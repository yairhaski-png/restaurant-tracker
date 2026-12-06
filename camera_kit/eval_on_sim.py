#!/usr/bin/env python3
"""Measure how a trained model reads the simulator: per class accuracy, how many of the tables it finds in a
frame, and the full table-state recall at 30 tables. No cheating: the model only sees the image and gives boxes.

  python camera_kit/eval_on_sim.py --weights runs/restaurant/weights/best.pt --dataset dataset
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["table_empty", "table_waiting_order", "table_dining", "table_dirty", "customer", "staff"]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_truth(path, W, H):
    boxes = []
    for ln in Path(path).read_text().splitlines():
        if not ln.strip():
            continue
        c, cx, cy, w, h = map(float, ln.split())
        boxes.append((int(c), [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--part", default="val", choices=["val", "train"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.weights)
    print("classes the model trained on:", model.names)
    images = sorted((Path(args.dataset) / "images" / args.part).glob("*.jpg"))
    per_class_tp = Counter()
    per_class_fn = Counter()
    per_class_fp = Counter()
    state_hits = state_total = 0
    table_count_by_truth = defaultdict(lambda: [0, 0])  # truth tables -> [matched, found]
    confusion = defaultdict(int)
    samples = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]
        truth = read_truth(Path(args.dataset) / "labels" / args.part / (img_path.stem + ".txt"), W, H)
        result = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False, max_det=300)[0]
        pred = [(int(c), [float(v) for v in xy]) for c, xy in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist())]
        used = [False] * len(pred)
        truth_tables = [b for b in truth if b[0] < 4]
        matched_tables = 0
        for tc, tb in truth:
            best, best_score = -1, 0.3
            for i, (pc, pb) in enumerate(pred):
                if used[i]:
                    continue
                score = iou(tb, pb)
                if score > best_score and (pc < 4) == (tc < 4):
                    best, best_score = i, score
            if best >= 0:
                used[best] = True
                per_class_tp[tc] += 1
                confusion[(tc, pred[best][0])] += 1
                if tc < 4:
                    state_total += 1
                    matched_tables += 1
                    if pred[best][0] == tc:
                        state_hits += 1
            else:
                per_class_fn[tc] += 1
                if tc < 4:
                    state_total += 1
        for i, (pc, _pb) in enumerate(pred):
            if not used[i]:
                per_class_fp[pc] += 1
        bucket = table_count_by_truth[len(truth_tables)]
        bucket[0] += matched_tables
        bucket[1] += len(truth_tables)
        samples += 1

    def pct(a, b):
        return round(100 * a / b, 1) if b else None

    per_class = {CLASSES[i]: {"found": per_class_tp[i], "missed": per_class_fn[i], "false_alarms": per_class_fp[i],
                              "recall_pct": pct(per_class_tp[i], per_class_tp[i] + per_class_fn[i])}
                 for i in range(6)}
    buckets = {str(k): {"truth_tables_in_frame": k, "found_pct": pct(v[0], v[1]), "samples": sum(1 for p in images if True)} for k, v in sorted(table_count_by_truth.items())}
    for k, v in table_count_by_truth.items():
        buckets[str(k)]["found_pct"] = pct(v[0], v[1])
    out = {
        "images": samples,
        "per_class": per_class,
        "table_state_accuracy_pct_when_matched": pct(state_hits, state_total),
        "find_rate_by_truth_count": {k: buckets[k]["found_pct"] for k in sorted(buckets, key=int)},
        "confusion_tables_only": {f"{CLASSES[a]} -> {CLASSES[b]}": n for (a, b), n in confusion.items() if a < 4 and b < 4},
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    Path("eval_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
