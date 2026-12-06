#!/usr/bin/env python3
"""Feeds the tracker from the restaurant simulator, until the real YOLO model is plugged in.

It reads the simulator's /api/truth, takes the table class the simulator draws on each
camera (table_empty / table_waiting_order / table_dining / table_dirty), and posts it to
the tracker's /detection exactly like the CV will: one frame per camera, with a
table_id, the table class, people_count and has_waiter.

  python3 sim_adapter.py --sim http://localhost:8080 --tracker http://localhost:8000
  python3 sim_adapter.py --noise 0.05      # 5% of detections get a wrong class, to test robustness
  python3 sim_adapter.py --sim-html restaurant_sim.html   # pin real table positions on the map
  python3 sim_adapter.py --auto            # boxes only (like a real detector): the tracker finds the tables itself
  python3 sim_adapter.py --auto --jitter 0.03 --ghosts 0.02 --dropout 0.03   # a messy detector

Without --auto, people_count and has_waiter come from the simulator's truth and the table ids
from its boxes. With --auto the adapter behaves like the model: it only sends the table, customer
and staff boxes, and cv_bridge.py works out counts and waiters from them.
"""
import argparse
import json
import random
import re
from datetime import datetime, timedelta
import sys
import time
import urllib.request

import httpx

from cv_bridge import frame_from_boxes

STATES = ["table_empty", "table_waiting_order", "table_dining", "table_dirty"]


def get_json(url):
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.load(r)


def table_positions(html_path, restaurant):
    """Pull table x/z from the simulator source so the dashboard map matches the room."""
    src = open(html_path, encoding="utf-8").read()
    start = src.find(f"id:'{restaurant}'")
    if start < 0:
        return {}
    m = re.search(r"tables:\[((?:\['[^']+','[^']+',[-.\d]+,[-.\d]+\],?)+)\]", src[start:])
    if not m:
        return {}
    out = {}
    for tid, _kind, x, z in re.findall(r"\['([^']+)','([^']+)',([-.\d]+),([-.\d]+)\]", m.group(1)):
        out[tid] = (float(x), float(z))
    return out


class MonotonicStamps:
    """Keeps the timeline moving forward when the simulator page is reloaded.

    A reloaded simulator starts its clock again at opening time. The tracker (like any real
    system) never sees time go backwards, so the adapter shifts the stamps to continue from where they were.
    """

    def __init__(self):
        self.offset = timedelta(0)
        self.last = None

    def fix(self, stamp):
        shifted = datetime.fromisoformat(stamp) + self.offset
        if self.last is not None and shifted < self.last - timedelta(seconds=30):
            self.offset += (self.last - shifted) + timedelta(seconds=1)
            shifted = datetime.fromisoformat(stamp) + self.offset
            print("the simulator clock went back (page reloaded?): continuing the timeline from where it was")
        if self.last is None or shifted > self.last:
            self.last = shifted
        return shifted.isoformat()


def frames_from_boxes_auto(truth, rng, noise, jitter, ghosts, dropout):
    """The detector's view: only boxes (tables, customers, staff). The bridge does the rest."""
    for cam in truth.get("cameras", []):
        if cam.get("offline"):
            continue                          # a cut camera sends nothing, the tracker must notice
        boxes = []
        for box in cam["boxes"]:
            cls = box["cls"]
            if cls > 3:
                boxes.append({"cls": cls, "conf": round(rng.uniform(0.7, 0.95), 2), "xyxy": box["xyxy"]})
                continue
            if dropout and rng.random() < dropout:
                continue                      # the detector missed this table in this frame
            conf = round(rng.uniform(0.8, 0.97), 2)
            if noise and rng.random() < noise:
                cls, conf = rng.choice([0, 1, 2, 3]), round(rng.uniform(0.3, 0.6), 2)
            x1, y1, x2, y2 = box["xyxy"]
            if jitter:
                w, h = x2 - x1, y2 - y1
                x1 += rng.gauss(0, jitter * w); x2 += rng.gauss(0, jitter * w)
                y1 += rng.gauss(0, jitter * h); y2 += rng.gauss(0, jitter * h)
            boxes.append({"cls": cls, "conf": conf, "xyxy": [x1, y1, x2, y2]})
        if ghosts and rng.random() < ghosts:
            # A false positive: a table-sized box somewhere there is no table.
            gx, gy = rng.uniform(20, 500), rng.uniform(20, 380)
            boxes.append({"cls": rng.choice([0, 1, 2, 3]), "conf": round(rng.uniform(0.6, 0.9), 2),
                          "xyxy": [gx, gy, gx + rng.uniform(40, 120), gy + rng.uniform(40, 100)]})
        yield frame_from_boxes(cam["camera_id"], truth["frame_id"], truth["timestamp"], 640, 480, boxes)


def frames_from_truth(truth, rng, noise, auto=False, jitter=0.0, ghosts=0.0, dropout=0.0):
    if auto:
        yield from frames_from_boxes_auto(truth, rng, noise, jitter, ghosts, dropout)
        return
    by_id = {t["table_id"]: t for t in truth["tables"]}
    for cam in truth.get("cameras", []):
        if cam.get("offline"):
            continue
        tables = []
        for box in cam["boxes"]:
            if box["cls"] > 3 or not box.get("table_id"):
                continue
            if dropout and rng.random() < dropout:
                continue                      # the detector missed this table in this frame
            t = by_id[box["table_id"]]
            state = box["cls_name"]
            confidence = round(rng.uniform(0.8, 0.97), 2)
            if noise and rng.random() < noise:
                state = rng.choice(STATES)
                confidence = round(rng.uniform(0.3, 0.6), 2)
            row = {
                "state": state,
                "people_count": t["people_count"],
                "has_waiter": t["has_waiter"],
                "confidence": confidence,
            }
            if auto:
                # Like a real detector: where the table is in the image, and nothing else about it.
                x1, y1, x2, y2 = box["xyxy"]
                if jitter:
                    w, h = x2 - x1, y2 - y1
                    x1 += rng.gauss(0, jitter * w); x2 += rng.gauss(0, jitter * w)
                    y1 += rng.gauss(0, jitter * h); y2 += rng.gauss(0, jitter * h)
                row["box"] = [x1, y1, x2, y2]
            else:
                row["table_id"] = box["table_id"]
            tables.append(row)
        if auto and ghosts and rng.random() < ghosts:
            # A false positive: a table-sized box somewhere there is no table.
            gx, gy = rng.uniform(20, 500), rng.uniform(20, 380)
            tables.append({"state": rng.choice(STATES), "people_count": 0, "has_waiter": False,
                           "confidence": round(rng.uniform(0.6, 0.9), 2),
                           "box": [gx, gy, gx + rng.uniform(40, 120), gy + rng.uniform(40, 100)]})
        yield {
            "frame_id": truth["frame_id"],
            "timestamp": truth["timestamp"],
            "camera_id": cam["camera_id"],
            "frame_width": 640,
            "frame_height": 480,
            "tables": tables,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", default="http://localhost:8080")
    ap.add_argument("--tracker", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--sim-html", default=None)
    ap.add_argument("--auto", action="store_true", help="send boxes only, no table ids or layout")
    ap.add_argument("--jitter", type=float, default=0.0, help="box edge noise, as a fraction of the box size")
    ap.add_argument("--ghosts", type=float, default=0.0, help="chance per frame of a false table box")
    ap.add_argument("--dropout", type=float, default=0.0, help="chance a real table is missed in a frame")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    tracker = httpx.Client(base_url=args.tracker, timeout=10.0, headers=headers)

    print(f"waiting for the simulator at {args.sim} ...")
    truth = None
    while not truth or not truth.get("tables"):
        try:
            truth = get_json(args.sim + "/api/truth")
        except Exception:
            truth = None
        time.sleep(0.5)

    cams = sorted(c["camera_id"] for c in truth.get("cameras", []))
    if cams:
        tracker.post("/config", json={"cameras": cams, "restaurant_name": truth.get("restaurant")}).raise_for_status()
        print("cameras:", ", ".join(cams))

    positions = table_positions(args.sim_html, truth["restaurant"]) if args.sim_html and not args.auto else {}
    layout = []
    for t in truth["tables"]:
        row = {"table_id": t["table_id"], "seats": t["seats"]}
        if t["table_id"] in positions:
            x, z = positions[t["table_id"]]
            row.update(x=x, y=z)
        layout.append(row)
    if args.auto:
        print("auto mode: the tracker will find the tables from the boxes")
    elif all("x" in r for r in layout):
        tracker.put("/layout", json={"tables": layout}).raise_for_status()
        print(f"layout pinned: {len(layout)} tables, restaurant '{truth['restaurant']}'")
    else:
        print("no positions available: the dashboard will use an automatic grid")

    last_frame, sent = -1, 0
    stamps = MonotonicStamps()
    while True:
        try:
            truth = get_json(args.sim + "/api/truth")
        except Exception as e:
            print("simulator unreachable:", e)
            time.sleep(1)
            continue
        if truth["frame_id"] == last_frame:
            time.sleep(0.05)
            continue
        last_frame = truth["frame_id"]
        truth["timestamp"] = stamps.fix(truth["timestamp"])
        try:
            for frame in frames_from_truth(truth, rng, args.noise, args.auto, args.jitter, args.ghosts, args.dropout):
                tracker.post("/detection", json=frame).raise_for_status()
            sent += 1
        except Exception as e:
            print("tracker rejected a frame:", e)
            time.sleep(1)
            continue
        if sent % 200 == 0:
            print(f"{sent} simulator frames forwarded, sim time {truth.get('sim_time')}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
