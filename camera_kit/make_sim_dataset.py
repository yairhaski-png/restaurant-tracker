#!/usr/bin/env python3
"""Make a YOLO dataset from the 3D simulator, headless. Up to 30 tables in one frame (the 'hall30' restaurant).

  pip install playwright && playwright install chromium
  python camera_kit/make_sim_dataset.py --sim ../restaurant_sim_local/restaurant_sim.html --out dataset

The simulator file is patched in memory (scenarios + the 30-table hall), nothing on disk changes.
Classes: 0 table_empty, 1 table_waiting_order, 2 table_dining, 3 table_dirty, 4 customer, 5 staff.
"""
import argparse
import asyncio
import base64
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import patch_simulator  # noqa: E402

CLASSES = ["table_empty", "table_waiting_order", "table_dining", "table_dirty", "customer", "staff"]

STEP = """(a) => {
  const {SCN, CFG, S, fastForward, sync, updateLighting, randomize, restoreLights, personBoxes, capture, labels, rnd} = window.__sim, cams = window.__sim.cams();
  SCN.pause = Math.random() < a.pause; CFG.traffic = rnd(.6, 2);
  fastForward(rnd(60, 240)); sync(); updateLighting(true); randomize(true); S.frame++;
  const pbs = personBoxes(), out = [];
  for (const cam of cams) {
    const W = a.W, H = a.H, cv = capture(cam, W, H), L = labels(cam, W, H, pbs);
    out.push({id: cam.userData.id, img: cv.toDataURL('image/jpeg', rnd(.74, .92)),
              L: L.map(l => ({cls: l.cls, r: l.r, tid: l.table_id || null}))});
  }
  randomize(false); restoreLights();
  return {frame: S.frame, out};
}"""

BUILD = """(a) => { const {RESTS, buildScene, CFG, rnd, fastForward, updateLighting} = window.__sim;
  const def = RESTS.find(r => r.id === a.id); buildScene(def); CFG.running = false;
  window.__sim.S.t = rnd(11.3, 22.5) * 3600; fastForward(rnd(30, 70) * 60); updateLighting(true); return def.tables.length; }"""


def yolo_lines(L, W, H):
    lines = []
    for l in L:
        x1, y1, x2, y2 = l["r"]
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        full, kept = (x2 - x1) * (y2 - y1), max(0, cx2 - cx1) * max(0, cy2 - cy1)
        if full <= 0 or kept / full < 0.3 or cx2 - cx1 < 5 or cy2 - cy1 < 5:
            continue
        lines.append(f"{l['cls']} {(cx1+cx2)/2/W:.6f} {(cy1+cy2)/2/H:.6f} {(cx2-cx1)/W:.6f} {(cy2-cy1)/H:.6f}")
    return lines


async def run(args):
    from playwright.async_api import async_playwright

    html = patch_simulator.patch(Path(args.sim).read_text(encoding="utf-8"))
    tmp = Path(args.sim).with_name("_dataset_gen.html")
    tmp.write_text(html, encoding="utf-8")
    out = Path(args.out)
    for part in ("train", "val"):
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    classes_seen = [0] * 6
    max_tables = 0
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            page = await browser.new_page(viewport={"width": 1200, "height": 800})
            await page.goto(tmp.as_uri())
            await page.wait_for_timeout(2500)
            plan = [("hall30", args.hall, 960, 720), ("grand", args.other, 640, 480), ("cafe", args.other, 640, 480), ("bistro", args.other, 640, 480)]
            for rid, frames, W, H in plan:
                await page.evaluate(BUILD, {"id": rid})
                for i in range(frames):
                    part = "val" if i % 8 == 7 else "train"
                    res = await page.evaluate(STEP, {"W": W, "H": H, "pause": args.pause})
                    for cam in res["out"]:
                        name = f"{rid}_{cam['id']}_{res['frame']:05d}"
                        (out / "images" / part / f"{name}.jpg").write_bytes(base64.b64decode(cam["img"].split(",")[1]))
                        lines = yolo_lines(cam["L"], W, H)
                        (out / "labels" / part / f"{name}.txt").write_text("\n".join(lines))
                        counts[part] += 1
                        for ln in lines:
                            classes_seen[int(ln.split()[0])] += 1
                        max_tables = max(max_tables, sum(1 for ln in lines if int(ln.split()[0]) < 4))
                    if i % 10 == 0:
                        print(f"{rid}: frame {i + 1}/{frames}", flush=True)
            await browser.close()
    finally:
        tmp.unlink(missing_ok=True)
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n")
    summary = {"images": counts, "boxes_per_class": dict(zip(CLASSES, classes_seen)), "most_tables_in_one_image": max_tables}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--hall", type=int, default=56, help="frames of the 30-table hall (5 cameras each)")
    ap.add_argument("--other", type=int, default=16, help="frames of each of the other restaurants")
    ap.add_argument("--pause", type=float, default=0.45, help="share of frames with waiters on break, to get more waiting/dirty tables")
    random.seed(7)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
