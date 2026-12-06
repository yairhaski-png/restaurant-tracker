#!/usr/bin/env python3
"""Run the trained YOLO model on a camera and feed the tracker. Nothing else to set up.

  pip install ultralytics opencv-python httpx
  python3 cv_runner.py --source rtsp://user:pass@192.168.1.20/stream --weights best.pt --camera-id front
  python3 cv_runner.py --source http://localhost:8080/stream/cam1.mjpg --weights best.pt --camera-id cam1
  python3 cv_runner.py --source 0 --weights best.pt --camera-id webcam      # a USB camera

One process per camera. The tracker discovers the tables from the boxes on its own;
open the dashboard, press Edit, and rename, merge or fix anything.
"""
import argparse
import time
from datetime import datetime

import httpx

from cv_bridge import frame_from_boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="RTSP/HTTP stream, a video file, or a camera number")
    ap.add_argument("--weights", required=True, help="the trained model, e.g. best.pt")
    ap.add_argument("--camera-id", required=True)
    ap.add_argument("--tracker", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to analyse")
    ap.add_argument("--conf", type=float, default=0.25, help="lowest detector confidence to send")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    client = httpx.Client(base_url=args.tracker, timeout=10.0,
                          headers={"X-API-Key": args.api_key} if args.api_key else {})
    frame_id, last = 0, 0.0
    while True:
        ok, image = cap.read()
        if not ok:
            print("no frame, retrying")
            time.sleep(1)
            cap.release()
            cap = cv2.VideoCapture(source)
            continue
        if time.time() - last < 1.0 / args.fps:
            continue                       # drop frames: the tracker needs a couple a second
        last = time.time()
        frame_id += 1
        result = model.predict(image, conf=args.conf, verbose=False)[0]
        boxes = [
            {"cls": int(c), "conf": float(p), "xyxy": [float(v) for v in xy]}
            for c, p, xy in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())
        ]
        height, width = image.shape[:2]
        frame = frame_from_boxes(args.camera_id, frame_id, datetime.now().astimezone().isoformat(), width, height, boxes)
        try:
            client.post("/detection", json=frame).raise_for_status()
        except Exception as e:
            print("tracker not reachable:", e)


if __name__ == "__main__":
    main()
