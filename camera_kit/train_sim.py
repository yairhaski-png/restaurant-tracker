#!/usr/bin/env python3
"""Train the six-class restaurant model on the dataset from make_sim_dataset.py.

  python camera_kit/train_sim.py --data dataset/data.yaml --epochs 30 --device cuda:0
  python camera_kit/run_camera.py --source 0 --weights runs/restaurant/weights/best.pt

On a CPU this is slow (minutes per epoch). On a graphics card it takes a few minutes in total.
max_det is raised so a frame with 30 tables, 90 customers and the staff is never cut off.
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="yolo11n.pt", help="starting weights")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.base)
    model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(Path(args.out).resolve()), name="restaurant", exist_ok=True, plots=False, workers=2, max_det=300,
                fliplr=0.5, mosaic=1.0, close_mosaic=3, patience=0)


if __name__ == "__main__":
    main()
