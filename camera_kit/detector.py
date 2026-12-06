"""Detector wrappers. The pipeline only needs detect(image) -> raw boxes, so tests can swap in a fake."""
from __future__ import annotations

from typing import Callable, Dict, List

CUSTOM_NAMES = {
    "table_empty": 0, "table_waiting_order": 1, "table_dining": 2, "table_dirty": 3,
    "customer": 4, "staff": 5,
}


def detect_mode(names: Dict[int, str]) -> str:
    """'custom' when the model carries the tracker's own classes, 'coco' for a standard pretrained YOLO."""
    values = {str(v).lower() for v in names.values()}
    if {"table_empty", "table_waiting_order", "table_dining", "table_dirty"} <= values:
        return "custom"
    if names.get(0) == "person" and names.get(60) == "dining table":
        return "coco"
    raise SystemExit(
        "This model is neither the trained restaurant model (table_empty, table_waiting_order, table_dining, "
        "table_dirty, customer, staff) nor a standard COCO YOLO (person, dining table). Its classes: "
        + ", ".join(f"{k}={v}" for k, v in sorted(names.items())[:20])
    )


class YoloDetector:
    """Ultralytics YOLO. Boxes come back as {"cls", "name", "conf", "xyxy"} with the model's own class ids,
    except that a custom model's ids are renamed to the tracker's (by class name, so the training order
    does not matter)."""

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 960, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.names: Dict[int, str] = dict(self.model.names)
        self.mode = detect_mode(self.names)
        self.remap = {}
        if self.mode == "custom":
            self.remap = {i: CUSTOM_NAMES[str(n).lower()] for i, n in self.names.items() if str(n).lower() in CUSTOM_NAMES}

    def detect(self, image) -> List[dict]:
        result = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        for c, p, xy in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
            c = int(c)
            if self.mode == "custom":
                if c not in self.remap:
                    continue
                out.append({"cls": self.remap[c], "name": self.names[c], "conf": float(p), "xyxy": [float(v) for v in xy]})
            else:
                out.append({"cls": c, "name": self.names[c], "conf": float(p), "xyxy": [float(v) for v in xy]})
        return out


class FakeDetector:
    """For tests and demos: a function from the image to raw boxes."""

    def __init__(self, fn: Callable, mode: str = "custom", names: Dict[int, str] | None = None):
        self.fn, self.mode, self.names = fn, mode, names or {}

    def detect(self, image) -> List[dict]:
        return self.fn(image)
