"""Image -> boxes -> what the tracker is told, plus every fact the live viewer shows."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv_bridge import CUSTOMER, STAFF, TABLE_CLASSES, assign, frame_from_boxes  # noqa: E402
from camera_kit.generic_mapper import COCO_ITEMS, COCO_PERSON, COCO_TABLE, map_coco  # noqa: E402

CLASS_NAMES = {0: "table_empty", 1: "table_waiting_order", 2: "table_dining", 3: "table_dirty", 4: "customer", 5: "staff"}


class ArucoReader:
    """Reads 4x4 ArUco markers on waiter aprons. Returns {marker_id: (cx, cy)}.
    OpenCV does this natively; no training data needed."""

    def __init__(self, dictionary: str = "DICT_4X4_100"):
        import cv2
        self.cv2 = cv2
        self.dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        self.detector = cv2.aruco.ArucoDetector(self.dic, cv2.aruco.DetectorParameters())

    def read(self, image) -> Dict[int, tuple]:
        corners, ids, _ = self.detector.detectMarkers(image)
        if ids is None:
            return {}
        out = {}
        for i, marker_id in enumerate(ids.flatten().tolist()):
            pts = corners[i].reshape(-1, 2)
            out[int(marker_id)] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        return out


class Pipeline:
    def __init__(self, detector, camera_id: str, staff_guess: str = "none", aruco: bool = False, aruco_to_name: Optional[Dict[int, str]] = None):
        self.detector = detector
        self.camera_id = camera_id
        self.staff_guess = staff_guess
        self.aruco_reader = ArucoReader() if aruco else None
        self.aruco_to_name = aruco_to_name or {}

    def process(self, image, frame_id: int, timestamp: str) -> dict:
        height, width = image.shape[:2]
        raw = self.detector.detect(image)
        mode = self.detector.mode
        if mode == "coco":
            mapped = map_coco(raw, self.staff_guess)
            boxes = mapped["boxes"]
            facts = mapped["info"]
        else:
            boxes = [{"cls": b["cls"], "conf": b["conf"], "xyxy": b["xyxy"]} for b in raw if b["cls"] in CLASS_NAMES]
            facts = None

        found = assign(boxes)
        tables, people, owner = found["tables"], found["people"], found["owner"]
        table_rows = []
        for i, t in enumerate(tables):
            mine = [p for p, o in zip(people, owner) if o == i]
            customers = sum(1 for p in mine if p["cls"] == CUSTOMER)
            staff = sum(1 for p in mine if p["cls"] == STAFF)
            if mode == "coco":
                items = facts[i]["items"]
                code = ("seated_nothing" if items == 0 else "seated_items") if customers else ("gone_items" if items else "gone_nothing")
            else:
                items = None
                code = "model_class"
            table_rows.append({
                "i": i, "xyxy": t["xyxy"], "kind": TABLE_CLASSES[t["cls"]], "conf": round(t["conf"], 3),
                "customers": customers, "staff": staff, "items": items, "why": code,
            })
        # ArUco markers: a tiny tag pinned to a waiter's apron. If a marker centre falls inside a
        # person's box (or close to it), that person IS that waiter. No training, no face data.
        aruco_markers = self.aruco_reader.read(image) if self.aruco_reader else {}
        aruco_rows = []
        waiter_assignment: Dict[int, str] = {}      # person index -> waiter name
        for marker_id, (mx, my) in aruco_markers.items():
            name = self.aruco_to_name.get(marker_id)
            best, best_dist = None, 180.0 ** 2
            for i, p in enumerate(people):
                x1, y1, x2, y2 = p["xyxy"]
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    d = (mx - cx) ** 2 + (my - cy) ** 2
                    if d < best_dist:
                        best, best_dist = i, d
            if best is not None and name:
                waiter_assignment[best] = name
            aruco_rows.append({"id": marker_id, "cx": mx, "cy": my, "waiter": name})

        people_rows = [
            {"xyxy": p["xyxy"], "role": "staff" if p["cls"] == STAFF else "customer",
             "conf": round(p["conf"], 3), "table": o, "waiter": waiter_assignment.get(i)}
            for i, (p, o) in enumerate(zip(people, owner))
        ]
        def role(b):
            if mode == "coco" and b["cls"] in COCO_ITEMS:
                return "item"
            if b["cls"] in (COCO_PERSON, COCO_TABLE) if mode == "coco" else b["cls"] in CLASS_NAMES:
                return "table_or_person"
            return "ignored"

        raw_rows = [
            {"name": b.get("name", CLASS_NAMES.get(b["cls"], str(b["cls"]))), "conf": round(b["conf"], 3), "xyxy": b["xyxy"],
             "used": role(b) != "ignored", "role": role(b)}
            for b in raw
        ]
        frame = frame_from_boxes(self.camera_id, frame_id, timestamp, width, height, boxes)
        # Credit the waiter to every table whose area the ArUco-tagged person is standing in.
        if waiter_assignment:
            for i, row in enumerate(frame["tables"]):
                row.setdefault("waiters_present", [])
                for pi, name in waiter_assignment.items():
                    if owner[pi] == i and not any(w.get("waiter_id") == name for w in row["waiters_present"]):
                        row["waiters_present"].append({"waiter_id": name, "confidence": 0.99})
        return {
            "frame_id": frame_id, "timestamp": timestamp, "width": width, "height": height, "mode": mode,
            "raw": raw_rows, "tables": table_rows, "people": people_rows, "frame": frame, "aruco": aruco_rows,
        }
