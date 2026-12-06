"""Turns raw detector boxes into the frame the tracker expects.

The model finds boxes: tables (4 classes), customers and staff. The tracker wants,
per table, its class, how many people sit at it, and whether staff is there. This
module does that step, so the model does not have to know about tables at all.

Classes: 0 table_empty, 1 table_waiting_order, 2 table_dining, 3 table_dirty,
         4 customer, 5 staff.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

TABLE_CLASSES = {0: "table_empty", 1: "table_waiting_order", 2: "table_dining", 3: "table_dirty"}
CUSTOMER, STAFF = 4, 5

# A person belongs to a table when the middle of their box falls inside the table's box
# grown by this much (people sit and stand around a table, not exactly on it).
GROW_X, GROW_Y = 0.1, 0.2


def _centre(box: Sequence[float]) -> tuple:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _grown(box: Sequence[float]) -> tuple:
    w, h = box[2] - box[0], box[3] - box[1]
    return box[0] - GROW_X * w, box[1] - GROW_Y * h, box[2] + GROW_X * w, box[3] + GROW_Y * h


def assign(boxes: List[dict]) -> dict:
    """Which people stand or sit at which table.

    Returns the table boxes, the people boxes, and for every person the index of the
    table they belong to (or None). frame_from_boxes and the live viewer both use this,
    so what the viewer draws is exactly what the tracker is told.
    """
    tables = [b for b in boxes if b["cls"] in TABLE_CLASSES]
    people = [b for b in boxes if b["cls"] in (CUSTOMER, STAFF)]
    owner: List[Optional[int]] = []
    for person in people:
        px, py = _centre(person["xyxy"])
        # The nearest table whose grown box holds this person.
        best, best_distance = None, None
        for i, table in enumerate(tables):
            gx1, gy1, gx2, gy2 = _grown(table["xyxy"])
            if gx1 <= px <= gx2 and gy1 <= py <= gy2:
                tx, ty = _centre(table["xyxy"])
                distance = (px - tx) ** 2 + (py - ty) ** 2
                if best_distance is None or distance < best_distance:
                    best, best_distance = i, distance
        owner.append(best)
    return {"tables": tables, "people": people, "owner": owner}


def frame_from_boxes(
    camera_id: str,
    frame_id: int,
    timestamp: str,
    width: int,
    height: int,
    boxes: List[dict],
) -> dict:
    """boxes: [{"cls": int, "conf": float, "xyxy": [x1, y1, x2, y2]}, ...] in pixels."""
    found = assign(boxes)
    tables, people, owner = found["tables"], found["people"], found["owner"]
    customers: Dict[int, int] = {i: 0 for i in range(len(tables))}
    staff: Dict[int, float] = {}

    for person, best in zip(people, owner):
        if best is None:
            continue
        if person["cls"] == CUSTOMER:
            customers[best] += 1
        else:
            staff[best] = max(staff.get(best, 0.0), person.get("conf", 0.9))

    rows = []
    for i, table in enumerate(tables):
        rows.append(
            {
                "box": list(table["xyxy"]),
                "state": TABLE_CLASSES[table["cls"]],
                "people_count": customers[i],
                "has_waiter": i in staff,
                "confidence": round(float(table.get("conf", 0.9)), 3),
            }
        )
    return {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "camera_id": camera_id,
        "frame_width": width,
        "frame_height": height,
        "tables": rows,
    }
