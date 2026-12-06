"""Turns the boxes of an ordinary pretrained YOLO (COCO classes) into the six classes the tracker uses.

This is the "works on almost any camera today" path, for when there is no custom model yet.
It is a heuristic, not a trained judgement:

  table box        = COCO "dining table"
  people           = COCO "person" (everyone counts as a customer, see staff_guess)
  things on table  = cups, glasses, bottles, bowls, cutlery, food

  people at the table, nothing on it   -> table_waiting_order
  people at the table, things on it    -> table_dining
  nobody there, things on it           -> table_dirty
  nobody there, nothing on it          -> table_empty

COCO has no "waiter", so staff can only be guessed (staff_guess="standing": a person whose box is
much taller than wide). With staff_guess="none" nobody is ever staff.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv_bridge import CUSTOMER, STAFF, assign  # noqa: E402

COCO_PERSON = 0
COCO_TABLE = 60
COCO_ITEMS = {39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}

STANDING_ASPECT = 2.2     # box height / width above this reads as standing


def _centre(b: Sequence[float]) -> tuple:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(point: tuple, box: Sequence[float], grow: float = 0.05) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - grow * w <= point[0] <= box[2] + grow * w
            and box[1] - grow * h <= point[1] <= box[3] + grow * h)


def is_standing(box: Sequence[float]) -> bool:
    w, h = max(box[2] - box[0], 1e-6), box[3] - box[1]
    return h / w >= STANDING_ASPECT


def map_coco(raw: List[dict], staff_guess: str = "none") -> Dict[str, list]:
    """raw: [{"cls": coco id, "conf", "xyxy"}]. Returns {"boxes": six-class boxes, "info": per table facts}.

    info[i] belongs to the i-th table box in "boxes" and holds the facts the decision used,
    so the viewer can say why a table got its class.
    """
    tables = [b for b in raw if b["cls"] == COCO_TABLE]
    items = [b for b in raw if b["cls"] in COCO_ITEMS]
    people = []
    for b in raw:
        if b["cls"] != COCO_PERSON:
            continue
        cls = STAFF if (staff_guess == "standing" and is_standing(b["xyxy"])) else CUSTOMER
        people.append({"cls": cls, "conf": b["conf"], "xyxy": b["xyxy"], "src": b})

    # First pass: who is at which table. The class of the table does not matter for that.
    provisional = [{"cls": 0, "conf": t["conf"], "xyxy": t["xyxy"]} for t in tables]
    found = assign(provisional + [{k: v for k, v in p.items() if k != "src"} for p in people])
    customers = [0] * len(tables)
    staff = [0] * len(tables)
    for person, owner in zip(people, found["owner"]):
        if owner is None:
            continue
        if person["cls"] == CUSTOMER:
            customers[owner] += 1
        else:
            staff[owner] += 1

    boxes: List[dict] = []
    info: List[dict] = []
    for i, table in enumerate(tables):
        on_table = sum(1 for it in items if _inside(_centre(it["xyxy"]), table["xyxy"]))
        if customers[i] > 0:
            cls = 2 if on_table > 0 else 1
        else:
            cls = 3 if on_table > 0 else 0
        boxes.append({"cls": cls, "conf": table["conf"], "xyxy": table["xyxy"]})
        info.append({"customers": customers[i], "staff": staff[i], "items": on_table})
    for p in people:
        boxes.append({"cls": p["cls"], "conf": p["conf"], "xyxy": p["xyxy"]})
    return {"boxes": boxes, "info": info}
