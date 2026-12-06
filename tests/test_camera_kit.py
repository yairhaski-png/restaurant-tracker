from datetime import datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from camera_kit.detector import FakeDetector, detect_mode
from camera_kit.generic_mapper import map_coco
from camera_kit.pipeline import Pipeline

TABLE = {"cls": 60, "conf": 0.9, "xyxy": [100, 100, 300, 250]}


def person(x1, y1, x2, y2):
    return {"cls": 0, "conf": 0.9, "xyxy": [x1, y1, x2, y2]}


def cup():
    return {"cls": 41, "conf": 0.8, "xyxy": [180, 150, 200, 180]}


def classes(raw, **kw):
    return [b["cls"] for b in map_coco(raw, **kw)["boxes"]]


def test_generic_four_states():
    seated = person(120, 120, 200, 260)
    assert classes([TABLE, seated])[0] == 1                      # people, nothing on it
    assert classes([TABLE, seated, cup()])[0] == 2               # people, things on it
    assert classes([TABLE, cup()])[0] == 3                       # nobody, things on it
    assert classes([TABLE])[0] == 0                              # nobody, nothing on it


def test_generic_person_far_from_table_does_not_count():
    far = person(600, 100, 680, 260)
    assert classes([TABLE, far])[0] == 0


def test_generic_staff_guess_standing():
    standing = person(300, 90, 340, 250)                         # tall and narrow, next to the table
    assert classes([TABLE, standing], staff_guess="none")[1] == 4
    assert classes([TABLE, standing], staff_guess="standing")[1] == 5


def test_detect_mode():
    assert detect_mode({0: "person", 60: "dining table"}) == "coco"
    assert detect_mode({0: "table_dirty", 1: "table_empty", 2: "table_dining", 3: "table_waiting_order", 4: "staff", 5: "customer"}) == "custom"
    with pytest.raises(SystemExit):
        detect_mode({0: "cat", 1: "dog"})


def test_pipeline_custom_mode_matches_the_bridge_format():
    raw = [
        {"cls": 2, "name": "table_dining", "conf": 0.9, "xyxy": [100, 100, 300, 250]},
        {"cls": 4, "name": "customer", "conf": 0.8, "xyxy": [120, 120, 200, 260]},
        {"cls": 5, "name": "staff", "conf": 0.8, "xyxy": [300, 90, 340, 250]},
    ]
    p = Pipeline(FakeDetector(lambda img: raw, mode="custom"), "camX")
    res = p.process(np.zeros((400, 600, 3), np.uint8), 1, "2026-01-01T12:00:00+00:00")
    row = res["frame"]["tables"][0]
    assert row["state"] == "table_dining" and row["people_count"] == 1 and row["has_waiter"] is True
    assert res["tables"][0]["customers"] == 1 and res["tables"][0]["staff"] == 1
    assert [q["table"] for q in res["people"]] == [0, 0]
    assert res["frame"]["camera_id"] == "camX" and res["frame"]["frame_width"] == 600


def test_whole_chain_from_boxes_to_alerts(tmp_path):
    """Fake detector in standard-YOLO mode -> pipeline -> real tracker, over a seated, eating, left-behind sequence."""
    timeline = {"now": "empty"}

    def detect(_img):
        s = timeline["now"]
        out = [dict(TABLE, name="dining table")]
        if s in ("seated", "eating"):
            out.append(dict(person(120, 120, 200, 260), name="person"))
        if s in ("eating", "dirty"):
            out.append(dict(cup(), name="cup"))
        return out

    pipeline = Pipeline(FakeDetector(detect, mode="coco"), "cam1")
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    image = np.zeros((400, 600, 3), np.uint8)
    t0 = datetime(2026, 1, 1, 12, 0, 0).astimezone()
    seen = []
    with TestClient(app) as client:
        client.post("/config", json={"min_confidence": 0.5})
        clock, frame = 0, 0
        for state, seconds in (("empty", 60), ("seated", 240), ("eating", 150), ("dirty", 200), ("empty", 60)):
            timeline["now"] = state
            for _ in range(seconds):
                clock += 1
                frame += 1
                res = pipeline.process(image, frame, (t0 + timedelta(seconds=clock)).isoformat())
                client.post("/detection", json=res["frame"]).raise_for_status()
            tables = client.get("/tables").json()
            seen.append((state, tables[0]["occupancy"] if tables else None, tables[0]["flags"] if tables else None))
    by = {s: (o, f) for s, o, f in seen}
    assert by["empty"][0] == "FREE"
    assert by["seated"][0] == "WAITING_ORDER" and "needs_waiter" in by["seated"][1]
    assert by["eating"][0] == "DINING" and "needs_waiter" not in by["eating"][1]
    assert by["dirty"][0] == "DIRTY" and "needs_waiter" in by["dirty"][1]
    assert by["empty"][0] == "FREE"
