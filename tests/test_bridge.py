from datetime import datetime

from cv_bridge import frame_from_boxes
from fastapi.testclient import TestClient

from app.main import create_app


def box(cls, x1, y1, x2, y2, conf=0.9):
    return {"cls": cls, "conf": conf, "xyxy": [x1, y1, x2, y2]}


def frame(boxes):
    return frame_from_boxes("cam1", 1, "2026-12-02T18:00:00", 640, 480, boxes)


def test_customers_are_counted_for_the_table_they_sit_at():
    result = frame([
        box(2, 100, 200, 200, 280),                 # table_dining
        box(4, 110, 150, 150, 260), box(4, 160, 150, 195, 260),
        box(4, 500, 100, 540, 220),                 # someone far from any table
    ])
    assert len(result["tables"]) == 1
    row = result["tables"][0]
    assert row["state"] == "table_dining" and row["people_count"] == 2 and row["has_waiter"] is False


def test_staff_next_to_a_table_marks_a_waiter_not_a_customer():
    row = frame([box(1, 100, 200, 200, 280), box(5, 190, 170, 225, 270)])["tables"][0]
    assert row["has_waiter"] is True and row["people_count"] == 0


def test_a_person_between_two_tables_counts_for_the_nearer_one():
    # The person's middle (205) is inside both tables' reach, and 5px nearer to the left one.
    result = frame([box(2, 100, 200, 200, 280), box(2, 215, 200, 315, 280), box(4, 190, 220, 220, 300)])
    assert [r["people_count"] for r in result["tables"]] == [1, 0]


def test_non_table_classes_do_not_become_tables():
    assert frame([box(4, 10, 10, 50, 120), box(5, 60, 10, 100, 120)])["tables"] == []


def test_bridge_output_is_accepted_and_the_tables_get_found():
    app = create_app(db_path=":memory:", config_path=None, run_background=False)
    with TestClient(app) as client:
        for sec in range(15):
            stamp = datetime(2026, 12, 2, 18, 0, sec).isoformat()
            boxes = [box(2, 100, 200, 200, 280), box(4, 120, 160, 160, 260), box(0, 400, 100, 480, 160)]
            r = client.post("/detection", json=frame_from_boxes("cam1", sec, stamp, 640, 480, boxes))
            assert r.status_code == 200
        states = {t["table_id"]: t for t in client.get("/tables").json()}
        assert len(states) == 2
        assert sorted(t["people_count"] for t in states.values()) == [0, 1]
