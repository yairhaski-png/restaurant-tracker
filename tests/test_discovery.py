"""Tables found from boxes alone, and the manager fixing them afterwards."""
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

START = datetime(2026, 12, 2, 18, 0, 0)

BOXES = {
    "a": [0.10, 0.10, 0.25, 0.30],
    "b": [0.50, 0.10, 0.70, 0.35],
    "c": [0.30, 0.60, 0.50, 0.90],
}


def frame(sec, boxes, camera="cam1", state="table_empty", confidence=0.9, **extra):
    return {
        "frame_id": sec,
        "timestamp": (START + timedelta(seconds=sec)).isoformat(),
        "camera_id": camera,
        "tables": [
            {"box": box, "state": state if isinstance(state, str) else state[name],
             "confidence": confidence, **extra}
            for name, box in boxes.items()
        ],
    }


def feed(client, seconds, boxes, camera="cam1", state="table_empty", start=0, **extra):
    for sec in range(start, start + seconds):
        client.post("/detection", json=frame(sec, boxes, camera, state, **extra)).raise_for_status()


@pytest.fixture
def client(tmp_path):
    app = create_app(db_path=tmp_path / "t.db", config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as c:
        yield c


def ids(client):
    return sorted(t["table_id"] for t in client.get("/tables").json())


def test_tables_appear_by_themselves_once_seen_steadily(client):
    feed(client, 3, BOXES)
    assert ids(client) == []                  # too soon to call them tables
    feed(client, 10, BOXES, start=3)
    assert ids(client) == ["T1", "T2", "T3"]
    layout = client.get("/layout").json()["tables"]
    assert len(layout) == 3 and not any(t["auto"] for t in layout)


def test_jittery_boxes_stay_the_same_table(client):
    for sec in range(40):
        shift = 0.004 * ((sec % 5) - 2)
        jittered = {k: [v[0] + shift, v[1] - shift, v[2] + shift, v[3] - shift] for k, v in BOXES.items()}
        client.post("/detection", json=frame(sec, jittered))
    assert len(ids(client)) == 3


def test_a_partly_hidden_table_is_still_the_same_table(client):
    feed(client, 15, BOXES)
    narrowed = dict(BOXES, a=[0.10, 0.10, 0.20, 0.30])      # half hidden by a pillar
    feed(client, 15, narrowed, start=15)
    assert len(ids(client)) == 3


def test_a_one_off_false_detection_is_not_a_table(client):
    feed(client, 15, BOXES)
    client.post("/detection", json=frame(20, {"ghost": [0.8, 0.8, 0.9, 0.95]}))
    feed(client, 30, BOXES, start=21)
    assert len(ids(client)) == 3


def test_unsure_detections_never_create_tables(client):
    feed(client, 30, BOXES, confidence=0.3)
    assert ids(client) == []


def test_pixel_boxes_need_the_image_size(client):
    pixel = {"frame_id": 1, "timestamp": START.isoformat(), "camera_id": "cam1",
             "tables": [{"box": [64, 48, 160, 144], "confidence": 0.9, "state": "table_empty"}]}
    assert client.post("/detection", json=pixel).status_code == 422
    pixel.update(frame_width=640, frame_height=480)
    assert client.post("/detection", json=pixel).status_code == 200


def test_pixel_and_normalised_boxes_are_the_same_place(client):
    for sec in range(15):
        client.post("/detection", json=frame(sec, {"a": [0.1, 0.1, 0.25, 0.3]}))
    for sec in range(15, 30):
        pixel = {"frame_id": sec, "timestamp": (START + timedelta(seconds=sec)).isoformat(),
                 "camera_id": "cam1", "frame_width": 1000, "frame_height": 500,
                 "tables": [{"box": [100, 50, 250, 150], "confidence": 0.9, "state": "table_empty"}]}
        client.post("/detection", json=pixel)
    assert ids(client) == ["T1"]


def test_discovered_table_tracks_state_like_any_other(client):
    feed(client, 15, BOXES)
    feed(client, 20, BOXES, start=15, state={"a": "table_waiting_order", "b": "table_empty", "c": "table_empty"})
    states = {t["table_id"]: t["occupancy"] for t in client.get("/tables").json()}
    assert list(states.values()).count("WAITING_ORDER") == 1


def test_names_survive_a_restart(tmp_path):
    kwargs = dict(db_path=tmp_path / "t.db", config_path=tmp_path / "c.json", run_background=False)
    with TestClient(create_app(**kwargs)) as c:
        feed(c, 15, BOXES)
        c.patch("/tables/T2", json={"name": "Window"})
        names = ids(c)
    with TestClient(create_app(**kwargs)) as c:
        feed(c, 15, BOXES, start=1000)
        assert ids(c) == names == ["T1", "T3", "Window"]


# ---------- the manager fixes things ----------

def test_rename_keeps_state_and_history(client):
    feed(client, 15, BOXES, state="table_dining")
    assert client.patch("/tables/T1", json={"name": "Bar"}).status_code == 200
    assert "Bar" in ids(client) and "T1" not in ids(client)
    assert any(e["type"] == "table_seated" for e in client.get("/tables/Bar/history").json())
    feed(client, 5, BOXES, start=15, state="table_dining")
    assert ids(client).count("Bar") == 1 and len(ids(client)) == 3     # still the same slot


def test_rename_to_an_existing_name_is_refused(client):
    feed(client, 15, BOXES)
    assert client.patch("/tables/T1", json={"name": "T2"}).status_code == 409


def test_seats_and_position_stick(client):
    feed(client, 15, BOXES)
    client.patch("/tables/T1", json={"seats": 6, "x": 1.5, "y": 2.5})
    t1 = next(t for t in client.get("/layout").json()["tables"] if t["table_id"] == "T1")
    assert (t1["seats"], t1["x"], t1["y"]) == (6, 1.5, 2.5)
    assert next(t for t in client.get("/tables").json() if t["table_id"] == "T1")["seats"] == 6


def test_moving_needs_both_coordinates(client):
    feed(client, 15, BOXES)
    assert client.patch("/tables/T1", json={"x": 3}).status_code == 422


def test_unknown_table_is_404(client):
    assert client.patch("/tables/NOPE", json={"seats": 2}).status_code == 404
    assert client.delete("/tables/NOPE").status_code == 404


def test_deleted_table_is_not_found_again(client):
    feed(client, 15, BOXES)
    assert client.delete("/tables/T3").status_code == 200
    feed(client, 40, BOXES, start=15)
    assert ids(client) == ["T1", "T2"]


def test_merging_two_cameras_views_makes_one_table(client):
    other = {"a2": [0.60, 0.50, 0.80, 0.80]}
    feed(client, 15, {"a": BOXES["a"]}, camera="cam1")
    feed(client, 15, other, camera="cam2")
    assert ids(client) == ["T1", "T2"]
    assert client.post("/tables/T2/merge", json={"into": "T1"}).status_code == 200
    assert ids(client) == ["T1"]
    # Both cameras now feed T1 and it takes the clearest view.
    feed(client, 20, {"a": BOXES["a"]}, camera="cam1", state="table_empty", start=15)
    feed(client, 20, other, camera="cam2", state="table_dining", start=15)
    t1 = client.get("/tables/T1").json()
    assert sorted(t1["source_cameras"]) == ["cam1", "cam2"]


def test_merge_into_itself_or_unknown_is_refused(client):
    feed(client, 15, BOXES)
    assert client.post("/tables/T1/merge", json={"into": "T1"}).status_code == 422
    assert client.post("/tables/T1/merge", json={"into": "NOPE"}).status_code == 404


def test_merge_drops_the_duplicates_history_but_keeps_the_others(client):
    feed(client, 15, {"a": BOXES["a"]}, camera="cam1", state="table_dining")
    feed(client, 15, {"a2": [0.6, 0.5, 0.8, 0.8]}, camera="cam2", state="table_dining")
    assert client.get("/tables/T2/history").json()
    client.post("/tables/T2/merge", json={"into": "T1"})
    assert client.get("/tables/T2/history").json() == []
    assert client.get("/tables/T1/history").json()


def test_synchronised_changes_across_cameras_are_suggested_as_a_merge(client):
    far = {"x": [0.6, 0.5, 0.8, 0.8]}
    lone = {"y": [0.1, 0.1, 0.3, 0.3]}
    sec = 0
    cycle = ["table_empty", "table_waiting_order", "table_dining", "table_dirty", "table_empty", "table_waiting_order"]
    for state in cycle:
        for _ in range(25):
            client.post("/detection", json=frame(sec, {"a": BOXES["a"]}, "cam1", state))
            client.post("/detection", json=frame(sec, far, "cam2", state))
            client.post("/detection", json=frame(sec, lone, "cam3", "table_empty"))
            sec += 1
    suggestion = client.get("/discovery").json()["suggestions"]
    assert len(suggestion) == 1
    assert sorted(suggestion[0]["cameras"]) == ["cam1", "cam2"]


def test_independent_tables_are_not_suggested(client):
    sec = 0
    one = ["table_empty", "table_waiting_order", "table_dining", "table_dirty"] * 2
    two = ["table_empty", "table_empty", "table_dirty", "table_dining", "table_waiting_order", "table_empty", "table_dirty", "table_dining"]
    for first, second in zip(one, two):
        for _ in range(60 if first != second else 20):
            client.post("/detection", json=frame(sec, {"a": BOXES["a"]}, "cam1", first))
            client.post("/detection", json=frame(sec, {"x": [0.6, 0.5, 0.8, 0.8]}, "cam2", second))
            sec += 1
    assert client.get("/discovery").json()["suggestions"] == []


def test_reset_starts_over(client):
    feed(client, 15, BOXES)
    client.post("/discovery/reset")
    assert ids(client) == []
    feed(client, 15, BOXES, start=15)
    assert len(ids(client)) == 3


def test_edits_need_the_key_when_one_is_set(tmp_path):
    app = create_app(db_path=":memory:", config_path=tmp_path / "c.json", run_background=False, api_key="k")
    with TestClient(app) as c:
        for sec in range(15):
            c.post("/detection", json=frame(sec, BOXES), headers={"X-API-Key": "k"})
        assert c.patch("/tables/T1", json={"seats": 4}).status_code == 401
        assert c.delete("/tables/T1").status_code == 401
        assert c.patch("/tables/T1", json={"seats": 4}, headers={"X-API-Key": "k"}).status_code == 200
