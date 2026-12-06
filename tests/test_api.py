import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(
        db_path=":memory:", config_path=tmp_path / "config.json", run_background=False
    )
    with TestClient(app) as c:
        c.post("/config", json={"needs_waiter_seconds": 60, "vacate_seconds": 10})
        yield c


def detection(ts: str, people: int, cam: str = "cam1", waiter: str | None = None, dirty=False):
    return {
        "frame_id": 1,
        "timestamp": ts,
        "camera_id": cam,
        "tables": [
            {
                "position": {"x": 3.5, "y": 7.2},
                "seats": 4,
                "people_count": people,
                "is_dirty": dirty,
                "confidence": 0.9,
                "waiters_present": (
                    [{"waiter_id": waiter, "confidence": 0.9}] if waiter else []
                ),
            }
        ],
    }


def test_detection_creates_table(client):
    r = client.post("/detection", json=detection("2026-12-02T18:00:00", 2))
    assert r.status_code == 200
    tables = client.get("/tables").json()
    assert len(tables) == 1
    assert tables[0]["table_id"] == "T1"
    assert tables[0]["occupancy"] == "OCCUPIED"


def test_utc_timestamps_are_converted_to_local(client):
    client.post("/detection", json=detection("2026-12-02T16:00:00Z", 2))
    history = client.get("/tables/T1/history").json()
    assert history[0]["timestamp"].startswith("2026-12-02T18:00:00")


def test_invalid_payload_is_rejected(client):
    bad = detection("2026-12-02T18:00:00", 2)
    bad["tables"][0]["confidence"] = 1.7
    assert client.post("/detection", json=bad).status_code == 422


def test_unknown_table_is_404(client):
    assert client.get("/tables/T99").status_code == 404


def test_history_records_transitions(client):
    client.post("/detection", json=detection("2026-12-02T18:00:00", 3))
    client.post("/detection", json=detection("2026-12-02T18:01:10", 3))
    client.post("/detection", json=detection("2026-12-02T18:01:20", 3, waiter="W1"))
    kinds = [e["type"] for e in client.get("/tables/T1/history").json()]
    assert kinds == [
        "table_seated",
        "needs_waiter_raised",
        "waiter_visit",
        "needs_waiter_cleared",
    ]


def test_layout_reports_positions_and_seats(client):
    client.post("/detection", json=detection("2026-12-02T18:00:00", 1))
    layout = client.get("/layout").json()
    assert layout["tables"] == [{"table_id": "T1", "x": 3.5, "y": 7.2, "seats": 4, "auto": False}]


def test_config_update_persists_and_applies(client):
    r = client.post("/config", json={"language": "en", "min_confidence": 0.95})
    assert r.json()["language"] == "en"
    # Detections at 0.9 are now below the minimum, so they cannot change state.
    client.post("/detection", json=detection("2026-12-02T18:00:00", 3))
    assert client.get("/tables").json()[0]["occupancy"] == "FREE"


def test_daily_report_aggregates(client):
    client.post("/detection", json=detection("2026-12-02T18:00:00", 3))
    client.post("/detection", json=detection("2026-12-02T18:01:10", 3))
    client.post("/detection", json=detection("2026-12-02T18:01:30", 3, waiter="W1"))
    client.post("/detection", json=detection("2026-12-02T18:20:00", 0))
    client.post("/detection", json=detection("2026-12-02T18:20:15", 0))
    report = client.get("/report/daily", params={"date": "2026-12-02"}).json()

    assert report["totals"]["seatings"] == 1
    assert report["totals"]["needs_waiter_alerts"] == 1
    table = report["tables"][0]
    assert table["turnover_count"] == 1
    assert table["avg_wait_for_waiter_seconds"] == 20.0
    waiter = report["waiters"][0]
    assert (waiter["waiter_id"], waiter["visits"], waiter["tables_served"]) == ("W1", 1, 1)
    assert report["hourly_heatmap"]["2026-12-02 18:00"]["seatings"] == 1


def test_evening_past_midnight_stays_in_one_report(client):
    client.post("/detection", json=detection("2026-12-02T23:50:00", 3))
    client.post("/detection", json=detection("2026-12-03T00:20:00", 3))
    assert client.get("/report/dates").json() == ["2026-12-02"]


def test_health_shows_camera_status(client):
    client.post("/detection", json=detection("2026-12-02T18:00:00", 1, cam="cam2"))
    health = client.get("/health").json()
    online = {c["camera_id"]: c["online"] for c in health["cameras"]}
    assert online["cam2"] is True
    assert online["cam1"] is False


def test_websocket_sends_snapshot_then_updates(client):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["kind"] == "snapshot"
        client.post("/detection", json=detection("2026-12-02T18:00:00", 3))
        message = ws.receive_json()
        assert message["kind"] == "update"
        assert any(e["type"] == "table_seated" for e in message["events"])
        assert message["tables"][0]["occupancy"] == "OCCUPIED"


def test_config_can_set_the_camera_list(client):
    client.post("/config", json={"cameras": ["camA", "camB"]})
    ids = [c["camera_id"] for c in client.get("/health").json()["cameras"]]
    assert ids == ["camA", "camB"]


def test_waiter_page_served(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        r = client.get("/waiter")
        assert r.status_code == 200
        assert "מלצר" in r.text and "/tables" in r.text and "function beep" in r.text


def test_report_page_served(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        r = client.get("/report")
        assert r.status_code == 200
        assert "סיכום יומי" in r.text and "/report/daily" in r.text and "wa.me" in r.text


def test_stats_dining_fallback_then_learned(tmp_path):
    from datetime import datetime, timedelta
    from fastapi.testclient import TestClient
    from app.main import create_app
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        # No history yet → fallback 45 min
        empty = client.get("/stats/dining").json()
        assert empty["fallback"] is True and empty["samples"] == 0
        # Feed a day of frames that create seatings and vacates (seated → dining → dirty → empty)
        t0 = datetime.now().astimezone()
        client.post("/config", json={"state_confirm_seconds": 3, "needs_waiter_seconds": 90, "vacate_seconds": 5, "min_confidence": 0.3})
        box = [.2, .2, .4, .5]
        for i, state in enumerate(["table_dining"] * 10 + ["table_dirty"] * 5 + ["table_empty"] * 10):
            frame = {"frame_id": i + 1, "timestamp": (t0 + timedelta(seconds=i * 60)).isoformat(),
                     "camera_id": "cam1", "frame_width": 640, "frame_height": 480,
                     "tables": [{"box": box, "state": state, "people_count": 2 if "dining" in state else 0, "confidence": .9}]}
            client.post("/detection", json=frame).raise_for_status()
        client.post("/tick", params={"at": (t0 + timedelta(seconds=30 * 60)).isoformat()})
        learned = client.get("/stats/dining").json()
        # At least one seating-vacate pair should now exist
        assert learned["samples"] >= 1
        assert learned["median_seconds"] >= 180


def test_queue_zone_crud_and_counting(tmp_path):
    from datetime import datetime, timedelta
    from fastapi.testclient import TestClient
    from app.main import create_app
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        assert client.get("/queue").json()["configured"] is False
        assert client.put("/zones", json={"cam1": [2, 0, 1, 1]}).status_code == 422          # bad geometry
        client.put("/zones", json={"cam1": [0.1, 0.1, 0.4, 0.9]}).raise_for_status()
        assert client.get("/zones").json() == {"cam1": [0.1, 0.1, 0.4, 0.9]}
        t0 = datetime.now().astimezone()
        for i in range(10):
            client.post("/detection", json={
                "frame_id": i + 1, "timestamp": (t0 + timedelta(seconds=i)).isoformat(), "camera_id": "cam1",
                "frame_width": 640, "frame_height": 480, "tables": [],
                "persons": [{"box": [0.15, 0.3, 0.25, 0.6]}, {"box": [0.2, 0.3, 0.3, 0.65]}, {"box": [0.9, 0.9, 0.95, 0.99]}],
            }).raise_for_status()
        q = client.get("/queue").json()
        assert q["total_now"] == 2 and q["longest_waiting_seconds"] >= 9
        # Empty for long enough → completed wait recorded and timer resets
        for i in range(12):
            client.post("/detection", json={
                "frame_id": 20 + i, "timestamp": (t0 + timedelta(seconds=30 + i)).isoformat(), "camera_id": "cam1",
                "frame_width": 640, "frame_height": 480, "tables": [], "persons": [],
            })
        q2 = client.get("/queue").json()
        assert q2["total_now"] == 0 and q2["longest_waiting_seconds"] == 0
        assert q2["zones"][0]["recent_completed_waits"] and q2["zones"][0]["recent_completed_waits"][-1] >= 9
        # Clear zones
        client.put("/zones", json={}).raise_for_status()
        assert client.get("/queue").json()["configured"] is False


def test_waiter_ack_records_visit_and_staff_list(tmp_path):
    from datetime import datetime, timedelta
    from fastapi.testclient import TestClient
    from app.main import create_app
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        client.post("/config", json={"waiter_names": ["אביב", "דני"], "state_confirm_seconds": 3, "needs_waiter_seconds": 20, "min_confidence": 0.3})
        assert client.get("/staff").json() == {"names": ["אביב", "דני"], "arucos": {}}
        t0 = datetime.now().astimezone()
        for i in range(8):
            client.post("/detection", json={"frame_id": i + 1, "timestamp": (t0 + timedelta(seconds=i * 5)).isoformat(),
                                             "camera_id": "cam1", "frame_width": 640, "frame_height": 480,
                                             "tables": [{"box": [.1, .1, .4, .4], "state": "table_waiting_order", "people_count": 2, "confidence": .9}]})
        client.post("/tick", params={"at": (t0 + timedelta(seconds=90)).isoformat()})
        tables_before = client.get("/tables").json()
        assert tables_before[0]["table_id"] == "T1"
        ack = client.post("/waiter/ack", json={"table_id": "T1", "waiter_id": "אביב"}).json()
        assert ack["accepted"] and ack["events"] and ack["events"][0]["type"] == "waiter_visit"
        assert ack["events"][0]["waiter_id"] == "אביב"
        waiters = client.get("/waiters").json()
        names = [w["waiter_id"] for w in waiters]
        assert "אביב" in names


def test_aruco_png_endpoint_and_pipeline_crediting(tmp_path):
    import cv2, numpy as np
    from fastapi.testclient import TestClient
    from app.main import create_app
    from camera_kit.detector import FakeDetector
    from camera_kit.pipeline import Pipeline
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        client.post("/config", json={"waiter_names": ["אביב"], "waiter_arucos": {"אביב": 7}, "state_confirm_seconds": 3, "needs_waiter_seconds": 15, "min_confidence": 0.3})
        png = client.get("/aruco/7.png")
        assert png.status_code == 200 and png.content.startswith(b"\x89PNG")
        assert client.get("/aruco/9000.png").status_code == 422
        # Build a frame: table + staff with marker inside
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        marker = cv2.aruco.generateImageMarker(dic, 7, 120)
        img = np.full((480, 640, 3), 200, dtype=np.uint8)
        img[140:260, 230:350] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        raw = [
            {"cls": 2, "name": "table_dining", "conf": 0.9, "xyxy": [150, 100, 350, 280]},
            {"cls": 5, "name": "staff", "conf": 0.9, "xyxy": [230, 130, 360, 320]},
        ]
        pipe = Pipeline(FakeDetector(lambda _: raw, mode="custom"), "cam1", aruco=True, aruco_to_name={7: "אביב"})
        res = pipe.process(img, 1, "2026-12-06T22:00:00+02:00")
        assert res["aruco"] and res["aruco"][0]["waiter"] == "אביב"
        assert res["frame"]["tables"][0]["waiters_present"][0]["waiter_id"] == "אביב"
