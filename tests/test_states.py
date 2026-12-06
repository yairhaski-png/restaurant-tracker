"""State-class input (the simulator's table classes), restart recovery, auth, layout."""

import sqlite3
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Config
from app.db import Database
from app.engine import EventType, StateEngine
from app.main import create_app
from app.models import (
    DetectionFrame,
    Flag,
    Occupancy,
    TableDetection,
    TableKind,
)
from app.registry import TableRegistry

T0 = datetime(2026, 12, 2, 18, 0, 0)

EMPTY = TableKind.EMPTY
WAITING = TableKind.WAITING_ORDER
DINING = TableKind.DINING
DIRTY = TableKind.DIRTY


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def frame(t, kind, table_id="T1", cam="cam1", conf=0.9, staff=False, people=0):
    return DetectionFrame(
        frame_id=int(t),
        timestamp=at(t),
        camera_id=cam,
        tables=[
            TableDetection(
                table_id=table_id,
                state=kind,
                confidence=conf,
                staff_present=staff,
                people_count=people,
            )
        ],
    )


@pytest.fixture
def engine() -> StateEngine:
    return StateEngine(
        Config(
            waiting_order_seconds=180,
            state_confirm_seconds=6,
            vacate_seconds=60,
            dirty_needs_waiter_seconds=120,
            stale_seconds=30,
        )
    )


def run(engine, kind, start, stop, step=5, **kw):
    events = []
    for t in range(start, stop, step):
        events += engine.ingest(frame(t, kind, **kw))
    return events


def types(events):
    return [e.type for e in events]


def state(engine, t, table_id="T1"):
    return engine.state_of(table_id, at(t))


# ---------- table classes decide the state ----------


def test_class_must_persist_before_seating(engine):
    engine.ingest(frame(0, WAITING))
    assert state(engine, 0).occupancy is Occupancy.FREE
    engine.ingest(frame(3, EMPTY))
    engine.ingest(frame(6, WAITING))
    assert state(engine, 6).occupancy is Occupancy.FREE


def test_waiting_order_seats_table(engine):
    events = run(engine, WAITING, 0, 20)
    assert EventType.SEATED in types(events)
    assert state(engine, 20).occupancy is Occupancy.WAITING_ORDER
    seated = next(e for e in events if e.type == EventType.SEATED)
    assert seated.payload["state"] == "WAITING_ORDER"


def test_waiting_order_raises_alert_after_threshold(engine):
    run(engine, WAITING, 0, 150, step=10)
    assert Flag.NEEDS_WAITER not in state(engine, 150).flags
    events = run(engine, WAITING, 150, 200, step=10)
    assert EventType.NEEDS_WAITER_RAISED in types(events)
    assert Flag.NEEDS_WAITER in state(engine, 200).flags


def test_dining_never_raises_alert(engine):
    run(engine, WAITING, 0, 30, step=5)
    events = run(engine, DINING, 30, 2000, step=20)
    assert EventType.NEEDS_WAITER_RAISED not in types(events)
    assert Flag.NEEDS_WAITER not in state(engine, 1990).flags
    assert state(engine, 1990).occupancy is Occupancy.DINING


def test_order_taken_records_wait_and_clears_alert(engine):
    run(engine, WAITING, 0, 200, step=10)
    assert Flag.NEEDS_WAITER in state(engine, 200).flags
    events = run(engine, DINING, 200, 230, step=5)
    order = next(e for e in events if e.type == EventType.ORDER_TAKEN)
    assert order.payload["wait_seconds"] > 180
    cleared = [e for e in events if e.type == EventType.NEEDS_WAITER_CLEARED]
    assert cleared and cleared[0].payload["reason"] == "order_taken"
    assert Flag.NEEDS_WAITER not in state(engine, 230).flags


def test_back_to_waiting_reopens_the_order_clock(engine):
    run(engine, WAITING, 0, 20, step=5)
    run(engine, DINING, 20, 40, step=5)
    events = run(engine, WAITING, 40, 60, step=5)
    assert EventType.ORDER_REOPENED in types(events)
    assert state(engine, 55).occupancy is Occupancy.WAITING_ORDER


def test_guest_in_restroom_does_not_free_the_table(engine):
    run(engine, DINING, 0, 20, step=5)
    # The class stays dining while nobody is visible at the table.
    run(engine, DINING, 20, 600, step=10, people=0)
    assert state(engine, 590).occupancy is Occupancy.DINING


def test_party_leaving_a_dirty_table_becomes_dirty(engine):
    run(engine, DINING, 0, 30, step=5)
    events = run(engine, DIRTY, 100, 180, step=10)
    vacated = next(e for e in events if e.type == EventType.VACATED)
    assert vacated.payload["became"] == "DIRTY"
    assert state(engine, 170).occupancy is Occupancy.DIRTY


def test_party_leaving_a_clean_table_becomes_free(engine):
    run(engine, DINING, 0, 30, step=5)
    events = run(engine, EMPTY, 100, 180, step=10)
    vacated = next(e for e in events if e.type == EventType.VACATED)
    assert vacated.payload["became"] == "FREE"


def test_one_empty_frame_does_not_clean_a_dirty_table(engine):
    run(engine, DIRTY, 0, 20, step=5)
    assert state(engine, 15).occupancy is Occupancy.DIRTY
    engine.ingest(frame(20, EMPTY))
    engine.ingest(frame(23, DIRTY))
    engine.ingest(frame(30, EMPTY))
    assert state(engine, 30).occupancy is Occupancy.DIRTY
    events = engine.ingest(frame(37, EMPTY))
    assert EventType.CLEANED in types(events)
    assert state(engine, 37).occupancy is Occupancy.FREE


def test_table_first_seen_dirty_is_recorded(engine):
    events = run(engine, DIRTY, 0, 20, step=5)
    assert EventType.DIRTY_DETECTED in types(events)
    assert state(engine, 15).occupancy is Occupancy.DIRTY


def test_dirty_table_raises_alert_and_seating_clears_it(engine):
    run(engine, DIRTY, 0, 150, step=10)
    assert Flag.NEEDS_WAITER in state(engine, 140).flags
    events = run(engine, WAITING, 150, 175, step=5)
    assert EventType.SEATED in types(events)
    assert Flag.NEEDS_WAITER not in state(engine, 170).flags


def test_clearest_camera_decides_the_class(engine):
    for t in (0, 5, 10):
        engine.ingest(frame(t, WAITING, cam="cam1", conf=0.9))
        engine.ingest(frame(t, DINING, cam="cam2", conf=0.6))
    assert state(engine, 10).occupancy is Occupancy.WAITING_ORDER


# ---------- staff ----------


def test_has_waiter_alias_marks_anonymous_staff():
    detection = TableDetection.model_validate(
        {"table_id": "T1", "confidence": 0.9, "has_waiter": True}
    )
    assert detection.waiters_present[0].waiter_id == "staff"


def test_anonymous_staff_counts_as_a_visit_and_resets_the_clock(engine):
    run(engine, WAITING, 0, 150, step=10)
    events = engine.ingest(frame(160, WAITING, staff=True))
    visit = next(e for e in events if e.type == EventType.WAITER_VISIT)
    assert visit.payload["waiter_id"] == "staff"
    run(engine, WAITING, 170, 300, step=10)
    assert Flag.NEEDS_WAITER not in state(engine, 290).flags


def test_staff_walking_past_a_free_table_is_not_a_visit(engine):
    events = run(engine, EMPTY, 0, 60, step=5, staff=True)
    assert EventType.WAITER_VISIT not in types(events)


# ---------- input validation and ids ----------


def test_detection_needs_an_id_or_a_position():
    with pytest.raises(ValidationError):
        TableDetection.model_validate({"confidence": 0.9, "state": "table_empty"})


def test_declared_ids_need_no_position(engine):
    run(engine, WAITING, 0, 20)
    assert state(engine, 20).position is None
    assert engine.registry.get("T1") is not None


# ---------- restart recovery ----------


def test_restart_does_not_count_the_same_party_twice():
    config = Config(state_confirm_seconds=6)
    first = StateEngine(config)
    recorded = []
    for t in range(0, 20, 5):
        recorded += [e.to_dict() for e in first.ingest(frame(t, WAITING))]
    assert state(first, 15).occupancy is Occupancy.WAITING_ORDER

    second = StateEngine(config, TableRegistry())
    second.restore(recorded)
    events = []
    for t in range(60, 90, 5):
        events += second.ingest(frame(t, WAITING))
    assert EventType.SEATED not in types(events)
    assert second.state_of("T1", at(85)).occupancy is Occupancy.WAITING_ORDER


def test_restart_restores_a_dining_and_a_dirty_table():
    config = Config(state_confirm_seconds=6, vacate_seconds=30)
    first = StateEngine(config)
    recorded = []
    for t in range(0, 30, 5):
        recorded += [e.to_dict() for e in first.ingest(frame(t, WAITING, table_id="A"))]
    for t in range(30, 60, 5):
        recorded += [e.to_dict() for e in first.ingest(frame(t, DINING, table_id="A"))]
    for t in range(0, 20, 5):
        recorded += [e.to_dict() for e in first.ingest(frame(t, DIRTY, table_id="B"))]

    second = StateEngine(config, TableRegistry())
    second.restore(recorded)
    assert second.state_of("A", at(70)).occupancy is Occupancy.DINING
    assert second.state_of("B", at(70)).occupancy is Occupancy.DIRTY


def test_restored_table_does_not_alert_at_once(engine):
    recorded = []
    for t in range(0, 20, 5):
        recorded += [e.to_dict() for e in engine.ingest(frame(t, WAITING))]
    fresh = StateEngine(engine.config, TableRegistry())
    fresh.restore(recorded)
    # First sighting after a long outage must not read as hours of waiting.
    events = fresh.ingest(frame(5000, WAITING))
    assert EventType.NEEDS_WAITER_RAISED not in types(events)


# ---------- database migration ----------


def test_old_registry_table_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE registry (table_id TEXT PRIMARY KEY, x REAL NOT NULL, "
        "y REAL NOT NULL, seats INTEGER NOT NULL, samples INTEGER NOT NULL DEFAULT 1)"
    )
    conn.execute("INSERT INTO registry VALUES ('T1', 3.5, 7.2, 4, 12)")
    conn.commit()
    conn.close()

    db = Database(path)
    assert db.load_registry() == [("T1", 3.5, 7.2, 4, 12, 0)]
    db.save_registry([("T2", None, None, 0, 1, 0)])
    assert len(db.load_registry()) == 2


# ---------- API: layout, auth, restart, report ----------


def now_local() -> datetime:
    return datetime.now().replace(microsecond=0) - timedelta(minutes=2)


def post(client, base, offset, kind, table_id="T1", staff=False, headers=None, seats=None):
    body = {
        "frame_id": 1,
        "timestamp": (base + timedelta(seconds=offset)).isoformat(),
        "camera_id": "cam1",
        "tables": [
            {
                "table_id": table_id,
                "state": kind,
                "confidence": 0.9,
                "staff_present": staff,
                **({"seats": seats} if seats else {}),
            }
        ],
    }
    return client.post("/detection", json=body, headers=headers or {})


def make_app(tmp_path, **kw):
    return create_app(
        db_path=str(tmp_path / "t.db"),
        config_path=tmp_path / "c.json",
        run_background=False,
        **kw,
    )


def test_tables_without_positions_get_an_automatic_grid(tmp_path):
    with TestClient(make_app(tmp_path)) as c:
        base = now_local()
        for index in range(1, 5):
            post(c, base, 0, "table_empty", table_id=f"T{index}")
        layout = c.get("/layout").json()["tables"]
    assert len(layout) == 4
    assert all(t["auto"] for t in layout)
    assert len({(t["x"], t["y"]) for t in layout}) == 4


def test_put_layout_fixes_positions_and_seats(tmp_path):
    with TestClient(make_app(tmp_path)) as c:
        base = now_local()
        post(c, base, 0, "table_empty")
        r = c.put(
            "/layout", json={"tables": [{"table_id": "T1", "x": 2, "y": 3, "seats": 4}]}
        )
        assert r.status_code == 200
        table = c.get("/layout").json()["tables"][0]
        assert (table["x"], table["y"], table["seats"], table["auto"]) == (2, 3, 4, False)
        assert c.get("/tables").json()[0]["seats"] == 4
        # A later detection reporting other seats must not override the fixed layout.
        post(c, base, 10, "table_empty", seats=8)
        assert c.get("/tables").json()[0]["seats"] == 4


def test_layout_survives_a_restart(tmp_path):
    with TestClient(make_app(tmp_path)) as c:
        c.put("/layout", json={"tables": [{"table_id": "T1", "x": 2, "y": 3, "seats": 4}]})
    with TestClient(make_app(tmp_path)) as c:
        table = c.get("/layout").json()["tables"][0]
    assert (table["x"], table["y"], table["seats"], table["auto"]) == (2, 3, 4, False)


def test_api_key_protects_writes_only(tmp_path):
    headers = {"X-API-Key": "secret"}
    with TestClient(make_app(tmp_path, api_key="secret")) as c:
        base = now_local()
        assert post(c, base, 0, "table_empty").status_code == 401
        assert post(c, base, 0, "table_empty", headers={"X-API-Key": "nope"}).status_code == 401
        assert post(c, base, 0, "table_empty", headers=headers).status_code == 200
        layout = {"tables": [{"table_id": "T1", "x": 1, "y": 1, "seats": 2}]}
        assert c.put("/layout", json=layout).status_code == 401
        assert c.put("/layout", json=layout, headers=headers).status_code == 200
        assert c.post("/config", json={"language": "en"}).status_code == 401
        assert c.get("/tables").status_code == 200
        assert c.get("/layout").status_code == 200


def test_no_key_configured_leaves_the_api_open(tmp_path):
    with TestClient(make_app(tmp_path)) as c:
        assert post(c, now_local(), 0, "table_empty").status_code == 200


def test_api_restart_keeps_one_seating_per_party(tmp_path):
    base = now_local()
    with TestClient(make_app(tmp_path)) as c:
        for offset in (0, 7, 14):
            post(c, base, offset, "table_waiting_order")
        assert c.get("/tables").json()[0]["occupancy"] == "WAITING_ORDER"
    with TestClient(make_app(tmp_path)) as c:
        for offset in (60, 67, 74):
            post(c, base, offset, "table_waiting_order")
        history = c.get("/tables/T1/history").json()
        assert [e["type"] for e in history].count("table_seated") == 1
        assert c.get("/tables").json()[0]["occupancy"] == "WAITING_ORDER"


def test_report_has_order_wait_and_unidentified_staff(tmp_path):
    base = now_local()
    with TestClient(make_app(tmp_path)) as c:
        for offset in (0, 7):
            post(c, base, offset, "table_waiting_order")
        post(c, base, 12, "table_waiting_order", staff=True)
        for offset in (20, 27):
            post(c, base, offset, "table_dining")
        date = c.get("/report/dates").json()[0]
        report = c.get("/report/daily", params={"date": date}).json()

    assert report["totals"]["orders_taken"] == 1
    assert report["totals"]["unidentified_staff_visits"] == 1
    assert report["waiters"] == []
    assert report["tables"][0]["avg_order_wait_seconds"] == 20.0


# ---------- back-to-back parties ----------


def test_party_seated_right_after_another_counts_as_a_new_seating(engine):
    run(engine, WAITING, 0, 20, step=5)
    run(engine, DINING, 20, 40, step=5)
    run(engine, EMPTY, 40, 70, step=5)          # 30s empty: shorter than vacate_seconds
    events = run(engine, WAITING, 70, 90, step=5)
    kinds = types(events)
    assert EventType.VACATED in kinds
    assert EventType.SEATED in kinds
    assert EventType.ORDER_REOPENED not in kinds
    vacated = next(e for e in events if e.type == EventType.VACATED)
    assert vacated.payload["became"] == "FREE"
    assert vacated.timestamp == at(40)          # when they actually left, not when we noticed


def test_new_party_after_a_dirty_gap_records_a_dirty_vacate(engine):
    run(engine, DINING, 0, 20, step=5)
    run(engine, DIRTY, 20, 50, step=5)
    events = run(engine, WAITING, 50, 70, step=5)
    vacated = next(e for e in events if e.type == EventType.VACATED)
    assert vacated.payload["became"] == "DIRTY"


def test_brief_misread_is_not_a_new_party(engine):
    run(engine, WAITING, 0, 20, step=5)
    run(engine, DINING, 20, 40, step=5)
    run(engine, EMPTY, 40, 47, step=3)           # a few seconds of noise
    events = run(engine, WAITING, 50, 70, step=5)
    assert EventType.SEATED not in types(events)
    assert EventType.ORDER_REOPENED in types(events)


def test_quick_turnover_is_counted_by_the_report(tmp_path):
    base = now_local()
    with TestClient(make_app(tmp_path)) as c:
        for offset in (0, 7):
            post(c, base, offset, "table_waiting_order")
        for offset in (20, 27):
            post(c, base, offset, "table_dining")
        for offset in (40, 47, 54, 61):
            post(c, base, offset, "table_empty")
        for offset in (70, 77):
            post(c, base, offset, "table_waiting_order")
        date = c.get("/report/dates").json()[0]
        report = c.get("/report/daily", params={"date": date}).json()
    assert report["tables"][0]["turnover_count"] == 2
