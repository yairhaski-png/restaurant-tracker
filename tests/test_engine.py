from datetime import datetime, timedelta

import pytest

from app.config import Config
from app.engine import EventType, StateEngine
from app.models import (
    DetectionFrame,
    Flag,
    Occupancy,
    Position,
    TableDetection,
    WaiterSighting,
)
from app.registry import TableRegistry

T0 = datetime(2026, 12, 2, 18, 0, 0)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def make_frame(
    t: float,
    people: int = 0,
    cam: str = "cam1",
    x: float = 3.0,
    y: float = 4.0,
    seats: int = 4,
    dirty: bool = False,
    waiter: str | None = None,
    conf: float = 0.9,
    waiter_conf: float = 0.9,
) -> DetectionFrame:
    return DetectionFrame(
        frame_id=int(t),
        timestamp=at(t),
        camera_id=cam,
        tables=[
            TableDetection(
                position=Position(x=x, y=y),
                seats=seats,
                people_count=people,
                is_dirty=dirty,
                confidence=conf,
                waiters_present=(
                    [WaiterSighting(waiter_id=waiter, confidence=waiter_conf)] if waiter else []
                ),
            )
        ],
    )


@pytest.fixture
def engine() -> StateEngine:
    config = Config(
        needs_waiter_seconds=300,
        dirty_needs_waiter_seconds=120,
        vacate_seconds=60,
        stale_seconds=30,
        camera_timeout_seconds=20,
    )
    return StateEngine(config)


def types(events) -> list[str]:
    return [e.type for e in events]


def state(engine: StateEngine, t: float, table_id: str = "T1"):
    return engine.state_of(table_id, at(t))


# ---------- occupancy ----------


def test_empty_table_is_free(engine):
    engine.ingest(make_frame(0, people=0))
    assert state(engine, 0).occupancy is Occupancy.FREE


def test_people_make_table_occupied(engine):
    engine.ingest(make_frame(0, people=0))
    events = engine.ingest(make_frame(10, people=3))
    assert EventType.SEATED in types(events)
    assert state(engine, 10).occupancy is Occupancy.OCCUPIED
    assert state(engine, 10).people_count == 3


def test_brief_gap_does_not_vacate(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0))
    engine.ingest(make_frame(40, people=0))
    assert state(engine, 40).occupancy is Occupancy.OCCUPIED


def test_empty_long_enough_vacates_to_free(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0))
    events = engine.ingest(make_frame(80, people=0))
    assert EventType.VACATED in types(events)
    assert state(engine, 80).occupancy is Occupancy.FREE


def test_people_returning_cancels_vacate(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0))
    engine.ingest(make_frame(50, people=2))
    engine.ingest(make_frame(100, people=2))
    assert state(engine, 100).occupancy is Occupancy.OCCUPIED


def test_vacated_with_plates_is_dirty(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0, dirty=True))
    engine.ingest(make_frame(80, people=0, dirty=True))
    assert state(engine, 80).occupancy is Occupancy.DIRTY


def test_dirty_table_reading_clean_becomes_free(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0, dirty=True))
    engine.ingest(make_frame(80, people=0, dirty=True))
    events = engine.ingest(make_frame(100, people=0, dirty=False))
    assert EventType.CLEANED in types(events)
    assert state(engine, 100).occupancy is Occupancy.FREE


# ---------- needs_waiter ----------


def test_needs_waiter_raised_after_threshold(engine):
    engine.ingest(make_frame(0, people=3))
    assert Flag.NEEDS_WAITER not in state(engine, 100).flags
    events = engine.ingest(make_frame(301, people=3))
    assert EventType.NEEDS_WAITER_RAISED in types(events)
    assert Flag.NEEDS_WAITER in state(engine, 301).flags


def test_needs_waiter_raised_only_once(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(301, people=3))
    events = engine.ingest(make_frame(320, people=3))
    assert EventType.NEEDS_WAITER_RAISED not in types(events)


def test_waiter_visit_clears_flag_and_records_response(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(301, people=3))
    events = engine.ingest(make_frame(350, people=3, waiter="W1"))
    assert EventType.NEEDS_WAITER_CLEARED in types(events)
    visit = next(e for e in events if e.type == EventType.WAITER_VISIT)
    assert visit.payload["waiter_id"] == "W1"
    assert visit.payload["alert_response_seconds"] == 49
    assert Flag.NEEDS_WAITER not in state(engine, 350).flags


def test_early_visit_resets_the_clock(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(200, people=3, waiter="W1"))
    engine.ingest(make_frame(450, people=3))
    assert Flag.NEEDS_WAITER not in state(engine, 450).flags
    engine.ingest(make_frame(510, people=3))
    assert Flag.NEEDS_WAITER in state(engine, 510).flags


def test_emptying_table_does_not_raise_needs_waiter(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(280, people=0))
    engine.ingest(make_frame(320, people=0))
    assert Flag.NEEDS_WAITER not in state(engine, 320).flags


def test_dirty_table_and_needs_waiter_combine(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0, dirty=True))
    engine.ingest(make_frame(80, people=0, dirty=True))
    engine.ingest(make_frame(210, people=0, dirty=True))
    s = state(engine, 210)
    assert s.occupancy is Occupancy.DIRTY
    assert Flag.NEEDS_WAITER in s.flags


def test_continuous_visit_counts_once(engine):
    engine.ingest(make_frame(0, people=3))
    all_events = []
    for t in range(100, 130, 2):
        all_events += engine.ingest(make_frame(t, people=3, waiter="W2"))
    assert types(all_events).count(EventType.WAITER_VISIT) == 1


def test_waiter_returning_after_gap_is_new_visit(engine):
    engine.ingest(make_frame(0, people=3))
    first = engine.ingest(make_frame(100, people=3, waiter="W2"))
    second = engine.ingest(make_frame(200, people=3, waiter="W2"))
    assert EventType.WAITER_VISIT in types(first)
    assert EventType.WAITER_VISIT in types(second)


def test_different_waiter_is_new_visit(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(100, people=3, waiter="W1"))
    events = engine.ingest(make_frame(104, people=3, waiter="W2"))
    assert EventType.WAITER_VISIT in types(events)


def test_low_confidence_waiter_is_ignored(engine):
    engine.ingest(make_frame(0, people=3))
    events = engine.ingest(make_frame(100, people=3, waiter="W1", waiter_conf=0.3))
    assert EventType.WAITER_VISIT not in types(events)


# ---------- confidence and fusion ----------


def test_weak_only_detection_does_not_change_state(engine):
    engine.ingest(make_frame(0, people=3))
    engine.ingest(make_frame(10, people=0, conf=0.2))
    engine.ingest(make_frame(100, people=0, conf=0.2))
    s = state(engine, 100)
    assert s.occupancy is Occupancy.OCCUPIED
    assert s.people_count == 3
    assert Flag.LOW_CONFIDENCE in s.flags


def test_weak_camera_is_outvoted_by_confident_one(engine):
    engine.ingest(make_frame(0, people=3, cam="cam1", conf=0.9))
    engine.ingest(make_frame(1, people=0, cam="cam2", conf=0.2))
    s = state(engine, 1)
    assert s.people_count == 3
    assert s.source_cameras == ["cam1"]


def test_occlusion_undercount_resolved_by_max(engine):
    engine.ingest(make_frame(0, people=2, cam="cam1"))
    engine.ingest(make_frame(1, people=4, cam="cam2"))
    assert state(engine, 1).people_count == 4


def test_waiter_seen_by_either_camera_counts(engine):
    engine.ingest(make_frame(0, people=3, cam="cam1"))
    engine.ingest(make_frame(100, people=3, cam="cam1"))
    events = engine.ingest(make_frame(101, people=3, cam="cam2", waiter="W3"))
    assert EventType.WAITER_VISIT in types(events)


# ---------- cameras and failover ----------


def test_camera_offline_detected_by_tick(engine):
    engine.ingest(make_frame(0, people=3, cam="cam1"))
    events = engine.tick(at(25))
    assert EventType.CAMERA_OFFLINE in types(events)
    health = {c.camera_id: c.online for c in engine.camera_health(at(25))}
    assert health["cam1"] is False


def test_camera_back_online_is_reported(engine):
    engine.ingest(make_frame(0, people=3, cam="cam1"))
    engine.tick(at(25))
    events = engine.ingest(make_frame(40, people=3, cam="cam1"))
    assert EventType.CAMERA_ONLINE in types(events)


def test_failover_second_camera_keeps_table_fresh(engine):
    for t in range(0, 20, 2):
        engine.ingest(make_frame(t, people=3, cam="cam1"))
        engine.ingest(make_frame(t, people=3, cam="cam2"))
    for t in range(20, 80, 2):
        engine.ingest(make_frame(t, people=3, cam="cam2"))
        engine.tick(at(t))
    s = state(engine, 80)
    assert Flag.STALE not in s.flags
    assert s.source_cameras == ["cam2"]


def test_single_camera_loss_marks_table_stale(engine):
    for t in range(0, 20, 2):
        engine.ingest(make_frame(t, people=3, cam="cam1"))
    events = engine.tick(at(60))
    assert EventType.STALE_RAISED in types(events)
    s = state(engine, 60)
    assert Flag.STALE in s.flags
    assert s.occupancy is Occupancy.OCCUPIED


def test_stale_clears_when_table_seen_again(engine):
    engine.ingest(make_frame(0, people=3, cam="cam1"))
    engine.tick(at(60))
    events = engine.ingest(make_frame(70, people=3, cam="cam1"))
    assert EventType.STALE_CLEARED in types(events)
    assert Flag.STALE not in state(engine, 70).flags


# ---------- registry ----------


def test_position_matching_keeps_one_table_id():
    registry = TableRegistry(match_radius=1.5)
    a = registry.resolve(Position(x=3.0, y=4.0), 4)
    b = registry.resolve(Position(x=3.2, y=3.9), 4)
    assert a == b == "T1"


def test_distant_positions_are_separate_tables():
    registry = TableRegistry(match_radius=1.5)
    a = registry.resolve(Position(x=3.0, y=4.0), 4)
    b = registry.resolve(Position(x=8.0, y=4.0), 4)
    assert a != b


def test_table_ids_survive_restart():
    first = TableRegistry(match_radius=1.5)
    first.resolve(Position(x=1.0, y=1.0), 2)
    ids = first.resolve(Position(x=6.0, y=6.0), 4)
    rows = first.rows()

    second = TableRegistry(match_radius=1.5)
    second.load(rows)
    assert second.resolve(Position(x=6.1, y=5.9), 4) == ids
    assert second.resolve(Position(x=1.05, y=0.95), 2) == "T1"
    assert second.resolve(Position(x=20.0, y=20.0), 4) == "T3"


def test_two_cameras_resolve_same_table(engine):
    engine.ingest(make_frame(0, people=2, cam="cam1", x=5.00, y=5.00))
    engine.ingest(make_frame(1, people=2, cam="cam2", x=5.15, y=4.90))
    assert len(engine.all_states(at(1))) == 1


# ---------- business day ----------


def test_evening_past_midnight_belongs_to_previous_day():
    config = Config(opening_time="10:00", closing_time="02:00")
    assert config.business_date(datetime(2026, 12, 3, 0, 30)).isoformat() == "2026-12-02"
    assert config.business_date(datetime(2026, 12, 2, 23, 0)).isoformat() == "2026-12-02"
    assert config.business_date(datetime(2026, 12, 3, 11, 0)).isoformat() == "2026-12-03"


def test_same_day_hours_use_calendar_day():
    config = Config(opening_time="09:00", closing_time="22:00")
    assert config.business_date(datetime(2026, 12, 2, 21, 59)).isoformat() == "2026-12-02"
    start, end = config.business_window(datetime(2026, 12, 2).date())
    assert (start.hour, end.hour, end.day) == (9, 22, 2)


# ---------- back-to-back parties (head-count format) ----------


def test_legacy_party_seated_after_an_empty_gap_is_a_new_seating(engine):
    for t in (0, 10, 20):
        engine.ingest(make_frame(t, people=3))
    for t in (25, 35, 45):
        engine.ingest(make_frame(t, people=0))        # 20s empty, vacate timer is 60s
    events = engine.ingest(make_frame(50, people=2))
    kinds = types(events)
    assert EventType.VACATED in kinds and EventType.SEATED in kinds
    vacated = next(e for e in events if e.type == EventType.VACATED)
    assert vacated.timestamp == at(25)


def test_legacy_short_dropout_is_not_a_new_seating(engine):
    for t in (0, 10, 20):
        engine.ingest(make_frame(t, people=3))
    engine.ingest(make_frame(25, people=0))
    engine.ingest(make_frame(32, people=0))
    events = engine.ingest(make_frame(40, people=3))
    assert EventType.SEATED not in types(events)
