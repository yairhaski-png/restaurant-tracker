"""Table state engine.

Occupancy is FREE / WAITING_ORDER / DINING / DIRTY (plus legacy OCCUPIED when
the CV only reports head counts), and flags layer on top, so a table can be
DIRTY and needing a waiter at the same time. Every transition emits an event,
which is what the API streams and the database stores.

Alerts:
  * WAITING_ORDER (or legacy OCCUPIED) with no waiter for too long.
  * DIRTY with no waiter for too long.
  * DINING never alerts: those guests already ordered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from .config import Config
from .fusion import FusionBuffer, Observation
from .models import (
    CameraHealth,
    DetectionFrame,
    Flag,
    LastWaiter,
    Occupancy,
    Position,
    TableKind,
    TableState,
)
from .discovery import TableDiscovery
from .registry import TableRegistry

# A party is at the table.
PARTY = {Occupancy.OCCUPIED, Occupancy.WAITING_ORDER, Occupancy.DINING}
# States in which "time since a waiter last attended" is being measured.
CLOCKED = {Occupancy.OCCUPIED, Occupancy.WAITING_ORDER, Occupancy.DIRTY}


class EventType:
    SEATED = "table_seated"
    ORDER_TAKEN = "order_taken"
    ORDER_REOPENED = "order_reopened"
    VACATED = "table_vacated"
    DIRTY_DETECTED = "table_dirty_detected"
    CLEANED = "table_cleaned"
    NEEDS_WAITER_RAISED = "needs_waiter_raised"
    NEEDS_WAITER_CLEARED = "needs_waiter_cleared"
    WAITER_VISIT = "waiter_visit"
    STALE_RAISED = "stale_raised"
    STALE_CLEARED = "stale_cleared"
    CAMERA_OFFLINE = "camera_offline"
    CAMERA_ONLINE = "camera_online"


@dataclass
class Event:
    type: str
    timestamp: datetime
    table_id: Optional[str] = None
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "timestamp": self.timestamp.isoformat(),
            "table_id": self.table_id,
            **self.payload,
        }


@dataclass
class _Table:
    table_id: str
    seats: int = 0
    position: Optional[Position] = None
    occupancy: Occupancy = Occupancy.FREE
    occupancy_since: Optional[datetime] = None
    people_count: int = 0
    last_update: Optional[datetime] = None
    # When any camera last reported this table. Kept on the table itself because
    # the fusion buffer forgets a camera's views once that camera goes offline.
    last_seen: Optional[datetime] = None
    source_cameras: List[str] = field(default_factory=list)

    # Debounce: a party must read gone this long before it counts as gone.
    empty_since: Optional[datetime] = None

    # Table class debounce (state mode): the class seen, and since when.
    observed_kind: Optional[TableKind] = None
    observed_since: Optional[datetime] = None
    # Whether the table looked dirty (rather than clean) while nobody was at it,
    # and the last moment it was seen that way.
    gap_dirty: bool = False
    gap_last_seen: Optional[datetime] = None

    # When the current wait for a waiter began.
    waiter_clock_start: Optional[datetime] = None
    needs_waiter_since: Optional[datetime] = None
    last_waiter: Optional[LastWaiter] = None

    # Visit tracking: frames arrive every couple of seconds, so one waiter
    # standing at a table must count as a single visit, not one per frame.
    visit_waiter: Optional[str] = None
    last_waiter_seen: Optional[datetime] = None

    flags: set = field(default_factory=set)

    def has(self, flag: Flag) -> bool:
        return flag in self.flags


class StateEngine:
    def __init__(self, config: Config, registry: Optional[TableRegistry] = None) -> None:
        self.config = config
        self.registry = registry or TableRegistry(config.table_match_radius)
        self.discovery = TableDiscovery(config.state_confirm_seconds)
        self.fusion = FusionBuffer(
            min_confidence=config.min_confidence,
            min_waiter_confidence=config.min_waiter_confidence,
        )
        self._tables: Dict[str, _Table] = {}
        self._camera_last_post: Dict[str, datetime] = {}
        self._camera_online: Dict[str, bool] = {}
        self._pending: List[Event] = []

    def apply_config(self) -> None:
        """Push config changes into components that copied values at startup."""
        self.fusion.min_confidence = self.config.min_confidence
        self.fusion.min_waiter_confidence = self.config.min_waiter_confidence
        self.registry.match_radius = self.config.table_match_radius

    def refresh_geometry(self) -> None:
        """Copy positions and seat counts from the registry into live tables."""
        for table in self._tables.values():
            registered = self.registry.get(table.table_id)
            if registered is not None:
                table.position = registered.position
                table.seats = registered.seats

    # ---------- restart recovery ----------

    def restore(self, events: List[dict]) -> None:
        """Rebuild each table's occupancy from today's recorded events.

        Without this a restart forgets who is seated, and the next detection
        would register the same party as a brand new seating.
        """
        for event in events:
            table_id = event.get("table_id")
            if not table_id:
                continue
            moment = datetime.fromisoformat(event["timestamp"])
            table = self._tables.get(table_id) or self._new_table(table_id, moment)
            kind = event["type"]

            if kind == EventType.SEATED:
                try:
                    table.occupancy = Occupancy(event.get("state") or "OCCUPIED")
                except ValueError:
                    table.occupancy = Occupancy.OCCUPIED
            elif kind in (EventType.ORDER_TAKEN,):
                table.occupancy = Occupancy.DINING
            elif kind == EventType.ORDER_REOPENED:
                table.occupancy = Occupancy.WAITING_ORDER
            elif kind == EventType.VACATED:
                table.occupancy = Occupancy(event.get("became") or "FREE")
            elif kind == EventType.DIRTY_DETECTED:
                table.occupancy = Occupancy.DIRTY
            elif kind == EventType.CLEANED:
                table.occupancy = Occupancy.FREE
            else:
                continue
            table.occupancy_since = moment

    # ---------- ingestion ----------

    def record_waiter_visit(self, table_id: str, waiter_id: str, now: datetime) -> List[Event]:
        """A waiter tapped 'קיבלתי' on their phone. Same effect as the camera seeing them: clears the
        needs_waiter flag, logs a WAITER_VISIT event with alert_response_seconds, and credits the waiter.
        """
        table = self._tables.get(table_id)
        if table is None:
            return []
        if table.occupancy is Occupancy.FREE:
            # a tap on a free table still counts as a visit for crediting the waiter
            pass
        from .models import WaiterSighting
        obs = Observation(table_id=table_id, position=None, seats=None, people_count=0,
                          is_dirty=False, confidence=1.0,
                          waiters=[WaiterSighting(waiter_id=waiter_id, confidence=1.0)],
                          timestamp=now)
        self._handle_waiters(table, obs, now)
        return self._drain()

    def ingest(self, frame: DetectionFrame) -> List[Event]:
        """Take one camera frame and advance the state of every table in it."""
        now = frame.timestamp
        self._mark_camera_alive(frame.camera_id, now)

        touched: List[str] = []
        for detection in frame.tables:
            if detection.table_id is None and detection.position is None:
                table_id = self._resolve_box(frame.camera_id, detection, now)
                if table_id is None:
                    continue
            else:
                table_id = self.registry.resolve(
                    position=detection.position,
                    seats=detection.seats,
                    declared_id=detection.table_id,
                )
            self.fusion.add(table_id, frame.camera_id, detection, now)
            touched.append(table_id)

        for table_id in dict.fromkeys(touched):
            observation = self.fusion.fuse(
                table_id, horizon=now, max_age_seconds=self.config.stale_seconds
            )
            if observation is not None:
                self._apply(observation, now)

        self._evaluate_timers(now)
        return self._drain()

    def _resolve_box(self, camera_id: str, detection, now: datetime) -> Optional[str]:
        """Turn a box in the image into a table, discovering the table if it is new."""
        found = self.discovery
        confident = detection.confidence >= self.config.min_confidence
        slot = found.observe(camera_id, detection.box, now) if confident else found.find(camera_id, detection.box)
        if slot is None or slot.ignored:
            return None
        if slot.table_id is None:
            if not found.ready(slot):
                return None
            cx = (slot.box[0] + slot.box[2]) / 2
            cy = (slot.box[1] + slot.box[3]) / 2
            # Each camera gets its own block of the map (two per row) until the manager
            # moves things; the picture keeps the camera's 4:3 shape.
            index = found.camera_index(camera_id)
            spot = Position(x=(index % 2) * 11.0 + cx * 10.0, y=(index // 2) * 9.0 + cy * 7.5)
            found.assign(slot, self.registry.create_auto(spot))
        if confident and detection.state is not None:
            found.note_state(slot, detection.state.value, now)
        return slot.table_id

    # ---------- manager edits ----------

    def rename_table(self, old_id: str, new_id: str) -> None:
        self.registry.rename(old_id, new_id)
        self.discovery.retarget(old_id, new_id)
        self.fusion.rename(old_id, new_id)
        table = self._tables.pop(old_id, None)
        if table is not None:
            table.table_id = new_id
            self._tables[new_id] = table

    def remove_table(self, table_id: str, ignore: bool) -> None:
        """Drop a table's live state. With ignore, its camera views never come back."""
        if ignore:
            self.discovery.ignore(table_id)
        self.registry.remove(table_id)
        self.fusion.forget(table_id)
        self._tables.pop(table_id, None)

    def merge_tables(self, old_id: str, into_id: str) -> None:
        """old_id is the same physical table as into_id, seen by another camera."""
        self.discovery.retarget(old_id, into_id)
        self.registry.remove(old_id)
        self.fusion.forget(old_id)
        self._tables.pop(old_id, None)

    def tick(self, now: Optional[datetime] = None) -> List[Event]:
        """Advance time without new detections, for timeouts and failover."""
        now = now or datetime.now()
        self.discovery.expire(now)
        self._check_cameras(now)
        self._evaluate_timers(now)
        return self._drain()

    # ---------- state transitions ----------

    def _new_table(self, table_id: str, now: datetime) -> _Table:
        registered = self.registry.get(table_id)
        table = _Table(
            table_id=table_id,
            seats=registered.seats if registered else 0,
            position=registered.position if registered else None,
            occupancy_since=now,
        )
        self._tables[table_id] = table
        return table

    def _apply(self, obs: Observation, now: datetime) -> None:
        table = self._tables.get(obs.table_id) or self._new_table(obs.table_id, now)

        table.last_seen = now

        if obs.weak_only:
            # Nobody is sure what they see. Keep the last known state, say so.
            table.flags.add(Flag.LOW_CONFIDENCE)
            table.source_cameras = obs.source_cameras
            if table.has(Flag.STALE):
                table.flags.discard(Flag.STALE)
                self._emit(EventType.STALE_CLEARED, now, table.table_id)
            return

        # The registry is the authority on geometry: it averages positions and
        # honours positions fixed by hand.
        registered = self.registry.get(obs.table_id)
        if registered is not None:
            table.position = registered.position
            table.seats = registered.seats
        table.people_count = obs.people_count
        table.source_cameras = obs.source_cameras
        table.last_update = now

        if obs.had_low_confidence:
            table.flags.add(Flag.LOW_CONFIDENCE)
        else:
            table.flags.discard(Flag.LOW_CONFIDENCE)

        if table.has(Flag.STALE):
            table.flags.discard(Flag.STALE)
            self._emit(EventType.STALE_CLEARED, now, table.table_id)

        # A restored or newly seated table starts its waiter clock when seen.
        if table.waiter_clock_start is None and table.occupancy in CLOCKED:
            table.waiter_clock_start = now

        # Visits are judged against the state the table was in, before this
        # frame changes it, so the waiter who cleans a table is credited.
        self._handle_waiters(table, obs, now)

        if obs.state is None:
            self._apply_legacy(table, obs, now)
        else:
            self._apply_state(table, obs, now)

    def _apply_legacy(self, table: _Table, obs: Observation, now: datetime) -> None:
        """CV reports head counts and a plates flag only."""
        if obs.people_count > 0:
            left_at = table.empty_since
            table.empty_since = None
            if table.occupancy not in PARTY:
                self._seat(table, Occupancy.OCCUPIED, now, obs)
            elif self._quick_turnover(table, left_at):
                self._record_quick_turnover(table, left_at)
                self._seat(table, Occupancy.OCCUPIED, now, obs)
            return

        if table.empty_since is None:
            table.empty_since = now
        table.gap_dirty = obs.is_dirty
        table.gap_last_seen = now
        # A dirty table that reads clean again has been bussed.
        if table.occupancy is Occupancy.DIRTY and not obs.is_dirty:
            self._clean(table, now)

    def _quick_turnover(self, table: _Table, left_at: Optional[datetime]) -> bool:
        """The table sat empty long enough that the returning people are a new party."""
        return (
            left_at is not None
            and table.gap_last_seen is not None
            and (table.gap_last_seen - left_at).total_seconds()
            >= self.config.turnover_gap_seconds
        )

    def _record_quick_turnover(self, table: _Table, left_at: datetime) -> None:
        # Dated when they actually left, not when we noticed the next party.
        self._emit(
            EventType.VACATED,
            left_at,
            table.table_id,
            became="DIRTY" if table.gap_dirty else "FREE",
            is_dirty=table.gap_dirty,
            quick_turnover=True,
        )

    def _apply_state(self, table: _Table, obs: Observation, now: datetime) -> None:
        """CV reports the table class. It decides the state, not the head count."""
        kind = obs.state
        if table.observed_kind is not kind:
            table.observed_kind = kind
            table.observed_since = now
        stable = (
            now - (table.observed_since or now)
        ).total_seconds() >= self.config.state_confirm_seconds

        if kind in (TableKind.WAITING_ORDER, TableKind.DINING):
            if not stable:
                return
            left_at = table.empty_since
            table.empty_since = None
            target = (
                Occupancy.WAITING_ORDER
                if kind is TableKind.WAITING_ORDER
                else Occupancy.DINING
            )
            if table.occupancy not in PARTY:
                self._seat(table, target, now, obs)
            elif kind is TableKind.WAITING_ORDER and self._quick_turnover(table, left_at):
                # The table sat empty, then a party is waiting to order: the old
                # party left and a new one sat down before the vacate timer fired.
                self._record_quick_turnover(table, left_at)
                self._seat(table, target, now, obs)
            elif table.occupancy is not target:
                self._change_party(table, target, now)
            return

        # Nobody is dining. A party that was here leaves through the vacate timer.
        if table.occupancy in PARTY:
            if table.empty_since is None:
                table.empty_since = now
            table.gap_dirty = kind is TableKind.DIRTY
            table.gap_last_seen = now
            return

        if not stable:
            return
        if kind is TableKind.DIRTY and table.occupancy is Occupancy.FREE:
            self._set_occupancy(table, Occupancy.DIRTY, now)
            table.waiter_clock_start = now
            self._emit(EventType.DIRTY_DETECTED, now, table.table_id)
        elif kind is TableKind.EMPTY and table.occupancy is Occupancy.DIRTY:
            self._clean(table, now)

    def _seat(
        self, table: _Table, target: Occupancy, now: datetime, obs: Observation
    ) -> None:
        self._set_occupancy(table, target, now)
        table.empty_since = None
        table.needs_waiter_since = None
        self._clear_needs_waiter(table, now, reason="table_seated")
        table.waiter_clock_start = now if target in CLOCKED else None
        self._emit(
            EventType.SEATED,
            now,
            table.table_id,
            people_count=obs.people_count,
            seats=table.seats,
            state=target.value,
        )

    def _change_party(self, table: _Table, target: Occupancy, now: datetime) -> None:
        previous = table.occupancy
        spent = int((now - (table.occupancy_since or now)).total_seconds())
        self._set_occupancy(table, target, now)

        if previous is Occupancy.WAITING_ORDER and target is Occupancy.DINING:
            self._emit(EventType.ORDER_TAKEN, now, table.table_id, wait_seconds=spent)
            self._clear_needs_waiter(table, now, reason="order_taken")
            table.waiter_clock_start = None
        elif target is Occupancy.WAITING_ORDER:
            self._emit(EventType.ORDER_REOPENED, now, table.table_id)
            self._clear_needs_waiter(table, now, reason="order_reopened")
            table.waiter_clock_start = now

    def _clean(self, table: _Table, now: datetime) -> None:
        self._set_occupancy(table, Occupancy.FREE, now)
        table.waiter_clock_start = None
        self._clear_needs_waiter(table, now, reason="table_cleaned")

    def _handle_waiters(self, table: _Table, obs: Observation, now: datetime) -> None:
        if not obs.waiters:
            return
        # Staff walking past a free table is not service.
        if table.occupancy is Occupancy.FREE:
            return

        best = max(obs.waiters, key=lambda w: w.confidence)
        table.last_waiter = LastWaiter(waiter_id=best.waiter_id, at=now)

        continuing = (
            table.visit_waiter == best.waiter_id
            and table.last_waiter_seen is not None
            and (now - table.last_waiter_seen).total_seconds()
            <= self.config.visit_gap_seconds
        )
        table.visit_waiter = best.waiter_id
        table.last_waiter_seen = now
        if continuing:
            # Same waiter still standing there: keep the attention clock fresh.
            if table.occupancy in CLOCKED:
                table.waiter_clock_start = now
            return

        wait_seconds = None
        if table.waiter_clock_start is not None:
            wait_seconds = int((now - table.waiter_clock_start).total_seconds())

        alert_response_seconds = None
        if table.needs_waiter_since is not None:
            alert_response_seconds = int(
                (now - table.needs_waiter_since).total_seconds()
            )

        self._emit(
            EventType.WAITER_VISIT,
            now,
            table.table_id,
            waiter_id=best.waiter_id,
            wait_seconds=wait_seconds,
            alert_response_seconds=alert_response_seconds,
            occupancy=table.occupancy.value,
        )

        if table.has(Flag.NEEDS_WAITER):
            table.flags.discard(Flag.NEEDS_WAITER)
            self._emit(
                EventType.NEEDS_WAITER_CLEARED,
                now,
                table.table_id,
                waiter_id=best.waiter_id,
                alert_response_seconds=alert_response_seconds,
                wait_seconds=wait_seconds,
            )
        table.needs_waiter_since = None
        if table.occupancy in CLOCKED:
            table.waiter_clock_start = now

    def _evaluate_timers(self, now: datetime) -> None:
        for table in self._tables.values():
            self._check_vacate(table, now)
            self._check_stale(table, now)
            self._check_needs_waiter(table, now)

    def _check_vacate(self, table: _Table, now: datetime) -> None:
        if table.occupancy not in PARTY:
            return
        if table.empty_since is None:
            return
        if (now - table.empty_since).total_seconds() < self.config.vacate_seconds:
            return

        observation = self.fusion.fuse(
            table.table_id, horizon=now, max_age_seconds=self.config.stale_seconds
        )
        is_dirty = observation.is_dirty if observation else False
        target = Occupancy.DIRTY if is_dirty else Occupancy.FREE

        self._set_occupancy(table, target, now)
        table.empty_since = None
        table.people_count = 0
        self._emit(
            EventType.VACATED,
            now,
            table.table_id,
            became=target.value,
            is_dirty=is_dirty,
        )

        if target is Occupancy.DIRTY:
            table.waiter_clock_start = now
            self._clear_needs_waiter(table, now, reason="party_left")
        else:
            table.waiter_clock_start = None
            self._clear_needs_waiter(table, now, reason="table_freed")

    def _check_stale(self, table: _Table, now: datetime) -> None:
        last_seen = table.last_seen
        if last_seen is None:
            return
        stale = (now - last_seen).total_seconds() > self.config.stale_seconds
        if stale and not table.has(Flag.STALE):
            table.flags.add(Flag.STALE)
            self._emit(
                EventType.STALE_RAISED,
                now,
                table.table_id,
                last_seen=last_seen.isoformat(),
                last_known_occupancy=table.occupancy.value,
            )

    def _check_needs_waiter(self, table: _Table, now: datetime) -> None:
        occupancy = table.occupancy
        if occupancy in (Occupancy.OCCUPIED, Occupancy.WAITING_ORDER):
            # Do not alert on a table that is already emptying out.
            if table.empty_since is not None:
                return
            threshold = (
                self.config.waiting_order_seconds
                if occupancy is Occupancy.WAITING_ORDER
                else self.config.needs_waiter_seconds
            )
        elif occupancy is Occupancy.DIRTY:
            threshold = self.config.dirty_needs_waiter_seconds
        else:
            # FREE, or DINING: guests who already ordered are not waiting.
            self._clear_needs_waiter(table, now, reason="no_longer_waiting")
            return

        if table.has(Flag.NEEDS_WAITER) or table.waiter_clock_start is None:
            return
        if (now - table.waiter_clock_start).total_seconds() < threshold:
            return

        table.flags.add(Flag.NEEDS_WAITER)
        table.needs_waiter_since = now
        self._emit(
            EventType.NEEDS_WAITER_RAISED,
            now,
            table.table_id,
            occupancy=occupancy.value,
            people_count=table.people_count,
            waiting_seconds=int((now - table.waiter_clock_start).total_seconds()),
        )

    def _clear_needs_waiter(self, table: _Table, now: datetime, reason: str) -> None:
        if not table.has(Flag.NEEDS_WAITER):
            return
        table.flags.discard(Flag.NEEDS_WAITER)
        table.needs_waiter_since = None
        self._emit(EventType.NEEDS_WAITER_CLEARED, now, table.table_id, reason=reason)

    def _set_occupancy(self, table: _Table, target: Occupancy, now: datetime) -> None:
        if table.occupancy is Occupancy.DIRTY and target is Occupancy.FREE:
            self._emit(EventType.CLEANED, now, table.table_id)
        table.occupancy = target
        table.occupancy_since = now

    # ---------- cameras ----------

    def _mark_camera_alive(self, camera_id: str, now: datetime) -> None:
        self._camera_last_post[camera_id] = now
        if not self._camera_online.get(camera_id, False):
            self._camera_online[camera_id] = True
            self._emit(EventType.CAMERA_ONLINE, now, None, camera_id=camera_id)

    def _check_cameras(self, now: datetime) -> None:
        timeout = self.config.camera_timeout_seconds
        for camera_id, last_post in self._camera_last_post.items():
            offline = (now - last_post).total_seconds() > timeout
            if offline and self._camera_online.get(camera_id, False):
                self._camera_online[camera_id] = False
                # Forget its views so fusion falls back to cameras still alive.
                self.fusion.drop_camera(camera_id)
                self._emit(
                    EventType.CAMERA_OFFLINE,
                    now,
                    None,
                    camera_id=camera_id,
                    last_seen=last_post.isoformat(),
                )

    # ---------- queries ----------

    def state_of(self, table_id: str, now: Optional[datetime] = None) -> Optional[TableState]:
        table = self._tables.get(table_id)
        if table is None:
            return None
        now = now or datetime.now()

        waiting = 0
        if table.occupancy in CLOCKED and table.waiter_clock_start is not None:
            waiting = max(0, int((now - table.waiter_clock_start).total_seconds()))

        return TableState(
            table_id=table.table_id,
            occupancy=table.occupancy,
            flags=sorted(table.flags, key=lambda f: f.value),
            since=table.occupancy_since or now,
            people_count=table.people_count,
            seats=table.seats,
            position=table.position,
            waiting_seconds=waiting,
            last_waiter=table.last_waiter,
            source_cameras=table.source_cameras,
            last_update=table.last_update or now,
        )

    def all_states(self, now: Optional[datetime] = None) -> List[TableState]:
        now = now or datetime.now()
        states = [self.state_of(tid, now) for tid in self._tables]
        return [s for s in states if s is not None]

    def camera_health(self, now: Optional[datetime] = None) -> List[CameraHealth]:
        now = now or datetime.now()
        known = set(self.config.cameras) | set(self._camera_last_post)
        health = []
        for camera_id in sorted(known):
            last_seen = self._camera_last_post.get(camera_id)
            health.append(
                CameraHealth(
                    camera_id=camera_id,
                    online=self._camera_online.get(camera_id, False),
                    last_seen=last_seen,
                    seconds_since_last_seen=(
                        int((now - last_seen).total_seconds()) if last_seen else None
                    ),
                )
            )
        return health

    # ---------- events ----------

    def _emit(self, event_type: str, now: datetime, table_id: Optional[str], **payload) -> None:
        self._pending.append(
            Event(type=event_type, timestamp=now, table_id=table_id, payload=payload)
        )

    def _drain(self) -> List[Event]:
        events = self._pending
        self._pending = []
        return events
