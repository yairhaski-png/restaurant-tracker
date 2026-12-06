"""Daily report: per-table stats, per-waiter stats, hourly heatmap.

Everything is derived from the event history, so a report can be rebuilt for
any past business day.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from statistics import mean
from typing import Dict, List, Optional

from .config import Config
from .db import Database
from .engine import EventType
from .models import ANONYMOUS_STAFF, DailyReport, TableReport, WaiterStats


def build_report(
    db: Database,
    config: Config,
    business_date: str,
    now: Optional[datetime] = None,
    seats_by_table: Optional[Dict[str, int]] = None,
) -> DailyReport:
    events = db.events_for_date(business_date)
    seats_by_table = seats_by_table or {}

    day = date.fromisoformat(business_date)
    window_start, window_end = config.business_window(day)
    # An unfinished day is measured up to now, not up to closing time.
    cutoff = min(window_end, now) if now else window_end

    intervals = _occupied_intervals(events, cutoff)
    tables = _table_reports(events, intervals, seats_by_table)
    waiters = _waiter_reports(events)
    heatmap = _hourly_heatmap(events, intervals)

    total_seatings = sum(t.turnover_count for t in tables)
    total_occupied = sum(t.total_occupied_seconds for t in tables)

    return DailyReport(
        business_date=business_date,
        opened_at=window_start,
        closed_at=window_end,
        tables=tables,
        waiters=waiters,
        hourly_heatmap=heatmap,
        totals={
            "seatings": total_seatings,
            "occupied_seconds": total_occupied,
            "needs_waiter_alerts": sum(
                1 for e in events if e["type"] == EventType.NEEDS_WAITER_RAISED
            ),
            "camera_outages": sum(
                1 for e in events if e["type"] == EventType.CAMERA_OFFLINE
            ),
            "orders_taken": sum(1 for e in events if e["type"] == EventType.ORDER_TAKEN),
            # Staff the CV saw but could not identify. Counted, not ranked.
            "unidentified_staff_visits": sum(
                1
                for e in events
                if e["type"] == EventType.WAITER_VISIT
                and e.get("waiter_id") == ANONYMOUS_STAFF
            ),
        },
    )


def _occupied_intervals(
    events: List[dict], cutoff: datetime
) -> Dict[str, List[tuple[datetime, datetime]]]:
    """Pair each seating with the vacate that ended it."""
    open_since: Dict[str, datetime] = {}
    intervals: Dict[str, List[tuple[datetime, datetime]]] = defaultdict(list)

    for event in events:
        table_id = event["table_id"]
        if table_id is None:
            continue
        moment = datetime.fromisoformat(event["timestamp"])
        if event["type"] == EventType.SEATED:
            open_since[table_id] = moment
        elif event["type"] == EventType.VACATED and table_id in open_since:
            intervals[table_id].append((open_since.pop(table_id), moment))

    for table_id, started in open_since.items():
        if cutoff > started:
            intervals[table_id].append((started, cutoff))
    return intervals


def _table_reports(
    events: List[dict],
    intervals: Dict[str, List[tuple[datetime, datetime]]],
    seats_by_table: Dict[str, int],
) -> List[TableReport]:
    seatings: Dict[str, int] = defaultdict(int)
    seats_seen: Dict[str, int] = {}
    responses: Dict[str, List[float]] = defaultdict(list)
    order_waits: Dict[str, List[float]] = defaultdict(list)

    for event in events:
        table_id = event["table_id"]
        if table_id is None:
            continue
        if event["type"] == EventType.SEATED:
            seatings[table_id] += 1
            if event.get("seats"):
                seats_seen[table_id] = event["seats"]
        elif event["type"] == EventType.ORDER_TAKEN:
            if event.get("wait_seconds") is not None:
                order_waits[table_id].append(event["wait_seconds"])
        elif event["type"] == EventType.WAITER_VISIT:
            if event.get("alert_response_seconds") is not None:
                responses[table_id].append(event["alert_response_seconds"])

    table_ids = sorted(set(seatings) | set(intervals) | set(seats_by_table))
    reports = []
    for table_id in table_ids:
        durations = [(end - start).total_seconds() for start, end in intervals.get(table_id, [])]
        reports.append(
            TableReport(
                table_id=table_id,
                seats=seats_by_table.get(table_id) or seats_seen.get(table_id) or 0,
                turnover_count=seatings.get(table_id, 0),
                avg_occupied_seconds=round(mean(durations), 1) if durations else None,
                total_occupied_seconds=int(sum(durations)),
                avg_wait_for_waiter_seconds=(
                    round(mean(responses[table_id]), 1) if responses.get(table_id) else None
                ),
                avg_order_wait_seconds=(
                    round(mean(order_waits[table_id]), 1) if order_waits.get(table_id) else None
                ),
            )
        )
    return reports


def _waiter_reports(events: List[dict]) -> List[WaiterStats]:
    visits: Dict[str, int] = defaultdict(int)
    tables: Dict[str, set] = defaultdict(set)
    responses: Dict[str, List[float]] = defaultdict(list)

    for event in events:
        if event["type"] != EventType.WAITER_VISIT:
            continue
        waiter_id = event.get("waiter_id")
        # Unidentified staff cannot be ranked against named waiters.
        if not waiter_id or waiter_id == ANONYMOUS_STAFF:
            continue
        visits[waiter_id] += 1
        if event["table_id"]:
            tables[waiter_id].add(event["table_id"])
        if event.get("alert_response_seconds") is not None:
            responses[waiter_id].append(event["alert_response_seconds"])

    reports = [
        WaiterStats(
            waiter_id=waiter_id,
            tables_served=len(tables[waiter_id]),
            avg_response_seconds=(
                round(mean(responses[waiter_id]), 1) if responses.get(waiter_id) else None
            ),
            visits=visits[waiter_id],
        )
        for waiter_id in visits
    ]
    # Fastest responders first; waiters with no measured response go last.
    reports.sort(key=lambda w: (w.avg_response_seconds is None, w.avg_response_seconds or 0))
    return reports


def _hourly_heatmap(
    events: List[dict],
    intervals: Dict[str, List[tuple[datetime, datetime]]],
) -> dict:
    """Seatings started and table-seconds occupied, bucketed by clock hour."""
    buckets: Dict[str, Dict[str, float]] = {}

    def bucket(moment: datetime) -> Dict[str, float]:
        key = moment.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%d %H:00")
        return buckets.setdefault(key, {"seatings": 0, "occupied_seconds": 0})

    for event in events:
        if event["type"] == EventType.SEATED:
            bucket(datetime.fromisoformat(event["timestamp"]))["seatings"] += 1

    for spans in intervals.values():
        for start, end in spans:
            cursor = start
            while cursor < end:
                hour_end = cursor.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                slice_end = min(hour_end, end)
                bucket(cursor)["occupied_seconds"] += (slice_end - cursor).total_seconds()
                cursor = slice_end

    return {
        key: {"seatings": int(v["seatings"]), "occupied_seconds": int(v["occupied_seconds"])}
        for key, v in sorted(buckets.items())
    }
