"""Mock CV: simulates a restaurant and posts detections like the real CV will.

This is also the format reference for the real CV. Every POST to /detection
has exactly the shape the engine expects.

    python mock_cv.py --url http://localhost:8000 --speed 20 --duration 7200
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import httpx

TABLES = {
    "T1": {"pos": (2.0, 2.0), "seats": 2},
    "T2": {"pos": (5.0, 2.0), "seats": 4},
    "T3": {"pos": (8.0, 2.0), "seats": 4},
    "T4": {"pos": (2.0, 6.0), "seats": 6},
    "T5": {"pos": (6.0, 6.0), "seats": 8},
    "T6": {"pos": (9.5, 6.0), "seats": 2},
}

# Every table is seen by two cameras, so one camera dropping out still leaves
# each table covered.
CAMERAS = {
    "cam1": ["T1", "T2", "T3"],
    "cam2": ["T3", "T4", "T5"],
    "cam3": ["T5", "T6", "T1"],
    "cam4": ["T2", "T4", "T6"],
}

# Speed factor: lower is faster. W1 is quick, W3 is slow.
WAITERS = {"W1": 0.6, "W2": 1.0, "W3": 1.7}


@dataclass
class SimTable:
    table_id: str
    x: float
    y: float
    seats: int
    people: int = 0
    seated_at: Optional[datetime] = None
    leave_at: Optional[datetime] = None
    dirty: bool = False
    dirty_since: Optional[datetime] = None
    clean_at: Optional[datetime] = None
    next_visit: Optional[datetime] = None
    waiter_id: Optional[str] = None
    waiter_until: Optional[datetime] = None
    cleaner_id: Optional[str] = None
    ordered: bool = False


class Restaurant:
    def __init__(self, start: datetime, seed: int, busyness: float) -> None:
        self.rng = random.Random(seed)
        self.now = start
        self.busyness = busyness
        # Ground truth, to check the engine's counts against.
        self.seat_log: list = []
        self.truth = {"seatings": 0, "orders": 0, "vacates": 0, "dirty_vacates": 0}
        # Table stays "waiting to order" until the waiter finishes the first visit.
        self.order_pending_until: Dict[str, datetime] = {}
        self.tables: Dict[str, SimTable] = {
            tid: SimTable(tid, meta["pos"][0], meta["pos"][1], meta["seats"])
            for tid, meta in TABLES.items()
        }

    def pick_waiter(self) -> str:
        return self.rng.choice(list(WAITERS))

    def step(self, now: datetime) -> None:
        self.now = now
        for table in self.tables.values():
            self._step_table(table)

    def _step_table(self, t: SimTable) -> None:
        now, rng = self.now, self.rng

        # A waiter standing at the table leaves after their visit.
        if t.waiter_id and t.waiter_until and now >= t.waiter_until:
            t.waiter_id = None
            t.waiter_until = None

        if t.people == 0 and not t.dirty:
            # Free table: maybe a party arrives.
            if rng.random() < 0.004 * self.busyness:
                t.people = rng.randint(max(1, t.seats // 2), t.seats)
                t.ordered = False
                t.seated_at = now
                self.truth["seatings"] += 1
                self.seat_log.append((t.table_id, now))
                t.leave_at = now + timedelta(seconds=rng.randint(600, 1800))
                waiter = self.pick_waiter()
                delay = rng.randint(60, 360) * WAITERS[waiter]
                t.next_visit = now + timedelta(seconds=delay)
                t.cleaner_id = waiter
            return

        if t.people > 0:
            if t.next_visit and now >= t.next_visit and not t.waiter_id:
                waiter = t.cleaner_id or self.pick_waiter()
                t.waiter_id = waiter
                t.waiter_until = now + timedelta(seconds=rng.randint(20, 45))
                t.cleaner_id = waiter
                if not t.ordered:
                    # Order is taken at the end of this first visit.
                    t.ordered = True
                    self.truth["orders"] += 1
                    self.order_pending_until[t.table_id] = t.waiter_until
                t.next_visit = now + timedelta(
                    seconds=rng.randint(240, 600) * WAITERS[waiter]
                )
            if t.leave_at and now >= t.leave_at:
                t.people = 0
                t.leave_at = None
                t.next_visit = None
                self.truth["vacates"] += 1
                if rng.random() < 0.75:
                    self.truth["dirty_vacates"] += 1
                    t.dirty = True
                    t.dirty_since = now
                    waiter = self.pick_waiter()
                    t.cleaner_id = waiter
                    t.clean_at = now + timedelta(seconds=rng.randint(60, 240) * WAITERS[waiter])
            return

        if t.dirty and t.clean_at:
            # Waiter arrives a few seconds before the table reads clean.
            if now >= t.clean_at - timedelta(seconds=15) and not t.waiter_id:
                t.waiter_id = t.cleaner_id or self.pick_waiter()
                t.waiter_until = t.clean_at + timedelta(seconds=10)
            if now >= t.clean_at:
                t.dirty = False
                t.clean_at = None
                t.dirty_since = None

    def kind(self, t: SimTable) -> str:
        if t.dirty:
            return "table_dirty"
        if t.people > 0:
            pending = self.order_pending_until.get(t.table_id)
            if not t.ordered or (pending and self.now < pending):
                return "table_waiting_order"
            return "table_dining"
        return "table_empty"

    def frame(self, camera_id: str, frame_id: int, fmt: str = "state") -> dict:
        rng = self.rng
        tables = []
        for table_id in CAMERAS[camera_id]:
            t = self.tables[table_id]
            confidence = rng.uniform(0.78, 0.97)
            people = t.people

            if rng.random() < 0.06:
                # The camera is unsure: low confidence and a garbage count.
                confidence = rng.uniform(0.15, 0.45)
                people = rng.randint(0, t.seats)
            elif people >= 2 and rng.random() < 0.15:
                # Someone is hidden behind another diner or a pillar.
                people -= 1

            waiters = []
            if t.waiter_id and rng.random() < 0.85:
                waiters.append(
                    {"waiter_id": t.waiter_id, "confidence": round(rng.uniform(0.7, 0.96), 2)}
                )

            if fmt == "legacy":
                tables.append(
                    {
                        "position": {
                            "x": round(t.x + rng.uniform(-0.12, 0.12), 3),
                            "y": round(t.y + rng.uniform(-0.12, 0.12), 3),
                        },
                        "seats": t.seats,
                        "people_count": people,
                        "is_dirty": t.dirty,
                        "confidence": round(confidence, 2),
                        "waiters_present": waiters,
                    }
                )
                continue

            # State format: the table class from the model, an id from a fixed
            # per-camera calibration, no position. A weak detection gets a wrong class.
            kind = self.kind(t)
            if confidence < 0.5:
                kind = rng.choice(
                    ["table_empty", "table_waiting_order", "table_dining", "table_dirty"]
                )
            tables.append(
                {
                    "table_id": t.table_id,
                    "state": kind,
                    "people_count": people,
                    "confidence": round(confidence, 2),
                    "waiters_present": waiters,
                }
            )
        return {
            "frame_id": frame_id,
            "timestamp": self.now.isoformat(),
            "camera_id": camera_id,
            "tables": tables,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--speed", type=float, default=20.0, help="sim seconds per wall second")
    parser.add_argument("--duration", type=int, default=7200, help="sim seconds to run")
    parser.add_argument("--step", type=int, default=2, help="sim seconds between frames")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--format", choices=["state", "legacy"], default="state")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--busyness", type=float, default=1.0)
    parser.add_argument("--start", default=None, help="ISO start time, default today 18:00")
    parser.add_argument(
        "--camera-outage",
        default="cam2:2400:2700",
        help="camera:start:end in sim seconds, or 'none'",
    )
    args = parser.parse_args()

    start = (
        datetime.fromisoformat(args.start)
        if args.start
        else datetime.now().replace(hour=18, minute=0, second=0, microsecond=0)
    )

    outage = None
    if args.camera_outage != "none":
        cam, a, b = args.camera_outage.split(":")
        outage = (cam, int(a), int(b))

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    client = httpx.Client(base_url=args.url, timeout=10.0, headers=headers)
    restaurant = Restaurant(start, args.seed, args.busyness)
    if args.format == "state":
        # Fixed layout, as it would come from the simulator's truth or a calibration.
        client.put(
            "/layout",
            json={
                "tables": [
                    {"table_id": tid, "x": m["pos"][0], "y": m["pos"][1], "seats": m["seats"]}
                    for tid, m in TABLES.items()
                ]
            },
        ).raise_for_status()
    frame_id = 0
    wall_started = time.monotonic()

    print(f"sim start {start.isoformat()}  speed x{args.speed}  duration {args.duration}s")
    for elapsed in range(0, args.duration, args.step):
        now = start + timedelta(seconds=elapsed)
        restaurant.step(now)

        for camera_id in CAMERAS:
            if outage and camera_id == outage[0] and outage[1] <= elapsed < outage[2]:
                continue
            frame_id += 1
            client.post(
                "/detection", json=restaurant.frame(camera_id, frame_id, args.format)
            ).raise_for_status()

        client.post("/tick", params={"at": now.isoformat()})

        # Pace to the requested speed.
        target_wall = elapsed / args.speed
        sleep_for = target_wall - (time.monotonic() - wall_started)
        if sleep_for > 0:
            time.sleep(sleep_for)

        if elapsed % 600 == 0:
            states = client.get("/tables").json()
            summary = " ".join(
                f"{s['table_id']}:{s['occupancy'][0]}{'!' if 'needs_waiter' in s['flags'] else ''}"
                for s in sorted(states, key=lambda s: s["table_id"])
            )
            print(f"  t+{elapsed:>5}s  {now.strftime('%H:%M')}  {summary}")

    report = client.get("/report/daily", params={"date": start.date().isoformat()}).json()
    print("done.")
    engine_seats = {}
    for tid in TABLES:
        history = client.get(f"/tables/{tid}/history", params={"limit": 5000}).json()
        engine_seats[tid] = [e["timestamp"][11:19] for e in history if e["type"] == "table_seated"]
    truth_seats = {}
    for tid, moment in restaurant.seat_log:
        truth_seats.setdefault(tid, []).append(moment.strftime("%H:%M:%S"))
    for tid in TABLES:
        if len(truth_seats.get(tid, [])) != len(engine_seats[tid]):
            print(f"  MISMATCH {tid}: truth {truth_seats.get(tid, [])}  engine {engine_seats[tid]}")
    print(f"  ground truth : {restaurant.truth}")
    print(f"  engine totals: {report['totals']}")
    print(f"  waiters      : {[(w['waiter_id'], w['visits'], w['avg_response_seconds']) for w in report['waiters']]}")
    waits = [t["avg_order_wait_seconds"] for t in report["tables"] if t["avg_order_wait_seconds"]]
    if waits:
        print(f"  avg order wait per table (s): {[round(w) for w in waits]}")


if __name__ == "__main__":
    main()
