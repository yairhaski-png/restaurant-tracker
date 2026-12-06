"""Public demo mode: runs a fake restaurant inside the server so the dashboard is alive
without any real camera. Started when DEMO_MODE=1 (used by the public Render deployment).
"""
from __future__ import annotations

import asyncio
import random
from datetime import datetime, timedelta
from typing import List

# One frame worth of "camera" data built from an in-memory restaurant state.
_TABLES = [
    ("T1", [0.03, 0.10, 0.20, 0.42], 2),
    ("T2", [0.25, 0.10, 0.42, 0.42], 4),
    ("T3", [0.47, 0.10, 0.64, 0.42], 2),
    ("T4", [0.69, 0.10, 0.86, 0.42], 4),
    ("T5", [0.03, 0.55, 0.20, 0.87], 6),
    ("T6", [0.25, 0.55, 0.42, 0.87], 4),
    ("T7", [0.47, 0.55, 0.64, 0.87], 2),
    ("T8", [0.69, 0.55, 0.86, 0.87], 4),
]

# Simple state machine per table: EMPTY -> WAITING -> DINING -> DIRTY -> EMPTY. Each state has a
# min/max duration in simulated minutes, and the demo advances time faster than real.
_DURATIONS = {
    "empty":   (3, 12),
    "waiting": (3, 10),
    "dining":  (20, 55),
    "dirty":   (2, 8),
}
_STATE_TO_KIND = {
    "empty": "table_empty",
    "waiting": "table_waiting_order",
    "dining": "table_dining",
    "dirty": "table_dirty",
}


class Demo:
    """A whole restaurant that lives inside the process. Advances 10x real time so the dashboard
    is interesting within seconds, not hours."""

    def __init__(self, speed: float = 10.0):
        self.speed = speed
        now = datetime.now().astimezone()
        self.now = now
        self.state: dict = {
            tid: {"status": "empty", "next_change": now + timedelta(minutes=random.uniform(0, 5)),
                  "seats": seats, "box": box, "waiter_seen": now}
            for tid, box, seats in _TABLES
        }

    def tick(self, seconds: float) -> dict:
        """Advance the fake clock, return one detection frame."""
        self.now += timedelta(seconds=seconds * self.speed)
        tables: List[dict] = []
        for tid, info in self.state.items():
            if self.now >= info["next_change"]:
                self._advance(info)
            kind = _STATE_TO_KIND[info["status"]]
            people = {"empty": 0, "waiting": info["seats"] - random.randint(0, 2), "dining": info["seats"] - random.randint(0, 1), "dirty": 0}[info["status"]]
            people = max(0, people)
            row = {"box": info["box"], "state": kind, "people_count": people, "confidence": 0.92, "seats": info["seats"]}
            # A waiter wanders past once in a while.
            if random.random() < 0.03 and info["status"] in ("waiting", "dining"):
                waiter = random.choice(["אביב", "דני", "מיכל"])
                row["waiters_present"] = [{"waiter_id": waiter, "confidence": 0.9}]
                info["waiter_seen"] = self.now
            tables.append(row)
        return {
            "frame_id": int((self.now.timestamp() * 1000) % (1 << 31)),
            "timestamp": self.now.isoformat(),
            "camera_id": "demo-cam",
            "frame_width": 1280, "frame_height": 720,
            "tables": tables,
        }

    def _advance(self, info: dict) -> None:
        nxt = {"empty": "waiting", "waiting": "dining", "dining": "dirty", "dirty": "empty"}
        info["status"] = nxt[info["status"]]
        lo, hi = _DURATIONS[info["status"]]
        info["next_change"] = self.now + timedelta(minutes=random.uniform(lo, hi))


async def run(app, interval_seconds: float = 1.0) -> None:
    """Background loop: post a frame every `interval_seconds` real seconds. Started by the lifespan
    when DEMO_MODE is on. Uses the private engine, not the HTTP endpoint, to avoid loopback traffic."""
    import os
    speed = float(os.environ.get("DEMO_SPEED", "10"))
    demo = Demo(speed=speed)
    engine = app.state.engine
    clock = app.state.clock
    lock = app.state.lock
    publish = app.state.publish
    config = app.state.config
    try:
        while True:
            await asyncio.sleep(interval_seconds)
            frame_dict = demo.tick(interval_seconds)
            # Build the Pydantic model so the engine accepts it as if from /detection
            from app.models import DetectionFrame
            frame = DetectionFrame(**frame_dict)
            frame.timestamp = config.to_local(frame.timestamp)
            async with lock:
                clock.observe(frame.timestamp)
                events = engine.ingest(frame)
                await publish(events)
    except asyncio.CancelledError:
        return
