"""Entrance queue tracking.

The manager marks a rectangular "waiting zone" on one or more cameras (normalised 0..1 coords).
On each detection frame we count people whose box centre falls inside the zone.
A sliding window gives the current queue length (smoothed), and a timer tracks the longest
wait since the zone was last empty.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class ZoneSample:
    at: datetime
    count: int


@dataclass
class ZoneState:
    camera_id: str
    box: List[float]                            # x1, y1, x2, y2 in 0..1
    samples: Deque[ZoneSample] = field(default_factory=lambda: deque(maxlen=400))
    waiting_since: Optional[datetime] = None    # when the zone last went from empty to not-empty
    completed_waits_seconds: Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    last_count: int = 0


class QueueTracker:
    """One tracker per restaurant; one state per configured camera zone."""

    def __init__(self, smoothing_seconds: float = 20.0, empty_grace_seconds: float = 8.0):
        self.smoothing_seconds = smoothing_seconds
        self.empty_grace_seconds = empty_grace_seconds   # ignore brief gaps of 0 so one missed frame doesn't reset the timer
        self._zones: Dict[str, ZoneState] = {}
        self._empty_since: Dict[str, datetime] = {}

    def set_zones(self, zones: Dict[str, List[float]]) -> None:
        """zones = {camera_id: [x1,y1,x2,y2]}. Missing cameras drop their state."""
        keep = set(zones.keys())
        for cam_id in list(self._zones.keys()):
            if cam_id not in keep:
                del self._zones[cam_id]
        for cam_id, box in zones.items():
            state = self._zones.get(cam_id)
            if state is None or state.box != box:
                self._zones[cam_id] = ZoneState(camera_id=cam_id, box=list(box))

    def zones(self) -> Dict[str, List[float]]:
        return {cid: list(st.box) for cid, st in self._zones.items()}

    def observe(self, camera_id: str, persons: List[dict], timestamp: datetime) -> None:
        """persons: [{box: [x1,y1,x2,y2]...}]. Called from the engine for every detection frame."""
        state = self._zones.get(camera_id)
        if state is None:
            return
        x1, y1, x2, y2 = state.box
        count = 0
        for p in persons:
            box = p["box"] if isinstance(p, dict) else p.box
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                count += 1
        state.last_count = count
        state.samples.append(ZoneSample(at=timestamp, count=count))
        # waiting timer
        if count > 0:
            if state.waiting_since is None:
                state.waiting_since = timestamp
            self._empty_since.pop(camera_id, None)
        else:
            empty_at = self._empty_since.setdefault(camera_id, timestamp)
            if (timestamp - empty_at).total_seconds() >= self.empty_grace_seconds and state.waiting_since is not None:
                waited = (empty_at - state.waiting_since).total_seconds()
                if waited >= 5:                                   # ignore blips
                    state.completed_waits_seconds.append(waited)
                state.waiting_since = None
                self._empty_since.pop(camera_id, None)

    def snapshot(self, now: datetime) -> dict:
        """What the dashboard shows."""
        zones = []
        total_now = 0
        longest_now = 0.0
        for cid, st in self._zones.items():
            # smoothed current: max of counts in the last smoothing_seconds, so a brief gap doesn't flicker the number
            recent = [s for s in st.samples if (now - s.at).total_seconds() <= self.smoothing_seconds]
            current = max((s.count for s in recent), default=0)
            waiting_seconds = (now - st.waiting_since).total_seconds() if st.waiting_since else 0.0
            total_now += current
            if waiting_seconds > longest_now:
                longest_now = waiting_seconds
            zones.append({
                "camera_id": cid,
                "box": list(st.box),
                "current_count": current,
                "waiting_seconds": round(waiting_seconds),
                "recent_completed_waits": [round(w) for w in list(st.completed_waits_seconds)[-5:]],
            })
        return {
            "zones": zones,
            "total_now": total_now,
            "longest_waiting_seconds": round(longest_now),
            "configured": bool(self._zones),
        }
