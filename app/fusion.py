"""Multi-camera fusion.

Several cameras can see the same table from different angles. Occlusion makes a
camera undercount, never overcount: a blocked view shows fewer people and hides
plates, it does not invent them. So people and plates are merged optimistically
(any confident camera that sees them wins), while geometry comes from the
clearest view, and waiter sightings are unioned across cameras.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from .models import Position, TableDetection, TableKind, WaiterSighting


@dataclass
class Observation:
    """One table's state after merging every camera that can see it."""

    table_id: str
    position: Optional[Position]
    seats: Optional[int]
    people_count: int
    is_dirty: bool
    confidence: float
    state: Optional[TableKind] = None
    waiters: List[WaiterSighting] = field(default_factory=list)
    source_cameras: List[str] = field(default_factory=list)
    timestamp: Optional[datetime] = None
    had_low_confidence: bool = False
    # True when no camera was confident: the numbers are a guess and must not
    # change the table's state.
    weak_only: bool = False


@dataclass
class _CameraView:
    detection: TableDetection
    timestamp: datetime


class FusionBuffer:
    """Holds the latest view of each table from each camera."""

    def __init__(self, min_confidence: float, min_waiter_confidence: float) -> None:
        self.min_confidence = min_confidence
        self.min_waiter_confidence = min_waiter_confidence
        # table_id -> camera_id -> latest view
        self._views: Dict[str, Dict[str, _CameraView]] = {}

    def add(
        self,
        table_id: str,
        camera_id: str,
        detection: TableDetection,
        timestamp: datetime,
    ) -> None:
        self._views.setdefault(table_id, {})[camera_id] = _CameraView(
            detection=detection, timestamp=timestamp
        )

    def forget(self, table_id: str) -> None:
        self._views.pop(table_id, None)

    def rename(self, old_id: str, new_id: str) -> None:
        views = self._views.pop(old_id, None)
        if views:
            self._views[new_id] = views

    def drop_camera(self, camera_id: str) -> None:
        """Forget everything an offline camera reported, so fusion fails over."""
        for cameras in self._views.values():
            cameras.pop(camera_id, None)

    def fuse(self, table_id: str, horizon: datetime, max_age_seconds: int) -> Optional[Observation]:
        cameras = self._views.get(table_id)
        if not cameras:
            return None

        fresh = {
            camera_id: view
            for camera_id, view in cameras.items()
            if (horizon - view.timestamp).total_seconds() <= max_age_seconds
        }
        if not fresh:
            return None

        confident = {
            camera_id: view
            for camera_id, view in fresh.items()
            if view.detection.confidence >= self.min_confidence
        }
        had_low_confidence = len(confident) < len(fresh)

        if not confident:
            # Every view is weak. Report the best one but mark it.
            best_id, best = max(
                fresh.items(), key=lambda item: item[1].detection.confidence
            )
            det = best.detection
            return Observation(
                table_id=table_id,
                position=det.position,
                seats=det.seats,
                people_count=det.people_count,
                is_dirty=det.is_dirty,
                confidence=det.confidence,
                state=det.state,
                waiters=[],
                source_cameras=[best_id],
                timestamp=best.timestamp,
                had_low_confidence=True,
                weak_only=True,
            )

        clearest_id, clearest = max(
            confident.items(), key=lambda item: item[1].detection.confidence
        )

        people_count = max(v.detection.people_count for v in confident.values())

        # When any confident camera gave a table class, the clearest such view
        # decides the state. Otherwise fall back to the legacy people/plates reading.
        classified = {
            camera_id: view
            for camera_id, view in confident.items()
            if view.detection.state is not None
        }
        state: Optional[TableKind] = None
        if classified:
            _, best_view = max(
                classified.items(), key=lambda item: item[1].detection.confidence
            )
            state = best_view.detection.state
            is_dirty = state is TableKind.DIRTY
        else:
            is_dirty = any(v.detection.is_dirty for v in confident.values())

        waiters: Dict[str, WaiterSighting] = {}
        for view in confident.values():
            for sighting in view.detection.waiters_present:
                if sighting.confidence < self.min_waiter_confidence:
                    continue
                existing = waiters.get(sighting.waiter_id)
                if existing is None or sighting.confidence > existing.confidence:
                    waiters[sighting.waiter_id] = sighting

        positioned = [v for v in confident.values() if v.detection.position is not None]
        seated = [v for v in confident.values() if v.detection.seats]
        return Observation(
            table_id=table_id,
            position=(
                max(positioned, key=lambda v: v.detection.confidence).detection.position
                if positioned
                else None
            ),
            seats=(
                max(seated, key=lambda v: v.detection.confidence).detection.seats
                if seated
                else None
            ),
            people_count=people_count,
            is_dirty=is_dirty,
            confidence=clearest.detection.confidence,
            state=state,
            waiters=list(waiters.values()),
            source_cameras=sorted(confident.keys()),
            timestamp=max(v.timestamp for v in confident.values()),
            had_low_confidence=had_low_confidence,
        )

    def tables(self) -> List[str]:
        return list(self._views.keys())

    def last_seen(self, table_id: str) -> Optional[datetime]:
        cameras = self._views.get(table_id)
        if not cameras:
            return None
        return max(view.timestamp for view in cameras.values())
