"""Table registry: keeps table_id stable across restarts.

Two ways a table gets its id:
  * The CV declares it (table_id), typically from a fixed per-camera calibration
    that maps an image region to a table. This is the reliable path.
  * The CV only gives a position, and the nearest registered table within a
    radius wins. Only valid when every camera reports one shared coordinate
    system, which an image detector does not do by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from .models import Position


@dataclass
class RegisteredTable:
    table_id: str
    position: Optional[Position]
    seats: int
    samples: int = 1
    # Positions set explicitly (PUT /layout) are never averaged away.
    pinned: bool = False

    def absorb(self, position: Optional[Position], seats: Optional[int]) -> None:
        if position is not None and not self.pinned:
            if self.position is None:
                self.position = position
            else:
                n = self.samples
                self.position = Position(
                    x=(self.position.x * n + position.x) / (n + 1),
                    y=(self.position.y * n + position.y) / (n + 1),
                )
            self.samples = min(self.samples + 1, 1000)
        if seats and not self.pinned:
            self.seats = seats


class TableRegistry:
    def __init__(self, match_radius: float = 1.5) -> None:
        self.match_radius = match_radius
        self._tables: Dict[str, RegisteredTable] = {}
        self._next_index = 1
        self.dirty = False  # unsaved changes

    def load(self, rows: list) -> None:
        """Restore from rows: (table_id, x, y, seats, samples, pinned)."""
        for table_id, x, y, seats, samples, pinned in rows:
            position = Position(x=x, y=y) if x is not None and y is not None else None
            self._tables[table_id] = RegisteredTable(
                table_id=table_id,
                position=position,
                seats=seats or 0,
                samples=samples,
                pinned=bool(pinned),
            )
        used = [
            int(tid[1:])
            for tid in self._tables
            if tid.startswith("T") and tid[1:].isdigit()
        ]
        self._next_index = max(used, default=0) + 1

    def resolve(
        self,
        position: Optional[Position],
        seats: Optional[int],
        declared_id: Optional[str] = None,
    ) -> str:
        """Return the stable table_id for a detection, registering if new."""
        if declared_id:
            table = self._tables.get(declared_id)
            if table is None:
                self._tables[declared_id] = RegisteredTable(
                    table_id=declared_id, position=position, seats=seats or 0
                )
                self.dirty = True
            else:
                table.absorb(position, seats)
            return declared_id

        if position is None:
            raise ValueError("cannot place a detection without table_id or position")

        nearest = self._nearest(position)
        if nearest is not None:
            nearest.absorb(position, seats)
            return nearest.table_id

        table_id = f"T{self._next_index}"
        while table_id in self._tables:
            self._next_index += 1
            table_id = f"T{self._next_index}"
        self._tables[table_id] = RegisteredTable(
            table_id=table_id, position=position, seats=seats or 0
        )
        self._next_index += 1
        self.dirty = True
        return table_id

    def create_auto(self, position: Position) -> str:
        """Register a table the tracker found by itself and give it the next name."""
        table_id = f"T{self._next_index}"
        while table_id in self._tables:
            self._next_index += 1
            table_id = f"T{self._next_index}"
        self._tables[table_id] = RegisteredTable(table_id=table_id, position=position, seats=0)
        self._next_index += 1
        self.dirty = True
        return table_id

    def rename(self, old_id: str, new_id: str) -> None:
        table = self._tables.pop(old_id)
        table.table_id = new_id
        self._tables[new_id] = table
        self.dirty = True

    def remove(self, table_id: str) -> None:
        self._tables.pop(table_id, None)
        self.dirty = True

    def edit(self, table_id: str, seats: Optional[int], position: Optional[Position]) -> None:
        """Manager edit: whatever is given is fixed and no longer learned."""
        table = self._tables[table_id]
        if seats is not None:
            table.seats = seats
        if position is not None:
            table.position = position
        table.pinned = True
        self.dirty = True

    def set_layout(self, table_id: str, x: float, y: float, seats: int) -> None:
        """Fix a table's place and size by hand. Overrides anything learned."""
        self._tables[table_id] = RegisteredTable(
            table_id=table_id,
            position=Position(x=x, y=y),
            seats=seats,
            samples=1,
            pinned=True,
        )
        self.dirty = True

    def _nearest(self, position: Position) -> Optional[RegisteredTable]:
        best: Optional[RegisteredTable] = None
        best_distance = self.match_radius
        for table in self._tables.values():
            if table.position is None:
                continue
            distance = table.position.distance_to(position)
            if distance <= best_distance:
                best = table
                best_distance = distance
        return best

    def get(self, table_id: str) -> Optional[RegisteredTable]:
        return self._tables.get(table_id)

    def all(self) -> list:
        return list(self._tables.values())

    def rows(self) -> list:
        return [
            (
                t.table_id,
                t.position.x if t.position else None,
                t.position.y if t.position else None,
                t.seats,
                t.samples,
                int(t.pinned),
            )
            for t in self._tables.values()
        ]
