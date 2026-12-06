"""Finds the tables by itself, from where the camera sees them.

A fixed camera sees a table in the same place of the image every frame. So the
detector's boxes can be grouped into "slots" per camera: a box that overlaps a
known slot is that slot; a box that overlaps none starts a candidate. A candidate
that keeps showing up becomes a table and gets a name. Nobody has to calibrate
anything: the manager can rename, merge or delete afterwards.

A slot is one camera's view of one table. The same table seen by two cameras is
two slots until they are merged (by hand, or from a suggestion: two slots whose
state changes happen together, again and again, are probably the same table).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

MATCH_IOU = 0.4          # a box this much on top of a slot is that slot
SLOT_SMOOTHING = 0.02    # how slowly a slot's box follows what it sees
PROMOTE_SIGHTINGS = 5    # frames a candidate must be seen in...
PROMOTE_SECONDS = 8      # ...spread over at least this long
CANDIDATE_TTL = 60       # a candidate not seen for this long was noise
MAX_TRANSITIONS = 40


def iou(a: List[float], b: List[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Slot:
    camera_id: str
    slot_id: int
    box: List[float]
    sightings: int = 1
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    table_id: Optional[str] = None       # None while still a candidate
    ignored: bool = False                # the manager said: this is not a table
    # Debounced class changes, used only to suggest merges.
    stable_state: Optional[str] = None
    candidate_state: Optional[str] = None
    candidate_since: Optional[datetime] = None
    transitions: List[Tuple[datetime, str]] = field(default_factory=list)


class TableDiscovery:
    def __init__(self, state_confirm_seconds: float = 6.0) -> None:
        self.state_confirm_seconds = state_confirm_seconds
        self._slots: Dict[Tuple[str, int], Slot] = {}
        self._next_slot: Dict[str, int] = {}
        self._camera_order: List[str] = []
        self.dirty = False

    # ---------- persistence ----------

    def load(self, rows: list) -> None:
        """Rows: (camera_id, slot_id, x1, y1, x2, y2, sightings, table_id, ignored)."""
        for camera_id, slot_id, x1, y1, x2, y2, sightings, table_id, ignored in rows:
            self._slots[(camera_id, slot_id)] = Slot(
                camera_id=camera_id, slot_id=slot_id, box=[x1, y1, x2, y2],
                sightings=sightings, table_id=table_id, ignored=bool(ignored),
            )
            self._next_slot[camera_id] = max(self._next_slot.get(camera_id, 1), slot_id + 1)
            if camera_id not in self._camera_order:
                self._camera_order.append(camera_id)

    def rows(self) -> list:
        return [
            (s.camera_id, s.slot_id, *s.box, s.sightings, s.table_id, int(s.ignored))
            for s in self._slots.values()
            if s.table_id is not None or s.ignored
        ]

    # ---------- matching ----------

    def camera_index(self, camera_id: str) -> int:
        if camera_id not in self._camera_order:
            self._camera_order.append(camera_id)
        return self._camera_order.index(camera_id)

    def find(self, camera_id: str, box: List[float]) -> Optional[Slot]:
        """The slot a box belongs to, without creating or updating anything."""
        best, best_score = None, MATCH_IOU
        for slot in self._slots.values():
            if slot.camera_id == camera_id:
                score = iou(slot.box, box)
                if score >= best_score:
                    best, best_score = slot, score
        return best

    def observe(self, camera_id: str, box: List[float], now: datetime) -> Slot:
        """Find or start the slot this box belongs to."""
        self.camera_index(camera_id)
        best, best_score = None, MATCH_IOU
        for slot in self._slots.values():
            if slot.camera_id != camera_id:
                continue
            score = iou(slot.box, box)
            if score >= best_score:
                best, best_score = slot, score
        if best is None:
            slot_id = self._next_slot.get(camera_id, 1)
            self._next_slot[camera_id] = slot_id + 1
            best = Slot(camera_id=camera_id, slot_id=slot_id, box=list(box), first_seen=now)
            self._slots[(camera_id, slot_id)] = best
        else:
            best.sightings += 1
            a = SLOT_SMOOTHING
            best.box = [(1 - a) * o + a * n for o, n in zip(best.box, box)]
            if best.table_id is not None:
                self.dirty = True if best.sightings % 200 == 0 else self.dirty
        if best.first_seen is None:
            best.first_seen = now
        best.last_seen = now
        return best

    def ready(self, slot: Slot) -> bool:
        """A candidate that has shown up enough to be called a table."""
        return (
            slot.table_id is None
            and not slot.ignored
            and slot.sightings >= PROMOTE_SIGHTINGS
            and slot.first_seen is not None
            and (slot.last_seen - slot.first_seen).total_seconds() >= PROMOTE_SECONDS
        )

    def assign(self, slot: Slot, table_id: str) -> None:
        slot.table_id = table_id
        self.dirty = True

    def expire(self, now: datetime) -> None:
        """Forget candidates that were only noise."""
        for key in [
            k for k, s in self._slots.items()
            if s.table_id is None and not s.ignored and s.last_seen is not None
            and (now - s.last_seen).total_seconds() > CANDIDATE_TTL
        ]:
            del self._slots[key]

    # ---------- merge suggestions ----------

    def note_state(self, slot: Slot, state: str, now: datetime) -> None:
        if slot.stable_state is None:
            slot.stable_state = state
            return
        if state == slot.stable_state:
            slot.candidate_state = None
            return
        if state != slot.candidate_state:
            slot.candidate_state, slot.candidate_since = state, now
            return
        if (now - slot.candidate_since).total_seconds() >= self.state_confirm_seconds:
            slot.stable_state = state
            slot.candidate_state = None
            slot.transitions.append((now, state))
            del slot.transitions[:-MAX_TRANSITIONS]

    def suggestions(self, window_seconds: float = 25.0, min_matches: int = 3, min_ratio: float = 0.7) -> List[dict]:
        """Pairs of slots on different cameras whose state changes happen together."""
        slots = [s for s in self._slots.values() if s.table_id and not s.ignored and s.transitions]
        found = []
        for i, a in enumerate(slots):
            for b in slots[i + 1:]:
                if a.camera_id == b.camera_id or a.table_id == b.table_id:
                    continue
                matched = self._matches(a, b, window_seconds)
                back = self._matches(b, a, window_seconds)
                ratio = min(matched / len(a.transitions), back / len(b.transitions))
                if min(matched, back) >= min_matches and ratio >= min_ratio:
                    found.append(
                        {"tables": [a.table_id, b.table_id], "cameras": [a.camera_id, b.camera_id],
                         "matched_changes": min(matched, back), "score": round(ratio, 2)}
                    )
        found.sort(key=lambda f: -f["score"])
        # One suggestion per table: its best partner.
        used, picked = set(), []
        for f in found:
            if f["tables"][0] in used or f["tables"][1] in used:
                continue
            used.update(f["tables"])
            picked.append(f)
        return picked

    @staticmethod
    def _matches(a: Slot, b: Slot, window: float) -> int:
        count = 0
        for ts, state in a.transitions:
            if any(s == state and abs((ts - t2).total_seconds()) <= window for t2, s in b.transitions):
                count += 1
        return count

    # ---------- manager actions ----------

    def slots_of(self, table_id: str) -> List[Slot]:
        return [s for s in self._slots.values() if s.table_id == table_id]

    def retarget(self, old_id: str, new_id: str) -> None:
        for slot in self.slots_of(old_id):
            slot.table_id = new_id
        self.dirty = True

    def ignore(self, table_id: str) -> None:
        for slot in self.slots_of(table_id):
            slot.ignored = True
            slot.table_id = None
        self.dirty = True

    def reset(self) -> None:
        self._slots.clear()
        self._next_slot.clear()
        self.dirty = True

    def describe(self) -> List[dict]:
        return [
            {"camera_id": s.camera_id, "slot": s.slot_id, "table_id": s.table_id,
             "ignored": s.ignored, "box": [round(v, 3) for v in s.box], "sightings": s.sightings}
            for s in self._slots.values()
        ]
