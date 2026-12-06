"""Data models for detection input and table state output."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import AliasChoices, BaseModel, Field, model_validator


class Occupancy(str, Enum):
    FREE = "FREE"
    # Legacy: a party is present but the CV did not say whether they ordered.
    OCCUPIED = "OCCUPIED"
    WAITING_ORDER = "WAITING_ORDER"
    DINING = "DINING"
    DIRTY = "DIRTY"


class TableKind(str, Enum):
    """Table classes exactly as the simulator and the trained model name them."""

    EMPTY = "table_empty"
    WAITING_ORDER = "table_waiting_order"
    DINING = "table_dining"
    DIRTY = "table_dirty"


# Waiter id used when the CV sees staff but cannot tell who it is.
ANONYMOUS_STAFF = "staff"


class Flag(str, Enum):
    NEEDS_WAITER = "needs_waiter"
    STALE = "stale"
    LOW_CONFIDENCE = "low_confidence"


class Position(BaseModel):
    x: float
    y: float

    def distance_to(self, other: "Position") -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


class WaiterSighting(BaseModel):
    waiter_id: str
    confidence: float = Field(ge=0.0, le=1.0)


class TableDetection(BaseModel):
    """One table as seen by one camera in one frame."""

    # Either table_id (from a fixed per-camera calibration) or position is required.
    table_id: Optional[str] = None
    position: Optional[Position] = None
    # Where the table is in the camera image: x1, y1, x2, y2. Either 0..1 or pixels
    # (then the frame needs frame_width / frame_height). With only a box, the tracker
    # finds and names the table itself.
    box: Optional[List[float]] = None
    seats: Optional[int] = Field(default=None, gt=0)
    # Table class from the trained model. When present it decides the state;
    # when absent the engine falls back to people_count and is_dirty.
    state: Optional[TableKind] = None
    people_count: int = Field(default=0, ge=0)
    is_dirty: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    waiters_present: List[WaiterSighting] = Field(default_factory=list)
    # Staff seen at the table, identity unknown.
    staff_present: bool = Field(
        default=False, validation_alias=AliasChoices("staff_present", "has_waiter")
    )

    @model_validator(mode="after")
    def _check(self) -> "TableDetection":
        if self.box is not None and (len(self.box) != 4 or self.box[2] <= self.box[0] or self.box[3] <= self.box[1]):
            raise ValueError("box must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        if self.table_id is None and self.position is None and self.box is None:
            raise ValueError("a detection needs a table_id, a position or a box")
        if self.staff_present and not self.waiters_present:
            self.waiters_present = [
                WaiterSighting(waiter_id=ANONYMOUS_STAFF, confidence=self.confidence)
            ]
        return self


class PersonDetection(BaseModel):
    """One person seen in the frame, independent of any table. Used to count a queue in a zone."""
    box: List[float]
    role: str = "customer"      # "customer" or "staff"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class DetectionFrame(BaseModel):
    """One frame from one camera, as posted by the CV engine."""

    frame_id: int
    timestamp: datetime
    camera_id: str
    # Image size, only needed when boxes are in pixels.
    frame_width: Optional[int] = Field(default=None, gt=0)
    frame_height: Optional[int] = Field(default=None, gt=0)
    tables: List[TableDetection] = Field(default_factory=list)
    # People the detector found that are not already counted at a table.
    # Required for the entrance-queue feature; sent only when a zone is configured for this camera.
    persons: List[PersonDetection] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalise_boxes(self) -> "DetectionFrame":
        """Boxes inside the engine are always 0..1 of the image."""
        for table in self.tables:
            if table.box is None:
                continue
            if max(table.box) > 1.5:
                if not (self.frame_width and self.frame_height):
                    raise ValueError("pixel boxes need frame_width and frame_height")
                x1, y1, x2, y2 = table.box
                table.box = [
                    x1 / self.frame_width, y1 / self.frame_height,
                    x2 / self.frame_width, y2 / self.frame_height,
                ]
        for person in self.persons:
            if max(person.box) > 1.5:
                if not (self.frame_width and self.frame_height):
                    raise ValueError("pixel boxes need frame_width and frame_height")
                x1, y1, x2, y2 = person.box
                person.box = [x1 / self.frame_width, y1 / self.frame_height, x2 / self.frame_width, y2 / self.frame_height]
        return self


class LastWaiter(BaseModel):
    waiter_id: str
    at: datetime


class TableState(BaseModel):
    """Current state of one table, as served to clients."""

    table_id: str
    occupancy: Occupancy
    flags: List[Flag] = Field(default_factory=list)
    since: datetime
    people_count: int
    seats: int
    position: Optional[Position] = None
    waiting_seconds: int = 0
    last_waiter: Optional[LastWaiter] = None
    source_cameras: List[str] = Field(default_factory=list)
    last_update: datetime


class CameraHealth(BaseModel):
    camera_id: str
    online: bool
    last_seen: Optional[datetime] = None
    seconds_since_last_seen: Optional[int] = None


class WaiterStats(BaseModel):
    waiter_id: str
    tables_served: int
    avg_response_seconds: Optional[float] = None
    visits: int


class TableReport(BaseModel):
    table_id: str
    seats: int
    turnover_count: int
    avg_occupied_seconds: Optional[float] = None
    total_occupied_seconds: int
    avg_wait_for_waiter_seconds: Optional[float] = None
    avg_order_wait_seconds: Optional[float] = None


class DailyReport(BaseModel):
    business_date: str
    opened_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    tables: List[TableReport] = Field(default_factory=list)
    waiters: List[WaiterStats] = Field(default_factory=list)
    hourly_heatmap: dict = Field(default_factory=dict)
    totals: dict = Field(default_factory=dict)
