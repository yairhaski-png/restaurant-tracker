"""Configuration: thresholds, business hours, language."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.json"


@dataclass
class Config:
    restaurant_name: str = "Demo Restaurant"
    language: str = "he"
    waiter_names: list = field(default_factory=list)       # names that appear in the phone picker
    waiter_arucos: dict = field(default_factory=dict)      # {waiter_name: aruco_marker_id (int 0-99)} for camera identification

    # A seated table with no waiter for this long raises needs_waiter.
    needs_waiter_seconds: int = 300

    # A party that has been waiting to order this long raises needs_waiter.
    # Diners who already ordered never raise it.
    waiting_order_seconds: int = 180

    # A table class must be seen continuously this long before the state
    # changes, so one noisy frame cannot flip a table.
    state_confirm_seconds: int = 6

    # A dirty table with no waiter for this long raises needs_waiter.
    dirty_needs_waiter_seconds: int = 120

    # In state mode: if a table reads empty or dirty at least this long and then
    # a party is waiting to order, that is a new party, even if the vacate timer
    # (vacate_seconds) has not fired yet. Keep it below vacate_seconds.
    turnover_gap_seconds: int = 20

    # A table must read empty for this long before we call the party gone.
    vacate_seconds: int = 60

    # Detections below this confidence are ignored.
    min_confidence: float = 0.5

    # Waiter sightings below this confidence are ignored.
    min_waiter_confidence: float = 0.6

    # No camera has reported a table for this long -> stale flag.
    stale_seconds: int = 30

    # A camera that has not posted for this long is considered offline.
    camera_timeout_seconds: int = 20

    # The same waiter seen again within this gap is one continuous visit.
    visit_gap_seconds: int = 30

    # Two detections within this distance are treated as the same table.
    table_match_radius: float = 1.5

    # Business hours. closing may be past midnight (e.g. 02:00).
    opening_time: str = "10:00"
    closing_time: str = "02:00"

    cameras: list = field(default_factory=lambda: ["cam1", "cam2", "cam3", "cam4"])

    # Restaurant's local zone. Timestamps with an offset (e.g. a trailing Z) are
    # converted to this zone; naive timestamps are assumed to already be local.
    timezone: str = "Asia/Jerusalem"

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Config":
        path = path or DEFAULT_CONFIG_PATH
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Optional[Path] = None) -> None:
        path = path or DEFAULT_CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, ensure_ascii=False)

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if key in self.__dataclass_fields__ and value is not None:
                setattr(self, key, value)

    def to_local(self, moment: datetime) -> datetime:
        """Naive local datetime in the restaurant's zone."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(ZoneInfo(self.timezone)).replace(tzinfo=None)

    def local_now(self) -> datetime:
        return datetime.now(ZoneInfo(self.timezone)).replace(tzinfo=None)

    @property
    def opening(self) -> time:
        return _parse_time(self.opening_time)

    @property
    def closing(self) -> time:
        return _parse_time(self.closing_time)

    @property
    def crosses_midnight(self) -> bool:
        return self.closing <= self.opening

    def business_date(self, moment: datetime) -> date:
        """Which business day a moment belongs to.

        When closing time is past midnight, the small hours still count as the
        previous day, so one evening never splits across two reports.
        """
        if self.crosses_midnight and moment.time() < self.closing:
            return (moment - timedelta(days=1)).date()
        return moment.date()

    def business_window(self, business_date: date) -> tuple[datetime, datetime]:
        """Start and end datetimes covered by a business date."""
        start = datetime.combine(business_date, self.opening)
        if self.crosses_midnight:
            end = datetime.combine(business_date + timedelta(days=1), self.closing)
        else:
            end = datetime.combine(business_date, self.closing)
        return start, end


def _parse_time(value: str) -> time:
    hours, _, minutes = value.partition(":")
    return time(int(hours), int(minutes or 0))
