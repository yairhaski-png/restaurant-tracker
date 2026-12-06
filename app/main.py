"""FastAPI app: detection ingest, REST queries, WebSocket live feed."""

from __future__ import annotations

import asyncio
import math
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import DEFAULT_CONFIG_PATH, Config
from .db import Database
from .engine import Event, StateEngine
from .models import Position, DailyReport, DetectionFrame
from .registry import TableRegistry
from .reporter import build_report

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class LayoutItem(BaseModel):
    table_id: str
    x: float
    y: float
    seats: int = Field(gt=0)


class LayoutUpdate(BaseModel):
    tables: List[LayoutItem]


class TableEdit(BaseModel):
    """What the manager can change on a table. Only the given fields change."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=30)
    seats: Optional[int] = Field(default=None, ge=0, le=99)
    x: Optional[float] = None
    y: Optional[float] = None


class MergeRequest(BaseModel):
    into: str


def _natural_key(value: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


class WaiterAck(BaseModel):
    table_id: str
    waiter_id: str = Field(min_length=1, max_length=40)


class ConfigUpdate(BaseModel):
    restaurant_name: Optional[str] = None
    waiter_names: Optional[List[str]] = None
    waiter_arucos: Optional[dict] = None
    waiting_order_seconds: Optional[int] = None
    state_confirm_seconds: Optional[int] = None
    visit_gap_seconds: Optional[int] = None
    language: Optional[str] = None
    needs_waiter_seconds: Optional[int] = None
    dirty_needs_waiter_seconds: Optional[int] = None
    vacate_seconds: Optional[int] = None
    min_confidence: Optional[float] = None
    min_waiter_confidence: Optional[float] = None
    stale_seconds: Optional[int] = None
    camera_timeout_seconds: Optional[int] = None
    table_match_radius: Optional[float] = None
    opening_time: Optional[str] = None
    closing_time: Optional[str] = None
    timezone: Optional[str] = None
    cameras: Optional[List[str]] = None


class Hub:
    """Fan-out of live messages to every connected dashboard."""

    def __init__(self) -> None:
        self._clients: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self._clients:
            self._clients.remove(ws)

    async def broadcast(self, message: dict) -> None:
        dead = []
        for ws in self._clients:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


class Clock:
    """Engine time that follows the detection stream.

    Frame timestamps may come from a simulator whose clock is not the server's.
    Time between frames is the last frame's timestamp plus real time elapsed
    since it arrived, so timeouts work for both live and simulated streams.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._anchor: Optional[datetime] = None
        self._anchor_mono = 0.0

    def observe(self, timestamp: datetime) -> None:
        if self._anchor is None or timestamp >= self.now():
            self._anchor = timestamp
            self._anchor_mono = time.monotonic()

    def now(self) -> datetime:
        if self._anchor is None:
            return self.config.local_now()
        return self._anchor + timedelta(seconds=time.monotonic() - self._anchor_mono)


def create_app(
    db_path: Optional[str] = None,
    config_path: Optional[Path] = None,
    run_background: bool = True,
    api_key: Optional[str] = None,
) -> FastAPI:
    config = Config.load(config_path)
    db = Database(db_path)
    registry = TableRegistry(config.table_match_radius)
    registry.load(db.load_registry())
    engine = StateEngine(config, registry)
    from .queue_tracker import QueueTracker
    queue = QueueTracker()
    # Load persisted zones if any.
    try:
        zone_json = (config_path or DEFAULT_CONFIG_PATH).with_name("zones.json")
        if zone_json.exists():
            import json
            queue.set_zones(json.loads(zone_json.read_text()))
    except Exception:
        pass
    engine.discovery.load(db.load_slots())
    # Resume today's occupancy so a restart does not double-count seatings.
    engine.restore(db.events_for_date(config.business_date(config.local_now()).isoformat()))

    # Writes need the key when one is set; reads (the dashboard) stay open.
    required_key = api_key if api_key is not None else os.environ.get("TRACKER_API_KEY")

    def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if required_key and not secrets.compare_digest(x_api_key or "", required_key):
            raise HTTPException(401, "missing or wrong X-API-Key")

    def save_registry_if_changed() -> None:
        if registry.dirty:
            db.save_registry(registry.rows())
            registry.dirty = False
        if engine.discovery.dirty:
            db.save_slots(engine.discovery.rows())
            engine.discovery.dirty = False
    hub = Hub()
    clock = Clock(config)
    lock = asyncio.Lock()

    async def publish(events: List[Event]) -> None:
        if not events:
            return
        db.record(events, config)
        now = clock.now()
        await hub.broadcast(
            {
                "kind": "update",
                "events": [e.to_dict() for e in events],
                "tables": [s.model_dump(mode="json") for s in engine.all_states(now)],
                "cameras": [c.model_dump(mode="json") for c in engine.camera_health(now)],
            }
        )

    async def background_loop() -> None:
        last_saved = time.monotonic()
        while True:
            await asyncio.sleep(1.0)
            async with lock:
                events = engine.tick(clock.now())
                await publish(events)
                if time.monotonic() - last_saved > 30:
                    db.save_registry(registry.rows())
                    registry.dirty = False
                    last_saved = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import os
        task = asyncio.create_task(background_loop()) if run_background else None
        demo_task = None
        if os.environ.get("DEMO_MODE") == "1":
            from . import demo as _demo
            # Pre-configure sensible defaults for the public demo
            config.update(restaurant_name="Demo Restaurant", waiter_names=["אביב", "דני", "מיכל"],
                          state_confirm_seconds=3, needs_waiter_seconds=120, dirty_needs_waiter_seconds=90,
                          vacate_seconds=10, min_confidence=0.3)
            demo_task = asyncio.create_task(_demo.run(app))
        yield
        for t in (task, demo_task):
            if t:
                t.cancel()
        db.save_registry(registry.rows())
        db.close()

    app = FastAPI(title="Restaurant Table Tracker", lifespan=lifespan)
    # Read-only access from pages on this machine (the simulator window reads /tables to check the tracker).
    # Writes stay same-origin: only GET is allowed across origins, and only from localhost.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["GET"],
        allow_headers=[],
    )
    app.state.engine = engine
    app.state.db = db
    app.state.config = config
    app.state.clock = clock
    app.state.publish = publish
    app.state.lock = lock

    # ---------- ingest ----------

    @app.post("/detection", dependencies=[Depends(require_key)])
    async def post_detection(frame: DetectionFrame) -> dict:
        frame.timestamp = config.to_local(frame.timestamp)
        async with lock:
            clock.observe(frame.timestamp)
            events = engine.ingest(frame)
            queue.observe(frame.camera_id, [p.model_dump() for p in frame.persons], frame.timestamp)
            save_registry_if_changed()
            await publish(events)
        return {"accepted": True, "events": [e.to_dict() for e in events]}

    @app.get("/queue")
    async def get_queue() -> dict:
        return queue.snapshot(clock.now())

    @app.get("/staff")
    async def get_staff() -> dict:
        return {"names": list(config.waiter_names or []), "arucos": dict(config.waiter_arucos or {})}

    @app.get("/aruco/{marker_id}.png")
    async def aruco_png(marker_id: int):
        """Printable ArUco marker. Each waiter gets one; they pin it on their apron.
        The camera detects it automatically — no training, no phone tap needed."""
        try:
            import cv2
            import numpy as np
        except ImportError:
            raise HTTPException(500, "OpenCV not installed on the server")
        if marker_id < 0 or marker_id > 99:
            raise HTTPException(422, "marker id must be 0..99")
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        size = 400
        img = cv2.aruco.generateImageMarker(dic, marker_id, size)
        # Add a 40 px white border + the marker id as big text below
        canvas = np.full((size + 160, size + 80), 255, dtype=np.uint8)
        canvas[20:20 + size, 40:40 + size] = img
        cv2.putText(canvas, f"#{marker_id}", (size // 2 - 10, size + 120), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 0, 6)
        ok, buf = cv2.imencode(".png", canvas)
        if not ok:
            raise HTTPException(500, "could not encode marker")
        from fastapi.responses import Response
        return Response(content=buf.tobytes(), media_type="image/png",
                        headers={"Content-Disposition": f'inline; filename="aruco_{marker_id}.png"'})

    @app.post("/waiter/ack", dependencies=[Depends(require_key)])
    async def post_waiter_ack(ack: WaiterAck) -> dict:
        """A waiter tapped 'קיבלתי' on the /waiter page. Records a visit for stats."""
        async with lock:
            now = clock.now()
            events = engine.record_waiter_visit(ack.table_id, ack.waiter_id, now)
            save_registry_if_changed()
            await publish(events)
        return {"accepted": True, "events": [e.to_dict() for e in events]}

    @app.get("/zones")
    async def get_zones() -> dict:
        return queue.zones()

    @app.put("/zones", dependencies=[Depends(require_key)])
    async def put_zones(zones: dict) -> dict:
        """Set (or clear) the entrance-queue zones. zones = {camera_id: [x1, y1, x2, y2]} in 0..1.
        Pass an empty object to turn the feature off."""
        for cid, box in zones.items():
            if (not isinstance(box, (list, tuple)) or len(box) != 4
                    or not all(0.0 <= float(v) <= 1.0 for v in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise HTTPException(422, f"zone for {cid} must be [x1,y1,x2,y2] in 0..1 with x2>x1 and y2>y1")
        queue.set_zones({cid: [float(v) for v in box] for cid, box in zones.items()})
        try:
            import json
            zone_json = (config_path or DEFAULT_CONFIG_PATH).with_name("zones.json")
            zone_json.parent.mkdir(parents=True, exist_ok=True)
            zone_json.write_text(json.dumps(queue.zones(), indent=1))
        except Exception:
            pass
        return queue.zones()

    @app.post("/tick", dependencies=[Depends(require_key)])
    async def post_tick(at: Optional[datetime] = None) -> dict:
        """Advance engine time manually. Useful for tests and simulations."""
        async with lock:
            moment = config.to_local(at) if at else clock.now()
            if at:
                clock.observe(moment)
            events = engine.tick(moment)
            await publish(events)
        return {"events": [e.to_dict() for e in events]}

    # ---------- queries ----------

    @app.get("/tables")
    async def get_tables() -> list:
        return [s.model_dump(mode="json") for s in engine.all_states(clock.now())]

    @app.get("/tables/{table_id}")
    async def get_table(table_id: str) -> dict:
        state = engine.state_of(table_id, clock.now())
        if state is None:
            raise HTTPException(404, f"unknown table {table_id}")
        return state.model_dump(mode="json")

    @app.get("/tables/{table_id}/history")
    async def get_history(
        table_id: str,
        date: Optional[str] = None,
        limit: int = Query(500, ge=1, le=5000),
    ) -> list:
        return db.table_history(table_id, limit=limit, business_date=date)

    def layout_tables() -> list:
        """Every known table with a place on the map.

        Tables the CV never gave a position for are laid out on a grid so the
        dashboard still shows them. Positions set by hand or learned win.
        """
        placed = [t for t in registry.all() if t.position is not None]
        unplaced = sorted(
            (t for t in registry.all() if t.position is None),
            key=lambda t: _natural_key(t.table_id),
        )
        tables = [
            {"table_id": t.table_id, "x": t.position.x, "y": t.position.y, "seats": t.seats, "auto": False}
            for t in placed
        ]
        if unplaced:
            spacing = 3.0
            columns = max(1, math.ceil(math.sqrt(len(unplaced))))
            top = (max(t["y"] for t in tables) + spacing) if tables else 0.0
            for index, t in enumerate(unplaced):
                tables.append(
                    {
                        "table_id": t.table_id,
                        "x": (index % columns) * spacing,
                        "y": top + (index // columns) * spacing,
                        "seats": t.seats,
                        "auto": True,
                    }
                )
        return tables

    @app.get("/layout")
    async def get_layout() -> dict:
        tables = layout_tables()
        xs = [t["x"] for t in tables] or [0.0]
        ys = [t["y"] for t in tables] or [0.0]
        return {
            "tables": tables,
            "bounds": {"min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)},
        }

    @app.put("/layout", dependencies=[Depends(require_key)])
    async def put_layout(update: LayoutUpdate) -> dict:
        """Fix where each table sits on the map and how many seats it has."""
        async with lock:
            for item in update.tables:
                registry.set_layout(item.table_id, item.x, item.y, item.seats)
            engine.refresh_geometry()
            save_registry_if_changed()
        return {"tables": len(update.tables)}

    # ---------- manager edits and discovery ----------

    def known_table(table_id: str) -> None:
        if registry.get(table_id) is None:
            raise HTTPException(404, f"unknown table {table_id}")

    async def push_snapshot() -> None:
        now = clock.now()
        await hub.broadcast(
            {
                "kind": "update",
                "events": [],
                "tables": [s.model_dump(mode="json") for s in engine.all_states(now)],
                "cameras": [c.model_dump(mode="json") for c in engine.camera_health(now)],
            }
        )

    @app.patch("/tables/{table_id}", dependencies=[Depends(require_key)])
    async def edit_table(table_id: str, edit: TableEdit) -> dict:
        """Rename a table, set its seats, or move it on the map."""
        if (edit.x is None) != (edit.y is None):
            raise HTTPException(422, "x and y go together")
        async with lock:
            known_table(table_id)
            if edit.seats is not None or edit.x is not None:
                position = Position(x=edit.x, y=edit.y) if edit.x is not None else None
                registry.edit(table_id, edit.seats, position)
                engine.refresh_geometry()
            name = edit.name.strip() if edit.name else None
            if name and name != table_id:
                if registry.get(name) is not None:
                    raise HTTPException(409, f"a table called {name} already exists")
                engine.rename_table(table_id, name)
                db.rename_table_events(table_id, name)
                db.delete_registry_row(table_id)
                table_id = name
            save_registry_if_changed()
            await push_snapshot()
        return {"table_id": table_id}

    @app.post("/tables/{table_id}/merge", dependencies=[Depends(require_key)])
    async def merge_table(table_id: str, request: MergeRequest) -> dict:
        """table_id is the same physical table as request.into, seen by another camera.

        The history of the duplicate is dropped; the table kept keeps its own.
        """
        async with lock:
            known_table(table_id)
            known_table(request.into)
            if request.into == table_id:
                raise HTTPException(422, "cannot merge a table into itself")
            engine.merge_tables(table_id, request.into)
            db.delete_table_events(table_id)
            db.delete_registry_row(table_id)
            save_registry_if_changed()
            await push_snapshot()
        return {"table_id": request.into}

    @app.delete("/tables/{table_id}", dependencies=[Depends(require_key)])
    async def delete_table(table_id: str) -> dict:
        """This is not a table. It is forgotten and will not be detected again."""
        async with lock:
            known_table(table_id)
            engine.remove_table(table_id, ignore=True)
            db.delete_table_events(table_id)
            db.delete_registry_row(table_id)
            save_registry_if_changed()
            await push_snapshot()
        return {"deleted": table_id}

    @app.get("/discovery")
    async def get_discovery() -> dict:
        return {
            "slots": engine.discovery.describe(),
            "suggestions": engine.discovery.suggestions(),
        }

    @app.post("/discovery/reset", dependencies=[Depends(require_key)])
    async def reset_discovery() -> dict:
        """Forget every table and start finding them again."""
        async with lock:
            for table in list(registry.all()):
                engine.remove_table(table.table_id, ignore=False)
                db.delete_registry_row(table.table_id)
            engine.discovery.reset()
            save_registry_if_changed()
            await push_snapshot()
        return {"reset": True}

    @app.get("/health")
    async def get_health() -> dict:
        cameras = engine.camera_health(clock.now())
        return {
            "status": "ok" if all(c.online for c in cameras if c.last_seen) else "degraded",
            "cameras": [c.model_dump(mode="json") for c in cameras],
            "tables": len(registry.all()),
        }

    @app.get("/waiters")
    async def get_waiters(date: Optional[str] = None) -> list:
        business_date = date or config.business_date(clock.now()).isoformat()
        report = build_report(db, config, business_date, now=clock.now())
        return [w.model_dump(mode="json") for w in report.waiters]

    @app.get("/report/daily")
    async def get_daily_report(date: Optional[str] = None) -> DailyReport:
        business_date = date or config.business_date(clock.now()).isoformat()
        seats = {t.table_id: t.seats for t in registry.all()}
        return build_report(db, config, business_date, now=clock.now(), seats_by_table=seats)

    @app.get("/report/dates")
    async def get_report_dates() -> list:
        return db.business_dates()

    @app.get("/stats/dining")
    async def stats_dining() -> dict:
        """Learned dining duration, used by the dashboard to estimate wait time for a new party.
        Falls back to the typical 45 minutes until there is history."""
        durations = db.dining_durations_recent(limit=100)
        if not durations:
            return {"median_seconds": 2700, "p75_seconds": 3300, "samples": 0, "fallback": True}
        s = sorted(durations)
        median = s[len(s) // 2]
        p75 = s[min(len(s) - 1, int(len(s) * 0.75))]
        return {"median_seconds": round(median), "p75_seconds": round(p75), "samples": len(s), "fallback": False}

    # ---------- config ----------

    @app.get("/config")
    async def get_config() -> dict:
        from dataclasses import asdict

        return asdict(config)

    @app.post("/config", dependencies=[Depends(require_key)])
    async def post_config(update: ConfigUpdate) -> dict:
        from dataclasses import asdict

        config.update(**update.model_dump(exclude_none=True))
        engine.apply_config()
        config.save(config_path)
        return asdict(config)

    # ---------- live feed ----------

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            now = clock.now()
            await ws.send_json(
                {
                    "kind": "snapshot",
                    "tables": [s.model_dump(mode="json") for s in engine.all_states(now)],
                    "cameras": [c.model_dump(mode="json") for c in engine.camera_health(now)],
                    "config": {
                        "language": config.language,
                        "restaurant_name": config.restaurant_name,
                    },
                }
            )
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.disconnect(ws)

    # ---------- dashboard ----------

    @app.get("/")
    async def dashboard() -> FileResponse:
        page = STATIC_DIR / "dashboard.html"
        if not page.exists():
            raise HTTPException(404, "dashboard not built yet")
        return FileResponse(page)

    @app.get("/waiter")
    async def waiter_page() -> FileResponse:
        """One-page alerts board for a tablet at the pass or the waiter's phone."""
        page = STATIC_DIR / "waiter.html"
        if not page.exists():
            raise HTTPException(404, "waiter page not built yet")
        return FileResponse(page)

    @app.get("/report")
    async def report_page() -> FileResponse:
        """Daily summary the manager opens or forwards on WhatsApp."""
        page = STATIC_DIR / "report.html"
        if not page.exists():
            raise HTTPException(404, "report page not built yet")
        return FileResponse(page)

    return app
