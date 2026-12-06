#!/usr/bin/env python3
"""Put the table tracker on a camera. One command, one camera.

  pip install -r requirements-camera.txt

  python camera_kit/run_camera.py --source rtsp://user:pass@192.168.1.20/stream1
  python camera_kit/run_camera.py --source 0                       # USB / laptop camera
  python camera_kit/run_camera.py --source video.mp4               # a recording
  python camera_kit/run_camera.py --source 0 --weights best.pt     # your trained restaurant model
  python camera_kit/run_camera.py --probe                          # which camera numbers work here

It starts the tracker (python run.py) by itself if none is running, runs the detector on the camera,
sends the boxes to the tracker, and serves a live page at http://localhost:8090 that draws every box
the detector found and how the system reads them. The tracker dashboard stays at http://localhost:8000.

Without --weights it uses the standard pretrained YOLO (yolo11n.pt, downloaded on first run) and a
heuristic for the table state. With your own model (classes table_empty, table_waiting_order, table_dining,
table_dirty, customer, staff) the model decides the state.
"""
from __future__ import annotations

import argparse
import atexit
import base64
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from camera_kit.pipeline import Pipeline  # noqa: E402

MATCH_IOU = 0.4


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def is_file(source: str) -> bool:
    return not source.isdigit() and "://" not in source


def resolve_source(source: str) -> str:
    """A youtube.com, youtu.be, twitch or a .mp4/.webm/.m3u8 URL goes through yt-dlp to the real stream URL."""
    if "youtube.com" in source or "youtu.be" in source or "twitch.tv" in source:
        try:
            import yt_dlp
        except ImportError:
            raise SystemExit("pip install yt-dlp  to run on youtube / twitch links")
        opts = {"quiet": True, "skip_download": True, "format": "best[ext=mp4][height<=720]/best[height<=720]/best"}
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(source, download=False)
        return info["url"]
    return source


def ensure_tracker(url: str, api_key: Optional[str]) -> Optional[subprocess.Popen]:
    """Start the tracker server when the URL is local and nothing answers there."""
    try:
        httpx.get(url + "/health", timeout=2.0).raise_for_status()
        return None
    except Exception:
        pass
    host = httpx.URL(url).host
    if host not in ("localhost", "127.0.0.1"):
        print(f"tracker at {url} is not answering (it is not local, so not starting one)")
        return None
    port = str(httpx.URL(url).port or 8000)
    env = dict(os.environ, TRACKER_PORT=port)
    if api_key:
        env["TRACKER_API_KEY"] = api_key
    proc = subprocess.Popen([sys.executable, str(ROOT / "run.py")], cwd=str(ROOT), env=env)
    atexit.register(proc.terminate)
    for _ in range(40):
        time.sleep(0.5)
        try:
            httpx.get(url + "/health", timeout=1.0).raise_for_status()
            print(f"started the tracker at {url}")
            return proc
        except Exception:
            continue
    print("the tracker did not start in time")
    return proc


def sync_confidence(client: httpx.Client, args, mode: str, owned: bool):
    """The tracker drops detections under its min_confidence (0.5). A standard YOLO is rarely that sure of a table."""
    try:
        current = client.get("/config").json()["min_confidence"]
    except Exception:
        return
    want = args.tracker_min_conf
    if want is None and mode == "coco" and owned:
        want = min(current, args.conf)
    if want is None:
        if mode == "coco" and current > args.conf:
            print(f"WARNING: the tracker ignores detections below {current}, and the standard YOLO is often less sure of a table. "
                  f"If no table shows up, add --tracker-min-conf {args.conf}")
        return
    if want != current:
        try:
            client.post("/config", json={"min_confidence": want}).raise_for_status()
            print(f"tracker min_confidence {current} -> {want}")
        except Exception as e:
            print("could not change the tracker's min_confidence:", e)


class LiveCapture:
    """Reads a live stream in its own thread and keeps only the newest frame, so a slow detector never
    falls behind an RTSP buffer. Reconnects when the stream drops."""

    def __init__(self, source):
        import cv2

        self.cv2, self.source = cv2, source
        self.frame, self.stamp, self.counter = None, 0.0, 0
        self.connected = False
        self.lock = threading.Lock()
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cap, wait = None, 1.0
        while not self.stop:
            if cap is None or not cap.isOpened():
                cap = self.cv2.VideoCapture(self.source)
                if not cap.isOpened():
                    self.connected = False
                    time.sleep(wait)
                    wait = min(wait * 2, 15.0)
                    continue
                wait = 1.0
            ok, image = cap.read()
            if not ok:
                self.connected = False
                cap.release()
                cap = None
                time.sleep(wait)
                continue
            self.connected = True
            with self.lock:
                self.frame, self.stamp, self.counter = image, time.time(), self.counter + 1

    def latest(self, after: int):
        with self.lock:
            if self.frame is None or self.counter == after:
                return None, after
            return self.frame.copy(), self.counter


class FileCapture:
    """A recording, analysed every 1/fps seconds of video time. Time in the tracker follows the video, so a
    one hour file is one hour for the tracker; --speed only decides how fast we get through it."""

    def __init__(self, path: str, fps: float, speed: float, loop: bool):
        import cv2

        self.cv2 = cv2
        self.path, self.step, self.speed, self.loop = path, 1.0 / fps, speed, loop
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.video_time = 0.0
        self.base = datetime.now().astimezone()
        self.started = time.time()
        self.connected = True

    def next(self):
        target = self.video_time
        self.cap.set(self.cv2.CAP_PROP_POS_MSEC, target * 1000)
        ok, image = self.cap.read()
        if not ok:
            if not self.loop:
                return None, None
            self.base += timedelta(seconds=self.video_time)
            self.video_time = 0.0
            self.started = time.time()
            self.cap.set(self.cv2.CAP_PROP_POS_MSEC, 0)
            ok, image = self.cap.read()
            if not ok:
                return None, None
        stamp = (self.base + timedelta(seconds=self.video_time)).isoformat()
        self.video_time += self.step
        if self.speed > 0:
            wait = self.started + self.video_time / self.speed - time.time()
            if wait > 0:
                time.sleep(wait)
        return image, stamp


class Shared:
    """What the web page reads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.snapshot = None
        self.jpeg_b64 = ""
        self.stats = {"detect_ms": 0.0, "fps": 0.0, "frames": 0, "posted": 0, "post_error": None, "camera_connected": False}
        self.tracker = {"ok": False, "slots": [], "tables": {}, "camera_online": None}


def poll_tracker(url: str, camera_id: str, shared: Shared, stop: threading.Event):
    client = httpx.Client(base_url=url, timeout=3.0)
    while not stop.is_set():
        view = {"ok": False, "slots": [], "tables": {}, "camera_online": None, "zone": None}
        try:
            disc = client.get("/discovery").json()
            tables = {t["table_id"]: t for t in client.get("/tables").json()}
            health = client.get("/health").json()
            cams = health.get("cameras") or []
            try:
                zones = client.get("/zones").json()
                view["zone"] = zones.get(camera_id)
            except Exception:
                pass
            online = next((c.get("online") for c in cams if c.get("camera_id") == camera_id), None)
            view = {"ok": True, "slots": [s for s in disc["slots"] if s["camera_id"] == camera_id],
                    "tables": tables, "camera_online": online}
        except Exception:
            pass
        with shared.lock:
            shared.tracker = view
        stop.wait(1.0)


def build_snapshot(shared: Shared) -> dict:
    with shared.lock:
        snap = shared.snapshot
        out = {"ready": snap is not None, "stats": dict(shared.stats), "tracker": {"ok": shared.tracker["ok"],
               "camera_online": shared.tracker["camera_online"]}}
        if snap is None:
            return out
        slots, tables = shared.tracker["slots"], shared.tracker["tables"]
        out.update({k: snap[k] for k in ("frame_id", "timestamp", "width", "height", "mode", "raw", "people")})
        out["image"] = shared.jpeg_b64
        rows = []
        for t in snap["tables"]:
            box = [t["xyxy"][0] / snap["width"], t["xyxy"][1] / snap["height"], t["xyxy"][2] / snap["width"], t["xyxy"][3] / snap["height"]]
            best, best_score = None, 0.0
            for s in slots:
                score = iou(s["box"], box)
                if score > best_score:
                    best, best_score = s, score
            row = dict(t)
            row["tracker"] = None
            if best is not None and best_score >= MATCH_IOU:
                state = tables.get(best.get("table_id")) if best.get("table_id") else None
                row["tracker"] = {
                    "slot": best["slot"], "sightings": best["sightings"], "table_id": best.get("table_id"),
                    "occupancy": state["occupancy"] if state else None,
                    "flags": state["flags"] if state else [],
                    "waiting_seconds": state["waiting_seconds"] if state else None,
                    "people_count": state["people_count"] if state else None,
                }
            rows.append(row)
        out["tables"] = rows
        return out


def make_app(shared: Shared):
    from fastapi import FastAPI
    from fastapi.responses import FileResponse

    app = FastAPI()
    page = Path(__file__).with_name("live.html")

    @app.get("/")
    def index():
        return FileResponse(page)

    @app.get("/snapshot")
    def snapshot():
        return build_snapshot(shared)

    return app


def encode(image, max_width: int = 960, quality: int = 70) -> str:
    import cv2

    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(image, (max_width, int(h * max_width / w)))
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def probe():
    import cv2

    found = False
    for i in range(6):
        cap = cv2.VideoCapture(i)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            print(f"camera {i}: works  ->  --source {i}")
            found = True
    if not found:
        print("no local camera answered on 0-5. For an IP camera use its rtsp:// address.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="rtsp://..., http://... stream, a video file, or a camera number")
    ap.add_argument("--weights", default="yolo11n.pt", help="your trained model, or leave for the standard YOLO")
    ap.add_argument("--camera-id", default="cam1")
    ap.add_argument("--tracker", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to analyse")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960, help="detector input size; bigger finds small tables better, slower")
    ap.add_argument("--device", default=None, help="cpu, cuda:0, mps ...")
    ap.add_argument("--aruco", action="store_true", help="scan every frame for ArUco markers and tag the waiter they belong to")
    ap.add_argument("--staff-guess", choices=["none", "standing"], default="none",
                    help="standard YOLO has no waiter class; 'standing' treats a tall, narrow person box as staff")
    ap.add_argument("--tracker-min-conf", type=float, default=None,
                    help="the tracker ignores detections below this confidence (default 0.5). The standard YOLO is often "
                         "only 0.25-0.4 sure about a table; when this run starts the tracker itself it is lowered to --conf")
    ap.add_argument("--port", type=int, default=8090, help="the live page")
    ap.add_argument("--no-send", action="store_true", help="only look, do not send to the tracker")
    ap.add_argument("--speed", type=float, default=1.0, help="video files: 1 = real time, 0 = as fast as possible")
    ap.add_argument("--loop", action="store_true", help="video files: start over at the end")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)

    if args.probe:
        return probe()
    if not args.source:
        ap.error("--source is required")

    from camera_kit.detector import YoloDetector

    print(f"loading {args.weights} ...")
    detector = YoloDetector(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device)
    print(f"model mode: {detector.mode}" + ("  (standard YOLO + heuristic for table state)" if detector.mode == "coco" else "  (your model decides the table state)"))
    run(args, detector)


def run(args, detector):
    aruco_to_name = {}
    if args.aruco and not args.no_send:
        try:
            r = httpx.get(args.tracker + "/staff", timeout=3.0).json()
            for name, mid in (r.get("arucos") or {}).items():
                aruco_to_name[int(mid)] = name
            if aruco_to_name:
                print(f"ArUco mapping loaded: {aruco_to_name}")
            else:
                print("ArUco on, but no mapping configured on the server yet")
        except Exception as e:
            print("Could not load ArUco mapping from tracker:", e)
    pipeline = Pipeline(detector, args.camera_id, args.staff_guess, aruco=args.aruco, aruco_to_name=aruco_to_name)
    shared = Shared()
    stop = threading.Event()

    client: Optional[httpx.Client] = None
    if not args.no_send:
        started = ensure_tracker(args.tracker, args.api_key)
        client = httpx.Client(base_url=args.tracker, timeout=5.0, headers={"X-API-Key": args.api_key} if args.api_key else {})
        sync_confidence(client, args, detector.mode, owned=started is not None)
        threading.Thread(target=poll_tracker, args=(args.tracker, args.camera_id, shared, stop), daemon=True).start()

    import uvicorn

    server = uvicorn.Server(uvicorn.Config(make_app(shared), host="0.0.0.0", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    print(f"live view:  http://localhost:{args.port}")
    if client:
        print(f"dashboard:  {args.tracker}")

    real = resolve_source(args.source) if not args.source.isdigit() else args.source
    source = int(real) if real.isdigit() else real
    live = FileCapture(real, args.fps, args.speed, args.loop) if is_file(real) else LiveCapture(source)
    frame_id, counter, last, rate = 0, 0, 0.0, []
    last_summary = None
    try:
        while True:
            if isinstance(live, FileCapture):
                image, stamp = live.next()
                if image is None:
                    print("end of video")
                    break
            else:
                image, counter = live.latest(counter)
                shared.stats["camera_connected"] = live.connected
                if image is None or time.time() - last < 1.0 / args.fps:
                    time.sleep(0.01)
                    continue
                stamp = datetime.now().astimezone().isoformat()
            last = time.time()
            frame_id += 1
            t0 = time.time()
            result = pipeline.process(image, frame_id, stamp)
            ms = (time.time() - t0) * 1000
            rate = [x for x in rate if last - x < 5.0] + [last]
            with shared.lock:
                shared.snapshot = result
                shared.jpeg_b64 = encode(image)
                shared.stats.update(detect_ms=round(ms, 1), fps=round(len(rate) / 5.0, 2), frames=frame_id,
                                    camera_connected=True)
            summary = [(t["kind"], t["customers"], t["staff"]) for t in result["tables"]]
            if summary != last_summary:
                last_summary = summary
                print(f"[{stamp[11:19]}] " + ("; ".join(f"table {i+1}: {k} people={c} staff={w}" for i, (k, c, w) in enumerate(summary)) or "no table in view"))
            if client is not None:
                # When a zone is configured for this camera, include all persons so the backend can count the queue.
                with shared.lock:
                    zone = shared.tracker.get("zone")
                if zone and result["mode"] == "custom":
                    result["frame"]["persons"] = [{"box": [p["xyxy"][0]/result["width"], p["xyxy"][1]/result["height"], p["xyxy"][2]/result["width"], p["xyxy"][3]/result["height"]], "role": p["role"]} for p in result["people"]]
                elif zone:  # coco mode
                    result["frame"]["persons"] = [{"box": [p["xyxy"][0]/result["width"], p["xyxy"][1]/result["height"], p["xyxy"][2]/result["width"], p["xyxy"][3]/result["height"]], "role": p["role"]} for p in result["people"]]
                try:
                    client.post("/detection", json=result["frame"]).raise_for_status()
                    with shared.lock:
                        shared.stats["posted"] += 1
                        shared.stats["post_error"] = None
                except Exception as e:
                    with shared.lock:
                        shared.stats["post_error"] = str(e)[:120]
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if isinstance(live, LiveCapture):
            live.stop = True
    if isinstance(live, FileCapture) and not args.loop:
        print("done; the live page stays up, Ctrl+C to quit")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
