#!/usr/bin/env python3
"""One command: the simulator, the tracker and the bridge between them, in one browser window.

  python3 start_with_simulator.py                       # simulator folder found automatically
  python3 start_with_simulator.py --sim-dir ~/Downloads/restaurant_sim_local
  python3 start_with_simulator.py --known-ids           # use the simulator's table ids instead of discovering tables

Left side: the simulator (3D restaurant, its cameras). Right side: the tracker's dashboard,
filling in on its own as the cameras report. Along the bottom, a check panel compares the tracker with the
simulator's own ground truth and says whether everything works. The simulator's "scenarios" tab has buttons
that create situations (seat a party, make waiters ignore a table, cut a camera ...).
Press Edit on the dashboard to rename or merge tables. Ctrl-C stops everything.
"""
import argparse
import atexit
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_sim_dir(given):
    candidates = [given] if given else [
        HERE.parent / "restaurant_sim_local",
        Path.home() / "Downloads" / "restaurant_sim_local",
        Path.cwd() / "restaurant_sim_local",
    ]
    for c in candidates:
        if c and (Path(c).expanduser() / "serve.py").exists():
            return Path(c).expanduser().resolve()
    sys.exit("Could not find the simulator folder (the one with serve.py). Pass --sim-dir.")


def wait_for(url, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=1)
            return True
        except Exception:
            time.sleep(0.4)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-dir", default=None)
    ap.add_argument("--sim-port", type=int, default=8080)
    ap.add_argument("--tracker-port", type=int, default=8000)
    ap.add_argument("--known-ids", action="store_true", help="skip table discovery: use the simulator's own table ids and positions")
    ap.add_argument("--keep", action="store_true", help="keep the tables and history from the last run")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    sim_dir = find_sim_dir(args.sim_dir)
    sim_url = f"http://localhost:{args.sim_port}"
    tracker_url = f"http://localhost:{args.tracker_port}"
    children = []
    atexit.register(lambda: [c.terminate() for c in children if c.poll() is None])

    # The page that puts both side by side lives next to the simulator so they share an origin.
    shutil.copy(HERE / "combined.html", sim_dir / "combined.html")

    # Add the "scenarios" tab to the simulator (a backup of the original is kept next to it).
    try:
        sim_file = sim_dir / "restaurant_sim.html"
        subprocess.run([sys.executable, str(HERE / "patch_simulator.py"), str(sim_file)], check=True)
    except subprocess.CalledProcessError:
        print("warning: could not add the scenarios tab to the simulator; it will run without it")

    data = HERE / "data"
    data.mkdir(exist_ok=True)
    if not args.keep:
        for f in ("simulator.db", "simulator.json"):
            (data / f).unlink(missing_ok=True)
    env = dict(os.environ, TRACKER_DB=str(data / "simulator.db"), TRACKER_CONFIG=str(data / "simulator.json"),
               TRACKER_PORT=str(args.tracker_port))

    print("starting the simulator server ...")
    children.append(subprocess.Popen([sys.executable, "serve.py", str(args.sim_port)], cwd=sim_dir))
    print("starting the tracker ...")
    children.append(subprocess.Popen([sys.executable, "run.py"], cwd=HERE, env=env))
    if not (wait_for(sim_url + "/api/ping") and wait_for(tracker_url + "/health")):
        sys.exit("the simulator or the tracker did not start")

    adapter = [sys.executable, "sim_adapter.py", "--sim", sim_url, "--tracker", tracker_url]
    adapter += ["--sim-html", str(sim_dir / "restaurant_sim.html")] if args.known_ids else ["--auto"]
    children.append(subprocess.Popen(adapter, cwd=HERE))

    page = f"{sim_url}/combined.html"
    print(f"\nopen {page}\n(the simulator starts streaming by itself; keep that tab visible)\n")
    if not args.no_browser:
        webbrowser.open(page)
    try:
        while all(c.poll() is None for c in children):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    print("stopping")


if __name__ == "__main__":
    main()
