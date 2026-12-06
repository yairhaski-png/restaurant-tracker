"""Pieces added for the simulator scenarios: the patcher, the monotonic stamps, the read-only CORS."""
import pathlib
import re
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import patch_simulator
import sim_adapter
from app.main import create_app

ROOT = pathlib.Path(__file__).resolve().parent.parent
SIM_COPIES = [
    ROOT.parent / "sim" / "restaurant_sim.orig.html",
    ROOT.parent / "restaurant_sim_local" / "restaurant_sim.html",
    pathlib.Path.home() / "Downloads" / "restaurant_sim_local" / "restaurant_sim.html",
]


def find_sim():
    for p in SIM_COPIES:
        if p.exists() and "SCN-BEGIN" not in p.read_text(encoding="utf-8"):
            return p
    return None


def test_patcher_applies_once_and_keeps_a_backup(tmp_path):
    src = find_sim()
    if src is None:
        pytest.skip("simulator file not available")
    target = tmp_path / "restaurant_sim.html"
    target.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    original = target.read_text(encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "patch_simulator.py"), str(target)], check=True)
    patched = target.read_text(encoding="utf-8")
    assert "SCN-BEGIN" in patched and 'id="p-scn"' in patched and 'data-t="scn"' in patched
    assert (tmp_path / "restaurant_sim.orig.html").read_text(encoding="utf-8") == original
    again = subprocess.run([sys.executable, str(ROOT / "patch_simulator.py"), str(target)], check=True, capture_output=True, text=True)
    assert "already patched" in again.stdout
    assert target.read_text(encoding="utf-8") == patched


def test_patcher_refuses_a_different_file():
    with pytest.raises(SystemExit):
        patch_simulator.patch("<html><body>not the simulator</body></html>")


def test_scenario_script_has_balanced_braces():
    js = (ROOT / "sim_scenarios.js").read_text(encoding="utf-8")
    code = re.sub(r"`(?:\\.|[^`\\])*`", "``", js)          # template literals hold their own braces
    code = re.sub(r"'(?:\\.|[^'\\])*'", "''", code)
    assert code.count("{") == code.count("}")
    assert code.count("(") == code.count(")")


def test_stamps_keep_moving_forward_when_the_simulator_restarts():
    m = sim_adapter.MonotonicStamps()
    a = m.fix("2026-12-04T11:30:00+02:00")
    b = m.fix("2026-12-04T15:00:00+02:00")
    c = m.fix("2026-12-04T11:30:05+02:00")          # page reloaded: the clock started again
    d = m.fix("2026-12-04T11:30:10+02:00")
    assert a < b < c < d
    assert (sim_adapter.datetime.fromisoformat(d) - sim_adapter.datetime.fromisoformat(c)).total_seconds() == pytest.approx(5)


def test_stamps_ignore_small_out_of_order_frames():
    m = sim_adapter.MonotonicStamps()
    m.fix("2026-12-04T11:30:10+02:00")
    late = m.fix("2026-12-04T11:30:05+02:00")          # two cameras can disagree by a moment
    assert late.startswith("2026-12-04T11:30:05")


def test_adapter_skips_cameras_the_simulator_cut():
    import random
    truth = {"frame_id": 1, "timestamp": "2026-12-04T11:30:00+02:00", "tables": [],
             "cameras": [{"camera_id": "cam1", "offline": True, "boxes": [{"cls": 0, "table_id": "T1", "cls_name": "table_empty", "xyxy": [10, 10, 100, 100]}]},
                         {"camera_id": "cam2", "boxes": [{"cls": 0, "table_id": "T1", "cls_name": "table_empty", "xyxy": [10, 10, 100, 100]}]}]}
    for auto in (True, False):
        frames = list(sim_adapter.frames_from_truth(dict(truth, tables=[{"table_id": "T1", "people_count": 0, "has_waiter": False}]),
                                                    random.Random(1), 0.0, auto=auto))
        assert [f["camera_id"] for f in frames] == ["cam2"]


def test_cors_allows_reads_from_localhost_only(tmp_path):
    app = create_app(db_path=str(tmp_path / "t.db"), config_path=tmp_path / "c.json", run_background=False)
    with TestClient(app) as client:
        ok = client.get("/health", headers={"Origin": "http://localhost:8080"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:8080"
        other = client.get("/health", headers={"Origin": "http://evil.example"})
        assert "access-control-allow-origin" not in other.headers
        pre = client.options("/tables/T1", headers={"Origin": "http://localhost:8080", "Access-Control-Request-Method": "DELETE"})
        assert pre.status_code == 400


def test_claude_app_page_builds_and_parses(tmp_path):
    src = find_sim()
    if src is None:
        pytest.skip("simulator file not available")
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_artifact", ROOT / "claude_app" / "build_artifact.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    html = mod.build(src.read_text(encoding="utf-8"))
    assert "APP-BEGIN" in html and 'id="vp"' in html and 'id="p-sys"' in html and "SCN-BEGIN" in html
    script = re.findall(r"<script>\n(.*?)</script>", html, re.S)[-1]
    out = tmp_path / "s.js"
    out.write_text(script, encoding="utf-8")
    node = subprocess.run(["which", "node"], capture_output=True, text=True).stdout.strip()
    if node:
        subprocess.run([node, "--check", str(out)], check=True)
