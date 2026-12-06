"""The 30-table hall exists, temporary bits are marked, and the simulator exposes the helpers the dataset generator needs."""
import pathlib
import subprocess
import sys

import pytest

import patch_simulator

ROOT = pathlib.Path(__file__).resolve().parent.parent
SIM_CANDIDATES = [
    ROOT.parent / "sim" / "restaurant_sim.orig.html",
    ROOT.parent / "restaurant_sim_local" / "restaurant_sim.html",
]


def _sim():
    for p in SIM_CANDIDATES:
        if p.exists() and "SCN-BEGIN" not in p.read_text(encoding="utf-8"):
            return p
    return None


def test_hall30_block_is_in_patch():
    src = _sim()
    if src is None:
        pytest.skip("simulator file not available")
    out = patch_simulator.patch(src.read_text(encoding="utf-8"))
    assert "'hall30'" in out and "אולם גדול" in out
    # The hook exposes what the dataset generator and the live viewer need:
    assert "randomize" in out and "restoreLights" in out and "updateLighting" in out
    # The dropdown no longer shows a fixed table count:
    assert "${r.tables.length}" not in out
    # Temporary bits are both marked and labelled:
    assert "markTemp" in out and "class=\"tmp" in out and "זמני" in out


def test_in_app_page_marks_temporary_bits_and_trims_streaming():
    src = _sim()
    if src is None:
        pytest.skip("simulator file not available")
    from claude_app import build_artifact

    html = build_artifact.build(src.read_text(encoding="utf-8"))
    assert "tmpb" in html and "זמני" in html
    assert "exportDataset" not in html and "streamTick" not in html


def test_dataset_generator_cli_exists_and_help_runs():
    out = subprocess.run([sys.executable, str(ROOT / "camera_kit" / "make_sim_dataset.py"), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "hall30" in out.stdout.lower() or "30-table" in out.stdout.lower() or "30 שולחנות" in out.stdout
