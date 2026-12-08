"""Tests for thin `v2v` CLI subprocess wrapper emitting clean JSON and exit codes."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin" / "v2v"


def test_cli_help_doctor_and_workspace_init(tmp_path):
    help_proc = subprocess.run([str(BIN), "--help"], capture_output=True, text=True, check=True)
    assert "vision" in help_proc.stdout and "verify" in help_proc.stdout

    doc_proc = subprocess.run([str(BIN), "doctor"], capture_output=True, text=True, check=True)
    doc = json.loads(doc_proc.stdout)
    assert doc["runtime_threejs"] and doc["runtime_kit"]

    game = tmp_path / "cli_game"
    init_proc = subprocess.run(
        [str(BIN), "workspace", "init", "--out", str(game), "--engine", "threejs", "--pbr-cache", str(tmp_path / "no-pbr")],
        capture_output=True,
        text=True,
        check=True,
    )
    init_data = json.loads(init_proc.stdout)
    assert init_data["engine"] == "threejs"
    assert (game / "lib" / "three.module.js").is_file()
