"""Check a recreation's build and hand it over: work/NAME/delivery/ with the game, its report, pictures of the game
beside the footage, and a script that serves it.

    python -m recreate deliver NAME

Measured here on the build's files: the page exists, holds no footage, runs offline, loads without uncaught errors,
and (first and third person) answers keys and mouse. Where the task has a recording to replay (its recorded inputs,
the inputs read from gameplay footage, or a cinematic source's empty trace), the judge's replay is scored against
it too. The builder's own
record of its requirements is read from the run, counted as the pipeline counts it. The verdict is PASS only
when every check that applies passes. Exit status 0 on PASS, 2 otherwise.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from recreate.project import emit, folder, load, save

SCENE_FLOOR = 0.6       # replay against the recording; a blank page scores about 0.33 on the Lantern Quay, built games 0.80 to 0.94
CONTROL_FLOOR = 0.5     # how the picture answers each recorded input; a blank page scores 0
VIDEO = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")
NOT_GAME = {"node_modules", "verification", "candidate_screenshots", "reference_screenshots", "tools", ".git", ".runtime",
            ".gbb", "agent", "interactive"}
REMOTE = re.compile(r"""(?:from\s+|import\s*\(\s*|src\s*=\s*|href\s*=\s*|fetch\s*\(\s*|url\(\s*)["']?(https?:)?//""", re.I)
RESPONDS = ("mouse_look", "move_forward", "move_left", "move_right", "move_back", "gamepad_move", "gamepad_look")


def _own_files(game: Path) -> list[Path]:
    return [p for p in game.rglob("*") if p.is_file() and not ({"lib", "node_modules"} & set(p.relative_to(game).parts))]


def _load_page(game: Path, out: Path, moments=(1.0, 4.0, 8.0)) -> dict[str, Any]:
    """Open the page as a player would and keep what it says and shows."""
    from playwright.sync_api import sync_playwright

    from bench_builder.controls_probe import _serve
    from bench_builder.gl_backend import gl_backend_args

    out.mkdir(parents=True, exist_ok=True)
    server, port = _serve(game)
    errors, shots = [], []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--enable-webgl", "--ignore-gpu-blocklist", *gl_backend_args()])
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("pageerror", lambda error: errors.append(str(error)[:300]))
            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="load", timeout=60000)
            waited = 0.0
            for moment in moments:
                page.wait_for_timeout(int((moment - waited) * 1000)); waited = moment
                shot = out / f"game-{moment:04.1f}s.png"
                page.screenshot(path=str(shot)); shots.append(shot)
            browser.close()
    finally:
        server.terminate()              # controls_probe._serve runs http.server in its own process
        server.wait(timeout=10)
    return {"errors": errors, "shots": shots}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    name = argv[0]
    data = load(name)
    run = Path((data.get("build") or {}).get("run") or "")
    candidate = run / "candidate"
    if not candidate.is_dir():
        raise SystemExit(f"{name} has no build to deliver yet (status: {data.get('status')})")
    from bench_builder.runtime_adapter import webgame_runtime_root

    root = webgame_runtime_root(candidate) or candidate
    base = folder(name)
    delivery = base / "delivery"
    if delivery.exists():
        shutil.rmtree(delivery)
    game = delivery / "game"
    excluded = NOT_GAME | {"builder_checks.json"} if data.get("creation") else NOT_GAME
    shutil.copytree(root, game, ignore=lambda d, names: [n for n in names if n in excluded or Path(n).suffix.lower() in VIDEO])
    checks: list[dict[str, Any]] = []
    checks.append({"check": "the page exists", "value": (game / "index.html").is_file(), "pass": (game / "index.html").is_file(),
                   "why": "index.html is what a browser opens"})
    shown = [p.relative_to(game).as_posix() for p in _own_files(game) if p.suffix in (".html", ".js", ".mjs")
             and re.search(r"<video|\.mp4\b|\.webm\b", p.read_text(encoding="utf-8", errors="replace"))]
    footage = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in VIDEO and not (NOT_GAME & set(p.relative_to(root).parts))]
    checks.append({"check": "no footage in the game", "value": footage + shown, "pass": not footage and not shown,
                   "why": "the recording is the reference, not part of the game"})
    remote = [p.relative_to(game).as_posix() for p in _own_files(game) if p.suffix in (".html", ".js", ".mjs")
              and REMOTE.search(p.read_text(encoding="utf-8", errors="replace"))]
    checks.append({"check": "runs offline", "value": remote, "pass": not remote, "why": "everything it loads is in the folder"})
    size = sum(p.stat().st_size for p in game.rglob("*") if p.is_file()) / 1e6
    checks.append({"check": "size", "value": f"{size:.0f} MB", "pass": True, "why": "for information"})

    work = base / "delivery-check"
    shutil.rmtree(work, ignore_errors=True)
    loaded = _load_page(game, delivery / "pictures")
    checks.append({"check": "loads without uncaught errors", "value": loaded["errors"], "pass": not loaded["errors"],
                   "why": "an exception while the game starts and runs for eight seconds"})

    contract_path = candidate / "game_design.json"
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8")) if contract_path.is_file() else {}
    except ValueError:
        contract = {}
    from bench_builder.controls_probe import camera_mode, run_controls_probe

    mode, speed = camera_mode(contract)
    if mode:
        probe = run_controls_probe(game, work / "controls", mode=mode, walk_speed_mps=speed)
        verdicts = {c.get("id"): c.get("verdict") for c in probe.get("checks") or []}
        works = [k for k in RESPONDS if verdicts.get(k) == "pass"]
        checks.append({"check": "a person can play it (keys and mouse)", "value": works or probe.get("reason") or probe.get("status"),
                       "pass": bool(works), "why": f"clicked in, mouse moved, W/A/S/D held ({mode.replace('_', ' ')} camera)"})
    else:
        checks.append({"check": "a person can play it", "value": "not probed", "pass": True,
                       "why": "the hands-on probe covers first- and third-person cameras; play it yourself"})

    from bench_builder.replay_compare_tools import ReplayCompareService, recording_sessions

    sessions = recording_sessions(run)
    creation = data.get("creation")
    if creation:
        receipt = Path(creation["verification"]) if creation.get("verification") else None
        feedback = json.loads(receipt.read_text(encoding="utf-8")) if receipt and receipt.is_file() else {}
        report_file = receipt.parent / "replay_compare.json" if receipt else None
        comparison = json.loads(report_file.read_text(encoding="utf-8")) if report_file and report_file.is_file() else {}
        values = (comparison.get("scorecard") or {}).get("values") or {}
        from recreate.creation.agent import git

        revision = git(root, "rev-parse", "HEAD") if (root / ".git").is_dir() else None
        replay_errors = (comparison.get("page_errors") or {}).get("count", 0)
        checked = bool(revision and revision == feedback.get("game_commit") and feedback.get("passed")
                       and not git(root, "status", "--porcelain", "--", ".", ":(exclude)builder_checks.json")
                       and comparison.get("sheets") and not replay_errors)
        checks.append({"check": "verified traversal and native comparison",
                       "value": f"scene {values.get('scene')}, control {values.get('control')}", "pass": checked,
                       "why": "synthetic reference scores guide iteration; the accepted checkpoint, route and replay certify the build"})
        for sheet in comparison.get("sheets") or []:
            source = (root / sheet).resolve()
            if source.is_file() and source.is_relative_to(Path(run).resolve()):
                shutil.copy2(source, delivery / "pictures" / source.name)
    elif sessions:
        session = sessions[0]
        seconds = int(json.loads((session / "session_metadata.json").read_text())["timing"]["duration_seconds"])
        report = ReplayCompareService(run, root)._run(session, root, seconds, 1, work / "replay")
        values = (report.get("scorecard") or {}).get("values") or {}
        scene = values.get("scene")
        checks.append({"check": "looks like the recording (scene)", "value": scene, "floor": SCENE_FLOOR,
                       "pass": isinstance(scene, (int, float)) and scene >= SCENE_FLOOR, "why": f"the judge's replay of {session.name}"})
        if (session / "input.jsonl").read_text(encoding="utf-8").strip():
            control = values.get("control")
            checks.append({"check": "answers the inputs like the recording (control)", "value": control, "floor": CONTROL_FLOOR,
                           "pass": isinstance(control, (int, float)) and control >= CONTROL_FLOOR, "why": "how the picture moves for each recorded input"})
        for sheet in report.get("sheets") or []:
            source = work / "replay" / Path(sheet).name
            if source.is_file():
                shutil.copy2(source, delivery / "pictures" / source.name)

    if not creation:
        from recreate.building import progress as build_progress

        progress = build_progress(name) or {}
        reached = bool(progress.get("targetSatisfied") and progress.get("runtimeSatisfied"))
        runtime = ", ".join(f"{c.get('id')} {c.get('status')}" for c in progress.get("runtimeChecks") or [])
        checks.append({"check": "the build reached its target", "value": f"the builder's record: {progress.get('passed')}/{progress.get('total')} "
                       f"({progress.get('percentage')}%), target {progress.get('targetPercent')}%; runtime checks: {runtime or 'none'}",
                       "pass": reached, "why": "the requirements the builder checked and its runtime checks, as the pipeline counts them"})

    frames = sorted((Path(run) / "public-inputs").rglob("frame-*.png"))[:: max(1, len(sorted((Path(run) / 'public-inputs').rglob('frame-*.png'))) // 3 or 1)][:3]
    for frame in frames:
        shutil.copy2(frame, delivery / "pictures" / ("footage-" + frame.name))
    for script, text in (("play.sh", '#!/usr/bin/env sh\ncd "$(dirname "$0")" && echo "http://localhost:8830" && python3 -m http.server 8830 --directory game\n'),
                         ("play.ps1", 'Set-Location $PSScriptRoot\nWrite-Output "http://localhost:8830"\npython -m http.server 8830 --directory game\n')):
        (delivery / script).write_text(text, encoding="utf-8")

    verdict = all(c["pass"] for c in checks)
    lines = [f"# {data.get('title', name)}: {'PASS' if verdict else 'NOT YET'}", "",
             f"Recreated from {data['source']['value']} ({data['source'].get('start') or 0:g}-{data['source'].get('end'):g} s) "
             f"by the build pipeline: features {', '.join(data['build'].get('features') or [])}; analysis "
             f"{', '.join((data.get('analysis') or {}).get('features') or []) or 'default'}"
             + (", Wiki research" if (data.get("analysis") or {}).get("wiki") else "") + ".", "",
             "| check | value | needed | result | what it means |", "|---|---|---|---|---|"]
    for c in checks:
        value = c["value"] if not isinstance(c["value"], list) else ("; ".join(map(str, c["value"])) or "none")
        lines.append(f"| {c['check']} | {value} | {c.get('floor', '')} | {'pass' if c['pass'] else 'FAIL'} | {c['why']} |")
    lines += ["", "## Play it", "", "Serve the folder and open it in a browser that uses the graphics card (`play.ps1` on Windows, "
              "`play.sh` elsewhere), then go to http://localhost:8830 and click into the game.", "",
              "`pictures/` holds frames of the footage, screenshots of the game a few seconds in, and, where a recording was replayed, "
              "the recording beside the game at the same moments.", "",
              f"The build's own files and log: `{run}`."]
    (delivery / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    data.update(status="delivered" if verdict else "checks failed", verdict="PASS" if verdict else "NOT YET",
                delivered=time.strftime("%Y-%m-%d %H:%M:%S"))
    save(name, data)
    emit({"verdict": "PASS" if verdict else "NOT YET", "delivery": str(delivery),
          "checks": [{k: c[k] for k in ("check", "value", "pass")} for c in checks]})
    return 0 if verdict else 2
