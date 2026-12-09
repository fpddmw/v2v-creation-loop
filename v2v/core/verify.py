"""Core Verify Python API: deterministic headless browser replay, controls, look-fit, grade-match, and seam checks."""

from __future__ import annotations

import argparse
import base64
from fractions import Fraction
import hashlib
import json
from math import ceil, dist, isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont, ImageStat

from v2v.contracts import (
    CONTROL_KEYS,
    CreationRoutes,
    RouteStep,
    VerificationIssue,
    VerificationResult,
    atomic_write_json,
    sha256_file,
)
from v2v.internal import (
    controls_probe as _controls_probe,
    feel_track as _feel_track,
    grade_match as _grade_match,
    input_response as _input_response,
    look_fit as _look_fit,
    motion_track as _motion_track,
    replay_fidelity as _replay_fidelity,
    replay_repeat as _replay_repeat,
    spatial_compare as _spatial_compare,
)
from v2v.internal.browser import (
    copy_game_snapshot,
    launch_chromium,
    launch_url,
    new_isolated_context,
    replay_clock_hz,
    run_replay_session,
    serve_static,
)
from v2v.internal.ffmpeg import ensure_ffmpeg_on_path, ffmpeg_exe
from v2v.internal.gl_backend import GL_BACKEND_ENV, LEGACY_GL_BACKEND_ENV, searched_gpu
from v2v.internal.process import heavy_job, run_isolated
from v2v.internal.recording_media import session_video

MAX_SECONDS = 360
REPLAY_OVERHEAD_SECONDS = 240
REPLAY_SLOWDOWN_LIMIT = 4
ALIGNED_SLOWDOWN = 4
QUEUE_LIMIT_SECONDS = 3600
ROWS_PER_SHEET = 6
MOTION_FPS = 6.0
TILE = (640, 360)
SLOW_REPLAY = 0.9
CARD_NOISE = 0.02
_UNRELATED = 0.5
PLAY_CHANNELS = {"response": "response_check", "feedback": "feedback_check", "motion": "motion_check"}
CONTROL_PARTS = ("response", "feedback", "motion")
PROBE_NAME = _spatial_compare.PROBE_NAME


class VerifyError(ValueError):
    """Expected verification setup or runtime failure."""


def _replay_worker(job_path: Path) -> int:
    ensure_ffmpeg_on_path(job_path.parent)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    args = SimpleNamespace(
        project=Path(job["project"]),
        checkpoint=job.get("checkpoint"),
        trajectory=Path(job["trajectory"]),
        video=Path(job["video"]),
        screenshot=Path(job["screenshot"]),
        trace=Path(job["trace"]),
        diagnostics=Path(job["diagnostics"]),
        probe=Path(job["probe"]) if job.get("probe") else None,
        timeout_seconds=180,
        headless=not job.get("desktop_browser", False),
        cancel_requested=None,
        align_videos=bool(job.get("align_videos")),
        wait_until_loaded=bool(job.get("wait_until_loaded")),
        random_seed=job.get("random_seed"),
    )
    try:
        run_replay_session(args)
    except Exception as exc:  # noqa: BLE001
        print(f"{type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
        return 1
    return 0


def _duration(session: Path) -> float:
    metadata = json.loads((session / "session_metadata.json").read_text(encoding="utf-8"))
    for section in ("timing", "video"):
        value = (metadata.get(section) or {}).get("duration_seconds")
        if value:
            return float(value)
    return float(MAX_SECONDS)


def sliced_session(source: Path, destination: Path, start: float, end: float) -> Path:
    """Slice a GameGym session to [start, end] seconds shifted to t=0."""
    destination.mkdir(parents=True, exist_ok=True)
    length = end - start
    metadata = json.loads((source / "session_metadata.json").read_text(encoding="utf-8"))
    for section in ("timing", "video"):
        block = metadata.get(section)
        if isinstance(block, dict):
            for key in ("duration_seconds", "source_duration_seconds"):
                if key in block:
                    block[key] = max(0.0, min(float(block[key]) - start, length))
            if "frame_count" in block and block.get("frame_rate"):
                rate = float(Fraction(str(block["frame_rate"])))
                block["frame_count"] = int(min(block["frame_count"], round(block.get("duration_seconds", length) * rate)))
    start_ns, end_ns = int(round(start * 1e9)), int(round(end * 1e9))
    events = [json.loads(line) for line in (source / "input.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    events.sort(key=lambda event: (int(event.get("time_ns", 0)), int(event.get("seq", 0))))
    held: dict[Any, dict] = {}
    buttons: dict[Any, dict] = {}
    state: dict[Any, dict] = {}
    kept: list[dict] = []
    restored = False

    def restore() -> None:
        kept.extend({**event, "time_ns": 0} for event in state.values())
        kept.extend({**press, "time_ns": 0, "repeat": False} for press in held.values())
        kept.extend({**press, "time_ns": 0} for press in buttons.values())

    for event in events:
        moment = int(event.get("time_ns", 0))
        if moment > end_ns:
            break
        if moment >= start_ns and not restored:
            restore()
            restored = True
        if moment >= start_ns:
            kept.append({**event, "time_ns": moment - start_ns})
        kind = event.get("event")
        if kind == "key_press":
            held[event.get("code")] = event
        elif kind == "key_release":
            held.pop(event.get("code"), None)
        elif kind == "mouse_press":
            buttons[event.get("button", 0)] = event
        elif kind == "mouse_release":
            buttons.pop(event.get("button", 0), None)
        elif kind in ("pointer_lock", "focus") and moment < start_ns:
            state[kind] = event
    if not restored:
        restore()
    cut = end_ns - start_ns
    for press in held.values():
        kept.append({**press, "event": "key_release", "time_ns": cut, "repeat": False})
    for press in buttons.values():
        kept.append({**press, "event": "mouse_release", "time_ns": cut, "buttons": 0})
    for seq, event in enumerate(kept):
        event["seq"] = seq
    (destination / "input.jsonl").write_text("".join(json.dumps(e) + "\n" for e in kept), encoding="utf-8")
    atomic_write_json(destination / "session_metadata.json", metadata)
    return destination


def game_tree_sha256(game_dir: Path | str) -> str:
    """Deterministic SHA-256 over all game files (excluding git, verification, node_modules, caches)."""
    root = Path(game_dir).resolve(strict=True)
    tree = hashlib.sha256()
    ignore_parts = {".git", ".godot", "verification", "verification-snapshots", "node_modules", ".DS_Store", "__pycache__"}
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in ignore_parts for part in rel_parts) or path.suffix == ".pyc":
            continue
        files.append(path)
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    for path in files:
        rel = path.relative_to(root).as_posix()
        tree.update(rel.encode("utf-8") + b"\0")
        tree.update(sha256_file(path).encode("ascii") + b"\0")
    return tree.hexdigest()


def _snapshot_receipt(snapshot: Path, out: Path) -> dict[str, Any]:
    tree = hashlib.sha256()
    files = []
    for path in sorted(p for p in snapshot.rglob("*") if p.is_file()):
        rel = path.relative_to(snapshot).as_posix()
        digest = hashlib.sha256()
        size = 0
        tree.update(rel.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
                tree.update(chunk)
        tree.update(b"\0")
        files.append({"path": rel, "bytes": size, "sha256": digest.hexdigest()})
    identity = {
        "schema": "replay-snapshot.v1",
        "tree_sha256": tree.hexdigest(),
        "file_count": len(files),
        "total_bytes": sum(row["bytes"] for row in files),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "replay-snapshot.json"
    atomic_write_json(receipt, {**identity, "files": files})
    return {**identity, "receipt": str(receipt.resolve())}


def _video_offset(out: Path) -> float:
    stamps = out / "frame_timestamps.jsonl"
    if stamps.is_file():
        first = stamps.read_text(encoding="utf-8").splitlines()[:1]
        if first:
            return -float(json.loads(first[0]).get("time_ns", 0)) / 1e9
    return 0.0


def _candidate_video(out: Path) -> Path:
    return next((p for p in (out / "recording.webm", out / "candidate.webm") if p.is_file()), out / "recording.webm")


def _sample_times(start: float, end: float, every: int, horizon: float) -> list[float]:
    times = [float(t) for t in range(0, int(horizon) + 1, every) if start <= t < end or (t >= horizon and end >= horizon)]
    return [min(t, max(0.0, horizon - 0.5)) if t >= horizon else t for t in times]


def _replay_clock_info(timing: Mapping[str, Any]) -> dict[str, Any] | None:
    if timing.get("replay_timing_mode") != "logical_clock":
        return None
    hz, speed = timing.get("logical_clock_hz"), timing.get("replay_speed")
    return {
        "hz": hz,
        "speed": speed,
        "completed": bool(timing.get("logical_clock_completed")),
        "repeatable": True,
    }


def _input_timing(out: Path) -> dict[str, Any]:
    try:
        metadata = json.loads((out / "session_metadata.json").read_text(encoding="utf-8"))
        stats = metadata["replay"]["event_statistics"]
        result: dict[str, Any] = {"max_input_lateness_ms": round(float(stats["max_event_lateness_ns"]) / 1e6, 1)}
        clock = _replay_clock_info(metadata.get("timing") or {})
        if clock:
            result["replay_clock"] = clock
        if stats.get("worst_event_time_ns") is not None:
            result["worst_input_time_seconds"] = round(float(stats["worst_event_time_ns"]) / 1e9, 3)
        if "events_over_33ms" in stats:
            result["inputs_over_33ms"] = int(stats["events_over_33ms"])
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return {"max_input_lateness_ms": None}


def _grab_frame(video: Path, at_seconds: float, output: Path) -> Path | None:
    frame = _replay_fidelity.grab(video, at_seconds, TILE)
    if frame is None:
        return None
    Image.fromarray(frame).save(output, quality=90)
    return output


def _luma(path: Path | None) -> float | None:
    if path is None or not path.is_file():
        return None
    return round(ImageStat.Stat(Image.open(path).convert("L")).mean[0], 1)


def _strip_how_to_read(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_how_to_read(v) for k, v in obj.items() if k != "how_to_read"}
    if isinstance(obj, list):
        return [_strip_how_to_read(item) for item in obj]
    return obj


def _play_parts(checks: Mapping[str, Any]) -> dict[str, float]:
    parts: dict[str, float] = {}
    for name, key in PLAY_CHANNELS.items():
        check = checks.get(key) or {}
        score = check.get("score")
        if score is None and check.get("build_unmeasured") is True:
            parts[name] = 0.0
        elif isinstance(score, (int, float)):
            val = float(score)
            if name == "motion":
                val = (val - _UNRELATED) / (1.0 - _UNRELATED)
            parts[name] = round(max(0.0, min(1.0, val)), 3)
    return parts


def _compute_scorecard(report: Mapping[str, Any], previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
    parts = _play_parts(report)
    control = [parts[name] for name in CONTROL_PARTS if name in parts]
    placement = ((report.get("spatial") or {}).get("summary") or {}).get("placement_score")
    if isinstance(placement, (int, float)):
        parts["placement"] = round(float(placement), 3)
    values: dict[str, float] = {}
    look = (report.get("fidelity_metric") or {}).get("mean")
    if isinstance(look, (int, float)):
        values["scene"] = round(float(look), 3)
    if control:
        values["control"] = round(sum(control) / len(control), 3)
    card: dict[str, Any] = {"values": values, "parts": parts}
    if values:
        card["weakest"] = min(values, key=values.get)  # type: ignore[arg-type]
    if parts:
        card["weakest_part"] = min(parts, key=parts.get)  # type: ignore[arg-type]
    before = ((previous or {}).get("scorecard") or {}).get("values") or {}
    if before:
        card["since_last_replay"] = {
            name: round(value - before[name], 3)
            for name, value in values.items()
            if name in before and abs(value - before[name]) >= CARD_NOISE
        }
    return card


def _previous_report(out: Path, session_name: str, seconds: int) -> dict[str, Any] | None:
    for path in sorted(out.parent.glob("*/report.json"), reverse=True):
        if path.parent == out or path.parent.name >= out.name:
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if report.get("recording") == session_name and report.get("replayed_seconds") == seconds:
            return report
    return None


def _render_sheets(samples: list[dict[str, Any]], out: Path) -> list[Path]:
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    sheets: list[Path] = []
    for start in range(0, len(samples), ROWS_PER_SHEET):
        rows = samples[start : start + ROWS_PER_SHEET]
        sheet = Image.new("RGB", (TILE[0] * 2, TILE[1] * len(rows)), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for row_idx, sample in enumerate(rows):
            for col_idx, key in enumerate(("reference", "candidate")):
                x, y = col_idx * TILE[0], row_idx * TILE[1]
                if sample[key] is not None:
                    sheet.paste(Image.open(sample[key]).convert("RGB").resize(TILE), (x, y))
                label = f"{'REFERENCE' if col_idx == 0 else 'YOUR BUILD'}  t={sample['t']:.1f}s  brightness={sample[key + '_brightness']}"
                if col_idx == 1 and sample.get("fidelity_metric") is not None:
                    label += f"  fidelity={sample['fidelity_metric']:.2f}"
                draw.rectangle([x, y, x + max(420, draw.textlength(label, font=font) + 12), y + 28], fill=(0, 0, 0))
                draw.text((x + 6, y + 4), label, fill=(255, 220, 0), font=font)
        path = out / f"sheet-{start // ROWS_PER_SHEET + 1:02d}.jpg"
        sheet.save(path, quality=82)
        sheets.append(path)
    return sheets


def replay(
    game_dir: Path | str,
    session_dir: Path | str,
    out_dir: Path | str,
    *,
    checkpoint: str | None = None,
    seconds: int | None = None,
    every_seconds: int = 2,
    align_videos: bool = True,
    contract: Mapping[str, Any] | None = None,
    desktop_browser: bool = False,
) -> VerificationResult:
    """Replay a recorded input session on a fixed-step headless browser and compare against reference video."""
    game = Path(game_dir).resolve(strict=True)
    session = Path(session_dir).resolve(strict=True)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (game / "index.html").is_file():
        raise VerifyError(f"game_dir missing index.html: {game}")
    if not (session / "input.jsonl").is_file() or not (session / "session_metadata.json").is_file():
        raise VerifyError(f"session_dir must contain input.jsonl and session_metadata.json: {session}")

    dur = _duration(session)
    chosen_seconds = int(min(MAX_SECONDS, max(1, ceil(dur)))) if seconds is None else int(seconds)
    if not 1 <= chosen_seconds <= MAX_SECONDS:
        raise VerifyError(f"seconds must be between 1 and {MAX_SECONDS}")
    if not 1 <= int(every_seconds) <= 120:
        raise VerifyError("every_seconds must be between 1 and 120")

    ref_video = session_video(session)
    ckpt_obj = {"id": checkpoint} if checkpoint else None
    try:
        session_meta = json.loads((session / "session_metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        session_meta = {}

    slowdown = ALIGNED_SLOWDOWN if align_videos else (REPLAY_SLOWDOWN_LIMIT if replay_clock_hz() else 1)
    limit = chosen_seconds * slowdown + REPLAY_OVERHEAD_SECONDS
    started = time.monotonic()

    with heavy_job(f"v2v replay {game.name}", max_wait_seconds=QUEUE_LIMIT_SECONDS) as slot:
        for again in (False, True):
            with tempfile.TemporaryDirectory(prefix="v2v-replay-") as tmp:
                tmp_path = Path(tmp)
                sliced = sliced_session(session, tmp_path / "session", 0.0, float(chosen_seconds))
                snapshot = tmp_path / "snapshot"
                copy_game_snapshot(game, snapshot)
                snapshot_identity = _snapshot_receipt(snapshot, out)
                job_path = tmp_path / "replay-job.json"
                job = {
                    "project": str(snapshot),
                    "checkpoint": ckpt_obj,
                    "trajectory": str(sliced),
                    "video": str(out / "recording.webm"),
                    "screenshot": str(out / "candidate-last.png"),
                    "trace": str(tmp_path / "trace.zip"),
                    "diagnostics": str(out / "replay.diagnostics.json"),
                    "probe": str(out / PROBE_NAME),
                    "align_videos": align_videos,
                    "random_seed": 1,
                    "desktop_browser": desktop_browser,
                }
                job_path.write_text(json.dumps(job), encoding="utf-8")
                run_isolated([sys.executable, "-m", "v2v.core.verify", "--replay-worker", str(job_path)], limit)
            timing = _input_timing(out)
            if again or float((timing.get("replay_clock") or {}).get("speed") or 1.0) >= SLOW_REPLAY:
                break

    offset = _video_offset(out)
    cand_video = _candidate_video(out)
    dropouts = _replay_fidelity.scene_dropouts(ref_video, cand_video, offset, chosen_seconds)
    times = _sample_times(0.0, float(chosen_seconds), int(every_seconds), float(chosen_seconds))
    samples = []
    for idx, t in enumerate(times):
        ref_img = _grab_frame(ref_video, t, out / f"ref-{idx:02d}.jpg")
        cand_img = _grab_frame(cand_video, t + offset, out / f"cand-{idx:02d}.jpg")
        samples.append(
            {
                "t": t,
                "reference": ref_img,
                "candidate": cand_img,
                "reference_brightness": _luma(ref_img),
                "candidate_brightness": _luma(cand_img),
            }
        )

    scorer = _replay_fidelity.reference_scorer(ref_video, session, min(float(MAX_SECONDS), dur))
    for sample in samples:
        if sample["reference"] is not None and sample["candidate"] is not None:
            res = scorer.compare(sample["reference"], sample["candidate"])
            sample["fidelity_metric"] = round(res["score"], 3)
            sample["fidelity_components"] = {name: round(res[name], 3) for name in _replay_fidelity.COMPONENTS}
    fidelity = _strip_how_to_read(
        _replay_fidelity.summarize(scorer, samples, [{"id": "full-clip", "fidelity_window": [0.0, float(chosen_seconds)]}])
    )
    sheets = _render_sheets(samples, out)

    min_motion_bins = 3 if ((session_meta.get("source") or {}).get("creation_origin") and chosen_seconds < 6) else None
    channels: dict[str, Any] = {}
    try:
        build_mt = _motion_track.measure_motion(cand_video, start=max(0.0, offset), end=offset + chosen_seconds, fps=MOTION_FPS)
        src_mt = _motion_track.measure_motion(ref_video, start=0.0, end=float(chosen_seconds), fps=MOTION_FPS)
        kwargs = {"min_bins": min_motion_bins} if min_motion_bins is not None else {}
        channels["motion_check"] = _motion_track.compare_motion(src_mt, build_mt, offset=-max(0.0, offset), **kwargs)
        channels["response_check"] = _input_response.compare(session, src_mt, build_mt, max(0.0, offset), float(chosen_seconds))
    except Exception as exc:  # noqa: BLE001
        channels["motion_check"] = {"score": None, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    try:
        channels["feedback_check"] = _feel_track.compare_feedback(
            ref_video, cand_video, session / "input.jsonl", offset, float(chosen_seconds)
        )
    except Exception as exc:  # noqa: BLE001
        channels["feedback_check"] = {"score": None, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    channels = _strip_how_to_read(channels)

    spatial = _spatial_compare.compare_run(contract or {}, out / PROBE_NAME if (out / PROBE_NAME).is_file() else None)
    diag_path = out / "replay.diagnostics.json"
    diagnostics = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {"count": 0, "entries": []}
    diag_errors = [
        e for e in diagnostics.get("entries") or []
        if e.get("kind") in ("page_error", "console_error", "request_failed", "request_blocked")
        and not (
            e.get("kind") == "console_error"
            and "404" in str(e.get("message") or "")
            and str(e.get("url") or "").endswith(("/look.json", "/favicon.ico"))
        )
    ]

    sample_rows = [
        {
            "t": s["t"],
            "reference_brightness": s["reference_brightness"],
            "candidate_brightness": s["candidate_brightness"],
            **({"fidelity_metric": s["fidelity_metric"], "fidelity_components": s["fidelity_components"]} if s.get("fidelity_metric") is not None else {}),
        }
        for s in samples
    ]
    report: dict[str, Any] = {
        "recording": session.name,
        "reference_video": str(ref_video),
        "checkpoint": checkpoint,
        "replayed_seconds": chosen_seconds,
        "candidate_snapshot": snapshot_identity,
        "wall_seconds": round(time.monotonic() - started, 1),
        "video_offset_seconds": offset,
        "queued_seconds": slot.waited_seconds,
        **timing,
        "scene_frame_check": dropouts,
        "sheets": [str(p) for p in sheets],
        "candidate_video": str(cand_video),
        "samples": sample_rows,
        "fidelity_metric": fidelity,
        "page_errors": {"count": len(diag_errors), "entries": diag_errors},
        "probe_log": str(out / PROBE_NAME) if (out / PROBE_NAME).is_file() else None,
        "spatial": spatial,
        **channels,
        "receipt": {
            "game_tree_sha256": game_tree_sha256(game),
            "checkpoint": checkpoint,
            "session_input_sha256": sha256_file(session / "input.jsonl"),
        },
    }
    report["scorecard"] = _compute_scorecard(report, _previous_report(out, session.name, chosen_seconds))
    atomic_write_json(out / "report.json", report)

    issues: list[VerificationIssue] = []
    if diag_errors:
        issues.append(VerificationIssue(code="browser_errors", message=f"{len(diag_errors)} browser/runtime error(s)", evidence=str(diag_path)))
    if not sheets or not cand_video.is_file():
        issues.append(VerificationIssue(code="missing_replay_outputs", message="Replay failed to produce video or comparison sheets"))
    passed = not issues and bool(report.get("scorecard"))
    vals = report["scorecard"].get("values") or {}
    res_obj = VerificationResult(
        kind="replay",
        passed=passed,
        summary=f"scene={vals.get('scene')} control={vals.get('control')} sheets={len(sheets)} errors={len(diag_errors)}",
        metrics={"scene": vals.get("scene"), "control": vals.get("control"), "replayed_seconds": chosen_seconds},
        artifacts={"report": str(out / "report.json"), "video": str(cand_video), "first_sheet": str(sheets[0]) if sheets else ""},
        issues=issues,
        raw=report,
    )
    res_obj.save(out / "verification.json")
    return res_obj


def controls(
    game_dir: Path | str,
    out_dir: Path | str,
    *,
    mode: str = "first_person",
    walk_speed_mps: float | None = None,
    checkpoint: str | None = None,
    feel: Mapping[str, Any] | None = None,
    include_gamepad: bool = False,
) -> VerificationResult:
    """Run scripted hands-on mouse+WASD verification in headless Chromium."""
    game = Path(game_dir).resolve(strict=True)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    probe = _controls_probe.run_controls_probe(
        game, out, mode=mode, walk_speed_mps=walk_speed_mps, checkpoint=checkpoint, include_gamepad=include_gamepad
    )
    if feel:
        probe = _feel_track.look_against_source(probe, feel)
    status = probe.get("status")
    failed_count = int(probe.get("failed") or 0)
    passed = status == "measured" and failed_count == 0
    probe = dict(probe)
    probe["receipt"] = {
        "game_tree_sha256": game_tree_sha256(game),
        "checkpoint": checkpoint,
        "mode": mode,
    }
    issues = [
        VerificationIssue(code=str(c.get("id") or "control_check"), message=str(c.get("note") or c))
        for c in probe.get("checks") or []
        if c.get("verdict") == "fail"
    ]
    if not passed and not issues:
        issues.append(VerificationIssue(code="controls_status", message=str(probe.get("reason") or f"status={status}")))
    result = VerificationResult(
        kind="controls",
        passed=passed,
        summary=f"status={status} passed={probe.get('passed', 0)} failed={failed_count}",
        metrics={"passed": int(probe.get("passed") or 0), "failed": failed_count, **(probe.get("feel") or {})},
        artifacts={"probe_json": str(out / _controls_probe.RESULT_NAME)},
        issues=issues,
        raw=probe,
    )
    result.save(out / "verification.json")
    return result


def _resolve_replay_inputs(replay_dir: Path | str, ref_video: Path | str | None) -> tuple[Path, Path]:
    rdir = Path(replay_dir).resolve(strict=True)
    report_path = rdir / "report.json"
    if not report_path.is_file():
        raise VerifyError(f"Missing replay report.json in {rdir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    video = Path(ref_video or report.get("reference_video") or "").resolve(strict=True)
    return rdir, video


def look_fit(
    game_dir: Path | str,
    replay_dir: Path | str,
    out_dir: Path | str,
    *,
    ref_video: Path | str | None = None,
    times: Sequence[float] | None = None,
    hud_margin: float = 0.12,
    query: str = "",
) -> VerificationResult:
    """Fit `createLook()` parameters (`look.json`) to reference frames at recorded replay camera poses."""
    game = Path(game_dir).resolve(strict=True)
    rdir, video = _resolve_replay_inputs(replay_dir, ref_video)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    samples = _spatial_compare.load_probe_log(rdir / PROBE_NAME)
    if not samples:
        raise VerifyError(f"Replay has no scene probe log ({PROBE_NAME}); install installSceneProbe first")
    seconds = json.loads((rdir / "report.json").read_text(encoding="utf-8")).get("replayed_seconds")
    wanted = [float(t) for t in times] if times else _look_fit.spread_times(samples, end=seconds)
    shots = []
    for idx, shot in enumerate(_look_fit.shots_from_probe(samples, wanted)):
        ref_frame = _grab_frame(video, shot["t"], out / f"reference-{idx:02d}.jpg")
        if ref_frame is not None:
            shots.append({**shot, "reference": ref_frame})
    if not shots:
        raise VerifyError("No requested look_fit timestamp had both a camera probe sample and reference frame")

    with heavy_job(f"v2v look_fit {game.name}", max_wait_seconds=QUEUE_LIMIT_SECONDS), tempfile.TemporaryDirectory(
        prefix="v2v-look-fit-"
    ) as tmp:
        snapshot = copy_game_snapshot(game, Path(tmp) / "snapshot")
        report = _look_fit.fit_look(snapshot, shots, out, query=query, margin=float(hud_margin))

    target_look = game / _look_fit.LOOK_FILE
    if target_look.is_file() and not target_look.is_symlink():
        shutil.copy2(target_look, out / "look-before.json")
    if not target_look.is_symlink():
        shutil.copy2(out / _look_fit.LOOK_FILE, target_look)

    result = VerificationResult(
        kind="look_fit",
        passed=True,
        summary=f"before={report.get('before')} after={report.get('after')} shots={len(shots)}",
        metrics={"before": report.get("before"), "after": report.get("after"), "seconds": report.get("seconds")},
        artifacts={"look": str(target_look), "sheet": str(report.get("sheet") or ""), "report": str(out / "report.json")},
        raw=report,
    )
    result.save(out / "verification.json")
    return result


def grade_match(
    game_dir: Path | str,
    replay_dir: Path | str,
    out_dir: Path | str,
    *,
    ref_video: Path | str | None = None,
    windows: list[list[float]] | None = None,
    every_seconds: float = 2.0,
    hud_margin: float = 0.15,
) -> VerificationResult:
    """Fit colour grade / 17^3 LUT from a replay output against the reference video."""
    game = Path(game_dir).resolve(strict=True)
    rdir, video = _resolve_replay_inputs(replay_dir, ref_video)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = _grade_match.grade_match(
        rdir, video, out, windows=windows, every_seconds=every_seconds, hud_margin=hud_margin, display_root=game
    )
    result = VerificationResult(
        kind="grade_match",
        passed=True,
        summary=f"grade_match complete ({out})",
        artifacts={"report": str(out / "report.json")},
        raw=report,
    )
    result.save(out / "verification.json")
    return result


def _check_historical_landmarks(expected_objects: Sequence[str] | None, visible_objects: set[str], checkpoint_id: str) -> None:
    expected = set(expected_objects or ())
    if not expected:
        return
    retained = expected & visible_objects
    needed = max(1, ceil(len(expected) / 2))
    if len(retained) < needed:
        raise VerifyError(
            f"Checkpoint {checkpoint_id} retained {len(retained)}/{len(expected)} tagged landmarks "
            f"(need at least {needed}; missing {sorted(expected - visible_objects)})"
        )


def _camera(page: Any) -> dict[str, Any]:
    probe = page.evaluate("window.__gbbSceneProbe?.()")
    camera = (probe or {}).get("camera") or {}
    position = camera.get("position") or []
    if len(position) != 3 or not all(isinstance(v, (int, float)) and isfinite(v) for v in position):
        raise VerifyError("Use installSceneProbe() to report the real player camera")
    return camera


def _navigate(
    page: Any,
    url: str,
    checkpoint: Mapping[str, Any] | None = None,
    *,
    errors: Sequence[str] | None = None,
) -> dict[str, Any]:
    page.goto(launch_url(url, checkpoint), wait_until="load", timeout=30000)
    if errors:
        raise VerifyError("Browser runtime errors on load: " + "; ".join(errors[:5]))
    page.wait_for_function("!!window.__gbbSceneProbe?.()?.camera", timeout=10000)
    page.locator("canvas:visible").first.wait_for(timeout=10000)
    return _camera(page)


def _mean_abs_image_diff(path_a: Path, path_b: Path) -> float:
    import numpy as np

    with Image.open(path_a) as img_a, Image.open(path_b) as img_b:
        arr_a = np.asarray(img_a.convert("RGB"), dtype=np.float32)
        arr_b = np.asarray(img_b.convert("RGB"), dtype=np.float32)
    if arr_a.shape != arr_b.shape:
        with Image.open(path_b) as img_b:
            arr_b = np.asarray(img_b.convert("RGB").resize((arr_a.shape[1], arr_a.shape[0])), dtype=np.float32)
    return float(np.mean(np.abs(arr_a - arr_b)))


def _capture_frontier_views(page: Any, out: Path, center_pos: Sequence[float]) -> tuple[Path, list[str]]:
    overhead = page.evaluate("(centre) => window.__gbbTopDown?.({centre, size_m: 30, pixels: 512})", list(center_pos))
    if not overhead or not overhead.startswith("data:image/png;base64,"):
        raise VerifyError("Use installTopDownProbe() to capture frontier_topdown.png")
    topdown_path = out / "frontier_topdown.png"
    topdown_path.write_bytes(base64.b64decode(overhead.split(",", 1)[1], validate=True))
    views = [str(topdown_path)]
    for label, dx in (("left", -180), ("right", 360)):
        page.evaluate("(dx) => window.__gbbMouseMove(dx, 0)", dx)
        page.evaluate("() => new Promise(requestAnimationFrame)")
        vpath = out / f"frontier_{label}.png"
        page.screenshot(path=vpath)
        views.append(str(vpath))
    page.evaluate("window.__gbbMouseMove(-180, 0)")
    page.evaluate("() => new Promise(requestAnimationFrame)")
    return topdown_path, views


def _walk(page: Any, leg: list[dict[str, Any]], *, max_steps: int = 20) -> dict[str, Any]:
    if not isinstance(leg, list) or not 1 <= len(leg) <= max_steps:
        raise VerifyError(f"Each seam leg needs 1 to {max_steps} steps")
    for action in leg:
        keys = action["keys"]
        ms = action["ms"]
        dx, dy = action["dx"], action["dy"]
        if not isinstance(keys, list) or not set(keys) <= CONTROL_KEYS:
            raise VerifyError("Invalid control key in seam route")
        if type(ms) is not int or not 20 <= ms <= 2500:
            raise VerifyError("Seam steps must specify ms in 20..2500")
        if not all(type(v) is int and abs(v) <= 2000 for v in (dx, dy)):
            raise VerifyError("Seam look deltas must be integers in -2000..2000")
        for key in dict.fromkeys(keys):
            page.keyboard.down(key)
        try:
            if dx or dy:
                page.evaluate("([dx, dy]) => window.__gbbMouseMove(dx, dy)", [dx, dy])
            page.wait_for_timeout(ms)
        finally:
            for key in dict.fromkeys(keys):
                page.keyboard.up(key)
    return _camera(page)


def seam(
    game_dir: Path | str,
    checkpoint: Mapping[str, Any] | str,
    *,
    routes_path: Path | str | None = None,
    historical: Sequence[Mapping[str, Any]] = (),
    historical_routes: Sequence[list[dict[str, Any]]] = (),
    out_dir: Path | str,
    require_interaction: bool = False,
    required_interaction_key: str = "KeyE",
) -> VerificationResult:
    """Verify historical checkpoints, outbound/return_path seam traversal, tagged landmarks, optional interaction gate, and spawn walk."""
    from playwright.sync_api import sync_playwright

    game = Path(game_dir).resolve(strict=True)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = {"id": checkpoint} if isinstance(checkpoint, str) else dict(checkpoint)
    routes_file = Path(routes_path).resolve(strict=True) if routes_path else (game / "creation_routes.json")
    raw_route = json.loads(routes_file.read_text(encoding="utf-8"))
    parsed_routes = CreationRoutes.from_dict(raw_route)  # contract schema validation
    if require_interaction and parsed_routes.interaction is None:
        raise VerifyError("Round requires an 'interaction' check in creation_routes.json")

    reports: list[dict[str, Any]] = []
    errors: list[str] = []
    continuous_walk = None
    interaction_report: dict[str, Any] | None = None

    with serve_static(game) as url, sync_playwright() as playwright:
        browser = launch_chromium(playwright, headless=True)
        context = new_isolated_context(browser, viewport={"width": 640, "height": 352}, device_scale_factor=1)
        try:
            context.add_init_script(_controls_probe.POINTER_LOCK_SCRIPT)
            origin = urlsplit(url).netloc
            context.route("**/*", lambda route: route.continue_() if urlsplit(route.request.url).netloc == origin else route.abort())
            page = context.new_page()
            page.on("pageerror", lambda err: errors.append(str(err)))

            spawn = _navigate(page, url, errors=errors)
            reports.append({"checkpoint": "spawn", "camera": spawn})
            for entrance in [*historical, ckpt]:
                actual = _navigate(page, url, entrance, errors=errors)
                expected = entrance.get("pose")
                if expected and (
                    dist(actual["position"], expected["position"]) > 0.5
                    or abs((actual["yaw_deg"] - expected["yaw_deg"] + 180) % 360 - 180) > 10
                ):
                    raise VerifyError(f"Checkpoint {entrance['id']} did not restore accepted pose")
                probed = page.evaluate("window.__gbbSceneProbe()?.objects || []")
                objects = {obj.get("instance_id") or obj["type_id"] for obj in probed}
                _check_historical_landmarks(entrance.get("objects"), objects, entrance["id"])
                reports.append({"checkpoint": entrance["id"], "camera": actual, "objects": sorted(objects)})

            page.locator("canvas:visible").first.click()
            start = _camera(page)
            before = page.screenshot()
            frontier = _walk(page, raw_route["outbound"])
            outbound_dist = dist(start["position"], frontier["position"])
            if outbound_dist < 1.0:
                raise VerifyError("Seam outbound route moved less than 1.0 m")
            anchor_path = out / "next_anchor.png"
            after = page.screenshot(path=anchor_path)
            if before == after:
                raise VerifyError("Rendered view did not change along outbound seam")
            shot = page.evaluate("window.__gbbSceneProbe()")
            frontier_objects = [obj for obj in (shot or {}).get("objects", []) if obj.get("visible", True)]
            if not frontier_objects:
                raise VerifyError("Outbound frontier shows no visible tagObject landmark for next-round seam")

            topdown_path, views = _capture_frontier_views(page, out, frontier["position"])

            returned = _walk(page, raw_route["return_path"])
            return_dist = dist(start["position"], returned["position"])
            if return_dist > 2.0:
                raise VerifyError(f"Return route stopped {return_dist:.2f} m from start (limit 2.0 m)")

            if historical:
                continuous_spawn = _navigate(page, url, errors=errors)
                page.locator("canvas:visible").first.click()
                continuous_leg = raw_route.get("from_spawn") or (
                    [cmd for leg in historical_routes for cmd in leg] + raw_route["outbound"]
                )
                continuous_end = _walk(page, continuous_leg, max_steps=80)
                goal_distance = dist(continuous_spawn["position"], frontier["position"])
                end_distance = dist(continuous_end["position"], frontier["position"])
                if dist(continuous_spawn["position"], continuous_end["position"]) < 1.5 or end_distance > max(3.5, 0.25 * goal_distance):
                    raise VerifyError(f"Continuous walk from spawn ended {end_distance:.2f} m from frontier")
                continuous_walk = {
                    "start": continuous_spawn,
                    "end": continuous_end,
                    "target_frontier": frontier["position"],
                    "distance_to_frontier_m": round(end_distance, 3),
                }

            if parsed_routes.interaction is not None:
                inter = parsed_routes.interaction
                inter_raw = raw_route["interaction"]
                req_key = required_interaction_key if require_interaction else inter.required_key
                trigger_keys = {k for step in inter_raw["trigger"] for k in step.get("keys") or []}
                if req_key not in trigger_keys:
                    raise VerifyError(f"Interaction {inter.id} trigger must press {req_key}")

                _navigate(page, url, ckpt, errors=errors)
                page.locator("canvas:visible").first.click()
                gate_pose = _walk(page, raw_route["outbound"])
                before_int_path = out / "interaction_before.png"
                page.screenshot(path=before_int_path)

                blocked_advance_m: float | None = None
                if inter.blocked_probe is not None:
                    blocked_end = _walk(page, inter_raw["blocked_probe"], max_steps=10)
                    blocked_advance_m = dist(gate_pose["position"], blocked_end["position"])
                    if blocked_advance_m >= 0.85:
                        raise VerifyError(
                            f"Interaction {inter.id} did not block passage before {req_key} (moved {blocked_advance_m:.2f} m)"
                        )
                    _navigate(page, url, ckpt, errors=errors)
                    page.locator("canvas:visible").first.click()
                    gate_pose = _walk(page, raw_route["outbound"])

                _walk(page, inter_raw["trigger"], max_steps=10)
                if inter.settle_ms > 0:
                    page.wait_for_timeout(inter.settle_ms)
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                after_int_path = out / "interaction_after.png"
                page.screenshot(path=after_int_path)
                pixel_diff = _mean_abs_image_diff(before_int_path, after_int_path)
                if pixel_diff < 1.5:
                    raise VerifyError(
                        f"Interaction {inter.id} did not visibly change rendered view (diff={pixel_diff:.2f} < 1.5)"
                    )

                after_shot = page.evaluate("window.__gbbSceneProbe()")
                after_objects = [obj for obj in (after_shot or {}).get("objects", []) if obj.get("visible", True)]
                if inter.use_post_interaction_anchor:
                    shutil.copy2(after_int_path, anchor_path)
                    topdown_path, views = _capture_frontier_views(page, out, gate_pose["position"])

                pass_advance_m: float | None = None
                if inter.pass_probe is not None:
                    pass_end = _walk(page, inter_raw["pass_probe"], max_steps=10)
                    pass_advance_m = dist(gate_pose["position"], pass_end["position"])
                    if pass_advance_m < 0.5:
                        raise VerifyError(
                            f"Interaction {inter.id} did not open passable space after {req_key} (moved {pass_advance_m:.2f} m)"
                        )
                    if blocked_advance_m is not None and pass_advance_m <= blocked_advance_m + 0.3:
                        raise VerifyError(
                            f"Interaction {inter.id} pass_probe ({pass_advance_m:.2f} m) did not exceed blocked_probe ({blocked_advance_m:.2f} m)"
                        )

                interaction_report = {
                    "id": inter.id,
                    "passed": True,
                    "required_key": req_key,
                    "pixel_diff": round(pixel_diff, 3),
                    "before_image": str(before_int_path),
                    "after_image": str(after_int_path),
                    "post_interaction_anchor": str(anchor_path) if inter.use_post_interaction_anchor else None,
                    "blocked_advance_m": round(blocked_advance_m, 3) if blocked_advance_m is not None else None,
                    "pass_advance_m": round(pass_advance_m, 3) if pass_advance_m is not None else None,
                    "after_objects": after_objects,
                }

            if errors:
                raise VerifyError("Browser runtime errors: " + "; ".join(errors[:5]))
        finally:
            context.close()
            browser.close()

    report = {
        "checkpoint_probes": reports,
        "starting_pose": start,
        "frontier": frontier,
        "returned_pose": returned,
        "outbound": raw_route["outbound"],
        "frontier_objects": frontier_objects,
        "next_anchor": str(anchor_path),
        "next_anchor_sha256": sha256_file(anchor_path),
        "views": views,
        **({"continuous_walk": continuous_walk} if continuous_walk is not None else {}),
        **({"interaction": interaction_report} if interaction_report is not None else {}),
        "receipt": {
            "game_tree_sha256": game_tree_sha256(game),
            "checkpoint": ckpt["id"],
            "historical_ids": [e.get("id") for e in historical],
            "require_interaction": bool(require_interaction),
            "required_interaction_key": required_interaction_key,
        },
    }
    atomic_write_json(out / "seam_report.json", report)
    metrics: dict[str, Any] = {
        "outbound_distance_m": round(outbound_dist, 3),
        "return_error_m": round(return_dist, 3),
        "frontier_landmarks": len(frontier_objects),
    }
    artifacts: dict[str, str] = {
        "seam_report": str(out / "seam_report.json"),
        "next_anchor": str(anchor_path),
        "topdown": str(topdown_path),
    }
    if interaction_report is not None:
        metrics["interaction_passed"] = True
        metrics["interaction_pixel_diff"] = interaction_report["pixel_diff"]
        if interaction_report.get("blocked_advance_m") is not None:
            metrics["interaction_blocked_advance_m"] = interaction_report["blocked_advance_m"]
        if interaction_report.get("pass_advance_m") is not None:
            metrics["interaction_pass_advance_m"] = interaction_report["pass_advance_m"]
        artifacts["interaction_before"] = interaction_report["before_image"]
        artifacts["interaction_after"] = interaction_report["after_image"]

    result = VerificationResult(
        kind="seam",
        passed=True,
        summary=(
            f"outbound={outbound_dist:.2f}m return_err={return_dist:.2f}m landmarks={len(frontier_objects)}"
            + (f" interaction={interaction_report['id']}:ok" if interaction_report else "")
        ),
        metrics=metrics,
        artifacts=artifacts,
        raw=report,
    )
    result.save(out / "verification.json")
    return result


def capture_interaction_anchor(
    game_dir: Path | str,
    checkpoint: Mapping[str, Any] | str,
    out_dir: Path | str,
    *,
    routes_path: Path | str | None = None,
    interaction: Mapping[str, Any] | None = None,
    outbound: Sequence[Mapping[str, Any]] | None = None,
    after_pass: bool = False,
) -> dict[str, Any]:
    """Execute an explicit runtime interaction in headless Chromium and capture post-interaction `anchor.png` + views."""
    from playwright.sync_api import sync_playwright

    game = Path(game_dir).resolve(strict=True)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = {"id": checkpoint} if isinstance(checkpoint, str) else dict(checkpoint)

    routes_file = Path(routes_path).resolve(strict=True) if routes_path else (game / "creation_routes.json")
    raw_route = json.loads(routes_file.read_text(encoding="utf-8")) if routes_file.is_file() else {}
    outbound_steps = list(outbound or raw_route.get("outbound") or [])
    inter_raw = dict(interaction or raw_route.get("interaction") or {})
    if not inter_raw or not inter_raw.get("trigger"):
        raise VerifyError("capture_interaction_anchor requires interaction trigger steps")

    trigger_steps = [dict(s) for s in inter_raw["trigger"]]
    for step in trigger_steps:
        RouteStep.from_dict(step)
    settle_ms = int(inter_raw.get("settle_ms", 600))
    errors: list[str] = []
    before_path = out / "before_interaction.png"
    anchor_path = out / "anchor.png"

    with serve_static(game) as url, sync_playwright() as playwright:
        browser = launch_chromium(playwright, headless=True)
        context = new_isolated_context(browser, viewport={"width": 640, "height": 352}, device_scale_factor=1)
        try:
            context.add_init_script(_controls_probe.POINTER_LOCK_SCRIPT)
            origin = urlsplit(url).netloc
            context.route("**/*", lambda route: route.continue_() if urlsplit(route.request.url).netloc == origin else route.abort())
            page = context.new_page()
            page.on("pageerror", lambda err: errors.append(str(err)))

            pose = _navigate(page, url, ckpt, errors=errors)
            page.locator("canvas:visible").first.click()
            if outbound_steps:
                pose = _walk(page, outbound_steps, max_steps=20)
            page.screenshot(path=before_path)
            _walk(page, trigger_steps, max_steps=10)
            if settle_ms > 0:
                page.wait_for_timeout(settle_ms)
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            after_open_path = out / "after_open.png"
            pass_steps = [dict(s) for s in (inter_raw.get("pass_probe") or [])]
            if after_pass and pass_steps:
                for step in pass_steps:
                    RouteStep.from_dict(step)
                page.screenshot(path=after_open_path)
                pixel_diff = _mean_abs_image_diff(before_path, after_open_path)
                if pixel_diff < 1.5:
                    raise VerifyError(
                        f"capture_interaction_anchor observed insufficient visual change (diff={pixel_diff:.2f} < 1.5)"
                    )
                pose = _walk(page, pass_steps, max_steps=20)
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                page.screenshot(path=anchor_path)
            else:
                page.screenshot(path=anchor_path)
                pixel_diff = _mean_abs_image_diff(before_path, anchor_path)
                if pixel_diff < 1.5:
                    raise VerifyError(
                        f"capture_interaction_anchor observed insufficient visual change (diff={pixel_diff:.2f} < 1.5)"
                    )
            shot = page.evaluate("window.__gbbSceneProbe()")
            visible_objects = [obj for obj in (shot or {}).get("objects", []) if obj.get("visible", True)]
            topdown_path, views = _capture_frontier_views(page, out, pose["position"])
            if errors:
                raise VerifyError("Browser runtime errors: " + "; ".join(errors[:5]))
        finally:
            context.close()
            browser.close()

    report = {
        "schema_version": "v2v.interaction_anchor.v1",
        "game_dir": str(game),
        "checkpoint_id": ckpt["id"],
        "interaction_id": inter_raw.get("id", "interaction"),
        "after_pass": bool(after_pass and pass_steps),
        "anchor_path": str(anchor_path),
        "anchor_sha256": sha256_file(anchor_path),
        "before_image": str(before_path),
        **({"after_open_image": str(after_open_path)} if (after_pass and pass_steps) else {}),
        "pixel_diff": round(pixel_diff, 3),
        "pose": pose,
        "topdown_path": str(topdown_path),
        "views": views,
        "visible_objects": visible_objects,
    }
    atomic_write_json(out / "capture_report.json", report)
    return report


def record_playthrough(
    game_dir: Path | str,
    out_dir: Path | str,
    *,
    routes_path: Path | str | None = None,
    steps: Sequence[Mapping[str, Any]] | None = None,
    viewport: tuple[int, int] = (1280, 720),
) -> dict[str, Any]:
    """Record one continuous real-player playthrough video from root spawn (never via setPose)."""
    from playwright.sync_api import sync_playwright

    game = Path(game_dir).resolve(strict=True)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if steps is not None:
        route_steps = [dict(s) for s in steps]
    else:
        routes_file = Path(routes_path).resolve(strict=True) if routes_path else (game / "creation_routes.json")
        raw_route = json.loads(routes_file.read_text(encoding="utf-8"))
        CreationRoutes.from_dict(raw_route)
        route_steps = list(
            raw_route.get("playthrough")
            or ((raw_route.get("from_spawn") or raw_route["outbound"]) + raw_route["return_path"])
        )

    if not 1 <= len(route_steps) <= 120:
        raise VerifyError("Playthrough route must have 1 to 120 steps")
    for step in route_steps:
        RouteStep.from_dict(step)

    errors: list[str] = []
    used_keys: list[str] = []
    seen_keys: set[str] = set()
    max_dist = 0.0
    final_frame = out / "final_frame.png"
    mp4_path = out / "playthrough.mp4"

    with (
        searched_gpu(GL_BACKEND_ENV not in os.environ and LEGACY_GL_BACKEND_ENV not in os.environ),
        tempfile.TemporaryDirectory(prefix="v2v-playthrough-") as tmp_dir,
        serve_static(game) as url,
        sync_playwright() as playwright,
    ):
        browser = launch_chromium(playwright, headless=True)
        context = new_isolated_context(
            browser,
            viewport={"width": viewport[0], "height": viewport[1]},
            device_scale_factor=1,
            record_video_dir=str(tmp_dir),
            record_video_size={"width": viewport[0], "height": viewport[1]},
        )
        video_handle = None
        try:
            context.add_init_script(_controls_probe.POINTER_LOCK_SCRIPT)
            origin = urlsplit(url).netloc
            context.route("**/*", lambda route: route.continue_() if urlsplit(route.request.url).netloc == origin else route.abort())
            page = context.new_page()
            video_handle = page.video
            page.on("pageerror", lambda err: errors.append(str(err)))

            start_pose = _navigate(page, url, errors=errors)
            page.locator("canvas:visible").first.click()
            page.wait_for_timeout(150)

            end_pose = start_pose
            for step in route_steps:
                for key in step.get("keys") or []:
                    if key not in seen_keys:
                        seen_keys.add(key)
                        used_keys.append(key)
                end_pose = _walk(page, [step], max_steps=1)
                max_dist = max(max_dist, dist(start_pose["position"], end_pose["position"]))
            page.wait_for_timeout(200)
            page.screenshot(path=final_frame)
            page.close()
            raw_webm = Path(video_handle.path()) if video_handle is not None else None
        finally:
            context.close()
            browser.close()

        if errors:
            raise VerifyError("Playthrough runtime errors: " + "; ".join(errors[:5]))
        if raw_webm is None or not raw_webm.is_file() or raw_webm.stat().st_size == 0:
            raise VerifyError("Playthrough failed to record browser video")

        proc = subprocess.run(
            [
                ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-i",
                str(raw_webm),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not mp4_path.is_file() or mp4_path.stat().st_size == 0:
            raise VerifyError(f"FFmpeg playthrough transcode failed: {proc.stderr.strip()}")

    report = {
        "schema_version": "v2v.playthrough.v1",
        "game_dir": str(game),
        "video_path": str(mp4_path),
        "final_frame": str(final_frame),
        "start_pose": start_pose,
        "end_pose": end_pose,
        "max_distance_from_spawn_m": round(max_dist, 3),
        "return_distance_to_spawn_m": round(dist(start_pose["position"], end_pose["position"]), 3),
        "step_count": len(route_steps),
        "used_keys": used_keys,
        "errors": errors,
    }
    atomic_write_json(out / "playthrough_report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v2v internal replay worker")
    parser.add_argument("--replay-worker", type=Path, required=True)
    raise SystemExit(_replay_worker(parser.parse_args().replay_worker))
