"""Run-bound replay-and-compare tool for Builder agents on recordings tasks.

Replays the public reference input trace from t = 0 against the agent's current web
build (the same headless GameGym replay the evaluator uses) and returns
side-by-side frames — reference left, candidate right — with mean brightness and a
deterministic frame-similarity curve (``replay_fidelity``), so direction, timing,
start-state and exposure mistakes show up while building. The
build's story beats (``window.__gameBeats``) are graded against the beat timeline
derived from the contract, and ``segments`` replays checkpoint-to-checkpoint slices
in parallel for fast full-length checks (docs/fast-verification.md). ``grade_match``
fits a colour grade (exposure, gamma, 3D LUT) from such a replay (see ``grade_match.py``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

# Harnesses launch this absolute file outside the repository. Replace the script's own
# directory on sys.path with the repository root: bench_builder/evaluation would
# otherwise shadow GameGym's top-level ``evaluation`` package used by the replay.
if not __package__:
    _here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != _here]
    sys.path.insert(0, str(_here.parent))

from bench_builder import story_beats  # noqa: E402 - after the sys.path repair above
from bench_builder.heavy_jobs import HeavyJobQueueTimeout, HeavyJobSlot, heavy_job
from bench_builder.recording_media import session_video
from bench_builder.spatial_compare import PROBE_NAME
from bench_builder.util.process import run_isolated

MAX_SECONDS = 360
MAX_PARALLEL = 4
REPLAY_OVERHEAD_SECONDS = 240
REPLAY_SLOWDOWN_LIMIT = 4  # GameGym's LOGICAL_CLOCK_MAX_SLOWDOWN
# An aligned replay steps frame by frame and runs slower than real time, so its wall-clock limit is wider.
ALIGNED_SLOWDOWN = 4
# How long a replay waits for the shared headless-replay slot before giving up (long review batches queue).
QUEUE_LIMIT_SECONDS = 3600
# Harness clients cap one tool call (Codex: 300 s), while a replay may queue for the slot and then run for
# the recording plus overhead. A call waits at most this long, then hands back a replay id to collect.
CALL_WAIT_SECONDS = 240
# rule_probes starts no further probe after this long in one call (a probe is up to 30 s plus the replay's start).
RULE_PROBE_BUDGET_SECONDS = 150
ROWS_PER_SHEET = 6
AUDIO_LOG_NAME = "audio.json"
MOTION_FPS = 6.0
TILE = (640, 360)
FRAME_WORKERS = 4
PAGE_CONTRACT = (
    "(window.__gameBeats = window.__gameBeats || []).push({kind: \"objective\", text: \"Enter the elevator.\"}) "
    "whenever an objective changes, a prompt or notification appears, a subtitle line starts or a scripted "
    "interaction completes; kind is objective, prompt, subtitle or interaction and text is the on-screen string. "
    "A beat listed without text is reported by its id: push({kind: \"interaction\", id: \"<beat id>\"}). After "
    "restoring ?checkpoint=<id>, push({kind: \"checkpoint\", id: \"<id>\"}). The harness timestamps every push."
)


class ReplayCompareError(ValueError):
    """An expected failure whose message is safe to show the agent."""


def recording_sessions(run_dir: Path) -> list[Path]:
    """Public recording sessions (with an input trace) frozen into this run."""
    root = run_dir / "public-inputs" / "recordings"
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir()
                  if (path / "input.jsonl").is_file() and (path / "session_metadata.json").is_file())


def reference_video(session: Path) -> Path | None:
    """The session's reference video (``video.filename`` in its metadata, else recording.webm/.mp4/...)."""
    try:
        return session_video(session)
    except ValueError:
        return None


def _checkpoint_for(run_dir: Path, session_id: str) -> dict | None:
    """The evaluator's checkpoint for this recording (same mapping as evaluation/jobs.py)."""
    mapping_path = run_dir / "public-inputs" / "checkpoints.json"
    if not mapping_path.is_file():
        return None
    try:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    checkpoint_id = (mapping.get("recordings") or {}).get(session_id)
    if not checkpoint_id:
        return None
    return next((item for item in mapping.get("checkpoints") or [] if item.get("id") == checkpoint_id),
                {"id": checkpoint_id})


def beat_timeline_for(run_dir: Path) -> dict[str, Any]:
    """The run's beat timeline: the one given with the run (public-inputs/beat_timeline.json, as scripts.splat_build
    reads it off the recording), else derived from the contract; empty, with a note, when there is neither."""
    try:
        given = run_dir / "public-inputs" / "beat_timeline.json"
        if given.is_file():
            return json.loads(given.read_text(encoding="utf-8"))
        contract = story_beats.load_contract(run_dir)
        if contract is None:
            return {"checkpoints": [], "beats": [], "notes": ["no game_design.json contract is bound to this run"]}
        return story_beats.derive_timeline(contract)
    except Exception as exc:  # a malformed contract must not stop a build launch or a replay
        return {"checkpoints": [], "beats": [], "notes": [f"beat timeline unavailable: {type(exc).__name__}: {exc}"]}


def _duration(session: Path) -> float:
    metadata = json.loads((session / "session_metadata.json").read_text(encoding="utf-8"))
    for section in ("timing", "video"):
        value = (metadata.get(section) or {}).get("duration_seconds")
        if value:
            return float(value)
    return float(MAX_SECONDS)


def sliced_session(source: Path, destination: Path, start: float, end: float) -> Path:
    """Copy a session keeping the input between ``start`` and ``end`` seconds, shifted to start at 0.

    Keys and mouse buttons held at ``start`` are pressed again at 0, and pointer-lock/focus state is
    restored, so the slice begins in the recording's input state; anything still held at the cut is
    released there.
    """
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
                rate = float(Fraction(str(block["frame_rate"])))  # e.g. "30" or "30000/1001"
                block["frame_count"] = int(min(block["frame_count"], round(block.get("duration_seconds", length) * rate)))
    start_ns, end_ns = int(round(start * 1e9)), int(round(end * 1e9))
    events = [json.loads(line) for line in (source / "input.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    events.sort(key=lambda event: (int(event.get("time_ns", 0)), int(event.get("seq", 0))))
    held, buttons, state = {}, {}, {}
    kept: list[dict] = []
    restored = False

    def restore() -> None:
        # The input state at the cut, re-applied before the first sliced event.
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
    for sequence, event in enumerate(kept):
        event["seq"] = sequence
    (destination / "input.jsonl").write_text("".join(json.dumps(e) + "\n" for e in kept), encoding="utf-8")
    (destination / "session_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return destination


def truncated_session(source: Path, destination: Path, seconds: float) -> Path:
    """Copy a session keeping only the first ``seconds`` of input; release held keys at the cut."""
    return sliced_session(source, destination, 0.0, seconds)


def run_replay_job(job: dict, limit: float) -> None:
    """Default replay runner: the evaluator's headless GameGym replay in an isolated worker."""
    job_path = Path(job["trajectory"]).with_name("replay-job.json")
    job_path.write_text(json.dumps(job), encoding="utf-8")
    # A wedged headless replay once held the tool's lock (and 2.7 CPU cores) for 90 minutes;
    # run it in its own process group with a wall-clock limit instead of in-process.
    run_isolated([sys.executable, str(Path(__file__).resolve()), "--replay-worker", str(job_path)], limit)


def _ensure_ffmpeg_on_path(work_dir: Path) -> None:
    """Expose bundled imageio-ffmpeg as ``ffmpeg`` on PATH when the host lacks a system binary."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
        if not exe.is_file():
            return
        bin_dir = (work_dir / ".bin").resolve()
        bin_dir.mkdir(parents=True, exist_ok=True)
        shim = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not shim.exists():
            try:
                shim.symlink_to(exe)
            except OSError:
                shutil.copy2(exe, shim)
                shim.chmod(0o755)
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception:  # noqa: BLE001 - best-effort fallback; GameGym reports if ffmpeg is still absent
        return


def _replay_worker(job_path: Path) -> int:
    from bench_builder.evaluation.sessions import run_browser

    _ensure_ffmpeg_on_path(job_path.parent)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    args = SimpleNamespace(
        project=Path(job["project"]), checkpoint=job["checkpoint"], trajectory=Path(job["trajectory"]),
        video=Path(job["video"]), screenshot=Path(job["screenshot"]), trace=Path(job["trace"]),
        diagnostics=Path(job["diagnostics"]), beats=Path(job["beats"]) if job.get("beats") else None,
        probe=Path(job["probe"]) if job.get("probe") else None,
        state=Path(job["state"]) if job.get("state") else None,
        audio=Path(job["audio"]) if job.get("audio") else None,
        gamepad=Path(job["gamepad"]) if job.get("gamepad") else None, gamepad_start=job.get("gamepad_start", 0.0),
        timeout_seconds=180, headless=not job.get("desktop_browser", False), signal_precleared=True, cancel_requested=None,
        align_videos=bool(job.get("align_videos")),
        # A replay that waits for loading without aligning to the reference (rule_probes).
        wait_until_loaded=bool(job.get("wait_until_loaded")),
        random_seed=job.get("random_seed"),     # Math.random: the same numbers every replay, unless the recording names its own seed
    )
    try:
        run_browser(args, recording=False, godot=False)
    except Exception as exc:
        print(f"{type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
        return 1
    return 0


def _frame(video: Path, at_seconds: float, output: Path) -> Path | None:
    """One frame decoded exactly like the review pairs (FFmpeg's JPEG path shifts dark colours)."""
    from PIL import Image

    from bench_builder.replay_fidelity import grab

    frame = grab(video, at_seconds, TILE)
    if frame is None:
        return None
    Image.fromarray(frame).save(output, quality=90)
    return output


def _luma(path: Path | None) -> float | None:
    if path is None:
        return None
    from PIL import Image, ImageStat
    return round(ImageStat.Stat(Image.open(path).convert("L")).mean[0], 1)


def _video_offset(out: Path) -> float:
    """Candidate-video time of replay t = 0 (the capture starts before the first replay frame)."""
    stamps = out / "frame_timestamps.jsonl"
    if stamps.is_file():
        first = stamps.read_text(encoding="utf-8").splitlines()[:1]
        if first:
            return -float(json.loads(first[0]).get("time_ns", 0)) / 1e9
    return 0.0


def _candidate_video(out: Path) -> Path:
    # GameGym writes the replay capture under its own artifact name.
    return next((path for path in (out / "recording.webm", out / "candidate.webm") if path.is_file()),
                out / "recording.webm")


def _page_errors(out: Path) -> Any:
    path = out / "replay.diagnostics.json"
    diagnostics = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return diagnostics if isinstance(diagnostics, list) else diagnostics.get("errors", diagnostics)


SLOW_REPLAY = 0.9  # game seconds per real second; below this the build cannot hold the replay's frame rate


def replay_clock(timing: dict) -> dict | None:
    """How the replay was timed, from its session metadata: None when it followed the wall clock.

    ``speed`` is game seconds played per real second. On the fixed-step clock a build that renders too slowly
    plays in slow motion instead of dropping inputs, so the speed is where a slow build shows."""
    if timing.get("replay_timing_mode") != "logical_clock":
        return None
    hz, speed = timing.get("logical_clock_hz"), timing.get("replay_speed")
    clock = {"hz": hz, "speed": speed, "completed": bool(timing.get("logical_clock_completed")),
             "repeatable": True}
    if not clock["completed"]:
        clock["note"] = (f"The replay was cut short after {timing.get('logical_clock_ticks', 0) / (hz or 1):.0f} s of "
                         "game time: the build renders too slowly to play the recording in four times its length. "
                         "Make frames cheaper before anything else.")
    elif speed is not None and float(speed) < SLOW_REPLAY:
        clock["note"] = (f"The replay played at {float(speed):.2f}x real time: about "
                         f"{float(speed) * float(hz):.0f} frames a second were rendered where the replay asks for "
                         f"{hz}. Inputs and camera are still exact (the replay slows down instead of dropping inputs); the video "
                         "can lose frames, so picture scores of a slow replay read low. "
                         "Either the machine was busy with other work, or the build's frames are too slow and a "
                         "player gets that frame rate: if it stays slow on a quiet machine, make frames cheaper.")
    return clock


def _input_timing(out: Path) -> dict:
    try:
        metadata = json.loads((out / "session_metadata.json").read_text())
        stats = metadata["replay"]["event_statistics"]
        result = {"max_input_lateness_ms": round(float(stats["max_event_lateness_ns"]) / 1e6, 1)}
        clock = replay_clock(metadata.get("timing") or {})
        if clock:
            result["replay_clock"] = clock
        if stats.get("worst_event_time_ns") is not None:
            result["worst_input_time_seconds"] = round(float(stats["worst_event_time_ns"]) / 1e9, 3)
        if "events_over_33ms" in stats:
            result["inputs_over_33ms"] = int(stats["events_over_33ms"])
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return {"max_input_lateness_ms": None}


def _sample_times(start: float, end: float, every: int, horizon: float) -> list[float]:
    times = [float(t) for t in range(0, int(horizon) + 1, every) if start <= t < end or (t >= horizon and end >= horizon)]
    return [min(t, horizon - 0.5) if t >= horizon else t for t in times]


HOW_TO_READ = (
    "The tool answers with a short form of the report (headline numbers and the worst items of each section); "
    "the full report is the file named in `report`, and `more` lists the sections that are longer there. "
    "Start with `scorecard`. `values` has three numbers: `scene` (what the frames show, by frame similarity at "
    "the same input moments), `control` (what the inputs make happen: the mean of the control `parts`, which are "
    "response, feedback, motion and beats) and `audio` (when the source has sound). `weakest` names the "
    "lowest of the three and `weakest_part` the lowest part; `since_last_replay` says how far each number moved "
    "since your previous replay of the same length (moves under 0.02 are measurement noise and are left out; an "
    "empty list means nothing moved). Replays are repeatable, so a number that moved, moved because of your "
    "edits: keep a change that raises the scorecard, undo one that lowers it. The Harness watches `scene` too: "
    "when it stops rising over several replays, your turn is interrupted for an independent scene critique. "
    "Open each sheet image. Left = reference recording, right = your build at the same input time. Check camera "
    "direction, position along the route, objective/HUD text, models and brightness; fix the largest differences "
    "first. `beats` grades the story beats your page reported (window.__gameBeats) against the reference: fix "
    "`first_missed_beat` before anything later in the story, since later beats usually depend on it. "
    "`fidelity_metric` points at the windows where the replay drifts furthest from the reference; check those first. "
    "`candidate_snapshot` identifies the files actually replayed, captured after acquiring the replay slot. "
    "Its receipt lists source and asset hashes; later candidate edits require new validation. `repeat` (when the "
    "very same files were replayed before) compares the two replays moment for moment: the camera, and "
    "`window.__gameState` where the page keeps it. The clock, the timers and `Math.random` are the replay's, so "
    "`differs` means the game does something of its own between two runs (it names the first moment and value): "
    "find it before trusting any other number. `spatial` (when "
    "your page publishes window.__gbbSceneProbe) measures your camera and tagged objects against the contract's "
    "camera rigs and reference boxes: `cameras` lists per-shot lens, height, pitch, horizon and subject-box "
    "differences, `worst_instances` the objects furthest from their reference position and size (screen "
    "coordinates 0-1 from the top-left). `layout_sheets` draw each contract place to scale from above (lanes, "
    "median, frontage, landmarks, route; forward is up) beside your top-down capture of its shots "
    "(window.__gbbTopDown): fix the world's shape there before dressing it. `room_check` measures the room in the "
    "reference frame and in yours at each sampled time, from the pictures alone: `mean` is 1 when every direction "
    "has the same free space, and `worst` lists the moments whose room is a different shape (metres to the wall "
    "ahead, clearance to each side, ceiling height) with a top-down picture of both. A hall where the source has "
    "a corridor shows up there whatever it is textured with: rebuild those walls first. `motion_check` measures "
    "how the picture moves in both videos, six times a second: turning (pan), moving forward or back (expand), "
    "overall motion and hard cuts. `worst` lists the stretches where the reference turns, moves or cuts and your "
    "build does not (or the reverse); still frames cannot show this, so read it even when the sheets look right. "
    "`replay_clock` says how the replay was timed. With `repeatable: true` the page ran on a fixed-step clock: "
    "one step of game time per rendered frame, inputs on exact steps, so the same build and the same inputs give "
    "the same replay every time and a difference between two replays comes from your edits, never from the "
    "machine. `speed` is game seconds per real second; under 0.9 your frames are too slow for a player even "
    "though the replay itself stays exact (its `note` says so). "
    "`response_check` is the game's feel: for every input the source's picture answers (a stick axis, a held "
    "key, the mouse) it gives the picture's speed per amount of input and the delay, measured on both videos "
    "with the same recorded inputs; `worst` names the inputs whose answer differs (\"pans at 1.08/s at a full "
    "push; yours does 0.79/s\"). Match those numbers before tuning anything by eye. "
    "`audio_check` (when the source has sound) compares the loudness over time, the moments sounds start and the "
    "balance of low to high frequencies between the source's sound track and what your page played through "
    "WebAudio; a silent build scores 0. Its `reference` lines describe the source's sound."
)


def channel_checks(reference: Path | None, candidate: Path, audio_log: Path, offset: float, seconds: float,
                   trace: Path | None = None, *, min_motion_bins: int | None = None) -> dict:
    """What still frames cannot show, measured the same way on both videos: how the picture moves
    (``motion_check``) and what the build sounds like (``audio_check``). Used by the builder's
    ``replay_compare`` and by the independent review. A channel with nothing to compare is left out;
    a measurement that breaks is reported as an error and never fails the replay."""
    import os

    checks: dict[str, Any] = {}
    if reference is None or os.environ.get("GBB_CHANNEL_CHECKS", "on").casefold() == "off":
        return checks
    try:
        from bench_builder import motion_track

        build = motion_track.measure_motion(candidate, start=max(0.0, offset), end=offset + seconds, fps=MOTION_FPS)
        source = motion_track.measure_motion(reference, start=0.0, end=float(seconds), fps=MOTION_FPS)
        compare_kwargs = {"min_bins": min_motion_bins} if min_motion_bins is not None else {}
        checks["motion_check"] = motion_track.compare_motion(source, build, offset=-max(0.0, offset), **compare_kwargs)
        if trace is not None and Path(trace).is_file():
            from bench_builder import input_response

            # The same recorded inputs, the same measurement, on both pictures: the game's feel in numbers.
            checks["response_check"] = input_response.compare(Path(trace).parent, source, build,
                                                              max(0.0, offset), float(seconds))
    except Exception as exc:  # noqa: BLE001 - measurement never fails a replay
        checks.setdefault("motion_check", {"score": None, "reason": f"{type(exc).__name__}: {exc}"[:300]})
    try:
        checks.update(_audio_check(reference, audio_log, float(seconds)))
    except Exception as exc:  # noqa: BLE001
        checks["audio_check"] = {"score": None, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    if trace is not None and Path(trace).is_file():
        try:
            from bench_builder import feel_track

            checks["feedback_check"] = feel_track.compare_feedback(reference, candidate, Path(trace), offset,
                                                                   float(seconds))
        except Exception as exc:  # noqa: BLE001
            checks["feedback_check"] = {"score": None, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    return checks


_UNRELATED = 0.5   # motion and audio scores read 0.5 for an unrelated moment of the source
CARD_NOISE = 0.02  # scorecard numbers closer than this to the previous replay's have not moved
PLAY_CHANNELS = {"response": "response_check", "feedback": "feedback_check", "motion": "motion_check",
                 "audio": "audio_check"}


def play_parts(checks: Mapping[str, Any]) -> dict[str, float]:
    """How the build plays in a replay, each measured channel as 0-1 (1 = like the source).

    ``checks`` holds the channel reports under their report keys (``response_check``, ...). Motion and audio
    scores start at 0.5 for "unrelated", so they are stretched to 0-1; unmeasured channels are left out."""
    parts: dict[str, float] = {}
    for name, key in PLAY_CHANNELS.items():
        check = checks.get(key) or {}
        score = check.get("score")
        if score is None and check.get("build_unmeasured") is True:
            parts[name] = 0.0  # the source sets a target here and the build gave nothing to measure
        elif isinstance(score, (int, float)):
            value = float(score)
            if name in ("motion", "audio"):
                value = (value - _UNRELATED) / (1 - _UNRELATED)
            parts[name] = round(max(0.0, min(1.0, value)), 3)
    return parts


CONTROL_PARTS = ("response", "feedback", "motion", "beats")   # what the inputs make happen
# When the Harness interrupts a turn for a scene critique (a turn can run for many hours without ending,
# and a review only ever ran between turns).
STALL_REPLAYS = 4           # scored replays of one length since the last review before a stall is called
STALL_MINUTES = 40          # ... and the time they must span
UNREVIEWED_MINUTES = 120    # a turn this long with no review is interrupted whatever it measured


def scene_history(candidate: Path, since: float) -> list[tuple[float, int, float]]:
    """(finished at, replayed seconds, scene) of the builder's own replays that finished after ``since``."""
    root = candidate / "verification" / "replay-compare"
    rows = []
    for path in root.glob("*/report.json") if root.is_dir() else ():
        try:
            finished = path.stat().st_mtime
            if finished <= since:
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            rows.append((finished, int(report["replayed_seconds"]), float(report["scorecard"]["values"]["scene"])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(rows)


def scene_stall(history: Sequence[tuple[float, int, float]], since: float, now: float) -> str | None:
    """Why a turn should be interrupted for a scene critique, or None while it should run on.

    Stalled or worse: among the replays of the most replayed length, the later half's best scene is no
    better than the earlier half's (within the scorecard's noise). Unmeasured: too long without a review."""
    lengths: dict[int, list[tuple[float, float]]] = {}
    for finished, seconds, scene in history:
        lengths.setdefault(seconds, []).append((finished, scene))
    series = max(lengths.values(), key=len, default=[])
    if len(series) >= STALL_REPLAYS and series[-1][0] - series[0][0] >= STALL_MINUTES * 60:
        half = len(series) // 2
        earlier, later = max(v for _, v in series[:half]), max(v for _, v in series[half:])
        if later <= earlier + CARD_NOISE:
            minutes = (series[-1][0] - series[0][0]) / 60
            return (f"the scene score {'fell' if later < earlier - CARD_NOISE else 'has not risen'} over "
                    f"{len(series)} replays in {minutes:.0f} minutes (best {earlier:.2f} early, {later:.2f} since)")
    if now - since >= UNREVIEWED_MINUTES * 60:
        return f"{(now - since) / 60:.0f} minutes of work have had no independent review"
    return None


def scorecard(report: Mapping[str, Any], previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Three numbers for a replay, and how each moved since the previous replay of the same length.

    ``scene`` is what the frames show (frame similarity at the same input moments: 1 = identical, 0.5 =
    unrelated), ``control`` what the inputs make happen (the mean of its ``parts``: the picture's answer to
    each input, reactions to presses, the picture's motion, story beats on time) and
    ``audio`` the sound, when the source has any. ``weakest`` names the lowest of the three and
    ``weakest_part`` the lowest control part or scene detail. Replays are repeatable, so a number that
    moved, moved because the build changed."""
    parts: dict[str, float] = {}
    channels = play_parts(report)
    audio = channels.pop("audio", None)
    parts.update(channels)
    beats = report.get("beats_summary") or {}
    if beats.get("expected"):
        parts["beats"] = round(beats.get("on_time", 0) / beats["expected"], 3)
    control = [parts[name] for name in CONTROL_PARTS if name in parts]
    placement = ((report.get("spatial") or {}).get("summary") or {}).get("placement_score")
    if isinstance(placement, (int, float)):
        parts["placement"] = round(float(placement), 3)   # a scene detail: tagged objects in place
    values: dict[str, float] = {}
    look = (report.get("fidelity_metric") or {}).get("mean")
    if isinstance(look, (int, float)):
        values["scene"] = round(float(look), 3)
    if control:
        values["control"] = round(sum(control) / len(control), 3)
    if audio is not None:
        values["audio"] = audio
    card: dict[str, Any] = {"values": values, "parts": parts}
    if values:
        card["weakest"] = min(values, key=values.get)
    if parts:
        card["weakest_part"] = min(parts, key=parts.get)
    before = ((previous or {}).get("scorecard") or {}).get("values") or {}
    if before:
        # The game replays exactly; the film of it does not (which captured frame lands on which step, and the
        # video encoder). Two replays of one build measured 0.008 apart at most, so smaller moves are not shown.
        card["since_last_replay"] = {name: round(value - before[name], 3) for name, value in values.items()
                                     if name in before and abs(value - before[name]) >= CARD_NOISE}
    return card


# A full report is 40-70 KB; 78 of them filled most of a six-hour build's context and forced a fresh
# session every other turn. The tool answers with this short form and the full report stays on disk.
BRIEF_SECTION_CHARS = 600
BRIEF_LIST_ITEMS = 4
_BRIEF_KEEP = ("score", "status", "mean", "summary", "gate", "worst", "worst_instances", "missing", "parts",
               "note", "first_missed", "first_late", "routes", "windows", "entries", "values", "weakest",
               "weakest_part", "since_last_replay")
BRIEF_NOTE = ("Short form. Every section's full numbers are in `report`: open that file and read only the section "
              "you are working on. `more` lists what was shortened here.")


def _brief_value(value: Any, depth: int = 0) -> Any:
    """Scalars stay; long lists keep their first items; nested objects keep scalars and the named keys."""
    if isinstance(value, dict):
        kept = {key: _brief_value(item, depth + 1) for key, item in value.items()
                if not isinstance(item, (dict, list)) or (key in _BRIEF_KEEP and depth < 3)}
        return {key: item for key, item in kept.items() if key != "how_to_read"}
    if isinstance(value, list):
        return [_brief_value(item, depth + 1) for item in value[:BRIEF_LIST_ITEMS]]
    return value[:300] if isinstance(value, str) else value


def brief(report: Mapping[str, Any], *, guide: bool = True) -> dict[str, Any]:
    """What the builder gets back from a replay: the scorecard, each section's headline and worst items, the
    file paths, and where the full report is. ``guide`` adds the reading guide (once per session is enough)."""
    if "scorecard" not in report and "segments" not in report:
        return dict(report)  # still running, or a report this function does not know
    receipt = str((report.get("candidate_snapshot") or {}).get("receipt") or "")
    short: dict[str, Any] = {}
    more: list[str] = []
    for key, value in report.items():
        if key == "how_to_read":
            continue
        if key == "segments":  # every slice's own line stays: each is one checkpoint's verdict
            short[key] = [_brief_value(item, 1) for item in value]
        elif isinstance(value, (dict, list)) and len(json.dumps(value)) > BRIEF_SECTION_CHARS:
            short[key] = _brief_value(value)
            more.append(key)
        else:
            short[key] = value
    if receipt:
        short["report"] = str(Path(receipt).with_name("report.json"))
    short["more"] = more
    short["how_to_read"] = (BRIEF_NOTE + " " + str(report.get("how_to_read") or "")) if guide else BRIEF_NOTE
    return short


def _repeat(out: Path, report: dict) -> dict | None:
    """Against the newest earlier replay beside ``out`` of the very same files, recording and length: do the two
    agree at every moment (replay_repeat)? None when there is no such replay."""
    from bench_builder import replay_repeat

    def files(folder: Path) -> set:                    # what was served, without the replays' own output folder
        rows = json.loads((folder / "replay-snapshot.json").read_text(encoding="utf-8"))["files"]
        return {(row["path"], row["sha256"]) for row in rows if not row["path"].startswith(out.parent.name + "/")}

    try:
        mine = files(out)
    except (OSError, ValueError, KeyError):
        return None
    for path in sorted(out.parent.glob("*/report.json"), reverse=True):
        if path.parent == out or path.parent.name >= out.name:
            continue
        try:
            other = json.loads(path.read_text(encoding="utf-8"))
            if all(other.get(key) == report.get(key) for key in ("recording", "replayed_seconds", "checkpoint")) \
                    and files(path.parent) == mine:
                return {**replay_repeat.compare(path.parent, out), "against": path.parent.name}
        except (OSError, ValueError, KeyError, AttributeError):
            continue
    return None


def _previous_report(out: Path, recording: str, seconds: float) -> dict | None:
    """The newest earlier report beside ``out`` for the same recording and length."""
    for path in sorted(out.parent.glob("*/report.json"), reverse=True):
        if path.parent == out or path.parent.name >= out.name:
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if report.get("recording") == recording and report.get("replayed_seconds") == seconds:
            return report
    return None


def _audio_check(reference: Path, audio_log: Path, seconds: float) -> dict:
    from bench_builder import audio_track
    from bench_builder.audio_meter import load_audio_log

    if not audio_track.has_audio(reference):
        return {}   # a source without a sound track sets no target
    source = audio_track.measure_audio(reference, 0.0, seconds)
    if source is None or source["loudness"]["silent_share"] > 0.98:
        return {}
    log = load_audio_log(audio_log)
    if log is None:
        return {"audio_check": {"score": None, "reason": "the replay kept no audio log"}}
    if not log.get("contexts") and log.get("media_elements_playing"):
        return {"audio_check": {"score": None, "build_unmeasured": True, "reason": (
            "the build plays <audio>/<video> elements straight to the speakers, which the replay cannot "
            "hear; route sound through an AudioContext so it is measured")}}
    # A fresh AudioContext starts a few tenths of a second after the page asks for it; allow that much.
    best = max((audio_track.compare_audio(source, log["rows"], offset=shift / 10) for shift in range(-4, 2)),
               key=lambda result: result.get("score") or 0.0)
    best["reference"] = audio_track.describe(source)
    if best.get("score") is None:
        best["build_unmeasured"] = True  # the source has sound and the build gave too little to compare
    return {"audio_check": best}


def _snapshot_receipt(snapshot: Path, out: Path) -> dict:
    """Persist the actual served snapshot identity before its temporary directory is removed."""
    tree = hashlib.sha256()
    files = []
    for path in sorted(p for p in snapshot.rglob("*") if p.is_file()):
        relative = path.relative_to(snapshot).as_posix()
        digest = hashlib.sha256()
        size = 0
        tree.update(relative.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
                tree.update(chunk)
        tree.update(b"\0")
        files.append({"path": relative, "bytes": size, "sha256": digest.hexdigest()})
    identity = {"schema": "replay-snapshot.v1", "tree_sha256": tree.hexdigest(),
                "file_count": len(files), "total_bytes": sum(row["bytes"] for row in files),
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "replay-snapshot.json"
    receipt.write_text(json.dumps({**identity, "files": files}, indent=2) + "\n", encoding="utf-8")
    return {**identity, "receipt": str(receipt.resolve())}


class ReplayCompareService:
    def __init__(self, run_dir: Path, candidate: Path, runner: Callable[[dict, float], None] = run_replay_job,
                 *, align_videos: bool = False, desktop_browser: bool = False):
        self.desktop_browser = desktop_browser
        self.run_dir = run_dir.resolve()
        self.candidate = candidate.resolve()
        self._runner = runner
        # Replay exactly as an aligned evaluation does (see evaluation.sessions.run_browser).
        self.align_videos = align_videos
        self._lock = threading.Lock()
        self._scorers: dict[tuple[str, int], Any] = {}
        self._jobs: dict[str, dict[str, Any]] = {}

    def replay_compare(self, seconds: int | None = None, every_seconds: int = 10, project: str = ".",
                       recording_id: str = "", segments: bool = False, max_parallel: int = 3) -> dict[str, Any]:
        """Replay the reference inputs against your build exactly like the evaluator (headless,
        no clicks, the evaluator's checkpoint) and compare it with the recording.

        Returns side-by-side sheets every `every_seconds` (reference left, your build right) to open
        with your image viewer, mean brightness per sample, replay diagnostics, and the story-beat
        check: every expected beat (see beat_timeline) graded on_time / early / late / missing, with
        `first_missed_beat` first. `seconds` defaults to 60, or to the whole recording with `segments`.
        `recording_id` picks one of several public recordings by folder name (default: the first); each
        replay starts from that recording's evaluator checkpoint.

        `segments: true` replays checkpoint-to-checkpoint slices concurrently (`max_parallel`,
        default 3), each starting your build with ?checkpoint=<reference checkpoint id>, so a
        full-length check takes about the longest slice + 20 s instead of the whole recording.
        The full single replay remains the authoritative check before completion.

        A call returns within about 4 minutes. A longer replay (or one queued behind another replay)
        answers `status: running` with a `replay_id`; collect its report with replay_result.
        """
        sessions = recording_sessions(self.run_dir)
        if recording_id:
            sessions = [path for path in sessions if path.name == recording_id]
        if not sessions:
            raise ReplayCompareError("no public recording session with an input trace is bound to this run")
        session = sessions[0]
        if seconds is None:
            seconds = int(min(MAX_SECONDS, _duration(session))) if segments else 60
        if not 5 <= int(seconds) <= MAX_SECONDS:
            raise ReplayCompareError(f"seconds must be between 5 and {MAX_SECONDS}")
        if not 2 <= int(every_seconds) <= 120 or int(seconds) / int(every_seconds) > 40:
            raise ReplayCompareError("every_seconds must be 2-120 and give at most 40 samples")
        if not 1 <= int(max_parallel) <= MAX_PARALLEL:
            raise ReplayCompareError(f"max_parallel must be between 1 and {MAX_PARALLEL}")
        project_dir = (self.candidate / project).resolve()
        if not project_dir.is_relative_to(self.candidate) or not (project_dir / "index.html").is_file():
            raise ReplayCompareError("project must be a directory inside this workspace containing index.html")
        if not self._lock.acquire(blocking=False):
            raise ReplayCompareError("a replay is already running; collect it with replay_result first")
        job: dict[str, Any] = {"id": f"replay-{len(self._jobs) + 1}", "recording": session.name,
                               "seconds": int(seconds), "started": time.monotonic(), "done": threading.Event()}
        self._jobs[job["id"]] = job

        def work() -> None:
            try:
                job["report"] = self._compare(session, project_dir, int(seconds), int(every_seconds),
                                              segments, int(max_parallel))
            except Exception as exc:  # noqa: BLE001 - raised to the agent when it collects the replay
                job["error"] = exc
            finally:
                self._lock.release()
                job["done"].set()

        # Not a daemon: on shutdown the server waits for the replay, whose limit stops a wedged browser.
        threading.Thread(target=work, name=job["id"]).start()
        return self._collect(job, CALL_WAIT_SECONDS)

    def replay_result(self, replay_id: str = "", wait_seconds: int = CALL_WAIT_SECONDS) -> dict[str, Any]:
        """Collect a replay_compare that answered `status: running`: waits up to `wait_seconds`
        (at most 240) and returns its report, or `status: running` again while it is still going.
        `replay_id` defaults to the newest replay."""
        job = self._jobs.get(replay_id) if replay_id else next(reversed(self._jobs.values()), None)
        if job is None:
            raise ReplayCompareError(f"no replay {replay_id!r}; start one with replay_compare" if replay_id
                                     else "no replay has been started; start one with replay_compare")
        return self._collect(job, min(max(0, int(wait_seconds)), CALL_WAIT_SECONDS))

    def _collect(self, job: dict[str, Any], wait: float) -> dict[str, Any]:
        if not job["done"].wait(wait):
            return {"status": "running", "replay_id": job["id"], "recording": job["recording"],
                    "replayed_seconds": job["seconds"], "elapsed_seconds": round(time.monotonic() - job["started"]),
                    "next": "Call replay_result with this replay_id to wait for the report. A new replay_compare "
                            "is refused until this one finishes."}
        if "error" in job:
            raise job["error"]
        return job["report"]

    def _compare(self, session: Path, project_dir: Path, seconds: int, every: int, segments: bool,
                 max_parallel: int) -> dict[str, Any]:
        if segments:
            # The batch is one machine-wide heavy job; its slices run in parallel inside that slot.
            label = f"replay_compare segments {self.run_dir.parent.name}/{self.run_dir.name}"
            try:
                with heavy_job(label, max_wait_seconds=QUEUE_LIMIT_SECONDS):
                    return self._run_segments(session, project_dir, seconds, every, max_parallel)
            except HeavyJobQueueTimeout as exc:
                raise ReplayCompareError(f"{exc} Retry later, or continue and compare after it finishes.") from None
        return self._run(session, project_dir, seconds, every)

    def beat_timeline(self) -> dict[str, Any]:
        """The story beats replay_compare grades and the reference checkpoints segment replays
        start from, derived from game_design.json. Each beat has a reference time `t_ref` (the
        recording frame that shows it) and the window in which your build must report it."""
        timeline = beat_timeline_for(self.run_dir)
        return {
            "page_contract": PAGE_CONTRACT,
            "checkpoints": [{key: item[key] for key in ("id", "t", "phase", "description")}
                            for item in timeline["checkpoints"]],
            "beats": [{key: beat[key] for key in ("id", "kind", "text", "label", "t_ref", "window_s", "requirement_ids")
                       if key != "label" or not beat["text"]} for beat in timeline["beats"]],
            "notes": timeline["notes"],
        }

    def controls_check(self, checkpoint: str = "") -> dict:
        """Play your build by hand, scripted: click into it, move the mouse, hold W/A/S/D, push a gamepad's
        sticks, and report what a person would run into (about 40 s).

        The replay only presses the recorded keys, so none of this shows in `replay_compare`. Checks: the
        click captures the mouse; mouse right turns right, proportionally, and back again; up looks up and
        the pitch stops before flipping; nothing moves with no input; W/S/A/D move forward/back/left/right
        of the camera, start promptly, stop when released, and a diagonal is not faster; a gamepad's left
        stick moves, its right stick turns, and half a push turns slower. `feel` holds the measured numbers
        (degrees per mouse pixel, walking speed, start delay, stop time, stick turn rate) to tune against
        `player_camera` in the contract. Without your scene probe the same gestures are filmed and read
        from the picture: directions only. `checkpoint` starts the build at `?checkpoint=<id>`."""
        from bench_builder import controls_probe

        contract = story_beats.load_contract(self.run_dir) or {}
        mode, speed = controls_probe.camera_mode(contract)
        if mode is None:
            return {"status": "skipped", "reason": "the contract's player_camera is not first or third person"}
        out = self.candidate / "verification" / "controls-check" / time.strftime("%Y%m%dT%H%M%S")
        from bench_builder.builder_progress import game_version
        from bench_builder.feel_track import look_against_source, run_feel_track
        from bench_builder.self_check import record_controls

        with self._lock:
            version = game_version(self.candidate)[0]
            probe = controls_probe.run_controls_probe(self.candidate, out, mode=mode, walk_speed_mps=speed,
                                                      checkpoint=checkpoint or None)
            # A check from load is the one completion asks for (bench_builder.self_check).
            entry = record_controls(self.candidate, version, checkpoint, probe, self._display_path(out))
            return {**look_against_source(probe, run_feel_track(self.run_dir)),
                    "self_check": {key: entry[key] for key in ("build_version", "checkpoint", "playable", "responds")}}

    def grade_match(self, replay_dir: str = "", windows: list[list[float]] | None = None,
                    every_seconds: float = 2.0, hud_margin: float = 0.15) -> dict:
        """Fit the colour grade that moves your build's replay toward the reference: exposure, gamma,
        black/white points and colour cast per time window, plus a 17³ LUT.

        `replay_dir` is a replay_compare output (default: the newest). `windows` are
        [[start, end], ...] clip seconds; pass your zones' time ranges to get one LUT per zone
        (default: 30 s windows). Frames are paired every `every_seconds`; black privacy boxes and the
        outer `hud_margin` of the frame are ignored. Writes grade.cube, grade-lut.png (three.js
        LUTImageLoader strip), per-window LUTs, preview sheets and report.json under
        verification/grade-match/<time>/ and returns before/after distances. Takes about 20-60 s.
        """
        from bench_builder.grade_match import grade_match

        source, reference = self._replay_source(replay_dir)
        if not self._lock.acquire(blocking=False):
            raise ReplayCompareError("a replay is running; run grade_match after it finishes")
        try:
            output = self.candidate / "verification" / "grade-match" / time.strftime("%Y%m%dT%H%M%S")
            return grade_match(source, reference, output, windows=windows,
                               every_seconds=every_seconds, hud_margin=hud_margin, display_root=self.candidate)
        finally:
            self._lock.release()

    def rule_probes(self, probe_ids: list[str] | None = None, rerun: bool = False) -> dict:
        """Run the contract's scripted rule probes against your build now: each starts the build at a
        checkpoint, plays its scripted inputs and reads `window.__gameState`, the same way the review
        does. Returns pass/fail/inconclusive counts and one line per probe (failed first). A probe is
        inconclusive when the state it reads is missing: expose that state rather than leaving it.

        Verdicts are kept per build version: a requirement with probes counts as passed in your progress
        only once its probes passed on the build as it stands, so run them again after every change. By
        default a call runs the probes that have no result on this build yet, for about three minutes, and
        lists the rest in `remaining`: call again until it is empty. `probe_ids` picks probes; `rerun`
        runs them even when this build already has their result."""
        from bench_builder import rule_probes as probes
        from bench_builder.builder_progress import game_version
        from bench_builder.self_check import probe_results, record_probes

        contract = story_beats.load_contract(self.run_dir) or {}
        listed = [probe for probe in contract.get("rule_probes") or [] if isinstance(probe, dict)]
        if not listed:
            raise ReplayCompareError("this contract has no rule probes")
        known = {str(probe.get("id")) for probe in listed}
        unknown = sorted(set(probe_ids or ()) - known)
        if unknown:
            raise ReplayCompareError(f"no such rule probe: {', '.join(unknown[:5])}")
        if not self._lock.acquire(blocking=False):
            raise ReplayCompareError("a replay is running; run rule_probes after it finishes")
        try:
            version = game_version(self.candidate)[0]
            done = probe_results(self.candidate)
            chosen = [probe for probe in listed if (str(probe.get("id")) in probe_ids if probe_ids else True)
                      and (rerun or probe_ids or not version
                           or (done.get(str(probe.get("id"))) or {}).get("build_version") != version)]
            output = self.candidate / "verification" / "rule-probes" / time.strftime("%Y%m%dT%H%M%S")
            results: list[dict] = []
            remaining: list[str] = []
            started = time.monotonic()
            for index, probe in enumerate(chosen):
                if results and time.monotonic() - started > RULE_PROBE_BUDGET_SECONDS:
                    remaining = [str(item.get("id")) for item in chosen[index:]]
                    break
                ran = probes.run_probes({**contract, "rule_probes": [probe]}, self.candidate, output / f"{index:03d}")
                results += ran
                record_probes(self.candidate, version, ran, self._display_path(output))
            summary = probes.merge_probe_results({}, results)["rule_probes"]
            order = ("fail", "inconclusive", "pass")
            on_build = [entry for key, entry in probe_results(self.candidate).items()
                        if key in known and entry.get("build_version") == version]
            return {"build_version": version, "counts": summary["counts"], "total": summary["total"],
                    "probes": sorted(({key: probe.get(key) for key in ("id", "requirement_id", "verdict", "reason")}
                                      for probe in summary["probes"]), key=lambda probe: order.index(probe["verdict"])),
                    "remaining": remaining,
                    "this_build": {"probes": len(known), "run": len(on_build),
                                   "passed": sum(entry.get("verdict") == "pass" for entry in on_build)},
                    "output": self._display_path(output)}
        finally:
            self._lock.release()

    def _replay_source(self, replay_dir: str) -> tuple[Path, Path]:
        """A replay_compare output folder (default: the newest) and the reference video it replayed."""
        if replay_dir:
            source = (self.candidate / replay_dir).resolve()
            if not source.is_relative_to(self.candidate):
                raise ReplayCompareError("replay_dir must be a replay_compare output inside this workspace")
        else:
            root = self.candidate / "verification" / "replay-compare"
            outputs = sorted(path for path in root.iterdir() if (path / "report.json").is_file()) if root.is_dir() else []
            if not outputs:
                raise ReplayCompareError("no replay_compare output yet; run replay_compare first")
            source = outputs[-1]
        if not (source / "report.json").is_file():
            raise ReplayCompareError("replay_dir has no report.json; pass a replay_compare output directory")
        recording = json.loads((source / "report.json").read_text(encoding="utf-8")).get("recording")
        sessions = recording_sessions(self.run_dir)
        session = next((path for path in sessions if path.name == recording), sessions[0] if sessions else None)
        reference = reference_video(session) if session is not None else None
        if reference is None:
            raise ReplayCompareError("the reference recording for this replay is not bound to this run")
        return source, reference

    def look_fit(self, replay_dir: str = "", times: list[float] | None = None, hud_margin: float = 0.12,
                 query: str = "") -> dict:
        """Fit the build's look numbers to the reference frames: sun direction, sky, haze, exposure, grade,
        and each surface's colour, roughness, dirt and wetness, searched automatically until the build's
        frames match the reference at the same moments and camera poses.

        Needs a build that draws through `createLook()` (lib/render-kit/look.js) and a replay with the
        scene probe. `replay_dir` is a replay_compare output (default: the newest); `times` are clip
        seconds to fit on (default: eight spread over the replay); pick moments whose surroundings exist
        when the page loads, or pass `query` (for example `checkpoint=<id>`) to load another state.
        `hud_margin` is the outer fraction of the frame left out. Writes the fitted `look.json` into the
        project root (the previous one is kept beside the report) and a reference/before/after sheet
        under verification/look-fit/<time>/; returns before/after differences per shot. Takes one to
        three minutes. It tunes numbers only: wrong geometry or a wrong surface type stays a difference.
        """
        from bench_builder import look_fit as fitter
        from bench_builder.program_bench import _copy_candidate_preview_snapshot
        from bench_builder.spatial_compare import load_probe_log

        source, reference = self._replay_source(replay_dir)
        samples = load_probe_log(source / PROBE_NAME)
        if not samples:
            raise ReplayCompareError("this replay has no scene probe log: install the scene probe "
                                     "(installSceneProbe in lib/render-kit/spatial.js) and replay again")
        seconds = json.loads((source / "report.json").read_text(encoding="utf-8")).get("replayed_seconds")
        wanted = [float(t) for t in times] if times else fitter.spread_times(samples, end=seconds)
        if not self._lock.acquire(blocking=False):
            raise ReplayCompareError("a replay is running; run look_fit after it finishes")
        try:
            output = self.candidate / "verification" / "look-fit" / time.strftime("%Y%m%dT%H%M%S")
            output.mkdir(parents=True, exist_ok=True)
            shots = []
            for index, shot in enumerate(fitter.shots_from_probe(samples, wanted)):
                frame = _frame(reference, shot["t"], output / f"reference-{index:02d}.jpg")
                if frame is not None:
                    shots.append({**shot, "reference": frame})
            if not shots:
                raise ReplayCompareError("no requested time has both a probe sample and a reference frame")
            label = f"look_fit {self.run_dir.parent.name}/{self.run_dir.name}"
            try:
                with heavy_job(label, max_wait_seconds=QUEUE_LIMIT_SECONDS), \
                        tempfile.TemporaryDirectory(prefix="gbb-look-fit-") as temporary:
                    snapshot = Path(temporary) / "snapshot"
                    _copy_candidate_preview_snapshot(self.candidate, snapshot, engine="webgame")
                    report = fitter.fit_look(snapshot, shots, output, query=query, margin=float(hud_margin))
            except HeavyJobQueueTimeout as exc:
                raise ReplayCompareError(f"{exc} Retry later.") from None
            except fitter.LookFitError as exc:
                raise ReplayCompareError(str(exc)) from None
            target = self.candidate / fitter.LOOK_FILE
            if target.is_file() and not target.is_symlink():
                shutil.copy2(target, output / "look-before.json")
            if not target.is_symlink():
                shutil.copy2(output / fitter.LOOK_FILE, target)
            return {**report, "look": self._display_path(target), "sheet": self._display_path(Path(report["sheet"])),
                    "next": "look.json in the project root now holds the fitted numbers; createLook({ look: "
                            "'look.json' }) loads them. Open the sheet (reference, before, after per row), then "
                            "run replay_compare: the scorecard's look should rise. What still differs is "
                            "geometry, a wrong surface type, or content the look does not cover."}
        finally:
            self._lock.release()

    def replay_to(self, output_dir: Path, *, seconds: int, every_seconds: int, recording_id: str = "",
                  stall_ms: float | None = None) -> dict:
        """Host-side replay of the whole build into ``output_dir`` (used by independent reviews).

        ``recording_id`` picks the public recording (default: the first one). With ``stall_ms``, a replay
        whose inputs ran later than that answers with its timing alone, before the comparisons are run."""
        sessions = recording_sessions(self.run_dir)
        if recording_id:
            sessions = [path for path in sessions if path.name == recording_id]
        if not sessions:
            raise ReplayCompareError("no public recording session with an input trace is bound to this run")
        with self._lock:
            return self._run(sessions[0], self.candidate, int(seconds), int(every_seconds), output_dir=output_dir,
                             stall_ms=stall_ms)

    def _job(self, snapshot: Path, checkpoint: dict | None, trace: Path, out: Path, scratch: Path,
             session: Path | None = None, start: float = 0.0) -> dict:
        from bench_builder.gamepad_replay import session_gamepad

        gamepad = session_gamepad(session) if session is not None else None
        return {
            **({"gamepad": str(gamepad), "gamepad_start": float(start)} if gamepad else {}),
            "project": str(snapshot), "checkpoint": checkpoint, "trajectory": str(trace),
            "video": str(out / "recording.webm"), "screenshot": str(out / "candidate-last.png"),
            "trace": str(scratch / "trace.zip"), "diagnostics": str(out / "replay.diagnostics.json"),
            "beats": str(out / "beats.json"), "probe": str(out / PROBE_NAME), "align_videos": self.align_videos,
            "state": str(out / "state.json"), "random_seed": 1,      # what replay_repeat compares between replays
            "audio": str(out / AUDIO_LOG_NAME),
            "desktop_browser": self.desktop_browser,
        }

    def _replay(self, job: dict, seconds: float) -> float:
        """Run one replay job; returns its wall seconds or raises an agent-safe ReplayCompareError."""
        from bench_builder.evaluation.sessions import replay_clock_hz

        # An aligned replay steps frame by frame; on the fixed-step clock a slow build plays in slow motion.
        # Either way the replay may take up to four times the recording, up to the harness's own cut-off.
        slowdown = ALIGNED_SLOWDOWN if self.align_videos else REPLAY_SLOWDOWN_LIMIT if replay_clock_hz() else 1
        limit = seconds * slowdown + REPLAY_OVERHEAD_SECONDS
        started = time.monotonic()
        try:
            self._runner(job, limit)
        except subprocess.TimeoutExpired:
            raise ReplayCompareError(
                f"replay did not finish within {limit:.0f} s and was stopped. The page may be stalling "
                "(very long frames) or the host is overloaded; retry once, then profile the build") from None
        except subprocess.CalledProcessError as exc:  # the agent needs the reason to fix its build
            detail = (exc.stderr or "").strip().splitlines()[-1:] or [f"exit {exc.returncode}"]
            raise ReplayCompareError(f"replay failed: {detail[0][:500]}") from None
        return time.monotonic() - started

    def _samples(self, session: Path, rows: list[dict], out: Path) -> list[dict]:
        """Reference/candidate frame pairs for ``rows`` ({t, video, at, label}), extracted in parallel."""
        reference = reference_video(session)

        def grab(numbered: tuple[int, dict]) -> dict:
            index, row = numbered
            ref = _frame(reference, row["t"], out / f"ref-{index:02d}.jpg") if reference is not None else None
            cand = _frame(row["video"], row["at"], out / f"cand-{index:02d}.jpg") if row["video"] else None
            return {"t": row["t"], "label": row.get("label", ""), "segment": row.get("segment"), "reference": ref,
                    "candidate": cand, "reference_brightness": _luma(ref), "candidate_brightness": _luma(cand)}

        with ThreadPoolExecutor(max_workers=FRAME_WORKERS) as pool:
            return list(pool.map(grab, enumerate(rows)))

    def _run(self, session: Path, project_dir: Path, seconds: int, every: int,
             output_dir: Path | None = None, stall_ms: float | None = None) -> dict:
        # Replays from builders, reviews and evaluations share one machine-wide slot limit.
        label = f"replay_compare {self.run_dir.parent.name}/{self.run_dir.name}"
        try:
            with heavy_job(label, max_wait_seconds=QUEUE_LIMIT_SECONDS) as slot:
                return self._replay_and_compare(session, project_dir, seconds, every, output_dir, slot,
                                                **({} if stall_ms is None else {"stall_ms": stall_ms}))
        except HeavyJobQueueTimeout as exc:
            raise ReplayCompareError(f"{exc} Retry later, or continue and compare after it finishes.") from None

    def _replay_and_compare(self, session: Path, project_dir: Path, seconds: int, every: int,
                            output_dir: Path | None, slot: HeavyJobSlot, stall_ms: float | None = None) -> dict:
        from bench_builder.program_bench import _copy_candidate_preview_snapshot

        stamp = time.strftime("%Y%m%dT%H%M%S")
        out = output_dir or self.candidate / "verification" / "replay-compare" / stamp
        out.mkdir(parents=True, exist_ok=True)
        checkpoint = _checkpoint_for(self.run_dir, session.name)
        timeline = beat_timeline_for(self.run_dir)
        started = time.monotonic()
        for again in (False, True):
            with tempfile.TemporaryDirectory(prefix="gbb-replay-compare-") as temporary_dir:
                temporary = Path(temporary_dir)
                trace = truncated_session(session, temporary / "session", float(seconds))
                snapshot = temporary / "snapshot"
                _copy_candidate_preview_snapshot(project_dir, snapshot, engine="webgame")
                snapshot_identity = _snapshot_receipt(snapshot, out)
                self._replay(self._job(snapshot, checkpoint, trace, out, temporary, session), seconds)
            timing = _input_timing(out)
            # A replay slowed by a busy machine keeps its inputs and its camera exact, not its pictures: the video
            # loses frames, and the same files scored scene 0.85 at 0.78x where they score 0.92. Once more, then
            # it stands (a build whose own frames are too slow is slow twice, and a player gets that).
            if again or float((timing.get("replay_clock") or {}).get("speed") or 1) >= SLOW_REPLAY:
                break
        timing = {**timing, **({"replayed_again": True} if again else {})}
        if stall_ms is not None and (timing.get("max_input_lateness_ms") or 0) > stall_ms:
            # The caller replays again: the comparisons of a stalled replay would be thrown away.
            return {"recording": session.name, "replayed_seconds": seconds, "stalled": True,
                    "candidate_snapshot": snapshot_identity, **timing}
        offset = _video_offset(out)
        candidate_video = _candidate_video(out)
        from bench_builder.replay_fidelity import scene_dropouts
        scene_frames = scene_dropouts(reference_video(session), candidate_video, offset, seconds)
        samples = self._samples(session, [{"t": t, "video": candidate_video, "at": t + offset}
                                          for t in _sample_times(0, seconds, every, seconds)], out)
        fidelity = self._fidelity(session, reference_video(session), samples, seconds)
        sheets = self._sheets(samples, out)
        beats = story_beats.score_beats(timeline["beats"], story_beats.load_beat_log(out / "beats.json"),
                                        horizon=float(seconds))
        spatial = self._spatial(out / PROBE_NAME)
        layouts = self._layouts(out)
        rooms = self._rooms(samples, out)
        try:
            session_meta = json.loads((session / "session_metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            session_meta = {}
        min_motion_bins = 3 if ((session_meta.get("source") or {}).get("creation_origin") and seconds < 6) else None
        channels = channel_checks(reference_video(session), candidate_video, out / AUDIO_LOG_NAME, offset, seconds,
                                  trace=session / "input.jsonl", min_motion_bins=min_motion_bins)
        from bench_builder.gamepad_replay import session_gamepad

        report = {
            "recording": session.name, "checkpoint": (checkpoint or {}).get("id"), "replayed_seconds": seconds,
            # True when the recording's analog stick values were played through the Gamepad API as well.
            "analog_sticks": bool(session_gamepad(session)),
            "candidate_snapshot": snapshot_identity,
            "first_missed_beat": beats["first_missed"], "beats_summary": beats["summary"],
            "wall_seconds": round(time.monotonic() - started, 1), "video_offset_seconds": offset,
            "scene_frame_check": scene_frames,
            "queued_seconds": slot.waited_seconds, "queued_behind": slot.queued_behind,
            **timing,
            "sheets": [self._display_path(p) for p in sheets],
            "candidate_video": self._display_path(candidate_video),
            **self._brightness(samples),
            "fidelity_metric": fidelity,
            "page_errors": _page_errors(out),
            "beats": beats,
            "probe_log": str(out / PROBE_NAME) if (out / PROBE_NAME).is_file() else None,
            **({"spatial": spatial} if spatial else {}),
            **({"layout_sheets": [self._display_path(p) for p in layouts]} if layouts else {}),
            **({"room_check": rooms} if rooms else {}),
            **channels,
            "how_to_read": HOW_TO_READ,
        }
        report = {"scorecard": scorecard(report, _previous_report(out, session.name, seconds)), **report}
        repeat = _repeat(out, report)
        if repeat:                                   # the same files replayed before: the camera and the game's state, moment for moment
            report["repeat"] = repeat
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    def _run_segments(self, session: Path, project_dir: Path, horizon: int, every: int, max_parallel: int) -> dict:
        from bench_builder.program_bench import _copy_candidate_preview_snapshot

        timeline = beat_timeline_for(self.run_dir)
        plan = story_beats.segment_plan(timeline["checkpoints"], timeline["beats"], float(horizon))
        startup = _checkpoint_for(self.run_dir, session.name)
        # Not under replay-compare/: replay-fidelity windows accept only the full replay as evidence.
        out = self.candidate / "verification" / "replay-segments" / time.strftime("%Y%m%dT%H%M%S")
        started = time.monotonic()
        results: dict[int, dict] = {}
        with tempfile.TemporaryDirectory(prefix="gbb-replay-segments-") as temporary_dir:
            temporary = Path(temporary_dir)
            snapshot = temporary / "snapshot"
            _copy_candidate_preview_snapshot(project_dir, snapshot, engine="webgame")
            snapshot_identity = _snapshot_receipt(snapshot, out)
            jobs = []
            for segment in plan:
                name = f"{segment['index']:02d}-{segment['checkpoint'] or 'start'}"
                segment_out = out / "segments" / name
                segment_out.mkdir(parents=True, exist_ok=True)
                scratch = temporary / name
                trace = sliced_session(session, scratch / "session", segment["start"], segment["replay_end"])
                checkpoint = startup if segment["checkpoint"] is None else {"id": segment["checkpoint"]}
                jobs.append((segment, segment_out, self._job(snapshot, checkpoint, trace, segment_out, scratch,
                                                             session, float(segment["start"]))))

            def replay(item: tuple[dict, Path, dict]) -> None:
                segment, segment_out, job = item
                try:
                    wall = self._replay(job, segment["replay_end"] - segment["start"])
                    results[segment["index"]] = {"wall_seconds": round(wall, 1), "error": None}
                except ReplayCompareError as exc:
                    results[segment["index"]] = {"wall_seconds": None, "error": str(exc)}

            # Longest slices first keeps the parallel makespan close to the longest slice.
            ordered = sorted(jobs, key=lambda item: item[0]["replay_end"] - item[0]["start"], reverse=True)
            with ThreadPoolExecutor(max_workers=max_parallel) as pool:
                list(pool.map(replay, ordered))
        replay_wall = time.monotonic() - started
        by_id = {beat["id"]: beat for beat in timeline["beats"]}
        rows, segment_reports, items, unexpected = [], [], [], []
        instrumented = False
        for segment, segment_out, _job in jobs:
            result = results[segment["index"]]
            emitted = (story_beats.load_beat_log(segment_out / "beats.json", offset=segment["start"])
                       if result["error"] is None else None)
            instrumented = instrumented or bool(emitted)
            scored = story_beats.score_beats(
                [by_id[key] for key in segment["beat_ids"]], emitted, horizon=segment["replay_end"],
                unchecked_reason="" if result["error"] is None else "segment replay failed",
                unexpected_before=segment["end"], timeline=timeline["beats"])
            for item in scored["items"]:
                item["segment"] = segment["index"]
            items.extend(scored["items"])
            unexpected.extend(scored["unexpected"])
            restored = None
            if segment["checkpoint"] is not None and emitted:
                restored = any(beat["kind"] == story_beats.CHECKPOINT_KIND and beat["id"] == segment["checkpoint"]
                               for beat in emitted)
            video = _candidate_video(segment_out) if result["error"] is None else None
            offset = _video_offset(segment_out)
            rows.extend({"t": t, "video": video, "at": t - segment["start"] + offset, "segment": segment["index"],
                         "label": f"seg {segment['index']} from {segment['checkpoint'] or 'start'}"}
                        for t in _sample_times(segment["start"], segment["end"], every, horizon))
            segment_reports.append({
                "index": segment["index"], "checkpoint": segment["checkpoint"] or (startup or {}).get("id"),
                "start_seconds": segment["start"], "end_seconds": segment["end"],
                "replayed_until_seconds": segment["replay_end"], "status": "failed" if result["error"] else "ok",
                "error": result["error"], "wall_seconds": result["wall_seconds"], "checkpoint_restored": restored,
                **_input_timing(segment_out), "beats_summary": scored["summary"],
                "first_missed_beat": scored["first_missed"],
                "candidate_video": self._display_path(video) if video else None,
                "page_errors": _page_errors(segment_out) if result["error"] is None else None,
            })
        samples = self._samples(session, rows, out)
        sheets = self._sheets(samples, out)
        # Story order, not slice order: a wide window can put a beat in an earlier slice than a sooner one.
        items.sort(key=lambda item: (item["t_ref"], item["id"]))
        beats = story_beats.summarize(items, instrumented=instrumented, unexpected=unexpected,
                                      beats_after_horizon=sum(b["t_ref"] >= horizon for b in timeline["beats"]))
        not_restored = [r["checkpoint"] for r in segment_reports if r["checkpoint_restored"] is False]
        notes = list(timeline["notes"])
        if len(plan) == 1:
            notes.append("no reference checkpoint could start a segment, so this was one full-length replay")
        report = {
            "recording": session.name, "mode": "segments", "authoritative": False, "notes": notes,
            "candidate_snapshot": snapshot_identity,
            "first_missed_beat": beats["first_missed"], "beats_summary": beats["summary"],
            "replayed_seconds": horizon, "wall_seconds": round(time.monotonic() - started, 1),
            "replay_wall_seconds": round(replay_wall, 1),
            "serial_replay_seconds": round(sum(r["wall_seconds"] or 0 for r in segment_reports), 1),
            "max_parallel": max_parallel,
            "checkpoints_not_restored": not_restored,
            "segments": segment_reports,
            "sheets": [self._display_path(p) for p in sheets],
            **self._brightness(samples),
            "beats": beats,
            "how_to_read": HOW_TO_READ + (
                " Segments start from restored checkpoints, so they cannot show drift that builds up across a "
                "checkpoint; run replay_compare without segments over the full length before declaring completion. "
                "A segment with checkpoint_restored false did not report {kind: \"checkpoint\", id}: implement that "
                "?checkpoint before trusting its beats."),
        }
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    def _spatial(self, probe: Path) -> dict | None:
        """The replay's scene probe against the contract (None when the contract has nothing spatial)."""
        from bench_builder.spatial_compare import compare_run

        try:
            from bench_builder.feel_track import run_feel_track

            contract = story_beats.load_contract(self.run_dir) or {}
            return compare_run(contract, probe if probe.is_file() else None, feel=run_feel_track(self.run_dir))
        except Exception as exc:  # noqa: BLE001 - measurement never fails a replay
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}

    def _rooms(self, samples: list[dict], out: Path) -> dict | None:
        """The room-shape comparison the review makes, on this replay's sampled frames: how far the wall
        ahead, the side clearances and the ceiling are in the reference frame and in the build's."""
        import os

        if os.environ.get("GBB_DEPTH_LAYOUT", "on").casefold() == "off":
            return None
        from bench_builder.layout_metric import room_layout, room_summary
        from bench_builder.spatial_compare import view_camera

        try:
            contract = story_beats.load_contract(self.run_dir) or {}
            pairs = {float(s["t"]): (s["reference"], s["candidate"]) for s in samples
                     if s.get("reference") and s.get("candidate")}
            if not pairs:
                return None
            summary = room_summary(room_layout(pairs, out / "room-check", camera=lambda t: view_camera(contract, t)))
            for row in summary.get("worst") or []:
                if row.get("top_down"):
                    row["top_down"] = self._display_path(Path(row["top_down"]))
            return summary if summary.get("status") == "measured" else None
        except Exception as exc:  # noqa: BLE001 - measurement never fails a replay
            return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]}

    def _layouts(self, out: Path) -> list[Path]:
        """Each contract place drawn to scale beside the build's top-down captures of its shots."""
        from bench_builder.place_plan import layout_sheets
        from bench_builder.spatial_compare import probe_topdowns

        try:
            contract = story_beats.load_contract(self.run_dir) or {}
            if not contract.get("places"):
                return []
            return layout_sheets(contract, probe_topdowns(out / PROBE_NAME), out / "layout")
        except Exception:  # noqa: BLE001 - a layout sheet never fails a replay
            return []

    @staticmethod
    def _brightness(samples: list[dict]) -> dict:
        pairs = [s for s in samples if s["reference_brightness"] is not None and s["candidate_brightness"] is not None]
        return {
            "samples": [{"t": s["t"], **({"segment": s["segment"]} if s.get("segment") is not None else {}),
                         "reference_brightness": s["reference_brightness"],
                         "candidate_brightness": s["candidate_brightness"],
                         **({"fidelity_metric": s["fidelity_metric"], "fidelity_components": s["fidelity_components"]}
                            if s.get("fidelity_metric") is not None else {})} for s in samples],
            "mean_brightness_reference": round(sum(s["reference_brightness"] for s in pairs) / len(pairs), 1) if pairs else None,
            "mean_brightness_candidate": round(sum(s["candidate_brightness"] for s in pairs) / len(pairs), 1) if pairs else None,
        }

    def _display_path(self, path: Path) -> str:
        return path.relative_to(self.candidate).as_posix() if path.is_relative_to(self.candidate) else str(path)

    def _fidelity(self, session: Path, reference_video: Path | None, samples: list[dict], seconds: int) -> dict | None:
        """Deterministic frame similarity per sample and per fidelity window; a screen, not a verdict."""
        from bench_builder import replay_fidelity
        from bench_builder.independent_review import fidelity_requirement_rows, recording_duration

        if reference_video is None or not reference_video.is_file():
            return None
        try:
            key = (str(reference_video), reference_video.stat().st_mtime_ns)
            if key not in self._scorers:  # calibration decodes the reference once per server process
                duration = min(float(MAX_SECONDS), recording_duration(session))
                self._scorers[key] = replay_fidelity.reference_scorer(reference_video, session, duration)
            scorer = self._scorers[key]
            for sample in samples:
                if sample["reference"] is not None and sample["candidate"] is not None:
                    result = scorer.compare(sample["reference"], sample["candidate"])
                    sample["fidelity_metric"] = round(result["score"], 3)
                    sample["fidelity_components"] = {name: round(result[name], 3)
                                                     for name in replay_fidelity.COMPONENTS}
            return replay_fidelity.summarize(scorer, samples, fidelity_requirement_rows(seconds))
        except Exception as exc:  # noqa: BLE001 - the sheets stay useful without the metric
            return {"id": replay_fidelity.METRIC_ID, "error": f"{type(exc).__name__}: {exc}"[:300]}

    def _sheets(self, samples: list[dict], out: Path) -> list[Path]:
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        sheets = []
        for start in range(0, len(samples), ROWS_PER_SHEET):
            rows = samples[start:start + ROWS_PER_SHEET]
            sheet = Image.new("RGB", (TILE[0] * 2, TILE[1] * len(rows)), (20, 20, 20))
            draw = ImageDraw.Draw(sheet)
            for row, sample in enumerate(rows):
                for col, key in enumerate(("reference", "candidate")):
                    x, y = col * TILE[0], row * TILE[1]
                    if sample[key] is not None:
                        sheet.paste(Image.open(sample[key]).convert("RGB").resize(TILE), (x, y))
                    label = (f"{'REFERENCE' if col == 0 else 'YOUR BUILD'}  t={sample['t']:.0f}s  "
                             f"brightness={sample[key + '_brightness']}")
                    if col == 1 and sample.get("label"):
                        label += f"  ({sample['label']})"
                    if col == 1 and sample.get("fidelity_metric") is not None:
                        label += f"  fidelity={sample['fidelity_metric']:.2f}"
                    draw.rectangle([x, y, x + max(420, draw.textlength(label, font=font) + 12), y + 28],
                                   fill=(0, 0, 0))
                    draw.text((x + 6, y + 4), label, fill=(255, 220, 0), font=font)
            path = out / f"sheet-{start // ROWS_PER_SHEET + 1:02d}.jpg"
            sheet.save(path, quality=82)
            sheets.append(path)
        return sheets


def create_replay_compare_mcp_server(service: ReplayCompareService) -> Any:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    from bench_builder.mcp_annotations import LOCAL_WRITE, READ_ONLY

    guided: list[bool] = []  # the reading guide goes out with the first report of this session only

    def expose(method):
        @wraps(method)
        def call(**kwargs):
            try:
                result = method(**kwargs)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                raise ToolError(str(exc)) from exc
            if method.__name__ in ("replay_compare", "replay_result") and "status" not in result:
                result = brief(result, guide=not guided)
                guided.append(True)
            return result
        return call

    server = MCPServer("reference_replay")
    server.tool(name="replay_compare", annotations=LOCAL_WRITE)(expose(service.replay_compare))
    server.tool(name="replay_result", annotations=READ_ONLY)(expose(service.replay_result))
    server.tool(name="beat_timeline", annotations=READ_ONLY)(expose(service.beat_timeline))
    server.tool(name="grade_match", annotations=LOCAL_WRITE)(expose(service.grade_match))
    server.tool(name="look_fit", annotations=LOCAL_WRITE)(expose(service.look_fit))
    server.tool(name="rule_probes", annotations=LOCAL_WRITE)(expose(service.rule_probes))
    server.tool(name="controls_check", annotations=LOCAL_WRITE)(expose(service.controls_check))
    return server


def replay_compare_servers(run_dir: Path, candidate: Path, *, align_videos: bool = False
                           ) -> tuple[dict[str, Any], ...]:
    return ({
        "name": "reference_replay",
        "command": sys.executable,
        "args": [str(Path(__file__).resolve()), "--run-dir", str(run_dir.resolve()),
                 "--candidate", str(candidate.resolve()), "--stdio",
                 *(["--align-videos"] if align_videos else [])],
        "env": [],
    },)


def _completion_instructions(probes: bool = False) -> str:
    from bench_builder.independent_review import play_ceilings

    measured = ("how the build plays, measured: the scorecard's `play` channels from the review's own replay, the "
                "share of `controls_check` checks that pass, and rule probes when the contract has them")
    counts = (f"The review's percentage is 70% the requirement list (graded from frame pairs) and 30% {measured}. "
              "A build that looks right and cannot be steered does not complete. "
              if play_ceilings() is not None else
              f"The review grades the requirement list from frame pairs and reports beside it {measured}. The "
              "requirement percentage decides completion; the play score is reported with its weakest part so "
              "you can raise it. ")
    return (counts + "You do not have to claim completion to be reviewed: after eight turns without a review the "
            "Harness runs one on the build as it stands and sends you the findings. The latest review's findings "
            "are kept in `verification/latest-review.md`.\n"
            + ("`mcp__reference_replay__rule_probes` runs the contract's scripted rule probes against your build "
               "whenever you want, with the same checks the review uses.\n" if probes else "")
            + "Every completion claim is first checked on the build as it stands, before any review: "
            + ("a requirement with a scored probe counts as passed only once the probes passed it on this exact "
               "build (a call runs the probes without a result on this build for about three minutes; call it until "
               "`remaining` is empty), and " if probes else "")
            + "`controls_check` with no checkpoint must find the build steerable from load, so an opening cinematic "
            "gives way to play on a click or a key. Every change to the game is a new build: check again after your "
            "last change.\n")


def _clock_instructions() -> str:
    """What a builder must know about the replay's clock (nothing when replays follow the wall clock)."""
    from bench_builder.evaluation.sessions import replay_clock_hz

    hz = replay_clock_hz()
    if not hz:
        return ""
    return (
        "\n### The replay runs on a fixed-step clock\n\n"
        f"Every replay (yours and the evaluator's) drives the page's time itself: {hz} steps a second, one step "
        "per rendered frame. `performance.now()`, the `requestAnimationFrame` timestamp, `Date.now()`, "
        "`setTimeout` and `setInterval` all follow it, and each recorded input arrives on an exact step. A slow "
        "frame makes the replay take longer; it never skips time or delays an input. So:\n"
        "- The same build and the same inputs give the same replay, every time, on any machine. When two replays "
        "differ, your edits differ. Do not replay twice to \"check stability\", and do not build input-timing "
        "workarounds (input grids, timestamp resampling, rendering in a worker to protect the main thread).\n"
        "- Take all game time from `performance.now()` or the `requestAnimationFrame` timestamp on the main "
        "thread. A clock the replay cannot drive (a Worker's own timers, `AudioContext.currentTime`, video "
        "playback time) makes the game depend on the machine again. A worker may render, never simulate.\n"
        "- Advance the simulation by elapsed time, never by a constant per frame: the replay steps at "
        f"{hz} Hz and a player's screen at 60 to 144 Hz, and both must move, turn and animate at the same speed. "
        "A fixed simulation step with an accumulator is the simplest way to guarantee it.\n"
        "- Replay time zero is the moment your canvas is ready (two frames after it has a size): game time "
        "stops there and waits, however long the harness takes, and continues with the first step of the "
        "replay. So attach the canvas when the game can show the recording's first frame, start the game's "
        "clock at that moment, and let nothing depend on how long the page has been open.\n"
        "- `replay_clock.speed` in each report is game seconds per real second. Under 0.9 the build is too slow "
        "for a player (the replay still measures it exactly): make frames cheaper.\n"
    )


def prepare_replay_compare(prompt: str, *, run_dir: Path, candidate: Path, plugin_id: str, engine: str,
                           align_videos: bool = False, independent_review: bool = True,
                           creation_mode: bool = False) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Bind the tool for local MCP harnesses when the run has a public input trace."""
    if plugin_id != "own-agent" or engine != "webgame" or not recording_sessions(run_dir):   # Recreate-AAA's builds
        return prompt, ()
    from bench_builder.evaluation.sessions import replay_clock_hz

    pace = ("frame by frame on the reference's clock" if align_videos
            else "on a fixed-step clock" if replay_clock_hz() else "real time")
    length_hint = "5–10 s for quick checks" if creation_mode else "60–120 s for quick checks"
    prompt += (
        "\n\n## Replay against the reference\n\n"
        "The `reference_replay` MCP server (tool `mcp__reference_replay__replay_compare`) replays the recorded "
        f"inputs from t = 0 against your current build exactly like the evaluator (headless browser, {pace}, "
        "no clicks, the evaluator's checkpoint) and returns side-by-side sheets — reference left, your build "
        f"right — plus mean brightness per sample. Use it after every significant change ({length_hint}, "
        "the full length before declaring completion) and open the returned sheet images. It serves your "
        "project exactly like the evaluator, so `node_modules/` is NOT served: vendor every runtime library into "
        "the project (for example copy three.js and its addons into `lib/`) or the game will not load. A call "
        "returns within about four minutes: a longer replay, or one queued behind another replay, answers "
        "`status: running` with a `replay_id`; collect its report with `mcp__reference_replay__replay_result`.\n"
        + ("\n### What completion counts\n\n"
           + _completion_instructions(bool((story_beats.load_contract(run_dir) or {}).get("rule_probes")))
           if independent_review else "")
        + _clock_instructions()
        + (f"\nThis run has {len(recording_sessions(run_dir))} public recordings: pass `recording_id` (the "
           "recording's folder name) to replay one of them from its own checkpoint; without it the tool replays "
           "the first.\n" if len(recording_sessions(run_dir)) > 1 else "")
    )
    timeline = beat_timeline_for(run_dir)
    if not creation_mode or timeline.get("beats"):
        prompt += (
            "\n## Story beats\n\n"
            "`mcp__reference_replay__beat_timeline` lists the story beats derived from game_design.json — objective "
            "changes, prompts, subtitles and interactions — with the reference time and window of each. Report them "
            f"from the page: {PAGE_CONTRACT} Outside replays the array is inert. Every replay_compare report grades "
            "each beat on_time, early, late or missing and names `first_missed_beat`: fix that one first, since the "
            "beats after it usually depend on it (a player who misses the elevator never triggers the rest).\n"
        )
    prompt += (
        "\n"
        "`mcp__reference_replay__grade_match` fits a colour grade from a replay_compare output: exposure, gamma, "
        "black/white points and colour cast per time window, a 17³ LUT (`.cube` and a three.js PNG strip) and "
        "before/after colour and luminance distances. Fix gross exposure at the source first (lights, fog, "
        "`toneMappingExposure`), replay again and refit: a LUT only fits the build it was measured on. Then copy "
        "the `.cube` into your assets and apply it as the last post-processing "
        "pass: three's own `LUTCubeLoader` + `LUTPass` added after `OutputPass` (vendored into `lib/` like the "
        "rest of three; no new dependencies), with the HUD kept out of the pass. When windows differ strongly "
        "(`per_zone_recommended`), pass your zones' time ranges as `windows` and switch the LUT per zone "
        "instead of using one global grade.\n\n"
        + (
            "`mcp__reference_replay__controls_check` plays your build with mouse and `WASD` (clicks in, turns the "
            "camera, walks in all four directions) and reports look responsiveness, start delay, stop time, and "
            "diagonal speed. Run it whenever you touch input or the camera.\n"
            if creation_mode else
            "`mcp__reference_replay__controls_check` plays your build by hand, scripted (about 40 s): it clicks in, "
            "moves the mouse, holds W/A/S/D and pushes a virtual gamepad's sticks, then lists what a person would "
            "run into (no mouse capture, mouse does not turn the camera, an inverted axis, a strafe in the wrong "
            "direction, sliding after release, a faster diagonal, a stick read as a button) and the measured feel "
            "(degrees per mouse pixel, walking speed, start delay, stop time, stick turn rate). The replay presses "
            "recorded keys only, so its frames never show any of this; every independent review runs the same "
            "check. It applies to first- and third-person games.\n"
        )
    )
    if timeline["checkpoints"]:
        prompt += (
            "\n## Checkpoint segments\n\n"
            "Besides the startup entrance, `?checkpoint=<id>` must accept every `reference_checkpoints` id in "
            "game_design.json (times in beat_timeline): start in the state the reference shows at that checkpoint's "
            "time — position and facing along the route, active objective and HUD, companions, doors and story "
            "progress (earlier beats done, later ones pending) — then push `{kind: \"checkpoint\", id}`. "
            "`replay_compare` with `segments: true` replays checkpoint-to-checkpoint slices of the trace in parallel "
            "(`max_parallel`, default 3), each from its checkpoint, so a full-length check costs about the longest "
            "slice instead of the whole recording. Iterate with segments; the full single replay (`segments: false` "
            "over the full length) is the authoritative check — run it before declaring completion.\n"
        )
    return prompt, replay_compare_servers(run_dir, candidate, align_videos=align_videos)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--replay-worker"]:
        return _replay_worker(Path(argv[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--seconds", type=int, help="Run one comparison and print the report")
    parser.add_argument("--segments", action="store_true", help="With --seconds: replay checkpoint segments in parallel")
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--beats", action="store_true", help="Print the derived beat timeline and exit")
    parser.add_argument("--align-videos", action="store_true",
                        help="Replay exactly as an aligned evaluation does (see evaluation.sessions.run_browser)")
    args = parser.parse_args(argv)
    service = ReplayCompareService(args.run_dir, args.candidate, align_videos=args.align_videos)
    if args.beats:
        print(json.dumps(service.beat_timeline(), indent=2, ensure_ascii=False))
        return 0
    if args.seconds:
        report = service.replay_compare(seconds=args.seconds, segments=args.segments, max_parallel=args.max_parallel)
        while report.get("status") == "running":
            report = service.replay_result(report["replay_id"])
        print(json.dumps(report, indent=2))
        return 0
    if not args.stdio:
        parser.error("choose --stdio, --seconds or --beats")
    create_replay_compare_mcp_server(service).run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
