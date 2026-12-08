"""Translate explicit Matrix-Game conditioning into the native GameGym trace."""

from __future__ import annotations

from collections import Counter

from bench_builder import checkpoints, inferred_input, program_bench
from bench_builder.video_build_task import write_silent_session

from .models import read_json, write_json

KEYS = ("KeyW", "KeyS", "KeyA", "KeyD")
MOUSE_DEG_PER_PX = 0.1
FALLBACK_DEG_PER_MODEL_UNIT = 18.0


def compile_trace(actions, fps, duration, motion):
    events = []
    limit = min(len(actions["keyboard"]), round(duration * fps))
    keyboard, mouse = actions["keyboard"][:limit], actions["mouse"][:limit]
    held = set()
    for frame, row in enumerate([*keyboard, [0] * len(KEYS)]):
        pressed = {key for key, value in zip(KEYS, row) if value}
        for key in KEYS:
            if (key in held) != (key in pressed):
                event = inferred_input._key_event("key_press" if key in pressed else "key_release", key)
                events.append({"time_ns": round(frame * 1e9 / fps), **event})
        held = pressed

    spans = []
    start = None
    for frame, row in enumerate([*mouse, [0, 0]]):
        if any(row) and start is None:
            start = frame
        if not any(row) and start is not None:
            spans.append((start / fps, frame / fps))
            start = None
    basis = []
    pointer_locked = False
    for left, right in spans:
        confident = [
            (time, yaw, pitch) for time, yaw, pitch, usable in motion.get("samples", [])
            if usable and left <= time < right
        ]
        sample_fps = motion.get("sample_fps", 6)
        if len(confident) >= max(1, round((right - left) * sample_fps / 2)):
            basis.append({"start": left, "end": right, "source": "measured"})
            sample_rows = [
                {"t": time, "pan": yaw / 60, "tilt": pitch / 60, "confidence": 1}
                for time, yaw, pitch in confident
            ]
            control = [{"start": left, "end": right, "camera": "mouse"}]
            traced = inferred_input.trace(
                {"controls": {}, "mouse_deg_per_px": MOUSE_DEG_PER_PX, "control": control},
                {"rows": sample_rows, "fps": sample_fps}, 60,
            )
            for item in traced:
                if item.get("event") == "pointer_lock":
                    if pointer_locked:
                        continue
                    pointer_locked = True
                events.append(item)
        else:
            basis.append({"start": left, "end": right, "source": "estimated_from_conditioning"})
            if not pointer_locked:
                events.append({"time_ns": round(left * 1e9), "event": "pointer_lock", "locked": True})
                pointer_locked = True
            scale = FALLBACK_DEG_PER_MODEL_UNIT / MOUSE_DEG_PER_PX
            carry_x = carry_y = 0.0
            for frame in range(round(left * fps), round(right * fps)):
                pitch, yaw = mouse[frame]
                carry_x += yaw * scale
                carry_y += -pitch * scale
                dx, dy = round(carry_x), round(carry_y)
                if dx or dy:
                    carry_x -= dx
                    carry_y -= dy
                    events.append({"time_ns": round(frame * 1e9 / fps), "event": "mouse_move",
                                   "dx": dx, "dy": dy,
                                   "buttons": 0, "button_mask": 0, "pointer_locked": True})
    events.sort(key=lambda row: (row["time_ns"], 0 if row["event"] == "pointer_lock" else 1))
    for seq, event in enumerate(events):
        event["seq"] = seq
    if not any(event["event"] in {"key_press", "mouse_move"} for event in events):
        raise ValueError("World-model rollout has no playable input trace")
    return events, basis


def install_recording(project, round_id, actions_path, motion, observation, earlier_checkpoints, *, fixture=False):
    task_dir = project.package_dir
    name = f"wm-r{round_id:03d}"
    recording_id = f"imported-{name}"
    session = task_dir / "recordings" / name
    if not session.is_dir():
        write_silent_session(project.clip.path, session, title=project.title)
    metadata_path = session / "session_metadata.json"
    metadata = read_json(metadata_path)
    fps = float(metadata["video"]["frame_rate"])
    duration = metadata["video"]["duration_seconds"]
    events, basis = compile_trace(read_json(actions_path), fps, duration, motion)
    metadata["source"].update(kind="gameplay", creation_origin="fixture" if fixture else "matrix-game")
    metadata["input"] = {
        "event_count": len(events), "event_counts": dict(Counter(row["event"] for row in events)),
        "device": "keyboard_mouse",
        "derived_from": ("test fixture action schedule and measured fixture video motion" if fixture else
                         "Matrix-Game conditioning and measured video motion"),
        "mouse_deg_per_px": MOUSE_DEG_PER_PX, "mouse_calibration": basis,
    }
    write_json(metadata_path, metadata)
    import json
    (session / "input.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events), encoding="utf-8",
    )
    checkpoint_id = f"round-{round_id:03d}-start"
    checkpoint = {
        "id": checkpoint_id,
        "pose": observation.get("pose"),
        "objects": sorted({obj.get("instance_id") or obj["type_id"] for obj in observation.get("objects", [])}),
        "description": (
            "Start at the original spawn" if round_id == 0 else
            f"Restore the accepted predecessor's exploration anchor and camera pose {observation['pose']}"
        ),
    }
    task = program_bench.load_task(task_dir)
    checkpoints.save(task, {
        "checkpoints": [{"id": entry["id"], "description": entry["description"]}
                        for entry in [*earlier_checkpoints, checkpoint]],
        "recordings": {recording_id: checkpoint_id},
    })
    return recording_id, checkpoint
