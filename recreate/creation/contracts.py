"""Bind a generated target to native footage, evidence, and build contracts."""

from __future__ import annotations

import shlex
import sys

from PIL import Image, ImageDraw

from recreate import analysis, footage, project, tools
from .models import write_json
from .wm_recording import install_recording


def tool_command(name, bridge=None):
    # Use this checkout's Python directly: inner agents need no project sync or writable global uv cache.
    environment = [f"PYTHONPATH={project.ROOT}", "PYTHONDONTWRITEBYTECODE=1"]
    if bridge:
        environment.append(f"RECREATE_CREATION_TOOL_BRIDGE={bridge}")
    return shlex.join(["env", *environment, sys.executable, "-m", "recreate", "tool", name])


def native_tool(name, tool, **arguments):
    answer = tools.call(name, tool, arguments)
    if not isinstance(answer, dict) or answer.get("error"):
        raise RuntimeError(f"{tool}: {answer}")
    return answer


def prepare_round(name, video, actions, observation, world, round_id, attempt_dir, *, fixture=False):
    creation = {"round": round_id, "origin": "fixture" if fixture else "matrix-game", "observation": observation}
    if (project.folder(name) / "project.json").is_file():
        stored, source = footage.video_project(name)
        if stored["source"]["value"] != str(video) or stored["creation"] != {
            **creation, **{key: stored["creation"][key] for key in ("recording_id", "checkpoint")
                         if key in stored["creation"]},
        }:
            raise ValueError("Registered creation task has different inputs")
    else:
        source, _, _ = footage.prepare_project(name, str(video), creation=creation)
        stored = project.load(name)
    if (stored.get("analysis") or {}).get("handed_off_at"):
        instructions = project.folder(name) / "ANALYZE_CREATION.md"
        package = footage.package(source)
    else:
        instructions, package, _, _ = analysis.prepare(name)
    meta = native_tool(name, "get_video_metadata")["videos"][0]
    seconds = meta["duration_seconds"]
    video_id = meta["id"]
    sampled = native_tool(name, "sample_frames", video=video_id, start_seconds=0, end_seconds=seconds,
                          count=6, width=420)
    frames = sampled["frames"]
    view = native_tool(name, "measure_view", video=video_id, timestamps=[f["timestamp_seconds"] for f in frames[::2]],
                       depth=False, height=300)
    motion = native_tool(name, "measure_camera_motion", video=video_id, start_seconds=0, end_seconds=min(30, seconds))
    write_json(package.analysis_dir / "creation_measurements.json", {"sample": sampled, "view": view, "motion": motion})
    from bench_builder.source_tracks import save_source_tracks

    save_source_tracks(source.clip.path, package.analysis_dir, video_id)
    if not (package.analysis_dir / "motion_track.json").is_file():
        write_json(package.analysis_dir / "motion_track.json", {
            "fps": motion["sample_fps"],
            "rows": [{"t": at, "pan": yaw / motion["hfov_deg"], "tilt": pitch / motion["hfov_deg"],
                      "confidence": int(confident)}
                     for at, yaw, pitch, confident in motion["samples"]],
        })
    recording_id, checkpoint = install_recording(
        source, round_id, actions, motion, observation, world["checkpoints"], fixture=fixture,
    )
    data = project.load(name)
    data["creation"].update(recording_id=recording_id, checkpoint=checkpoint)
    project.save(name, data)
    sheet = Image.new("RGB", (1284, 526), "#181c20")
    draw = ImageDraw.Draw(sheet)
    for index, frame in enumerate(frames):
        x, y = 428 * (index % 3), 263 * (index // 3)
        with Image.open(package.package_dir / frame["path"]) as image:
            image.thumbnail((420, 236))
            sheet.paste(image, (x, y))
        draw.text((x + 4, y + 240), f"Frame {index}  {frame['timestamp_seconds']:.2f}s", fill="white")
    sheet_path = attempt_dir / "evidence.jpg"
    sheet.save(sheet_path, quality=93)
    return {"name": name, "instructions": instructions, "package": package, "meta": meta, "frames": frames,
            "sheet": sheet_path, "recording_id": recording_id, "checkpoint": checkpoint, "motion": motion}


def handoff_round(native, proposal, world):
    package = native["package"]
    meta = native["meta"]
    evidence = [
        {"id": f"frame-{index}", "frame_path": frame["path"], "video_id": meta["id"],
         "image_size": frame["image_size"], "timestamp_seconds": frame["timestamp_seconds"]}
        for index, frame in enumerate(native["frames"])
    ]
    requirements = [
        {"id": feature["id"], "priority": "important", "category": "visual", "attribute": "visible target",
         "evaluation_unit": "scene", "preconditions": [], "action": "Walk through the generated area",
         "expected_observations": [feature["observation"]], "forbidden_observations": [],
         "acceptance": feature["implementation"], "evaluation_method": "reference and candidate replay",
         "evidence_status": "observed", "evidence_refs": [f"frame-{i}" for i in feature["frames"]],
         "confidence": "medium"}
        for feature in proposal["features"]
    ]
    checkpoint = native["checkpoint"]
    delta = {
        "shared_landmarks": proposal["shared_landmarks"],
        "connection": proposal["connection"],
        "visible_additions": proposal["features"],
        "inferred_fill": proposal["uncertainties"],
        "ignored_artifacts": proposal["ignored_artifacts"],
        "checkpoint": checkpoint,
    }
    contract = {
        "source_mode": "gameplay", "input_videos": [meta], "evidence": evidence,
        "observable_requirements": requirements, "creation_delta": delta,
        "player_camera": {"mode": "first_person", "hfov_deg": native["motion"]["hfov_deg"]},
        "reference_checkpoints": [{"id": checkpoint["id"], "t": 0, "description": checkpoint["description"]}],
        "lifecycle": {key: {"evidence_status": "not_observed"}
                      for key in ("victory_conditions", "failure_conditions", "restart")},
        "project_intent": world["intent"], "accepted_world": world["world_state"],
    }
    write_json(package.analysis_dir / "game_design.json", contract)
    (package.analysis_dir / "GAMEPLAY.md").write_text(
        "# Creation target\n\n" + world["intent"]["premise"] + "\n\n" + proposal["connection"] + "\n",
        encoding="utf-8",
    )
    (package.analysis_dir / "EVIDENCE.md").write_text(
        "# Generated reference\n\n" + "\n".join(
            f"- {row['id']} at {row['timestamp_seconds']:.2f} s: {row['frame_path']}" for row in evidence
        ) + "\n",
        encoding="utf-8",
    )
    if not (project.load(native["name"]).get("analysis") or {}).get("handed_off_at") and analysis.handoff([native["name"]]):
        raise RuntimeError("Native creation handoff rejected the evidence or contract")
    return contract
