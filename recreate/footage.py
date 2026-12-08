"""The footage of one recreation: the pipeline's video project, and the Video Agent's package made from it.

    python -m recreate prepare NAME

``prepare`` makes the video project the way the benchmark's pages do (the same functions): it fetches or takes the
video, cuts the part, samples the reference frames and packages them for the analysis. The command takes the
footage from ``recreate.toml`` at the repository root once the user has answered its footage questions (``recreate/config.py``
turns them into this module's ``SOURCE --name NAME --start S --end E --brief TEXT``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from recreate.project import emit, folder, load, save


def task_root() -> Path:
    from bench_builder.program_bench import TASK_ROOT

    return TASK_ROOT


def video_project(name: str):
    """``(project.json's data, the pipeline's video project)`` of the recreation."""
    from bench_builder.video_recreation import load_video_project

    data = load(name)
    return data, load_video_project(task_root() / data["task_id"])


def package(project, *, creation_mode: bool | None = None):
    """The Video Agent's package of the project (made on first use, the same one after)."""
    from bench_builder.video_agent import prepare_video_agent_input

    if creation_mode is None:
        manifest = project.package_dir / "benchmark.json"
        creation_mode = manifest.is_file() and (
            json.loads(manifest.read_text(encoding="utf-8")).get("source", {}).get("origin") == "creation_world_model"
        )
    return prepare_video_agent_input(
        [project.clip.path], project.package_dir / "video_agent",
        source_binding={"source_kind": "creation_world_model" if creation_mode else "gameplay_video",
                        "task_id": project.task_id},
    )


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def prepare_project(name: str, source: str, *, start_seconds: float | None = None,
                    end_seconds: float | None = None, brief: str | None = None,
                    creation: dict | None = None):
    """Register and prepare footage in the same native task pipeline for both workflows."""
    from bench_builder.video_recreation import create_video_project, materialize_video_clip, prepare_video_project, update_gameplay_brief

    base = folder(name)
    if (base / "project.json").is_file():
        raise SystemExit(f"{name} exists already: choose another --name")
    local = Path(source)
    if local.is_file():
        project = create_video_project(task_root=task_root(), name=name, engine="webgame", upload_name=local.name,
                                       upload_bytes=local.read_bytes(), plugin_id="upload_mp4")
    elif source.startswith(("http://", "https://")):
        project = create_video_project(task_root=task_root(), name=name, engine="webgame", source_url=source)
    else:
        raise SystemExit(f"{source} is neither a URL nor a video file")
    log(f"video project {project.task_id}: {project.title} ({project.duration_seconds:.0f} s)")
    start = start_seconds or 0.0
    end = min(end_seconds or project.duration_seconds, project.duration_seconds)
    project = materialize_video_clip(project, start_seconds=start, end_seconds=end)
    log(f"clip {start:g}-{end:g} s")
    project, _task, _artifacts = prepare_video_project(
        project, processor_id="ffmpeg_frames_v1", settings={}, creation_mode=creation is not None,
    )
    log("reference frames prepared")
    if brief:
        text = Path(brief[1:]).read_text(encoding="utf-8") if brief.startswith("@") else brief
        project = update_gameplay_brief(project, text)
    package(project, creation_mode=creation is not None)
    data = {"name": name, "task_id": project.task_id, "title": project.title,
                     "source": {"value": source, "start": start, "end": end}, "status": "prepared"}
    if creation is not None:
        data["creation"] = creation
    save(name, data)
    return project, start, end


def prepare(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m recreate prepare")
    parser.add_argument("source", help="a YouTube / Bilibili / direct video URL, or a video file")
    parser.add_argument("--name", required=True)
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--brief", help="what the person wants, for the analysis: text, or @FILE")
    args = parser.parse_args(argv)
    project, start, end = prepare_project(args.name, args.source, start_seconds=args.start,
                                          end_seconds=args.end, brief=args.brief)
    emit({"name": args.name, "task_id": project.task_id, "title": project.title, "clip_seconds": round(end - start, 2),
          "task_folder": str(project.package_dir), "next": f"python -m recreate analyze {args.name}"})
    return 0
