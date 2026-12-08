"""Durable gameplay-video projects that feed the existing Agent Build loop."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from bench_builder.program_bench import (
    ProgramBenchTask,
    default_manifest,
    load_task,
    validate_agent_build_inputs,
)
from bench_builder.video_reference_processors import (
    VideoReferenceArtifacts,
    VideoReferenceProcessorError,
    get_video_reference_processor,
)
from bench_builder.video_source_plugins import (
    ResolvedVideo,
    VideoClipArtifact,
    VideoClipSelection,
    VideoSourceInput,
    VideoSourcePluginError,
    get_video_source_plugin,
    select_video_source_plugin,
)
from bench_builder.video_agent import prepare_video_agent_input
from bench_builder.video_source_plugins.providers import UPLOAD_VIDEO_SUFFIXES


SOURCE_RECORD_NAME = "video-source.json"
CLIP_RECORD_NAME = "video-clip.json"
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


class VideoRecreationError(RuntimeError):
    """Raised when a gameplay-video project cannot advance."""


@dataclass(frozen=True)
class VideoProject:
    task_id: str
    name: str
    engine: str
    package_dir: Path
    plugin_id: str
    source: VideoSourceInput
    title: str
    duration_seconds: float
    preview_source: str | Path
    source_options: Mapping[str, Any]
    clip: VideoClipArtifact | None = None
    processor_id: str = ""
    reference_settings: Mapping[str, Any] | None = None
    frame_count: int = 0

    @property
    def prepared(self) -> bool:
        return (self.package_dir / "benchmark.json").is_file() and self.frame_count > 0


def video_task_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).strip().casefold()).strip("-")
    if not slug:
        raise VideoRecreationError("task name must contain a letter or number")
    return f"video-{slug}"[:128].rstrip("-")


def _package(task_root: Path, task_id: str) -> Path:
    if not _TASK_ID.fullmatch(task_id):
        raise VideoRecreationError("video task id is invalid")
    root = task_root.resolve()
    package = (root / task_id).resolve()
    if package.parent != root:
        raise VideoRecreationError("video task must stay inside the task root")
    return package


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VideoRecreationError(f"{label} could not be read") from exc
    if not isinstance(value, dict):
        raise VideoRecreationError(f"{label} is invalid")
    return value


def _source_input(package: Path, payload: Mapping[str, Any]) -> VideoSourceInput:
    raw = payload.get("input")
    if not isinstance(raw, Mapping):
        raise VideoRecreationError("video source input is missing")
    relative = str(raw.get("path") or "")
    path = (package / relative).resolve() if relative else None
    if path is not None and not path.is_relative_to(package):
        raise VideoRecreationError("uploaded source path is invalid")
    return VideoSourceInput(
        kind=str(raw.get("kind") or ""),
        url=str(raw.get("url") or ""),
        path=path,
        filename=str(raw.get("filename") or ""),
    )


def _clip_from_record(package: Path) -> VideoClipArtifact | None:
    path = package / "reference_video" / CLIP_RECORD_NAME
    if not path.is_file():
        return None
    payload = _read_json(path, "video clip record")
    clip_path = (package / str(payload.get("path") or "")).resolve()
    if not clip_path.is_relative_to(package) or not clip_path.is_file():
        raise VideoRecreationError("selected video clip is unavailable")
    return VideoClipArtifact(
        plugin_id=str(payload.get("plugin_id") or ""),
        path=clip_path,
        start_seconds=float(payload.get("start_seconds") or 0.0),
        end_seconds=float(payload.get("end_seconds") or 0.0),
        duration_seconds=float(payload.get("duration_seconds") or 0.0),
    )


def load_video_project(path: str | Path) -> VideoProject:
    supplied = Path(path).resolve()
    package = supplied if supplied.is_dir() else supplied.parent
    payload = _read_json(package / "reference_video" / SOURCE_RECORD_NAME, "video source")
    resolved = payload.get("resolved")
    if not isinstance(resolved, Mapping):
        raise VideoRecreationError("resolved video metadata is missing")
    preview = resolved.get("preview_source")
    if resolved.get("preview_kind") == "path":
        preview = (package / str(preview or "")).resolve()
    settings_path = package / "reference_video" / "reference-settings.json"
    settings = _read_json(settings_path, "reference settings") if settings_path.is_file() else None
    frame_dir = package / "public" / "reference" / "frames"
    frame_count = len(tuple(frame_dir.glob("frame-*.png"))) if frame_dir.is_dir() else 0
    return VideoProject(
        task_id=str(payload.get("task_id") or package.name),
        name=str(payload.get("name") or package.name),
        engine=str(payload.get("engine") or "webgame"),
        package_dir=package,
        plugin_id=str(payload.get("plugin_id") or ""),
        source=_source_input(package, payload),
        title=str(resolved.get("title") or payload.get("name") or package.name),
        duration_seconds=float(resolved.get("duration_seconds") or 0.0),
        preview_source=preview if isinstance(preview, (str, Path)) else "",
        source_options=dict(payload.get("options") or {}),
        clip=_clip_from_record(package),
        processor_id=str((settings or {}).get("processor_id") or ""),
        reference_settings=settings,
        frame_count=frame_count,
    )


def discover_video_projects(task_root: Path) -> tuple[VideoProject, ...]:
    root = task_root.resolve()
    if not root.is_dir():
        return ()
    projects: list[VideoProject] = []
    for record in sorted(root.glob(f"*/reference_video/{SOURCE_RECORD_NAME}")):
        try:
            projects.append(load_video_project(record.parent.parent))
        except VideoRecreationError:
            continue
    return tuple(projects)


def create_video_project(
    *,
    task_root: Path,
    name: str,
    engine: str,
    source_url: str = "",
    upload_name: str = "",
    upload_bytes: bytes | None = None,
    plugin_id: str = "",
    plugin_options: Mapping[str, Any] | None = None,
    recording_footage: bool = False,
) -> VideoProject:
    task_id = video_task_id(name)
    package = _package(task_root, task_id)
    record_path = package / "reference_video" / SOURCE_RECORD_NAME
    if record_path.exists():
        raise VideoRecreationError(
            f"a gameplay-video task named {name!r} already exists; open it from Existing project"
        )
    if engine != "webgame":
        raise VideoRecreationError("target engine must be WebGame")
    if upload_bytes is not None:
        suffix = Path(upload_name).suffix.casefold()
        if suffix not in UPLOAD_VIDEO_SUFFIXES:
            raise VideoRecreationError("Unsupported video format; use " + ", ".join(sorted(UPLOAD_VIDEO_SUFFIXES)))
        source_path = package / "reference_video" / f"source{suffix}"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(upload_bytes)
        source = VideoSourceInput(
            kind="upload", path=source_path, filename=Path(upload_name).name
        )
    else:
        url = str(source_url).strip()
        if not url:
            raise VideoRecreationError("video URL is required")
        source = VideoSourceInput(kind="url", url=url)
    try:
        plugin = (
            get_video_source_plugin(plugin_id)
            if plugin_id
            else select_video_source_plugin(source)
        )
        options = plugin.validate_options(plugin_options)
        capability = plugin.probe(source, options)
        if not capability.ready:
            raise VideoRecreationError(capability.reason)
        resolved = plugin.resolve(source, options)
    except VideoSourcePluginError as exc:
        raise VideoRecreationError(str(exc)) from exc
    package.mkdir(parents=True, exist_ok=True)
    for directory in ("task", "task_gt", "evaluator", "tracks", "reference_video", *(("recordings",) if recording_footage else ())):
        (package / directory).mkdir(exist_ok=True)
    source_path_value = ""
    preview_kind = "url"
    preview_value = str(resolved.preview_source)
    if source.path is not None:
        source_path_value = source.path.relative_to(package).as_posix()
    if isinstance(resolved.preview_source, Path):
        preview_kind = "path"
        preview_value = resolved.preview_source.resolve().relative_to(package).as_posix()
    _write_json(
        record_path,
        {
            "schema": "gameplay-video.source.v1",
            "task_id": task_id,
            "name": str(name).strip(),
            "engine": engine,
            "plugin_id": plugin.descriptor.plugin_id,
            "options": options,
            "input": {
                "kind": source.kind,
                "url": source.url,
                "path": source_path_value,
                "filename": source.filename,
            },
            "resolved": {
                "title": resolved.title,
                "duration_seconds": resolved.duration_seconds,
                "preview_kind": preview_kind,
                "preview_source": preview_value,
                "metadata": dict(resolved.metadata),
            },
            "opened_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return load_video_project(package)


def _resolve_project(project: VideoProject) -> tuple[Any, ResolvedVideo, dict[str, Any]]:
    try:
        plugin = get_video_source_plugin(project.plugin_id)
        options = plugin.validate_options(project.source_options)
        resolved = plugin.resolve(project.source, options)
    except VideoSourcePluginError as exc:
        raise VideoRecreationError(str(exc)) from exc
    return plugin, resolved, options


def materialize_video_clip(
    project: VideoProject, *, start_seconds: float, end_seconds: float
) -> VideoProject:
    plugin, resolved, options = _resolve_project(project)
    selection = VideoClipSelection(float(start_seconds), float(end_seconds))
    try:
        clip = plugin.materialize_clip(
            resolved,
            selection,
            project.package_dir / "reference_video" / "clip.mp4",
            options,
        )
    except VideoSourcePluginError as exc:
        raise VideoRecreationError(str(exc)) from exc
    _write_json(
        project.package_dir / "reference_video" / CLIP_RECORD_NAME,
        {
            "schema": "gameplay-video.clip.v1",
            "plugin_id": clip.plugin_id,
            "path": clip.path.relative_to(project.package_dir).as_posix(),
            "start_seconds": clip.start_seconds,
            "end_seconds": clip.end_seconds,
            "duration_seconds": clip.duration_seconds,
        },
    )
    return load_video_project(project.package_dir)


def _agent_prompt(project: VideoProject, *, creation_mode: bool = False) -> str:
    if creation_mode:
        return ("Build an original game from the internally generated target. Use the creation delta, "
                "preserve prior accepted content and verify the trace through the named checkpoint.\n")
    return (
        f"Recreate the game shown in the selected gameplay clip from {project.title}.\n\n"
        "Use the complete timestamped reference frame sequence and the editable gameplay brief. "
        "Build a runnable game from the empty starter, verify it locally, and iterate on visible "
        "behavior and presentation. Do not copy reference frames into the runtime game.\n"
    )


def prepare_video_project(
    project: VideoProject,
    *,
    processor_id: str,
    settings: Mapping[str, Any],
    creation_mode: bool = False,
) -> tuple[VideoProject, ProgramBenchTask, VideoReferenceArtifacts]:
    if project.clip is None:
        raise VideoRecreationError("select a source clip before preparing Agent inputs")
    try:
        processor = get_video_reference_processor(processor_id)
        normalized = processor.validate_options(
            {**dict(settings), "source_title": project.title}
        )
        artifacts = processor.prepare(
            project.clip,
            project.package_dir,
            normalized,
        )
    except VideoReferenceProcessorError as exc:
        raise VideoRecreationError(str(exc)) from exc
    frame_paths = [
        path.relative_to(project.package_dir).as_posix()
        for path in sorted(artifacts.frame_dir.glob("frame-*.png"))
    ]
    # Evaluation cases authored on the task's recordings survive preparing the reference again.
    previous = project.package_dir / "benchmark.json"
    previous_evaluator = _read_json(previous, "task manifest").get("evaluator") if previous.is_file() else None
    manifest = default_manifest(
        task_id=project.task_id,
        name=project.name,
        engine=project.engine,
        instruction=("Build the original game described by the current generated target and creation delta."
                     if creation_mode else "Recreate the game shown in the public gameplay-video reference."),
        source={
            "kind": "local_task",
            "origin": "creation_world_model" if creation_mode else "gameplay_video",
            "record_id": f"video:{project.task_id}",
            "runtime_adapter": project.engine,
            "video_source_plugin": project.plugin_id,
            "video_reference_processor": processor_id,
            "source_url": project.source.url,
        },
        design=[
            artifacts.design_path.relative_to(project.package_dir).as_posix(),
            artifacts.design_still_path.relative_to(project.package_dir).as_posix(),
        ],
    )
    if isinstance(previous_evaluator, dict) and "judge_cases" in previous_evaluator:
        manifest["evaluator"] = previous_evaluator
        manifest["ground_truth"] = {}
    manifest["inputs"]["frames"] = frame_paths
    manifest["inputs"]["reference"] = [
        project.clip.path.relative_to(project.package_dir).as_posix(),
        artifacts.reference_manifest_path.relative_to(project.package_dir).as_posix(),
        artifacts.timeline_path.relative_to(project.package_dir).as_posix(),
        artifacts.settings_path.relative_to(project.package_dir).as_posix(),
        artifacts.gameplay_path.relative_to(project.package_dir).as_posix(),
    ]
    video_agent_package = prepare_video_agent_input(
        [project.clip.path],
        project.package_dir / "video_agent",
        source_binding={
            "source_kind": "creation_world_model" if creation_mode else "gameplay_video",
            "task_id": project.task_id,
        },
    )
    video_agent_documents = [
        path.relative_to(project.package_dir).as_posix()
        for path in (
            video_agent_package.analysis_dir / "GAMEPLAY.md",
            video_agent_package.analysis_dir / "game_design.json",
        )
        if path.is_file()
    ]
    manifest["requires_video_agent"] = True
    manifest["video_agent"] = {
        "job_id": "",
        "status": "prepared",
        "goal_status": None,
        "input_manifest": video_agent_package.manifest_path.relative_to(
            project.package_dir
        ).as_posix(),
        "analysis_dir": video_agent_package.analysis_dir.relative_to(
            project.package_dir
        ).as_posix(),
        "documents": video_agent_documents,
    }
    manifest["inputs"]["video_agent_documents"] = video_agent_documents
    manifest["agent_prompt"] = _agent_prompt(project, creation_mode=creation_mode).rstrip()
    _write_json(project.package_dir / "benchmark.json", manifest)
    (project.package_dir / "prompt.md").write_text(
        manifest["agent_prompt"] + "\n", encoding="utf-8"
    )
    task = load_task(project.package_dir)
    errors = validate_agent_build_inputs(task.package_dir, task.manifest)
    if errors:
        raise VideoRecreationError("prepared Agent inputs are invalid: " + "; ".join(errors))
    return load_video_project(project.package_dir), task, artifacts


def update_gameplay_brief(project: VideoProject, brief: str) -> VideoProject:
    text = str(brief).strip()
    gameplay_path = project.package_dir / "reference_video" / "GAMEPLAY.md"
    gameplay_path.write_text(text + ("\n" if text else ""), encoding="utf-8")
    design_path = project.package_dir / "public" / "design.json"
    if design_path.is_file():
        design = _read_json(design_path, "public design")
        design["brief"] = text
        _write_json(design_path, design)
    return load_video_project(project.package_dir)


def estimated_frame_count(duration_seconds: float, fps: float) -> int:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        return 0
    if not math.isfinite(fps) or fps <= 0:
        return 0
    return max(1, min(1800, int(math.floor(duration_seconds * fps))))


__all__ = [
    "VideoProject",
    "VideoRecreationError",
    "create_video_project",
    "discover_video_projects",
    "estimated_frame_count",
    "load_video_project",
    "materialize_video_clip",
    "prepare_video_project",
    "update_gameplay_brief",
    "video_task_id",
]
