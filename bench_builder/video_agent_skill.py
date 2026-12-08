"""Versioned task instructions, independent of the Codex process harness."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping

SKILL_NAME = "video-to-game-understanding"
SKILL_MARKER = "Video understanding skill v2"
SKILL_SOURCE = Path(__file__).resolve().parents[1] / "skills" / SKILL_NAME


WIKI_SECTION = "## Wiki research\n"
CINEMATIC_SECTION = "## Cinematic sources (trailers and other edited footage)\n"
INPUT_TIMELINE_SECTION = "## Input timeline (gameplay footage without recorded inputs)\n"


def without_section(skill: str, heading: str) -> str:
    """The skill text without the section that starts at ``heading``."""
    start = skill.find(heading)
    if start < 0:
        return skill
    end = skill.find("\n## ", start + len(heading))
    return skill[:start] + (skill[end + 1:] if end >= 0 else "")


def _wiki_enabled(package_dir: Path) -> bool:
    try:
        config = json.loads((package_dir / "wiki" / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and config.get("enabled") is True


def snapshot_skill(analysis_dir: Path, codex_home: Path, run_dir: Path, *, native_codex: bool = True,
                   creation_mode: bool = False) -> Path:
    """Retain a fresh job's exact skill, registered natively when using Codex."""
    target = (codex_home if native_codex else run_dir) / "skills" / SKILL_NAME
    if target.exists():
        raise ValueError("A new Video Agent job must not overwrite an existing skill snapshot")
    shutil.copytree(SKILL_SOURCE, target)
    from bench_builder.asset_manifest import asset_manifest_pinned, without_skill_section

    skill = target / "SKILL.md"
    text = original = skill.read_text(encoding="utf-8")
    if not asset_manifest_pinned(analysis_dir.parent):
        text = without_skill_section(text)
    if not _wiki_enabled(analysis_dir.parent):
        text = without_section(text, WIKI_SECTION)   # a job without Wiki research is not told about it
    if creation_mode:
        text = without_section(text, CINEMATIC_SECTION)
        text = without_section(text, INPUT_TIMELINE_SECTION)
    if text != original:
        skill.write_text(text, encoding="utf-8")
    files = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(target.rglob("*")) if p.is_file()}
    # Infrastructure provenance only; never writes agent-authored evidence or requirements.
    code_files = ("video_agent.py", "video_agent_goal_runner.py", "video_agent_harness_runner.py", "video_agent_tools.py",
                  "video_agent_inventory.py", "video_agent_skill.py", "cv_inventory.py", "taxonomy.py",
                  "wiki_research.py", "wiki_sources.py", "wiki_storage.py", "wiki_evidence.py", "wiki_systems.py",
                  "asset_manifest.py")
    code_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in code_files}
    (run_dir / "instructions.json").write_text(json.dumps({
        "workflow": SKILL_MARKER, "skill_directory": str(target),
        "skill_files_sha256": files, "code_files_sha256": code_hashes,
        "analysis_directory": str(analysis_dir),
    }, indent=2), encoding="utf-8")
    return target / "SKILL.md"


def task_prompt(package, skill_path: Path, timeout_seconds: int, *, native_goals: bool = True,
                wiki: Mapping[str, Any] | None = None) -> str:
    execution = (
        "Create and pursue one persistent native goal: understand the bound gameplay videos "
        "and produce a granular, source-grounded Builder handoff. Follow the skill's evidence "
        "contract; choose your own inspection workflow using native Codex capabilities.\n"
        if native_goals else
        "Understand the bound gameplay videos and produce a granular, source-grounded Builder "
        "handoff. Follow the skill's evidence contract using the selected agent's available "
        "file, image and planning capabilities. The harness owns session continuation and "
        "completion. Treat references to Codex in the shared skill as references to your "
        "available native capabilities; do not call unavailable Codex goal or delegation APIs. "
        "Finish the required documents and inventory checks before reporting completion.\n"
    )
    from bench_builder.asset_manifest import asset_manifest_pinned

    tools = ("get_video_metadata, sample_frames, detect_objects (YOLOE), inspect_checkpoint, get_inventory_status "
             "and draft_asset_manifest" if asset_manifest_pinned(package.package_dir) else
             "get_video_metadata, sample_frames, detect_objects (YOLOE), inspect_checkpoint and get_inventory_status")
    wiki_enabled = bool(wiki and wiki.get("enabled"))
    research = (
        "Wiki research is ENABLED for this job, and its results are part of the handoff: "
        "wiki_research.systems and wiki_research.maps in game_design.json (the skill's Wiki research "
        "section; get_wiki_status returns their coverage). Read the job-owned "
        f"configuration at {package.package_dir / 'wiki' / 'config.json'}. "
        "The video_agent MCP server additionally exposes search_wiki, read_wiki_page, "
        "read_wiki_image and get_wiki_status. External game knowledge is authorized ONLY through these "
        "bound tools. Bound video evidence and tool-archived Wiki sources are semantic inputs.\n"
        if wiki_enabled else
        "Only bound source videos, supplied overview and source samples are semantic evidence. "
        "Do not inspect external game knowledge.\n"
    )
    return (
        f"{SKILL_MARKER}. Use ${SKILL_NAME}; read {skill_path} and its contract reference.\n"
        + execution +
        f"The total job wall-clock budget is {timeout_seconds} seconds, including continuations. "
        "Work within it and preserve useful partial results early.\n"
        f"The video_agent MCP server exposes {tools}. These are callable tools, not "
        "shell commands or MCP resources. Use the native tools made available by your agent. "
        "Do not install tools.\n" + research +
        f"Package: {package.package_dir}\n"
        f"Analysis: {package.analysis_dir}\n"
        f"Overview directory: {package.overview_dir}\n"
        f"Input manifest: {package.manifest_path}\n"
        "Read the input manifest for video IDs and existing overview frames. Do not alter "
        "source inputs or tool-owned sampling/inventory records.\n"
    )
