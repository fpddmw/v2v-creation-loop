"""The Video Agent's part, done by the agent that runs these commands: no agent is started here.

    python -m recreate analyze NAME [--wiki] [--game-name TEXT] [--tripo] [--review]
    python -m recreate handoff NAME

``analyze`` sets the package up as the pipeline does for an analysis (its Wiki research, the asset list and the
Wiki table it owes, the skill as this recreation gets it) and writes ``work/NAME/ANALYZE.md``: what to do, with the
pipeline's tools as commands. Whoever reads that file writes the contract. ``handoff`` runs the pipeline's own
completion check; when nothing is pending it binds the contract to the task, where the build takes it from.
With strict completion (``--review``) it audits the contract first: fresh reviewers, your subagents, mark the
requirements the footage cannot show. A build's reviewers can only fail such a requirement, so without the marks
a strict build cannot reach its target.

What is chosen and done is kept in ``work/NAME/project.json`` under ``analysis``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from recreate import footage
from recreate.project import emit, folder, load, save

INSTRUCTIONS = "ANALYZE.md"
SKILL_FOLDER = "analysis"           # work/NAME/analysis/: the skill as this recreation gets it, and its provenance


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def instructions(name: str, skill: Path, package, wiki: bool, audit: bool = False) -> str:
    """What the reader of ANALYZE.md does: the Video Agent's task, with its tools as commands."""
    from bench_builder.asset_manifest import asset_manifest_pinned

    tool = f"uv run python -m recreate tool {name}"
    sources = (
        f"Wiki research is on, and its results are part of the handoff: `wiki_research.systems` and "
        f"`wiki_research.maps` in `game_design.json` (the skill's Wiki research section; `get_wiki_status` returns "
        f"their coverage). Its settings are in `{package.package_dir / 'wiki' / 'config.json'}`. What you know about "
        f"the game from anywhere else is not evidence: outside knowledge comes in only through `search_wiki`, "
        f"`read_wiki_page` and `read_wiki_image`, which keep what they read."
        if wiki else
        "Only the footage, its overview frames and the samples you take are evidence. Do not bring in what you know "
        "about the game from anywhere else, and do not look it up.")
    audited = (
        "\n\nStrict completion is on, so the handoff audits the contract before it binds it: run it in the "
        "background. It prints a line starting with `REVIEWER` for each brief: give the brief file to a fresh "
        "subagent of yours (the file alone; it only reads), save its whole reply where the line says, then create "
        "the `.done` file it names. The reviewers mark the requirements the footage cannot show, and those are "
        "left out of what the build's reviewers must confirm."
        if audit else "")
    return f"""# Analyze {name}: write the contract

You do the Video Agent's part yourself: study the footage and write the contract the game is built from. Nothing
else runs in the background, so the contract exists when you have written it.

## The instructions

Read `{skill / 'SKILL.md'}` and its `references/contract.md`, and follow them. They are the pipeline's own, written
for an agent a harness starts, so read three things your way:

- **Tools.** Where they name a tool (`sample_frames`, `get_inventory_status`, `measure_view`, ...), it is a command:
  `{tool} TOOL '{{"json": "arguments"}}'`. `{tool}` alone lists every tool with its arguments.
  {"`draft_asset_manifest` is among them: this analysis owes the asset list for Tripo models. " if asset_manifest_pinned(package.package_dir) else ""}Paths in an answer are relative to the package; open the images to look at them.
- **Goals and sessions.** Where they speak of a goal, of continuing a session or of Codex, that is you working
  until the status below is ready. There is no goal to create or update.
- **Helpers.** Where they suggest delegating, use subagents of your own if you have them, or do it yourself.

## Where things are

- Package: `{package.package_dir}`
- Input manifest (video ids, the overview frames there are): `{package.manifest_path}`
- Overview frames: `{package.overview_dir}`
- Write the documents here: `{package.analysis_dir}`

Do not change the source videos or the records the tools keep (`samples/`, `wiki/`).

## What counts as evidence

{sources}

## Done

`{tool} get_inventory_status` lists what the contract still owes under `pending`. Work until it is empty, then:

    uv run python -m recreate handoff {name}

It runs the same check, and binds the contract to the task for the build.{audited}
"""


def _skill(name: str, package, *, creation_mode: bool = False) -> Path:
    """The Video Agent's skill as this recreation gets it: without sections this mode does not owe."""
    from bench_builder.video_agent_skill import SKILL_NAME, snapshot_skill

    run = folder(name) / SKILL_FOLDER
    shutil.rmtree(run / "skills" / SKILL_NAME, ignore_errors=True)        # a new choice of options gets a new copy
    run.mkdir(parents=True, exist_ok=True)
    return snapshot_skill(package.analysis_dir, run, run, native_codex=False,
                          creation_mode=creation_mode).parent


def creation_instructions(name: str, skill: Path, package) -> str:
    """Focused instructions for analyzing synthetic creation rollouts."""
    tool = f"uv run python -m recreate tool {name}"
    return f"""# Analyze creation target {name}

Study the generated exploration video and produce the creation contract.

## Tools and files

- Core observation rules: `{skill / 'SKILL.md'}` (focus on chronological evidence, visible vs inferred separation, and spatial landmarks; ignore YOLOE/Wiki/100-requirement quotas).
- Tool CLI: `{tool} TOOL '{{"json": "arguments"}}'` (`sample_frames`, `measure_view`, `measure_camera_motion`, `get_inventory_status`).
- Package: `{package.package_dir}`
- Input manifest: `{package.manifest_path}`
- Pre-computed view/motion measurements: `{package.analysis_dir / 'creation_measurements.json'}`
- Write contract documents to: `{package.analysis_dir}`

## Creation contract requirements (`game_design.json`)

- Distinguish **shared landmarks** (seam connecting to prior rounds), **visible additions** (`creation_delta.visible_additions`, each linked to sampled frame evidence), **inferred fill** (`creation_delta.inferred_fill`), and **ignored artifacts** (`creation_delta.ignored_artifacts`: diffusion warping or flicker to omit).
- Check `creation_measurements.json` (`sample`, `view`, `motion`) and ensure every cited `evidence` frame matches the native sampler manifest.
- Verify with `{tool} get_inventory_status` (`pending` empty), then run `uv run python -m recreate handoff {name}`.
"""


def analyze(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m recreate analyze")
    parser.add_argument("name")
    parser.add_argument("--wiki", action="store_true", help="Wiki research: the game's documented rules into the contract")
    parser.add_argument("--game-name", default="", help="the game's name, for Wiki research")
    parser.add_argument("--tripo", action="store_true", help="the contract comes with an asset list for Tripo models")
    parser.add_argument("--review", action="store_true",
                        help="strict completion: at the handoff your subagents mark what the footage cannot show (the contract audit)")
    args = parser.parse_args(argv)
    file, package, features, wiki = prepare(args.name, wiki=args.wiki, game_name=args.game_name,
                                            tripo=args.tripo, review=args.review)
    emit({"instructions": str(file), "contract": str(package.analysis_dir), "features": list(features),
          "wiki": bool(wiki["enabled"]),
          "next": f"read {file.name} and write the contract, then python -m recreate handoff {args.name}"})
    return 0



def prepare(name: str, *, wiki: bool = False, game_name: str = "", tripo: bool = False, review: bool = False):
    """Prepare the native analyst package and handoff instructions."""
    from bench_builder import video_agent
    from bench_builder.wiki_research import normalize_wiki_options, prepare_wiki_research
    from bench_builder.workflow_features import normalize_features

    data, project = footage.video_project(name)
    if (data.get("analysis") or {}).get("handed_off_at"):
        raise SystemExit(f"{name}'s contract is handed off already; its build goes on from it "
                         f"(python -m recreate build {name})")
    package = footage.package(project)
    if data.get("creation"):
        manifest = json.loads(package.manifest_path.read_text(encoding="utf-8"))
        manifest["creation_mode"] = True
        package.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    features = normalize_features([f for f, on in (("contract_audit", review), ("tripo_assets", tripo)) if on],
                                  stage="video_agent")
    wiki = normalize_wiki_options({"enabled": True, **({"game_name": game_name} if game_name else {})}
                                  if wiki else None)
    prepare_wiki_research(package.package_dir, wiki)
    video_agent._bind_asset_manifest(package, "tripo_assets" in features)
    video_agent._bind_wiki_systems(package, bool(wiki["enabled"]))
    is_creation = bool(data.get("creation"))
    skill = _skill(name, package, creation_mode=is_creation)
    file = folder(name) / ("ANALYZE_CREATION.md" if is_creation else INSTRUCTIONS)
    text = (creation_instructions(name, skill, package) if is_creation
            else instructions(name, skill, package, bool(wiki["enabled"]), "contract_audit" in features))
    file.write_text(text, encoding="utf-8")
    before = data.get("analysis") or {}
    data["analysis"] = {"features": list(features), "wiki": dict(wiki) if wiki["enabled"] else None,
                        "skill": str(skill), "started_at": before.get("started_at") or _now(), "updated_at": _now(),
                        "handed_off_at": None}
    if data.get("status") in (None, "prepared"):
        data["status"] = "analyzing"
    save(name, data)
    return file, package, features, wiki


def pending(name: str) -> list[str]:
    """What the contract still owes, as the pipeline checks it before a build may start."""
    from bench_builder.video_agent_inventory import inventory_status

    package = footage.task_root() / load(name)["task_id"] / "video_agent"
    return [str(item) for item in inventory_status(package / "samples", package / "analysis")["pending"]]


def bind(task, package) -> None:
    """The handed-off contract in the task's manifest, where the build's preparation reads it: the documents and the
    evidence folders the builder gets (as the pipeline's bind_video_agent_to_task writes them)."""
    from bench_builder.program_bench import load_task
    from bench_builder.video_agent import VIDEO_AGENT_DOCUMENT_NAMES, _atomic_write_text

    root = task.package_dir.resolve()
    relative = lambda path: Path(path).resolve().relative_to(root).as_posix()
    documents = [relative(package.analysis_dir / n) for n in VIDEO_AGENT_DOCUMENT_NAMES if (package.analysis_dir / n).is_file()]
    manifest = dict(task.manifest)
    manifest["inputs"] = {**(manifest.get("inputs") or {}), "video_agent_documents": documents,
                          "video_agent_evidence": [relative(package.package_dir / n) for n in ("overview", "samples")
                                                   if (package.package_dir / n).is_dir()]}
    manifest["requires_video_agent"] = True
    manifest["video_agent"] = {"job_id": "", "status": "completed", "goal_status": "complete",
                               "written_by": "the agent that ran the skill",
                               "input_manifest": relative(package.manifest_path),
                               "analysis_dir": relative(package.analysis_dir), "documents": documents}
    _atomic_write_text(task.manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    load_task(task.package_dir)                       # the manifest still reads as a task


def audit(package, *, ask=None, **options: Any) -> str:
    """The pipeline's contract audit with your subagents as its reviewers (``recreate.review.handover``, as a review's
    are): the requirements no frame shows are marked, which takes them out of what a strict build's reviewers must
    confirm, and the camera the recorded inputs can reach is measured. An audited, unchanged contract is left as it
    is. Returns the audit's summary line."""
    from bench_builder.contract_audit import audit_video_agent_job, summary_line
    from bench_builder.independent_review import ReviewerCommand, parse_reviewer_reply
    from recreate.review import REPLY_MINUTES, REVIEWERS, handover

    ask = ask or handover()
    record = audit_video_agent_job(
        SimpleNamespace(input_package=package.package_dir, analysis_dir=package.analysis_dir), mode="on",
        command=ReviewerCommand(acpx=(), agent=REVIEWERS, timeout_seconds=REPLY_MINUTES * 60),
        reviewer_runner=lambda command, folder, prompt: parse_reviewer_reply(ask(command, folder, prompt)),
        progress=footage.log, **options)
    return summary_line(record) if record else ""


def handoff(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        raise SystemExit("python -m recreate handoff NAME")
    name = argv[0]
    from bench_builder.program_bench import load_task

    data, project = footage.video_project(name)
    record = data.get("analysis") or {}
    if not record:
        raise SystemExit(f"{name} has no analysis yet: python -m recreate analyze {name}")
    owed = pending(name)
    if owed:
        emit({"handoff": False, "pending": owed[:30], "more": max(0, len(owed) - 30),
              "next": "finish what is pending, then hand off again"})
        return 1
    package = footage.package(project)
    if "contract_audit" in record.get("features", []):          # strict completion: the reviewers are your subagents
        footage.log(audit(package))
    bind(load_task(project.package_dir), package)
    record.update(handed_off_at=record.get("handed_off_at") or _now(), updated_at=_now())
    data["analysis"] = record
    if not (data.get("build") or {}).get("run"):
        data["status"] = "analyzed"
    save(name, data)
    emit({"handoff": True, "contract": str(package.analysis_dir), "next": f"python -m recreate build {name}"})
    return 0


def state(name: str) -> dict[str, Any]:
    """The analysis as the pages show it: ``not_started``, ``running`` (set up, not handed off) or ``completed``."""
    data = load(name)
    record = data.get("analysis") or {}
    status = "completed" if record.get("handed_off_at") else "running" if record else "not_started"
    return {"status": status, "handedOff": status == "completed", "features": list(record.get("features") or []),
            "wiki": record.get("wiki") or {"enabled": False}, "startedAt": record.get("started_at") or "",
            "updatedAt": record.get("updated_at") or ""}
