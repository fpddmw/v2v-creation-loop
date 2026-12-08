"""Agent Build, done by the agent that runs these commands: no agent is started here.

    python -m recreate build NAME [--tripo] [--gaussian-splat-reconstruct first|third] [--review] [--no-render-kit] [--target PERCENT]
    python -m recreate status NAME

``build`` makes the run the way the pipeline's Agent Build does before it would hand it to an agent: the
workspace with the contract, the footage's frames and the toolchain, the Tripo models and the reconstruction when
chosen, the render kit, the pipeline's own build instructions and its tool servers. It uses the pipeline's own
functions for each of those steps (``bench_builder/program_bench.py``'s ``run_agent_build`` calls the same ones, in
this order) and none of the harness. Then it writes ``work/NAME/BUILD.md``. Whoever reads that file builds the game,
with the tools as commands (``python -m recreate tool``). ``status`` says how far the build's own record has come;
with strict completion (``--review``), whether the newest independent review (``python -m recreate review``)
confirmed the build as it stands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recreate import footage
from recreate.project import emit, folder, load, save
from recreate.tools import SERVERS_FILE

INSTRUCTIONS = "BUILD.md"
CORE_FEATURES = ("replay_tools", "align_videos", "search_gpu")
# The name of a build made here: the run folder's suffix, where the pipeline puts the name of the agent it started,
# and the name the progress, replay and Tripo preparations hand their tool servers to (builder_progress_tools,
# tripo_tools, replay_compare_tools: Recreate-AAA's own versions of them say so).
RUN_LABEL = "own-agent"
MCP_TOOL = re.compile(r"mcp__[a-z0-9]+(?:_[a-z0-9]+)*?__([a-z0-9_]+)")
STARTER_PAGE = "<!doctype html><html><body><canvas></canvas></body></html>"   # program_bench's starter, for a draft


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _freeze(task, draft: str) -> str:
    from bench_builder.development_inputs import freeze

    return freeze(task, draft).name


def _draft(task_id: str, recording_id: str | None = None) -> str | None:
    """Every build replays inputs against the footage and is checked the same way; only where the inputs come
    from differs. A cinematic source (a trailer, edited footage) replays an empty trace, gameplay its recorded
    trace, and gameplay without one the inputs the analysis read from the footage (bench_builder.inferred_input),
    as the benchmark's recipe runner does for the first two. Returns the development draft to build from."""
    root = footage.task_root() / task_id
    try:
        mode = json.loads((root / "video_agent" / "analysis" / "game_design.json").read_text(encoding="utf-8")).get("source_mode")
    except (OSError, ValueError):
        return None
    from bench_builder.video_build_task import VideoBuildTaskError, prepare_cinematic_task, prepare_gameplay_task

    if mode == "cinematic":
        if not (root / "recordings" / "trailer").is_dir():
            prepare_cinematic_task(root)
            footage.log("cinematic source: an empty-input recording and trailer-mode instruction are in the default draft")
        return "default"
    from bench_builder import inferred_input

    folder = recording_id.removeprefix("imported-") if recording_id else inferred_input.recorded_folder(root)
    if folder is None:
        try:
            inferred_input.write_session(root)
        except ValueError as exc:
            raise SystemExit(f"{exc}") from exc
        folder = inferred_input.FOLDER
        footage.log("gameplay without recorded inputs: the inputs read from the footage are the replayed recording")
    try:
        prepare_gameplay_task(root, f"imported-{folder}")
    except VideoBuildTaskError as exc:
        raise SystemExit(f"preparing the build: {exc}") from exc
    footage.log(f"recording imported-{folder}, the contract, the measurements and the instruction are in the default draft")
    return "default"


def prepare(name: str, features: list[str], *, view: str = "", target: int = 100,
            base_candidate: Path | None = None, creation_context: str = "") -> dict[str, Any]:
    """Make the run. Returns ``{"run", "candidate", "prompt", "tools", "gl_backend", "reviewed"}``."""
    from bench_builder import program_bench as pb
    from bench_builder.builder_progress_tools import prepare_builder_progress_prompt
    from bench_builder.development_inputs import prepare_progress_contract, verify
    from bench_builder.gl_backend import searched_gpu
    from bench_builder.usage_policy import BUILDER_DISCIPLINE
    from bench_builder.video_agent_tools import builder_video_mcp_servers
    from bench_builder.workflow_features import builder_options, option_on, replay_tools_enabled

    data, project = footage.video_project(name)
    if not (data.get("analysis") or {}).get("handed_off_at"):
        raise SystemExit(f"{name}'s contract is not handed off yet: python -m recreate handoff {name}")
    task = pb.load_task(footage.task_root() / project.task_id)
    draft = _draft(project.task_id, (data.get("creation") or {}).get("recording_id"))
    if draft:
        inputs = task.package_dir / "development" / "revisions" / _freeze(task, draft)
        verify(inputs)
        task = replace(task, development_inputs=inputs)
        task = replace(task, manifest={**task.manifest, "inputs": {"starter": task.manifest["inputs"]["starter"]}})
    options = {**builder_options({}, features), **({"reconstruction_view": view} if view else {})}
    errors = pb.validate_agent_build_inputs(task.package_dir, task.manifest)
    if errors:
        raise SystemExit("the build's inputs are invalid: " + "; ".join(errors))
    pb._require_indexed_workflow(task)
    engine = task.engine.casefold()
    run_id, run = pb._new_run_dir(pb.RUN_ROOT, task.task_id, RUN_LABEL)
    candidate, public_inputs, prompt_path = run / "candidate", run / "public-inputs", run / "prompt.md"
    pb._write_json(run / "workspace-state.json", {"status": "preparing", "started_at": _now()})
    with searched_gpu(option_on(options, "search_gpu") or option_on(options, "reconstruction")) as gpu:
        # the workspace: the starter, or an empty page and the draft's assets
        if base_candidate is not None:
            import subprocess

            subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(base_candidate), str(candidate)],
                           check=True, stdin=subprocess.DEVNULL)
        elif task.development_inputs is None:
            pb._reject_links(task.starter_dir, label="public starter")
            shutil.copytree(task.starter_dir, candidate, symlinks=True)
        else:
            candidate.mkdir(parents=True)
            (candidate / "index.html").write_text(STARTER_PAGE)
        pb._reject_links(candidate, label="materialized candidate")
        if task.development_inputs is not None or not pb.is_local_task(task):
            pb._prepare_workspace_assets(task, candidate)
        pb._make_unprivileged_tree_writable(candidate, user=pb._container_user())
        pb._prepare_public_inputs(task, public_inputs)
        if task.development_inputs is not None:
            shutil.copy2(task.development_inputs / "inputs.json", run / "development-inputs.json")
        pb._write_json(run / "progress-policy.json", {"version": 2, "reporting": "versioned"})
        if task.development_inputs is not None:
            prepare_progress_contract(run)
        workspace = pb._prepare_shell_workspace(task, candidate=candidate, public_inputs=public_inputs, root=pb.RUN_ROOT)
        # strict completion: fresh reviewers decide completion (recreate/review.py), where there is a recording to replay
        reviewed = False
        if option_on(options, "independent_review"):
            from bench_builder.independent_review import independent_review_enabled

            reviewed = independent_review_enabled(options, task.engine, run)
            if not reviewed:
                options.pop("independent_review")
                footage.log("strict completion is off for this build: there is no recording to replay")
        is_creation = bool(data.get("creation"))
        # the instructions, and a tool server for each tool the build gets
        prompt = pb.agent_harness_prompt_text(
            task, mode="lite", build_round=1, goal_mode=not is_creation, autoplay_demo=False,
            shell_workspace=workspace, browser_broker_available=False,
            completion_threshold_percent=target, progress_tools_available=not is_creation,
            independent_review=reviewed, creation_mode=is_creation,
            continuation_candidate=base_candidate is not None,
        )
        if reviewed:
            from bench_builder.independent_review import prepare_independent_review

            prompt = prepare_independent_review(prompt, run_dir=run, target_percent=target)
        if is_creation:
            servers = []
        else:
            prompt, servers = prepare_builder_progress_prompt(
                prompt, run_dir=run, candidate=candidate, public=workspace.public,
                plugin_id=RUN_LABEL, resume=False,
            )
            servers = list(servers)
        pregenerate = None
        if option_on(options, "tripo_assets"):
            from bench_builder.asset_pregen import prepare_asset_pregeneration
            from bench_builder.tripo_tools import prepare_tripo_skill

            prompt, tripo = prepare_tripo_skill(prompt, run_dir=run, candidate=candidate, plugin_id=RUN_LABEL,
                                                quality_profile="manifest")
            servers += tripo
            if tripo:
                prompt, pregenerate = prepare_asset_pregeneration(
                    prompt, run_dir=run, candidate=candidate, plugin_id=RUN_LABEL, runs_root=pb.RUN_ROOT,
                    fallback_game=task.task_id, quality_profile="manifest", original_characters=False)
        discipline = BUILDER_DISCIPLINE
        if is_creation and not reviewed:
            discipline = discipline.replace(
                " A fresh\n  session must read this checkpoint and the latest review (`verification/latest-review.md`, kept\n  by the Harness) before modifying the candidate.",
                "",
            )
        prompt += discipline
        if option_on(options, "render_kit"):
            from bench_builder.render_kit import prepare_render_kit

            if is_creation:
                prompt = prepare_render_kit(prompt, candidate=candidate, allow_fetch=False)
            else:
                prompt = prepare_render_kit(prompt, candidate=candidate)
        if option_on(options, "reconstruction") and engine == "webgame":
            from bench_builder.reconstruction import prepare_reconstruction

            prompt = prepare_reconstruction(prompt, run_dir=run, candidate=candidate, public=public_inputs, fresh=True,
                                            figures=option_on(options, "tripo_assets"), view=view)
        if replay_tools_enabled(options) and engine == "webgame":
            prompt = _spatial(prompt, run, candidate)
        if replay_tools_enabled(options):
            from bench_builder.replay_compare_tools import prepare_replay_compare

            prompt, replay = prepare_replay_compare(
                prompt, run_dir=run, candidate=candidate,
                plugin_id=RUN_LABEL, engine=task.engine,
                align_videos=option_on(options, "align_videos"),
                independent_review=reviewed, creation_mode=is_creation,
            )
            servers += replay
        prompt_path.write_text(prompt + creation_context, encoding="utf-8")
        pb._reject_links(prompt_path, label="agent prompt")
        _write_result(pb, task, run, run_id, options, target)
        if pregenerate is not None:
            footage.log("generating the Tripo models the contract lists (one to three minutes each)")
            outcome = pregenerate(None)
            if outcome.get("status") == "failed":
                footage.log(f"Tripo pre-generation failed: {outcome.get('error')}")
    servers = [*builder_video_mcp_servers(workspace.public, candidate / "verification" / "reference-frames"), *servers]
    (run / "agent").mkdir(exist_ok=True)
    (run / "agent" / SERVERS_FILE).write_text(json.dumps({"mcpServers": servers}, indent=2) + "\n", encoding="utf-8")
    pb._write_json(run / "workspace-state.json", {"status": "open", "opened_at": _now()})
    prepared = {"run": run, "candidate": candidate, "prompt": prompt_path, "tools": [s["name"] for s in servers],
                "gl_backend": (gpu or {}).get("backend"), "reviewed": reviewed}
    if is_creation:
        register_prepared_build(name, prepared, features, target,
                                inherited=base_candidate is not None, creation=True)
    return prepared


def register_prepared_build(name: str, prepared: dict[str, Any], features: list[str], target: int,
                            *, tool_prefix: str = "", inherited: bool = False, creation: bool = False) -> None:
    """Publish the prepared native workspace and tools to the standard project record."""
    file = folder(name) / INSTRUCTIONS
    file.write_text(instructions(name, prepared, target, tool_prefix=tool_prefix,
                                 inherited=inherited, creation=creation), encoding="utf-8")
    data = load(name)
    previous = data.get("build") or {}
    data.update(status="building", build={
        "run": str(prepared["run"]), "features": features, "target": target,
        "gl_backend": prepared.get("gl_backend", previous.get("gl_backend")),
        "reviewed": prepared.get("reviewed", previous.get("reviewed", False)),
    })
    save(name, data)


def _spatial(prompt: str, run: Path, candidate: Path) -> str:
    """The spatial helpers and, for gameplay, the measured space (program_bench.run_agent_build's own text)."""
    from bench_builder.independent_review import _base_contract
    from bench_builder.render_kit import install_spatial
    from bench_builder.video_build_task import _space_lines

    install_spatial(candidate)
    prompt += (
        "\n\n## Spatial helpers\n\n`lib/render-kit/spatial.js` (see `lib/render-kit/README.md`) places "
        "cameras from measured rigs (`placeShotCamera`, `rigAt`), builds roads, frontage, vehicle "
        "cabins and floor plans to contract dimensions (`buildRoad`, `buildFrontage`, `buildCabin`, "
        "`buildRooms` with `resolveWalls` for collision) and publishes the scene probe "
        "(`installSceneProbe`, `tagObject`) and a top-down capture (`installTopDownProbe`). "
        "With the probe installed, every replay measures your camera and tagged objects against the "
        "contract's camera rigs and reference boxes (`spatial` in the replay_compare report).\n")
    if "## Space (build it to size" not in prompt:
        try:
            base = _base_contract(run)
            measured = json.loads(base.read_text(encoding="utf-8-sig")) if base else {}
        except (OSError, ValueError):
            measured = {}
        if isinstance(measured, dict) and (measured.get("places") or measured.get("player_camera")
                                           or measured.get("rule_probes") or measured.get("wiki_research")):
            prompt += "\n\n" + _space_lines(measured)
    return prompt


def _write_result(pb, task, run: Path, run_id: str, options: dict[str, str], target: int) -> None:
    """The run's record, in the pipeline's shape (pages and the progress reader read it)."""
    result = {
        "schema_version": pb.SCHEMA_VERSION, "run_id": run_id, "task_id": task.task_id, "task_name": task.name,
        "status": "open", "mode": "lite", "calibration_id": "", "display_name": "",
        "build": {"round": 1, "continuation": False, "conversation_id": run_id, "goal_mode": True,
                  "completion_threshold_percent": target, "autoplay_demo": False, "parent_run_id": "",
                  "harness_options": dict(options)},
        "agent": {"profile_id": RUN_LABEL, "name": "the agent that runs the skill",
                  "note": "no agent is started for this build: the agent that ran `recreate build` builds it"},
        "candidate": None, "scores": {"overall": 0.0, "components": pb._component_scores({})}, "diagnostics": [],
        "artifacts": {"candidate": "candidate", "prompt": "prompt.md", "public_inputs": "public-inputs",
                      "tool_servers": f"agent/{SERVERS_FILE}"},
        "timestamps": {"started_at": _now()},
    }
    if task.development_inputs is not None:
        result["development_inputs"] = json.loads((task.development_inputs / "inputs.json").read_text(encoding="utf-8"))
    pb._write_json(run / pb.RESULT_NAME, result)


def instructions(name: str, prepared: dict[str, Any], target: int,
                 *, tool_prefix: str = "", inherited: bool = False, creation: bool = False) -> str:
    """BUILD.md: how to read the pipeline's build instructions when you are the builder, then those instructions."""
    tool = tool_prefix or f"uv run python -m recreate tool {name}"
    body = MCP_TOOL.sub(lambda match: match.group(1), Path(prepared["prompt"]).read_text(encoding="utf-8"))
    review = f"uv run python -m recreate review {name}"
    workspace_origin = (
        "it inherits the accepted game from the previous round with"
        if inherited else "it starts as the pipeline's starter page with"
    )
    if creation:
        return f"""# Build {name}

You are the builder. Build or extend the playable game inside `{prepared['candidate']}`.

- **Workspace**: `{prepared['candidate']}` ({workspace_origin} the contract, reference clips in `reference_screenshots/`, `lib/render-kit/`, and cached `assets/pbr/`).
- **Tools**: call `{tool} TOOL '{{"json": "arguments"}}'` (or `{tool}` alone to list tools: {', '.join(prepared['tools'])}).
- **Looking at images**: `view_image` means opening the image file directly.
- **No goal/judge boilerplate**: verify with `replay_compare`, `look_fit`, and `controls_check`, then stop when ready for `recreate create verify`.
- **Network and installs**: the workspace's modules are complete; do not install others into the game.

---

{body}
"""
    if prepared.get("reviewed"):
        done = (f"the newest independent review confirmed the build as it stands, and its runtime checks and own checks "
                f"(rule probes and controls, under `checks`) hold")
        reviewed = f"""
  - **The independent review.** Where they say the Harness replays your build and has fresh reviewers judge it,
    you start that review: `{review}`, in the background, once your own record reaches the target. It prints a
    line starting with `REVIEWER` for each reviewer's brief: give the brief file to a fresh subagent of yours,
    the file alone (one that has not seen your notes, reading only), save its whole reply where the line says,
    then create the `.done` file it names. The findings come back in `verification/latest-review.md`: fix them,
    then review again. Nothing interrupts you when the scene stops improving: `{review} --scene-only` asks the
    scene critic alone whenever you want its report."""
    else:
        done = (f"the target ({target}%) and the runtime checks met, and the build's own checks (rule probes and "
                f"controls, under `checks`) holding")
        reviewed = ""
    return f"""# Build {name}

You are the builder. Nothing else runs in the background: the game exists when you have built it.

- **Workspace**: `{prepared['candidate']}`. Build the game there; {workspace_origin}
  the contract, the footage's frames (`reference_screenshots/`), the toolchain (`.runtime/toolchain/`: Node, the
  modules in `node_modules/`, and the Chromium for your own screenshots under `.runtime/toolchain/browsers`).
- **Instructions**: the pipeline's own, below this line of rules. They were written for a builder that a harness
  starts, so read these things your way:
  - **Tools.** A tool they name (`update_progress`, `get_progress`, `sample_frames`, `replay_compare`, ...) is a
    command, run from the repository root: `{tool} TOOL '{{"json": "arguments"}}'`. `{tool}` alone lists the
    tools this build has with their arguments (its tool servers: {', '.join(prepared['tools'])}). A tool the list
    does not have is not part of this build.
  - **Looking at images.** `view_image` means opening the image file with whatever you look at images with.
  - **Goals, turns and rounds.** There is no goal to create or update and no harness that ends a turn. You are
    done when `uv run python -m recreate status {name}` says `complete`: {done}; until then, go on. If your
    session ends first, a later one reads this file and `get_progress` and goes on from the workspace as it is.{reviewed}
  - **Network and installs.** The workspace's modules are complete; do not install others into the game.
- **Helpers.** Use subagents of your own for parts of the work if you have them. Keep one builder's record:
  `update_progress` is the only writer of `builder_checks.json`.
- **When it is built**: `uv run python -m recreate deliver {name}`.

---

{body}
"""


def build(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m recreate build")
    parser.add_argument("name")
    parser.add_argument("--tripo", action="store_true", help="Tripo models: pre-generated from the asset list, and the Tripo tools")
    parser.add_argument("--tripo-budget", type=int, help="the most Tripo credits this build may spend (the Tripo tools refuse past it)")
    parser.add_argument("--gaussian-splat-reconstruct", choices=("first", "third"), help="Gaussian splat reconstruction of the place, seen in first or third person (a recording with inputs)")
    parser.add_argument("--review", action="store_true", help="strict completion: fresh reviewers, your subagents, decide completion on replays (recreate review)")
    parser.add_argument("--no-render-kit", action="store_true", help="leave out the physically based render kit and its look fitting (on by default)")
    parser.add_argument("--target", type=int, default=100, help="the requirement pass target in percent (default 100)")
    args = parser.parse_args(argv)
    if args.tripo and args.tripo_budget:                # the user agreed to it at setup: the tools enforce it, nobody asks
        os.environ["GBB_TRIPO_BUDGET_CREDITS"] = str(args.tripo_budget)
    features = [*CORE_FEATURES, *(f for f, on in (("tripo_assets", args.tripo), ("render_kit", not args.no_render_kit),
                                                  ("reconstruction", bool(args.gaussian_splat_reconstruct)),
                                                  ("strict_completion", args.review)) if on)]
    if args.review and "contract_audit" not in ((load(args.name).get("analysis") or {}).get("features") or ()):
        footage.log("strict completion on a contract that was not audited (its analysis was set up without --review): "
                    "the reviewers also judge requirements the footage cannot show")
    prepared = prepare(args.name, features, view=args.gaussian_splat_reconstruct or "", target=args.target)
    register_prepared_build(args.name, prepared, features, args.target)
    file = folder(args.name) / INSTRUCTIONS
    emit({"instructions": str(file), "workspace": str(prepared["candidate"]), "run": str(prepared["run"]),
          "tools": prepared["tools"], "target": args.target, "strict_completion": prepared["reviewed"],
          "next": f"read {file.name} and build the game, then python -m recreate deliver {args.name}"})
    return 0


def checks(name: str) -> str | None:
    """What the build's own checks (rule probes and controls from load, bench_builder.self_check) still find on the
    build as it stands; None when they hold. A completion claim is not complete while they find something."""
    from bench_builder.self_check import completion_findings

    run = (load(name).get("build") or {}).get("run")
    if not run:
        return None
    try:
        return completion_findings(Path(run))
    except Exception as exc:  # noqa: BLE001 - a broken check is a finding, not a pass
        return f"The build's own checks could not run: {type(exc).__name__}: {exc}"


def progress(name: str) -> dict[str, Any] | None:
    """The build's own record against its target, as the pipeline reads it; None before there is a build."""
    from bench_builder.build_progress import read_build_progress
    from bench_builder.program_bench import RUN_ROOT

    build = load(name).get("build") or {}
    if not build.get("run"):
        return None
    run = Path(build["run"])
    return read_build_progress(RUN_ROOT, run.parent.name, run.name, int(build.get("target") or 100))


def status(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        raise SystemExit("python -m recreate status NAME")
    name = argv[0]
    data = load(name)
    out: dict[str, Any] = {"name": name, "task_id": data["task_id"], "status": data.get("status")}
    if (data.get("analysis") or {}).get("job_id") and not (data.get("build") or {}).get("run"):
        from recreate import analysis

        owed = analysis.pending(name)
        out["contract"] = {"ready": not owed, "pending": owed[:12], "more": max(0, len(owed) - 12)}
    record = progress(name)
    if record is not None:
        out["build"] = {key: record.get(key) for key in (
            "passed", "partial", "failed", "pending", "total", "percentage", "weightedPercentage", "targetPercent",
            "targetSatisfied", "runtimeChecks", "runtimeSatisfied", "scoredBy", "warnings") if record.get(key) is not None}
        findings = checks(name)
        if findings:
            out["build"]["checks"] = findings
        run = Path(data["build"]["run"])
        from bench_builder.builder_progress import strict_scoring

        if strict_scoring(run):                     # fresh reviewers decide, not the builder's own record
            from recreate.review import standing

            review = out["build"]["review"] = standing(run, record.get("independentReview"))
            met = review["confirmed"]
        else:
            met = bool(record.get("targetSatisfied"))
        out["build"]["complete"] = bool(met and record.get("runtimeSatisfied") and not findings)
    emit(out)
    return 0
