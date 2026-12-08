"""Create, analyze, and build tasks for the authenticated Codex CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from .contracts import tool_command
from .models import read_json, run_logged, write_json

ROOT = Path(__file__).resolve().parents[2]


def object_schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


TEXT = {"type": "string"}
SEGMENT = object_schema(
    movement={"type": "string", "enum": ["idle", "forward", "back", "left", "right",
                                         "forward_left", "forward_right"]},
    yaw={"type": "string", "enum": ["still", "left", "right"]},
    pitch={"type": "string", "enum": ["still", "up", "down"]},
    weight={"type": "integer", "minimum": 1, "maximum": 8},
)
EXPLORATION_SCHEMA = object_schema(goal=TEXT, segments={"type": "array", "items": SEGMENT})

INTENT_SCHEMA = object_schema(
    premise=TEXT, player_experience=TEXT, constraints={"type": "array", "items": TEXT},
    image_prompt=TEXT, opening=EXPLORATION_SCHEMA,
)
ANALYSIS_SCHEMA = object_schema(
    usable={"type": "boolean"}, reason=TEXT, connection=TEXT,
    features={"type": "array", "items": object_schema(
        observation=TEXT, implementation=TEXT, frames={"type": "array", "items": {"type": "integer"}},
    )},
    uncertainties={"type": "array", "items": TEXT},
    shared_landmarks={"type": "array", "items": TEXT},
    ignored_artifacts={"type": "array", "items": TEXT},
)


def codex(args, prompt, cwd, log, *, writable=False, images=(), extra_dirs=(), replay_network=False, schema=None, output=None):
    command = [args.codex, "--ask-for-approval", "never", "exec",
               "--skip-git-repo-check", "--sandbox", "workspace-write" if writable else "read-only",
               "--color", "never", "--cd", str(cwd)]
    if replay_network:
        command += ["-c", "sandbox_workspace_write.network_access=true"]
    if args.codex_model:
        command += ["--model", args.codex_model]
    for folder in extra_dirs:
        command += ["--add-dir", str(folder)]
    for image in images:
        command += ["--image", str(image)]
    if schema:
        schema_path = output.with_suffix(".schema.json")
        write_json(schema_path, schema)
        command += ["--output-schema", str(schema_path), "--output-last-message", str(output)]
    run_logged([*command, "-"], log, cwd=cwd, text_input=prompt, timeout=args.agent_timeout)
    if output:
        return read_json(output)


def initialize_design(args, run_dir):
    intent = codex(args, f"""
Turn this original game idea into a concise visual brief for making a playable first-person 3D browser game.

IDEA
{args.idea}

Return an abstract premise, player experience and a handful of constraints. The demo uses WASD, mouse look,
and collision. image_prompt must be a self-contained prompt for one landscape, full-bleed first-person
gameplay frame with recognizable depth, a clear route into unexplored space, and no HUD, text, loading screen,
or letterboxing. Keep its main landmarks in the central wide crop. Show the initial visible world as a visual
hypothesis. Provide 2–4 weighted opening action segments using a short observation, a turn if helpful,
and enough forward movement to reveal space. Weights are relative durations.
Do not write code, specify a complete map, or reference an existing game's characters, assets or levels.
""".strip(), run_dir, run_dir / "intent.log", schema=INTENT_SCHEMA, output=run_dir / "intent.json")
    return {"idea": args.idea, "intent": intent, "accepted_rounds": []}


def plan_exploration(args, design, feedback, anchor, round_dir):
    images = [anchor, *(round_dir / name for name in feedback["views"] if (round_dir / name).is_file())]
    return codex(args, f"""
Plan a short action sequence from these actual browser views and the verified anchor pose. The first image
is the exact Matrix-Game input, additional images are orientation/top-down views where present. Choose a
route toward genuinely unimplemented space, with one shared landmark at the seam. Give 2–4 segments
with relative duration weights. The model takes movement and look actions; the goal text guides the builder.

Intent: {json.dumps(design["intent"], ensure_ascii=False)}
Accepted world: {json.dumps(design["world_state"], ensure_ascii=False)}
Runtime feedback: {json.dumps(feedback, ensure_ascii=False)}
""".strip(), round_dir, round_dir / "explore.log", images=images,
        schema=EXPLORATION_SCHEMA, output=round_dir / "exploration_plan.json")


def analyze(args, world, anchor, observation, native, attempt_dir, round_id):
    phase = "the first executable scene" if round_id == 0 else "one connected addition to the same game"
    measured = native["package"].analysis_dir / "creation_measurements.json"
    command = tool_command(native["name"])
    result = codex(args, f"""
Analyze the generated footage for {phase}. First image: the conditioning anchor. Second image:
timestamped native samples. Read {native['instructions']} for the native tools, and {measured} for
measure_view and measure_camera_motion results. For more evidence actually invoke:
    {command} sample_frames '{{"video":"{native["meta"]["id"]}","start_seconds":0,"end_seconds":1,"count":4}}'
Return the concise structured result described by the output schema. The controller binds it into the
native contract. Keep shared landmarks, visible new features, inferred completion, and diffusion artifacts
explicit. Score usability by spatial coherence, visible additions and whether the extension connects.
Every feature cites numbered evidence frames. Never promote the model's distortions into topology or rules.

Intent: {json.dumps(world["intent"], ensure_ascii=False)}
Accepted world: {json.dumps(world["world_state"], ensure_ascii=False)}
Observation: {json.dumps(observation, ensure_ascii=False)}
""".strip(), attempt_dir, attempt_dir / "analyze.log", writable=True,
        extra_dirs=[native["package"].package_dir], images=[anchor, native["sheet"]],
        schema=ANALYSIS_SCHEMA, output=attempt_dir / "analysis.json")
    if result["usable"]:
        if not 1 <= len(result["features"]) <= 8:
            raise ValueError("Usable analysis must cite one to eight observable features")
        for index, feature in enumerate(result["features"], 1):
            if not feature["frames"] or any(type(k) is not int or not 0 <= k < len(native["frames"])
                                            for k in feature["frames"]):
                raise ValueError("Analysis cited an invalid native evidence frame")
            feature["id"] = f"r{round_id:03d}-f{index:02d}"
    return result


def build(args, prepared, round_dir, native, failure=""):
    from .bridge import serve_tools

    name = native["name"]
    candidate = prepared["candidate"]
    with serve_tools(name, prepared["run"] / "agent") as bridge:
        tool = tool_command(name, bridge)
        images = [path for path in (round_dir / "anchor.png", native["sheet"]) if path.is_file()]
        prompt = f"""
Read {prepared['prompt']} and {project_instructions(name)} for your native workspace and tool bindings.
Your working directory is {candidate}. Attached images: first (when present) is the full-resolution
conditioning anchor (anchor.png), and second is the timestamped native evidence sheet. The creation
instructions at the end of the native prompt specify this round's checkpoint, creative delta, and return
route. Build the real game and use the bound tool CLI in an inner loop. Run replay_compare against the
generated recording, inspect its sheets, fit lighting via createLook and look_fit, run controls_check, and
record verified requirement IDs with update_progress. Use actual output to fix problems, then replay again
if needed. Use the full command prefix below so browser tools run through the round's host bridge. The
prefix in the upstream instructions is the manual form.

Standalone game files and local assets ship. Import Three.js through the render-kit shim or its local
bundled module. Keep node_modules and the development runtime out of shipped game imports.

Bound tool command prefix: {tool}
Example: {tool} replay_compare '{{"seconds":5,"every_seconds":2}}'
Previous verification findings: {failure or "first attempt"}
""".strip()
        codex(args, prompt, candidate, round_dir / "build.log", writable=True,
              extra_dirs=[prepared["run"]], replay_network=True, images=images)


def project_instructions(name):
    return ROOT / "work" / name / "BUILD.md"


def git(game, *args):
    return subprocess.check_output(["git", "-C", str(game), *args], text=True, stderr=subprocess.STDOUT).strip()
