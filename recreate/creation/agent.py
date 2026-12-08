"""Create, analyze, and build tasks for the authenticated Codex CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw
from bench_builder.video_agent_tools import VideoAgentToolService

from .models import read_json, run_logged, write_json

ROOT = Path(__file__).resolve().parents[2]


def object_schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


TEXT = {"type": "string"}
DIRECTION = {"type": "string", "enum": ["forward", "left", "right"]}
INTENT_SCHEMA = object_schema(
    premise=TEXT, player_experience=TEXT, constraints={"type": "array", "items": TEXT},
    image_prompt=TEXT, opening_direction=DIRECTION,
)
ANALYSIS_SCHEMA = object_schema(
    usable={"type": "boolean"}, reason=TEXT, connection=TEXT,
    features={"type": "array", "items": object_schema(
        observation=TEXT, implementation=TEXT, frames={"type": "array", "items": {"type": "integer"}},
    )},
    uncertainties={"type": "array", "items": TEXT},
)
EXPLORATION_SCHEMA = object_schema(direction=DIRECTION, goal=TEXT)


def codex(args, prompt, cwd, log, *, writable=False, images=(), schema=None, output=None):
    command = [args.codex, "--ask-for-approval", "never", "exec", "--ephemeral",
               "--skip-git-repo-check", "--sandbox", "workspace-write" if writable else "read-only",
               "--color", "never", "--cd", str(cwd)]
    if args.codex_model:
        command += ["--model", args.codex_model]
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
hypothesis. Choose an opening camera action.
Do not write code, specify a complete map, or reference an existing game's characters, assets or levels.
""".strip(), run_dir, run_dir / "intent.log", schema=INTENT_SCHEMA, output=run_dir / "intent.json")
    return {"idea": args.idea, "intent": intent, "accepted_rounds": []}


def plan_exploration(args, design, feedback, anchor, round_dir):
    return codex(args, f"""
Plan one short exploration from this actual browser render and verified camera pose. The game already
contains the accepted design below. Choose a visible frontier, opening or direction of exploration where
the game can plausibly grow beyond what has already been built. Give a concrete goal for the next design
handoff and a relative direction (forward, left or right) for Matrix-Game's action conditioning.
The builder's suggestion is a hint; use the actual screenshot and keep one visible landmark at the seam.
There is no textual conditioning in the video model, so make the goal achievable with the selected motion.

Accepted design: {json.dumps(design, ensure_ascii=False)}
Runtime feedback: {json.dumps(feedback, ensure_ascii=False)}
""".strip(), round_dir, round_dir / "explore.log", images=[anchor],
        schema=EXPLORATION_SCHEMA, output=round_dir / "exploration_plan.json")


def evidence(video, attempt_dir):
    # Use the actual upstream video package sampler rather than a second extraction implementation.
    service = VideoAgentToolService(video.parent, attempt_dir / "overview", attempt_dir / "samples")
    meta = service.get_video_metadata(video.stem)["video"]
    result = service.sample_frames(video.stem, 0, meta["duration_seconds"], count=6, width=420)
    frames = result["frames"]
    sheet = Image.new("RGB", (1284, 526), "#181c20")
    draw = ImageDraw.Draw(sheet)
    for frame in frames:
        index = frame["index"]
        x, y = 428 * (index % 3), 263 * (index // 3)
        with Image.open(service.package_dir / frame["path"]) as image:
            image.thumbnail((420, 236))
            sheet.paste(image, (x, y))
        draw.text((x + 4, y + 240), f"Frame {index}  {frame['timestamp_seconds']:.2f}s", fill="white")
    image_path = attempt_dir / "evidence.jpg"
    sheet.save(image_path, quality=93)
    write_json(attempt_dir / "evidence.json", {"video": meta, "frames": frames})
    return image_path, len(frames)


def analyze(args, design, anchor, observation, video, attempt_dir, round_id):
    sheet, count = evidence(video, attempt_dir)
    skill = ROOT / "skills/video-to-game-understanding/SKILL.md"
    phase = "the first executable scene" if round_id == 0 else "one connected new area of the same game"
    result = codex(args, f"""
Analyze this synthetic gameplay hypothesis for {phase}. The first image is the anchor; the second image
shows timestamped frames from one Matrix-Game action-conditioned rollout. There is no original game behind
the clip. Use the upstream skill at {skill} for chronological, evidence-linked observations. This task's
schema and creation instructions supersede its recreation, detector, delegation, and goal instructions.

Return usable=false if the sequence supplies no coherent space to build (or, on extension, no connected
new visible area). State what is visible and what is inferred. Focus on up to six actionable visual or
spatial features. Each feature must cite at least one numbered frame and include how to implement it.
During extension, distinguish a real visible addition from objects already present in the accepted game.
Do not infer actual simulation mechanics or exact scale from the synthetic frames; keep the brief's rules.
In connection describe the shared visual landmark and how the new content connects to it.

Current design: {json.dumps(design, ensure_ascii=False)}
Starting observation: {json.dumps(observation, ensure_ascii=False)}
""".strip(), attempt_dir, attempt_dir / "analyze.log", images=[anchor, sheet],
        schema=ANALYSIS_SCHEMA, output=attempt_dir / "analysis.json")
    if result["usable"]:
        if not 1 <= len(result["features"]) <= 6:
            raise ValueError("Usable analysis must have one to six evidence-linked features")
        for index, feature in enumerate(result["features"], 1):
            if not feature["frames"] or any(type(k) is not int or not 0 <= k < count for k in feature["frames"]):
                raise ValueError("Analysis cited an invalid evidence frame")
            feature["id"] = f"r{round_id:03d}-f{index:02d}"
    return result, sheet


BUILD_PROTOCOL = """
Write game source only inside the current game workspace. Use the local ./vendor/three/build/three.module.js.
The deliverable is a static index.html and local assets, playable by normal WASD keys and mouse look, with
first-person perspective, wall collision and a continuous traversable 3D world. All imagery is actual 3D
rendered by the game. The reference artwork and generated video are observations for scene design.

For automated play support ?capture=1. In this mode the canvas fills the viewport, with no UI/start overlay,
and normal keydown/keyup listeners still update input state. The simulation advances only via
window.creation.advance({frames, yaw, pitch}). Advance a fixed 1/60 second per frame using the SAME movement
and collision code as ordinary play, apply look deltas in radians once per call, then render the current
state. Positive yaw turns right, positive pitch looks up. window.creation.getPose() returns a plain
{position:[x,y,z], yaw, pitch} with finite numbers. Capture mode starts at the normal spawn. Keep the
spawn, speed, input conventions, and all previously accepted routes and geometry stable on extension.

Write playtest.json at the game root with keys:
  outbound: an array of {keys, frames, yaw, pitch} from the previous frontier (from spawn on round 0)
    through the target area to the new frontier;
  return_path: an array of those same commands leading from the new frontier back to the outbound start;
  next_exploration: {direction: "forward"|"left"|"right", goal: descriptive string};
  implemented_features: one {id, source, description} per current target feature, using its exact ID and
    a relative path to the actual source or asset that realizes it. Describe approximations candidly.
Keys are an array chosen from "KeyW", "KeyA", "KeyS", "KeyD"; frames are 1–240 ticks, yaw and pitch are
finite deltas in radians. Start a route with a short clear segment. Test paths must use normal movement,
not teleportation, and move at least one world unit. Return path should end near the outbound start.
On extension, keep the previous accepted outbound commands byte-for-byte reproducible in behavior.
The runner independently replays them before your new outbound. A blocking boundary at the previous
frontier may be opened behind the seam to enable the new path. Face the unexplored space at the end
of outbound. If repairing, change only what is needed to address the failed check.
"""


def build(args, game, round_dir, design_path, sheet, feedback, *, repair=False):
    previous = round_dir / "previous_feedback.json"
    write_json(previous, feedback)
    prior = bool(feedback)
    phase = "extend the checked-in game in this workspace" if prior else "create the first game in this empty workspace"
    failures = (round_dir / "verify_error.txt").read_text() if repair else ""
    prompt = f"""
Read the cumulative design and current target from {design_path}. Read accepted engine observations and
prior navigation commands from {previous}. Use the attached evidence frames to {phase}. Keep the game
design's intent and controls and implement the current target using real geometry and collision.
Draw visible connections and key landmarks from the generated images. Infer only the minimum missing content
needed to make the observed proposal playable. The last accepted Git commit is available on extension.
{BUILD_PROTOCOL}
Verification feedback from repair attempt (empty on first attempt): {failures}
""".strip()
    codex(args, prompt, game, round_dir / "build.log", writable=True, images=[sheet])


def git(game, *args):
    return subprocess.check_output(["git", "-C", str(game), *args], text=True, stderr=subprocess.STDOUT).strip()
