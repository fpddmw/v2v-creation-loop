"""Run a visual-first creation session from a game idea."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys

from .agent import ROOT, analyze, build, git, initialize_design, plan_exploration
from .models import explore, generate_initial_image, matrix_preflight, sha256, write_json
from .play import play_and_verify


def prepare_game(game, previous):
    if previous:
        git(game.parent, "clone", "-q", "--no-hardlinks", str(previous), str(game))
    else:
        game.mkdir()
        git(game, "init", "-q")
        shutil.copytree(ROOT / "vendor/three", game / "vendor/three")


def commit_game(game, round_id):
    git(game, "add", "--all")
    changed = git(game, "diff", "--cached", "--name-only").splitlines()
    if not any(name != "playtest.json" and not name.startswith("vendor/three/") for name in changed):
        raise ValueError("The Coding Agent did not change playable source files")
    git(game, "-c", "user.name=Recreate Creation", "-c", "user.email=creation@localhost",
        "commit", "-qm", f"Accept creation round {round_id}")
    return git(game, "rev-parse", "HEAD")


def matrix_actions(direction, latent_frames, attempt=0):
    count = 4 * (latent_frames - 1) + 1
    neutral = min(4, count // 5)
    turn_end = neutral + (count - neutral) // 3
    yaw = {"left": -0.1, "forward": 0.0, "right": 0.1}[direction]
    # Try a shorter turn on the first retry and a straight approach on the second.
    turn_scale = (1, 0.6, 0)[attempt]
    keyboard, mouse = [], []
    for index in range(count):
        turning = index < turn_end and bool(yaw * turn_scale)
        keyboard.append([int(index >= neutral and not turning), 0, 0, 0])
        mouse.append([0, yaw * turn_scale if index >= neutral and turning else 0])
    return {"keyboard": keyboard, "mouse": mouse}


def step_status(state_path, state, stage, **fields):
    state.update(stage=stage, **fields)
    write_json(state_path, state)
    print(f"[{stage}] {fields.get('round', '')}", flush=True)


def imagine_and_analyze(args, design, observation, round_dir, round_id, state_path, state):
    anchor = round_dir / "anchor.png"
    direction = observation["exploration"]["direction"]
    for attempt in range(args.video_retries + 1):
        attempt_dir = round_dir / f"attempt_{attempt:02d}"
        attempt_dir.mkdir()
        actions = attempt_dir / "actions.json"
        write_json(actions, matrix_actions(direction, args.latent_frames, attempt))
        step_status(state_path, state, "imagine", round=round_id, attempt=attempt)
        video = explore(args, anchor, actions, attempt_dir, args.seed + round_id * 3 + attempt)
        step_status(state_path, state, "analyze", round=round_id, attempt=attempt)
        analysis, sheet = analyze(args, design, anchor, observation, video, attempt_dir, round_id)
        if analysis["usable"]:
            shutil.copyfile(video, round_dir / "exploration.mp4")
            shutil.copyfile(actions, round_dir / "actions.json")
            return analysis, sheet, attempt_dir.name
    raise RuntimeError(f"No usable exploratory video after {args.video_retries + 1} attempts: {analysis['reason']}")


def build_and_verify(args, game, round_dir, design_path, features, sheet, history, state_path, state, round_id):
    for attempt in range(2):
        step_status(state_path, state, "build", round=round_id, attempt=attempt)
        try:
            build(args, game, round_dir, design_path, sheet, history, repair=bool(attempt))
            step_status(state_path, state, "play_and_verify", round=round_id, attempt=attempt)
            return play_and_verify(game, round_dir, history, features, attempt)
        except Exception as exc:
            (round_dir / f"build_error_{attempt}.txt").write_text(str(exc) + "\n", encoding="utf-8")
            if attempt:
                raise
            (round_dir / "verify_error.txt").write_text(str(exc) + "\n", encoding="utf-8")


def run(args, run_dir):
    run_dir.mkdir(parents=True)
    state_path = run_dir / "state.json"
    state = {"game": None, "accepted": []}
    game = None
    history = []
    try:
        step_status(state_path, state, "intent")
        design = initialize_design(args, run_dir)
        write_json(run_dir / "design.json", design)
        round_zero = run_dir / "round_000"
        round_zero.mkdir()
        step_status(state_path, state, "imagine_initial_image", round=0)
        generate_initial_image(design["intent"]["image_prompt"], round_zero, args.image_model, args.image_base_url)
        observation = {
            "source": "generated_image",
            "exploration": {
                "direction": design["intent"]["opening_direction"],
                "goal": "Depict the opening space and playable route suggested by the game idea.",
            },
        }
        for round_id in range(args.rounds):
            round_dir = run_dir / f"round_{round_id:03d}"
            anchor = round_dir / "anchor.png"
            if game is not None:
                step_status(state_path, state, "explore", round=round_id)
                round_dir.mkdir()
                previous_feedback = history[-1]
                previous_anchor = game.parent / previous_feedback["observation"]
                shutil.copyfile(previous_anchor, anchor)
                if sha256(anchor) != previous_feedback["observation_sha256"]:
                    raise ValueError("The next round anchor does not match the accepted browser render")
                observation = {
                    "source": "game_render", "game_commit": previous_feedback["game_commit"],
                    "pose": previous_feedback["frontier"],
                    "exploration": plan_exploration(args, design, previous_feedback, anchor, round_dir),
                }
            observation["anchor_sha256"] = sha256(anchor)
            write_json(round_dir / "observation.json", observation)
            analysis, sheet, attempt_name = imagine_and_analyze(
                args, design, observation, round_dir, round_id, state_path, state,
            )
            target = {
                "round": round_id, "source": attempt_name, "observation": observation,
                "video_sha256": sha256(round_dir / "exploration.mp4"), "analysis": analysis,
            }
            candidate_design = round_dir / "design_candidate.json"
            write_json(candidate_design, {**design, "current_target": target})
            candidate = round_dir / "game"
            prepare_game(candidate, game)
            feedback = build_and_verify(
                args, candidate, round_dir, candidate_design, analysis["features"], sheet, history, state_path, state,
                round_id,
            )
            feedback["game_commit"] = commit_game(candidate, round_id)
            write_json(round_dir / "validation.json", feedback)
            game = candidate
            history.append(feedback)
            design["accepted_rounds"].append({**target, "game_commit": feedback["game_commit"]})
            write_json(run_dir / "design.json", design)
            state["accepted"].append({"round": round_id, "game_commit": feedback["game_commit"]})
            step_status(state_path, state, "accepted", round=round_id, game=str(game.relative_to(run_dir)))
        step_status(state_path, state, "complete")
    except Exception as exc:
        failed_stage = state.get("stage")
        step_status(state_path, state, "failed", failed_stage=failed_stage, error=str(exc))
        raise
    return game


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m recreate create", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--idea")
    source.add_argument("--idea-file", type=Path, help="UTF-8 game brief")
    parser.add_argument("--rounds", type=int, choices=[1, 2, 3], default=3, help="Includes the initial creation round")
    parser.add_argument("--run-dir", type=Path, help="New directory for the game versions and evidence")
    parser.add_argument("--image-model", default="gpt-image-1.5")
    parser.add_argument("--image-base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--codex", default=os.getenv("CODEX_CLI", "codex"))
    parser.add_argument("--codex-model", default=os.getenv("CODEX_MODEL"))
    parser.add_argument("--agent-timeout", type=int, default=1200, help="Per Codex call, in seconds")
    parser.add_argument("--matrix-dir", default=os.getenv("MATRIX_GAME_DIR"))
    parser.add_argument("--matrix-checkpoint", default=os.getenv("MATRIX_GAME_CHECKPOINT"))
    parser.add_argument("--matrix-vae-dir", default=os.getenv("MATRIX_GAME_VAE_DIR"))
    parser.add_argument("--matrix-python", default=os.getenv("MATRIX_GAME_PYTHON", "python"))
    parser.add_argument("--matrix-ssh", default=os.getenv("MATRIX_GAME_SSH"))
    parser.add_argument("--latent-frames", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-retries", type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args(argv)
    if args.idea_file:
        args.idea = args.idea_file.read_text(encoding="utf-8")
    args.idea = args.idea.strip()
    if not args.idea:
        parser.error("The game idea cannot be empty")
    if args.latent_frames < 3 or args.latent_frames % 3:
        parser.error("--latent-frames must be a positive multiple of 3")
    if not 0 <= args.seed <= 2**32 - 10:
        parser.error("--seed must be in [0, 4294967286]")
    run_dir = (args.run_dir or ROOT / "work" / "creation" /
               datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")).resolve()
    try:
        matrix_preflight(args)
        game = run(args, run_dir)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Creation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Playable game: {game}\nEvidence: {run_dir}")
    return 0
