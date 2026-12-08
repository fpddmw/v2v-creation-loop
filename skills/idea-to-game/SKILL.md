---
name: idea-to-game
description: Create and iteratively evolve an original playable 3D browser game from a text idea through visual imagination (OpenAI Images + Matrix-Game 2.0) and Recreate-AAA's native rendering, replay comparison, and verification pipeline. Use when the user asks to invent or grow a new game from a prompt/idea rather than recreating an existing gameplay recording.
---

# Idea to Game (Visual-First Creation Loop)

Work from the Recreate-AAA checkout root using `uv run python -m recreate create ...`.
Every round builds or extends a single cumulative Three.js browser game using Recreate-AAA's native `render-kit`, `spatial.js`, fixed-step `replay_compare`, `look_fit`, and `controls_check` tools.

## 1. Prerequisites & Modes

- **Real inference mode** (cold-start image + Matrix-Game 2.0 Universal):
  - Set `OPENAI_API_KEY` and ensure `codex login status` is authenticated.
  - Set `MATRIX_GAME_DIR`, `MATRIX_GAME_CHECKPOINT`, and `MATRIX_GAME_VAE_DIR` (plus `MATRIX_GAME_SSH` and `MATRIX_GAME_PYTHON` when running Matrix-Game on a remote CUDA host).
- **Local fixture / testing mode** (no CUDA required):
  - Pass `--fixture-video path/to/round0.mp4 [--fixture-video round1.mp4]` to supply test rollouts while exercising the full native Recreate-AAA analysis, build, replay comparison, and multi-round inheritance loop.

## 2. Two Workflows

### A. Automated multi-round run (recommended)
```sh
uv run python -m recreate create run --idea "Your game idea" --rounds 3 --run-dir work/creation/my-game
```
If interrupted or a round fails verification, resume cleanly from the last checkpointed state:
```sh
uv run python -m recreate create run --resume --run-dir work/creation/my-game
```

### B. Stage-by-stage / Agent-driven workflow
1. `uv run python -m recreate create init --idea "…" --run-dir PATH` — generate `world_design.json` intent & opening action script.
2. `uv run python -m recreate create explore --run-dir PATH` — generate Round 0 conditioning `anchor.png` (or reuse `next_anchor.png` + frontier views on extension rounds and plan `exploration_plan.json`).
3. `uv run python -m recreate create imagine --run-dir PATH` — compile `actions.json` and run Matrix-Game (or copy fixture) to produce `exploration.mp4`.
4. `uv run python -m recreate create analyze --run-dir PATH` — register the native task, run `sample_frames` / `measure_view` / `measure_camera_motion`, compile `actions.json` into `recordings/wm-rNNN/input.jsonl`, extract `creation_delta`, and bind `game_design.json`.
5. `uv run python -m recreate create build --prepare-only --run-dir PATH` — prepare the inherited `candidate/` workspace (`render-kit`, `spatial.js`, `BUILD.md`) without launching Codex; build directly inside `candidate/` using the native tools listed in `BUILD.md`.
6. `uv run python -m recreate create verify --run-dir PATH` — run `replay_compare`, `controls_check`, checkpoint & landmark checks, seam `outbound`/`return_path`, and continuous walk from `spawn`; commit `G_t` and update `world_design.json`.
7. Repeat steps 2–6 for subsequent rounds, then run `uv run python -m recreate create deliver --run-dir PATH`.
8. Check progress anytime with `uv run python -m recreate create status --run-dir PATH`.

## 3. Builder Runtime Contract Quick Reference

- **Normal play & checkpoints**: Keep normal spawn + WASD/pointer-lock mouse look working at the root URL, and restore exact pose for `?checkpoint=<id>` (for every checkpoint in `public-inputs`).
- **Native probes & look**: Use `lib/render-kit/look.js` (`createLook`) + `look_fit`, and call `installSceneProbe`, `installTopDownProbe`, and `tagObject` from `lib/render-kit/spatial.js`.
- **`creation_routes.json`**: Provide `outbound` and `return_path` (1–20 steps each of `{"keys":["KeyW"],"ms":500,"dx":0,"dy":0}` with `ms` 20–2500, `dx/dy` integers in `-2000..2000`, `outbound` moving `>= 1 m` to a frontier with `>= 1` visible `tagObject` landmark, `return_path` returning within `2.0 m` of start; optional `from_spawn` up to 60 steps on extension rounds).
- **No unnecessary boilerplate**: Creation mode does not require `create_goal`, `update_progress`, `builder_checks.json`, gamepad support, or audio tracks.
