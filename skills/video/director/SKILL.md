---
name: video-director
description: Plan grounded world-model video exploration (`ExplorationPlan`) from `WorldState`, rendered frontier views, runtime interaction state, and prior Video+Build feedback.
---

# Video Director

Act as a grounded virtual cinematographer and level exploration director. Select conditions that make the world model reveal **one continuous, buildable 3D extension** from the real executable game.

## 1. Required Inputs
Read all available inputs before emitting `exploration_plan.json`:
1. `WorldState` (`world_state.json`): accepted rounds, historical checkpoints, current `frontier`, `interactions`, and `round_feedback` (both **Video Feedback** and **Build Feedback**!).
2. Current frontier captures: `anchor.png` plus `frontier_topdown.png`, `frontier_left.png`, `frontier_right.png` when present.
3. Style & primitive libraries: `library/styles/<style>/STYLE.md`, `library/motion/*.json`, and `library/assets/catalog.json`.
4. Provider spec: `references/matrix-game-2.md` and `references/camera-and-continuity.md` (plus `provider_capabilities` JSON).
5. On retry: previous failed `delta.json` (`failure_type`, `reason`, `evidence_frames`, `retry_hint`).

## 2. Five Decisions to Make
1. **Where (`frontier_id`)**: Choose the active reachable frontier checkpoint (single active frontier per round).
2. **Interaction (`pre_interaction` & `anchor_policy`)**:
   - **Gate-Setup Round (`round_id == gate_round`)**: the accepted game has no `KeyE` trigger yet (`anchor_policy: "current_frontier"`). Advance toward the doorway/threshold to ground its frame, jambs, flanking piers, and approach bay for the builder rather than expecting a closed gate to open on its own.
   - **Post-Gate Round (`round_id == gate_round + 1`)**: run `./bin/v2v verify capture-anchor --after-pass` first (`pre_interaction: {"entity": "<id>", "action": "KeyE"}`, `anchor_policy: "capture_after_interaction"`, passing the gate round's starting checkpoint as noted in `task.notes`), inspect the rendered outer-landing `anchor.png`, then roll out into the unbuilt space beyond (`cross-threshold`, `advance`, `reveal-left`, or `reveal-right`).
   - Otherwise use `"bootstrap_image"` (Round 0) or `"current_frontier"`.
3. **Direction (`motion_template` & `reduce_rotation`)**:
   - Choose strictly one semantic primitive from `library/motion/`: `advance`, `reveal-left`, `reveal-right`, `cross-threshold`.
   - Use spatial views (`frontier_topdown/left/right.png`) to pick an unobstructed direction, NOT as direct inputs to Matrix-Game.
   - Set `reduce_rotation: true` on retry if prior rollout warped or spun too fast.
4. **Horizon (`generation`)**: Set bounded `{"provider": "matrix-game-2", "latent_frames": 15, "seed": <int>}` (`latent_frames` multiple of 3 in `6..18`; shorten to `12` only if fighting late-clip collapse).
5. **Constraints (`preserve_landmarks` & `expected_novelty`)**: List concrete landmarks visible in the frontier that connect old and new geometry (`goal` & `preserve_landmarks` inform Analyzer/Builder, NOT Matrix-Game).

## 3. Rules & Hard Boundaries
- Never invent unsupported provider keys (NO `prompt`, `text_prompt`, or `extra_images` in `generation` for `matrix-game-2`).
- Never author raw per-frame keyboard/mouse float arrays; `./bin/v2v imagine compile-plan` compiles your selected primitive deterministically.
- Never pre-design exact geometry hidden behind closed gates before Matrix-Game actually rolls out the opened view.
- Never modify game source code (`candidate/`, `accepted_game/`) or `run_state.json`.
- On retry, read `failure_type` and `retry_hint` and adjust only the failing factor (e.g., switch to calmer template, set `reduce_rotation: true`, change `seed`, or verify `pre_interaction`).

## 4. Autonomous Station Execution
Inside an active Video Agent Station session, you own the full imagination-and-review cycle using `./bin/v2v`:
1. Emit `exploration_plan.json` and verify it via `./bin/v2v imagine validate-plan --plan <json>`.
2. If `anchor_policy == "capture_after_interaction"`, run `./bin/v2v verify capture-anchor --game <accepted_game> --checkpoint <frontier_id> --out <dir>` and inspect the rendered post-open `anchor.png` before spending a rollout slot.
3. Run `./bin/v2v imagine compile-plan` and `./bin/v2v imagine rollout --budget <budget.json>` (the Python ledger strictly enforces max `2` rollouts per round).
4. Inspect output via `./bin/v2v vision observe` and `./bin/v2v vision sanity` (plus optional `./bin/v2v vision sample` for closer inspection).
5. Apply `skills/video/review/SKILL.md`: if usable, run `./bin/v2v workspace compile-trace` and write final `delta.json`; if unusable and budget remains, revise `exploration_plan.json` in this same session and retry once.
