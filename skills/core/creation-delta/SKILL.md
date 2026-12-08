---
name: creation-delta
description: Analyze synthetic world-model exploration rollouts to separate shared connection landmarks, visible new features, inferred fill, and diffusion artifacts.
---

# Creation Delta Extraction

When analyzing a generated exploration clip (e.g., from Matrix-Game or a fixture clip) for an original game round:

1. **Compare the conditioning anchor (`anchor.png`) against the sampled rollout sheet**:
   - `shared_landmarks`: elements visible in BOTH the conditioning anchor and the rollout that physically anchor the new round to prior geometry.
   - `connection`: explicit spatial description of how the new area connects out from the shared seam (direction, opening, elevation, sightline).
   - `visible_additions`: 1–8 concrete new structures, props, terrain formations, or interactive elements visibly revealed in the rollout, each citing valid sampled frame indices `0..N-1`.
   - `inferred_fill`: off-camera or blurred regions (side walls, return sightlines, backing geometry) that the builder must plausibly complete so a human can explore cleanly without falling off the world.
   - `ignored_artifacts`: temporal flicker, texture swimming, impossible Escher warping, or floating fragments caused by diffusion errors—do NOT instruct the builder to faithfully reproduce model distortions.

2. **Treat camera motion as approximate (strict 4-way provenance)**:
   - Keep `ActionSchedule` (requested model inputs), `MotionTrack` (estimated visual motion), `ActionTrace` (compiled replay inputs), and runtime trace (`probe.json`) strictly separate. Do not add replay-only game shortcuts to match synthetic motion.
   - Pair with `skills/video/review/SKILL.md` for discrete `verdict` evaluation (`continuity`, `novelty`, `geometry`, `buildability` ∈ `pass|weak|fail`) and structured `failure_type` / `retry_hint` rejection when no new buildable 3D space is revealed.
   - Trust visible landmark parallax over minor optical-flow jitter, while keeping `player_camera.hfov_deg` and `eye_height_m` consistent across rounds.
