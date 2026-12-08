# Failure Diagnosis & Feedback Reference

Distilled from `cajias/agentic-video-skills` (MIT) QC protocol and `v2v` Build-Feedback rules.

## 1. Failure Taxonomy (`failure_type` Enum)

| `failure_type` | Observed Symptom | Actionable `retry_hint` for Video Director |
| :--- | :--- | :--- |
| **`video_corrupted`** | Bad resolution, < 3 frames, blank/flat frames (`sanity.ok == false`) | Keep template or switch to `advance`, increment `seed`, check anchor image |
| **`insufficient_exploration`** | Camera turns in place or pixel energy comes only from flicker/flames/rain (`static_camera_warning: true`), revealing no buildable depth | Switch to `advance` or `cross-threshold`, set `reduce_rotation: true` |
| **`anchor_disconnect`** | Frame 0 jumps away from `anchor.png` or `preserve_landmarks` disappear immediately | Set `reduce_rotation: true`, shorten `latent_frames: 12`, pick clearer seam frontier |
| **`severe_artifact`** | Wall melting, Escher impossibility, flickering doorway morphs | Reduce rotation (`reduce_rotation: true`), try `advance` + new `seed` |
| **`unbuildable_complexity`** | Rollout invents dense organic crowds/hyper-ornate interiors impossible for Three.js + `catalog.json` | Change `motion_template` toward simpler `advance` / `reveal-left` / `reveal-right` and different `seed` |
| **`no_post_interaction_change`** | Pre-rollout `KeyE` capture did not visibly alter the gate/doorframe view | Verify `pre_interaction` target & trigger range before re-capturing anchor |

## 2. Build Feedback Carried Across Rounds
Record what previous Coding Agent rounds succeeded or struggled with (`round_feedback.json`) so future Video Director runs adapt:
- If previous build required `Repair` due to `seam` blocking or narrow doorway clearances, prefer centered `advance` / `cross-threshold` templates with wider sightlines.
- If previous build showed large visual gap, stay strictly aligned with `STYLE.md` (`ancient-ruins` palette and chunky modular silhouettes) during subsequent anchor captures.
