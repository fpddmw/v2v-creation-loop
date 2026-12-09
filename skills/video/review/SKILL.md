---
name: video-review
description: Evaluate generated exploration clips for Buildable Imagination (`Continuity`, `Novelty`, `Geometry`, `Buildability`) before committing Coding Agent budget.
---

# Video Review (R2V Feasibility Gate & CreationDelta)

Evaluate whether a generated exploration clip should be passed to Coding Agent (`usable: true` with `CreationDelta`) or rejected back to Video Director (`usable: false` with structured failure diagnosis). Pair this skill with `skills/core/video-observation/SKILL.md` and `skills/core/creation-delta/SKILL.md`.

## 1. Required Inputs
- Conditioning `anchor.png`
- Extracted evidence sheet (`evidence.jpg`) and sampled frames (`frames/`)
- Programmatic telemetry: `observation.json`, `motion_track.json`, `sanity.json`
- Active `exploration_plan.json`, `WorldState`, and `library/styles/<style>/STYLE.md`

## 2. Four Discrete Evaluation Checks
Score each check discretely as **`pass` | `weak` | `fail`** (NEVER invent numeric quality scores like `84.3`):
1. **Continuity**: Does the clip begin from the anchor seam and preserve named `preserve_landmarks`?
2. **Novelty**: Does the camera genuinely move into unbuilt 3D space? (Reject static-camera flicker—e.g. fire/rain/shimmer flagged by `static_camera_warning`—with zero spatial discovery.) On a Gate-Setup Round (`gate_round`), advancing into the close-up approach/threshold of a sealed doorway to expose flanking masonry, jamb depth, and floor-seam landmarks counts as valid buildable novelty (`pass`/`weak`, NOT `fail`) even though Matrix-Game cannot open a sealed door yet; reserve rooms beyond the gate for the Post-Gate Round.
3. **Geometry**: Are floor, walls, arches, and depth cues coherent enough to map into 3D coordinates?
4. **Buildability**: Can Three.js + curated `catalog.json` modules realize the new features without hallucinated photoreal complexity?

## 3. Acceptance vs Rejection Rules
- **Accept (`usable: true`)**: Continuity, Novelty, Geometry, and Buildability are non-`fail` (do NOT reject solely for minor lighting, exposure, or fog differences—Three.js lighting is adjustable).
  - Emit complete `CreationDelta`: `verdict`, `shared_landmarks`, `connection`, `visible_additions` (1–8 concrete items citing `frames`), `inferred_fill`, `ignored_artifacts`.
- **Reject (`usable: false`)**: Any of the 4 checks is `fail` or `sanity.json` failed (`ok: false`).
  - Consult `references/failure-diagnosis.md` and produce structured failure fields: `usable: false`, `verdict`, `reason`, `failure_type`, `evidence_frames`, `retry_hint` (`{"motion_template": ..., "reduce_rotation": ..., "latent_frames": ..., "note": ...}`).
  - Inside an autonomous Video Station with remaining budget (`used < max_rollouts` in `budget.json`), immediately apply `retry_hint` back in `video-director` to adjust `exploration_plan.json` and retry once; if the budget is exhausted (`used >= max_rollouts`), write the final rejected `delta.json` cleanly so the loop halts and preserves all evidence.
- Never fabricate buildable objects not grounded in actual sampled frames.
