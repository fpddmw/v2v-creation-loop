---
name: creation-world-seam
description: Multi-round world extension protocol — spawn vs ?checkpoint=<id> restoration, landmark continuity, and creation_routes.json seam verification.
---

# Creation World Seam & Continuation

Every creation round extends one cumulative playable game (`game_dir`).

1. **Normal Spawn vs `?checkpoint=<id>`**:
   - Loading the root URL (no query parameter) must initialize the playable opening spawn of the complete world (`WASD` + pointer-lock mouse look ready immediately, no blocking splash menu).
   - Loading `?checkpoint=<id>` for ANY checkpoint in `WorldState.checkpoints` (all historical rounds plus the current round) must deterministically teleport the player/camera to that checkpoint's exact position and heading so fixed-step replays and seam audits start on the exact anchor pose.
   - On extension rounds (`round_id > 0`), preserve earlier geometry, spawn, collisions, and checkpoints—keep a continuous walkable path open from spawn all the way to the new area.

2. **Landmark Tagging for Continuity**:
   - Tag key spatial structures in every round with `spatial.tagObject(mesh, typeId, instanceId)`.
   - At least half of each historical checkpoint's tagged landmarks (minimum 1) should remain recognizable when revisiting `?checkpoint=<id>` unless legitimately occluded by close surrounding geometry.

3. **`creation_routes.json` Contract (`v2v.checkpoint.v1`)**:
   Write `creation_routes.json` at the root of `game_dir`:
   - `outbound`: 1–20 steps (`{"keys": ["KeyW"], "ms": 500, "dx": 0, "dy": 0}`).
     - Starts at the current round's checkpoint, walks at least **1.0 m** through the newly built area, and stops at an unobstructed frontier facing unexplored space with **at least 1 visible `tagObject` landmark** in frame (this camera view becomes the next round's `anchor.png`).
   - `return_path`: 1–20 steps returning within **2.0 m** of the outbound start under normal collision (after `verify seam` rotates the camera -180 px horizontally to face back).
   - `from_spawn` *(recommended on `round_id > 0`)*: up to 80 steps walking continuously from normal root spawn to the new frontier.
   - `interaction` *(required on interactive gate rounds)*: object specifying `id`, `required_key` (`"KeyE"`), `blocked_probe` (steps checking passage is blocked before `KeyE`), `trigger` (steps pressing `KeyE`), `settle_ms` (`0..5000`), `pass_probe` (steps advancing through the opened gate after `KeyE`), and `use_post_interaction_anchor: true` so post-open rendered captures can feed the next round's exploration.
   - `playthrough` *(recommended on final round)*: up to 120 steps walking from root spawn through every area, triggering interactive gates with `KeyE`, and returning toward spawn for delivery MP4 capture.
   - Allowed keys: `KeyW`, `KeyA`, `KeyS`, `KeyD`, `Space`, `ShiftLeft`, `KeyE`, `KeyF`. `ms` in `20..2500`, integer `dx`/`dy` in `-2000..2000`.

4. **Post-Open Doorway Framing for World-Model Continuity**:
   - On interactive gate rounds, stop `outbound` 2.0–2.4 m before the closed gate (with `KeyE` reach >= 3.5 m) so the full doorway frame and opening leaves stay visible in `before_interaction.png` and `next_anchor.png`, and Matrix-Game clears the doorway in under 2 s.
   - Behind the opened doorway, build ONLY a short 4–5 m walkable stone threshold landing beyond the sill ending at a clear step/collider (NEVER a 25+ m slab highway), keep `look.sky.visible = true` (no opaque fog/mist curtain), and place textured unwalkable distant ground plus low ruined silhouettes 15–35 m out toward the sky horizon (without prebuilding playable chamber rooms) so the next round's world-model rollout receives strong doorway + landing + horizon parallax cues.
