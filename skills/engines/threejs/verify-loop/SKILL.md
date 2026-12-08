---
name: threejs-verify-loop
description: Use `v2v verify` commands (`replay`, `controls`, `look-fit`, `grade-match`, `seam`) to inspect and iterate on a Three.js build.
---

# Three.js Verification & Iteration Loop

Follow this verification order so geometry and controls are solid before tuning lighting or colour:

## 1. Structural Playthrough & Replay (`v2v verify replay`)

```sh
./bin/v2v verify replay --game <game_dir> --session <session_dir> --checkpoint <checkpoint_id> --seconds 5 --every 2 --out <out_dir>
```

- Inspect the generated `sheet-01.jpg` (left = reference clip, right = your build at the same fixed-step input moment).
- Check `metrics.scene` (frame similarity), `metrics.control` (response/feedback/motion agreement), and `issues` (browser console/page/network errors).
- Fix camera orientation, layout/scale, collisions, and turning speed (`motion_check`) before tuning shaders or colours.
- Run a full-length replay (omitting `--seconds` or matching the full rollout duration) before declaring the round ready.

## 2. Controls Feel Audit (`v2v verify controls`)

```sh
./bin/v2v verify controls --game <game_dir> --out <out_dir> [--checkpoint <id>]
```

- Verifies pointer lock capture, horizontal/vertical look axis polarity, pitch clamping, stationary idle behavior, cardinal WASD direction alignment, start latency, stop time, and normalized diagonal movement.
- Run whenever touching player movement, pointer lock, or camera rotation.

## 3. Look & Grade Calibration (`v2v verify look-fit` / `grade-match`)

- Requires `createLook()` + `installSceneProbe` + a completed `verify replay` directory (`probe.json`):
  ```sh
  ./bin/v2v verify look-fit --game <game_dir> --replay-dir <replay_out> --out <look_out>
  ```
- Writes fitted `look.json` directly into `<game_dir>/look.json` and emits a `before / after / reference` sheet. Follow with a quick `verify replay` to confirm scorecard lift.
- Optionally run `./bin/v2v verify grade-match` to fit a 17³ `.cube` LUT (`kit.setLUT(...)`).

## 4. World Seam & Continuity Check (`v2v verify seam`)

```sh
./bin/v2v verify seam --game <game_dir> --checkpoint <checkpoint_id_or_json> --out <seam_out> [--historical-json <hist.json>]
```

- Checks root spawn playability, exact `?checkpoint=<id>` pose restoration across all historical checkpoints, `>= 50%` (min 1) landmark retention, `creation_routes.json` `outbound` (`>= 1.0 m`, `>= 1` visible `tagObject`), `return_path` (`<= 2.0 m` back to start), and continuous walk from spawn (`from_spawn` on extension rounds).
- Outputs `next_anchor.png`, `frontier_topdown.png`, `frontier_left.png`, `frontier_right.png`, and `VerificationResult`.
