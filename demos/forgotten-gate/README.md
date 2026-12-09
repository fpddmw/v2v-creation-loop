# The Forgotten Gate — End-to-End `v2v` Creation Loop Demo

**"The Forgotten Gate: a first-person ancient sandstone ruins corridor leading to a sealed mechanical stone doorway that opens with E into a hidden moonlit chamber."**

This showcase packages the full verified 3-round game build, GPU-accelerated playthrough video, round-by-round visual evidence sheets, and telemetry from a live end-to-end run of the `v2v` Agent-Native Dual-Agent Creation Loop (`v2v.loop`).

- **Cold-start visual anchor**: OpenAI `gpt-image-1.5` (`bootstrap_anchor.png`)
- **World model video rollouts**: `Matrix-Game 2.0 Universal` on a remote RTX 4090 (24 GB VRAM)
- **Video Director / Video Review / Coding Agents**: `codex exec` (`gpt-6.2-sol`, `xhigh` reasoning)
- **Target engine**: Offline Three.js + `render-kit` + curated KayKit CC0 ruins kit + `sand_01` PBR texture set (`ancient-ruins` Style Pack)
- **Verified accepted rounds**: Rounds `0`, `1`, `2` (git commit `4b40042`), plus a live Round `3` rollout that was honestly stopped by the R2V novelty feasibility gate (`insufficient_exploration`).

---

## Play Locally

No build step or external CDN is required—all Three.js modules and assets are bundled offline inside `game/`. Serve over local HTTP (ES modules require HTTP rather than `file://`):

```bash
python3 -m http.server 8765 --bind 127.0.0.1 -d demos/forgotten-gate/game
```

Then open `http://127.0.0.1:8765` in your browser:

1. **Click the canvas** to capture the mouse pointer.
2. **Move**: `W` / `A` / `S` / `D` · **Look**: mouse movement.
3. **Interact**: walk to the twin-leaf bronze-trimmed stone gate at the end of the corridor and press **`E`** to open it into the moonlit ruins courtyard.

*(Asset hygiene note: `game/assets/pbr/` was trimmed to retain only the `sand_01` texture set referenced by `corridor.js` and `look.json`, keeping the playable bundle lightweight and verified with zero HTTP 404s and `14/14` passing `verify controls` checks.)*

---

## Playthrough Video & Summary Metrics

- **Full Playthrough Recording (1280×720, 117.8 s, hardware WebGL)**: [`media/playthrough.mp4`](media/playthrough.mp4)
- **Sanitized Reports**:
  - [`reports/playthrough_report.json`](reports/playthrough_report.json)
  - [`reports/run_summary.json`](reports/run_summary.json)
  - [`reports/round_003_rejection_delta.json`](reports/round_003_rejection_delta.json)

![12-frame playthrough contact sheet](media/playthrough_evidence.jpg)

| Stage / Round | Rollouts / Shots | Outcome | Key Quantitative Metrics |
|---|---|---|---|
| **Bootstrap** | `gpt-image-1.5` | Accepted | Cold-start sandstone arch & torch corridor anchor |
| **Round 0** (`r0:video -> coding -> accept`) | 1 rollout (`15f`, `advance`) | **Accepted** (`5a8b644`, 16s accept) | `controls 14/14`, `seam 16.67 m` (`return_err 0.06 m`), `scene_fidelity 0.284`, `motion_similarity 0.348` |
| **Round 1** (`r1:video -> coding -> accept`) | 1 rollout (`12f`, `advance`) | **Accepted** (`1e8b603`, 10s accept) | `controls 14/14`, `seam 14.05 m` (`return_err 0.00 m`), **`KeyE` `pixel_diff 14.506`**, `scene_fidelity 0.436`, `motion_similarity 0.591` |
| **Round 2** (`r2:video -> coding -> accept`) | 2 rollouts (`15f -> 18f`, `reveal-right`, `--after-pass`) | **Accepted** (`4b40042`, 11s accept) | `controls 14/14`, `seam 22.09 m` (`return_err 0.16 m`), `scene_fidelity 0.628`, `motion_similarity 0.610`, `control_score 0.220` |
| **Deliver** (`record_playthrough`) | 82-step round-trip route | **Delivered** | `1280×720 / 117.8 s`, `max_distance_from_spawn_m 54.524`, **`return_distance_to_spawn_m 0.018`**, `errors: []` |
| **Round 3** (`r3:video`) | 2 rollouts (`15f`) | **Halted at R2V Gate** | `continuity/geometry/buildability: pass`, **`novelty: fail`** (`insufficient_exploration`) |

---

## Visual Progression Gallery

### Cold-Start Bootstrap Anchor (`gpt-image-1.5`)
![Bootstrap anchor](media/bootstrap_anchor.png)

### Round 0 — Corridor & Sealed Gate Discovery
![Round 0 Matrix-Game observation](media/r0_evidence.jpg)

### Round 1 — Gate Frame & Threshold Detail (`KeyE` Mechanical Door)
![Round 1 Matrix-Game observation](media/r1_evidence.jpg)

### Round 2 — Post-Gate Outer Landing & Moonlit Courtyard Flank
![Round 2 Matrix-Game observation](media/r2_evidence.jpg)

### Round 3 — Honest R2V Novelty Rejection (`insufficient_exploration`)
From the Round 2 frontier (`[13.031, 1.065, -53.314]`), both budgeted Matrix-Game rollouts preserved continuity but showed only the pre-existing rubble edge and low capped wall without revealing new architectural openings. Video Review failed the `novelty` check and halted cleanly before overwriting the verified 3-round build:

![Round 3 rejected observation](media/r3_rejected_evidence.jpg)

---

## Candid Harness Observations & Known Playability Limits

This real E2E run validated the core Agent-Native loop mechanics (coarse receipt reuse with 10–16 s `accept` runs, atomic `candidate/` vs. `accepted_game/` git isolation, self-retry scaling from `15f` to `18f`, `--after-pass` post-interaction anchor capture, and honest R2V gate rejection) and surfaced clear areas for the next harness iteration:

- **Player HUD & Interaction Guidance**: The generated game relies on an `.sr-only` accessibility span for control hints and lacks visible on-screen prompts ("Click to look", "Press E to open") or a crosshair.
- **Pointer-Lock Resilience & Sensitivity**: In `game.js`, `mousemove` rotation requires pointer lock (or an actively focused canvas element), with no click-drag or arrow-key fallback if browser pointer lock is declined or `Esc` is pressed; sensitivity is also conservative (`0.1 deg/px`).
- **Metric Over-Fitting on Pacing & FOV**: Because replay checks prioritize exact frame alignment, Coding set `walkSpeed = 1.12 m/s` (slow for a 33 m corridor) and widens horizontal FOV from `60°` to `124°` near the gate.
- **Active Frontier Viewpoint Selection**: Round 3 started from an open-rubble sightline rather than actively selecting among frontier side views (`frontier_left` / `frontier_right` / `frontier_topdown`) for deeper architectural structure.
