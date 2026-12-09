# `v2v` — Visual-First 3D Game Creation Platform

`v2v` provides a clean shared core consumed identically by **Coding Agents** (via `./bin/v2v` CLI + static atomic Skills) and automated **Creation Loops** (via Python API `v2v.core`):

```text
Coding Agent (AGENTS.md + skills/INDEX.md) ──▶ ./bin/v2v (CLI Adapter) ──▶ v2v.core Python API ◀── Automated Loop
                                                                                  │
                                                  ┌───────────────────────────────┴───────────────────────────────┐
                                                  ▼                                                               ▼
                                       runtime/ (Three.js SDK, Godot slot)                         v2v.providers/ (Matrix-Game, OpenAI, Tripo3D)
                                                  ▲
                                                  │
                                          v2v.contracts/ (versioned schemas)
```

## Directory Layout

- **`v2v/contracts/`** — Independent versioned schemas: `Task` (`v2v.task.v1`), `WorldState` (`v2v.world_state.v1`), `ActionSchedule` / `ActionTrace` (`v2v.action_trace.v1`), `Checkpoint` / `CreationRoutes` (`v2v.checkpoint.v1`), `Observation` (`v2v.observation.v1`), `VerificationResult` (`v2v.verification.v1`).
- **`v2v/core/`** — Shared Python API (`vision`, `verify`, `workspace`, `imagine`).
- **`v2v/cli/` & `bin/v2v`** — Thin CLI adapter emitting structured JSON.
- **`v2v/providers/`** — Model Provider SDK (`WorldModelProvider`, `ImageGenProvider`, `Asset3DProvider`).
- **`v2v/internal/`** — Audited process locks, FFmpeg shims, optical motion tracking, replay fidelity, look/grade optimization, WebGL backend probing, controls probe, and deterministic fixed-step GameGym browser runner.
- **`runtime/`** — Engine Runtime SDK (`runtime/threejs/` vendored Three.js + `render-kit`, `spatial.js`, `look.js`, `humanoid.js`; `runtime/godot/` reserved slot).
- **`skills/`** — Static atomic Skills routed by [skills/INDEX.md](skills/INDEX.md) (zero Python prompt splicing).
- **`AGENTS.md` / `CLAUDE.md`** — Minimal repository rules and Skill routing instructions.

## Quick Start

```sh
# Check environment readiness (FFmpeg, GameGym, Playwright/WebGL, runtime SDK, PBR cache)
./bin/v2v doctor

# Initialize a Three.js game workspace with offline runtime SDK
./bin/v2v workspace init --out work/my-game --engine threejs

# Run tests (contracts, providers, vision, workspace, CLI, real headless Chromium verification)
uv run pytest -v
```

## Live Creation Loop & Demo Showcase

- **Dual-Agent Loop Harness (`v2v/loop/`)**: Orchestrates `video` (Director + GPU World Model rollout + Review), `coding` (Three.js build + controls/replay/seam/playthrough verification), `accept` (receipt reuse + atomic git snapshot promotion), and `deliver`.
- **Featured E2E Demo — *The Forgotten Gate***: Packaged in [`demos/forgotten-gate/README.md`](demos/forgotten-gate/README.md) with the trimmed offline Three.js build ([`demos/forgotten-gate/game/`](demos/forgotten-gate/game/)), 117.8 s hardware-rendered playthrough video ([`demos/forgotten-gate/media/playthrough.mp4`](demos/forgotten-gate/media/playthrough.mp4)), round-by-round visual evidence sheets, and sanitized run reports.

```sh
# Play The Forgotten Gate locally (click canvas, WASD + mouse, E at the gate)
python3 -m http.server 8765 --bind 127.0.0.1 -d demos/forgotten-gate/game
```

*Upstream attribution: branched from and built upon [Recreate-AAA/Recreate-AAA](https://github.com/Recreate-AAA/Recreate-AAA).*
