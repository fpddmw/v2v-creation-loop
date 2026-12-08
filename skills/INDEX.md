# Skill Index & Routing Map

Load ONLY the skills required for your current **Phase × Role × Engine**. Keep context lean: do not load unused engine families or optional extensions unless needed.

## 1. Symmetric Dual-Agent Routing Matrix

| Agent Role | Phase | Target / Scope | Required Skills to Load | Primary CLI / Core API | Output Contract |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Video Agent** | `bootstrap` (Round 0) | Style Pack (`library/styles/<style>/`) | [skills/video/bootstrap/SKILL.md](video/bootstrap/SKILL.md)<br>[image-prompting.md](video/bootstrap/references/image-prompting.md) | `v2v imagine anchor --brief <json>` (`v2v.core.imagine`) | `WorldIntent` (`brief.json`) |
| **Video Agent** | `plan` (Director) | Action-conditioned World Model | [skills/video/director/SKILL.md](video/director/SKILL.md)<br>[matrix-game-2.md](video/director/references/matrix-game-2.md)<br>[camera-and-continuity.md](video/director/references/camera-and-continuity.md) | `v2v imagine validate-plan` / `compile-plan` / `rollout`<br>`v2v verify capture-anchor` | `ExplorationPlan` (`v2v.exploration_plan.v1`) |
| **Video Agent** | `analyze` (Review & Delta) | Generated Rollout | [skills/video/review/SKILL.md](video/review/SKILL.md)<br>[failure-diagnosis.md](video/review/references/failure-diagnosis.md)<br>[skills/core/video-observation/SKILL.md](core/video-observation/SKILL.md)<br>[skills/core/creation-delta/SKILL.md](core/creation-delta/SKILL.md) | `v2v vision observe` / `sanity` (`v2v.core.vision`) | `Observation` (`v2v.observation.v1`)<br>`CreationDelta` (`delta.json`) |
| **Coding Agent** | `build` / `repair` | Three.js Cumulative Game (`threejs`) | [skills/core/builder-discipline/SKILL.md](core/builder-discipline/SKILL.md)<br>[skills/core/creation-world-seam/SKILL.md](core/creation-world-seam/SKILL.md)<br>[skills/engines/threejs/core/SKILL.md](engines/threejs/core/SKILL.md)<br>[skills/engines/threejs/render-kit/SKILL.md](engines/threejs/render-kit/SKILL.md)<br>[skills/engines/threejs/spatial-probe/SKILL.md](engines/threejs/spatial-probe/SKILL.md)<br>[skills/engines/threejs/verify-loop/SKILL.md](engines/threejs/verify-loop/SKILL.md) | `v2v workspace init --style <id>` (`v2v.core.workspace`)<br>`v2v verify replay\|controls\|seam\|playthrough` (`v2v.core.verify`) | `CreationRoutes` (`creation_routes.json`)<br>`VerificationResult` (`v2v.verification.v1`) |
| **Coding Agent** | `build` (reserved) | Godot (`godot`) | [skills/engines/godot/README.md](engines/godot/README.md) | Not yet active | Reserved |
| **Extension** | Optional 3D prop | Tripo3D | [skills/extensions/tripo3d/SKILL.md](extensions/tripo3d/SKILL.md) | `v2v tripo ...` (`Tripo3DProvider`) | `<game>/assets/tripo/*` |

## 2. Shared Style & Asset Library
- `library/styles/<style>/STYLE.md` & `render-preset.json` — Shared Art Bible, palette, and `createLook()` preset read by both Video Agent and Coding Agent (`ancient-ruins` active).
- `library/motion/*.json` — Predefined exploration motion primitives (`advance`, `reveal-left`, `reveal-right`, `cross-threshold`).
- `library/assets/catalog.json` & `LICENSES.md` — Curated CC0 modular 3D assets (`kaykit-dungeon`) + license provenance.

## 3. All Skill Families

### Video Agent (`skills/video/`)
- [skills/video/bootstrap/SKILL.md](video/bootstrap/SKILL.md) — Round 0 cold-start first-person observation design ([image-prompting.md](video/bootstrap/references/image-prompting.md)).
- [skills/video/director/SKILL.md](video/director/SKILL.md) — Frontier & motion planning (`ExplorationPlan`) with [matrix-game-2.md](video/director/references/matrix-game-2.md) and [camera-and-continuity.md](video/director/references/camera-and-continuity.md).
- [skills/video/review/SKILL.md](video/review/SKILL.md) — Discrete buildability gate (`Continuity`, `Novelty`, `Geometry`, `Buildability`) and [failure-diagnosis.md](video/review/references/failure-diagnosis.md).

### Core (Engine-Agnostic Coding & Observation)
- [skills/core/builder-discipline/SKILL.md](core/builder-discipline/SKILL.md) — Iterative engineering discipline, token hygiene, determinism, and checkpointing.
- [skills/core/video-observation/SKILL.md](core/video-observation/SKILL.md) — Chronological video inspection, frame sampling rules, and evidence attribution.
- [skills/core/creation-delta/SKILL.md](core/creation-delta/SKILL.md) — Separating synthetic rollout evidence (`shared_landmarks`, `visible_additions`, `inferred_fill`, `ignored_artifacts`) and 4-way motion provenance.
- [skills/core/creation-world-seam/SKILL.md](core/creation-world-seam/SKILL.md) — Multi-round world inheritance, `creation_routes.json` (`interaction`, `playthrough`), and bidirectional seam continuity.

### Engines (`threejs` First-Class Family)
- [skills/engines/threejs/core/SKILL.md](engines/threejs/core/SKILL.md) — Offline bundling under `lib/`, WASD + PointerLock input, `?checkpoint=<id>` state restoration.
- [skills/engines/threejs/render-kit/SKILL.md](engines/threejs/render-kit/SKILL.md) — `lib/render-kit/render-kit.js`, `look.js`, PBR library, postprocessing, and `humanoid.js`.
- [skills/engines/threejs/spatial-probe/SKILL.md](engines/threejs/spatial-probe/SKILL.md) — `lib/render-kit/spatial.js`, scene/top-down probes, `tagObject`, and road/room/rig helpers.
- [skills/engines/threejs/verify-loop/SKILL.md](engines/threejs/verify-loop/SKILL.md) — Inner build-verify loop (`replay`, `controls`, `look-fit`, `grade-match`, `seam`).

### Extensions (Opt-In Only)
- [skills/extensions/tripo3d/SKILL.md](extensions/tripo3d/SKILL.md) — Text/image-to-3D GLB generation, rigging, animation presets, and glTF optimization.
