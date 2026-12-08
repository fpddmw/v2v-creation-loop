# Skill Index & Routing Map

Load ONLY the skills required for your current **Phase × Engine × Extension**. Keep context lean: do not load unused engine families or optional extensions unless needed.

## 1. Routing Matrix

| Task Phase / Role | Target Engine | Required Skills to Load | Primary CLI / Core API | Output Contract |
| :--- | :--- | :--- | :--- | :--- |
| **Observe generated rollout** | Any | `skills/core/video-observation/SKILL.md`<br>`skills/core/creation-delta/SKILL.md` | `v2v vision ...` (`v2v.core.vision`) | `Observation` (`v2v.observation.v1`) |
| **Build or extend Three.js game** | `threejs` | `skills/core/builder-discipline/SKILL.md`<br>`skills/core/creation-world-seam/SKILL.md`<br>`skills/engines/threejs/core/SKILL.md`<br>`skills/engines/threejs/render-kit/SKILL.md`<br>`skills/engines/threejs/spatial-probe/SKILL.md`<br>`skills/engines/threejs/verify-loop/SKILL.md` | `v2v workspace ...` (`v2v.core.workspace`)<br>`v2v verify ...` (`v2v.core.verify`) | `CreationRoutes` (`creation_routes.json`)<br>`VerificationResult` (`v2v.verification.v1`) |
| **Build Godot game (future)** | `godot` | See `skills/engines/godot/README.md` | Not yet active | Reserved |
| **Generate 3D GLB assets (optional)** | Any | `skills/extensions/tripo3d/SKILL.md` | `v2v tripo ...` (`Tripo3DProvider`) | `<game>/assets/tripo/*` |

## 2. Skill Families

### Core (Engine-Agnostic)
- [skills/core/builder-discipline/SKILL.md](core/builder-discipline/SKILL.md) — Iterative engineering discipline, token hygiene, determinism, and checkpointing.
- [skills/core/video-observation/SKILL.md](core/video-observation/SKILL.md) — Chronological video inspection, frame sampling rules, and evidence attribution.
- [skills/core/creation-delta/SKILL.md](core/creation-delta/SKILL.md) — Separating synthetic rollout evidence (`shared_landmarks`, `visible_additions`, `inferred_fill`, `ignored_artifacts`).
- [skills/core/creation-world-seam/SKILL.md](core/creation-world-seam/SKILL.md) — Multi-round world inheritance, `creation_routes.json` contract, and bidirectional seam continuity.

### Engines (`threejs` First-Class Family)
- [skills/engines/threejs/core/SKILL.md](engines/threejs/core/SKILL.md) — Offline bundling under `lib/`, WASD + PointerLock input, `?checkpoint=<id>` state restoration.
- [skills/engines/threejs/render-kit/SKILL.md](engines/threejs/render-kit/SKILL.md) — `lib/render-kit/render-kit.js`, `look.js`, PBR library, postprocessing, and `humanoid.js`.
- [skills/engines/threejs/spatial-probe/SKILL.md](engines/threejs/spatial-probe/SKILL.md) — `lib/render-kit/spatial.js`, scene/top-down probes, `tagObject`, and road/room/rig helpers.
- [skills/engines/threejs/verify-loop/SKILL.md](engines/threejs/verify-loop/SKILL.md) — Inner build-verify loop (`replay`, `controls`, `look-fit`, `grade-match`, `seam`).

### Extensions (Opt-In Only)
- [skills/extensions/tripo3d/SKILL.md](extensions/tripo3d/SKILL.md) — Text/image-to-3D GLB generation, rigging, animation presets, and glTF optimization.
