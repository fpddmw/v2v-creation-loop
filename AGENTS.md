# Repository Agent Guide (`v2v`)

`v2v` is the shared Python API, CLI, Runtime SDK, and Skill platform for building and verifying playable 3D games from visual imagination. Coding Agents (via CLI) and automated loops (via Python API) share the exact same underlying capabilities (`v2v.core`, `v2v.contracts`, `v2v.providers`).

## Architecture Map

- **`v2v/contracts/`** — Versioned data contracts (`Task`, `WorldState`, `ActionSchedule`, `ActionTrace`, `Checkpoint`, `CreationRoutes`, `Observation`, `VerificationResult`). Do not invent ad-hoc JSON schemas when a contract applies.
- **`v2v/core/`** — Core Python API: `vision`, `verify`, `workspace`, `imagine`.
- **`v2v/loop/`** — Agent-Native creation loop stations (`state`, `policies`, `agents`, `orchestrator`).
- **`v2v/cli/` & `bin/v2v`** — Thin CLI adapter (`./bin/v2v <group> <cmd> ...` or `uv run python -m v2v ...`) emitting structured JSON to stdout.
- **`v2v/providers/`** — Model Provider SDK (`WorldModelProvider`, `ImageGenProvider`, `Asset3DProvider`).
- **`runtime/`** — Engine Runtime SDK (`runtime/threejs/` vendored Three.js + `render-kit` + `spatial.js` + `humanoid.js`, `runtime/godot/` reserved slot).
- **`library/`** — Shared Art Bible Style Packs (`library/styles/`), semantic motion primitives (`library/motion/`), and curated CC0 asset catalog (`library/assets/`).
- **`skills/`** — Symmetric Video Agent (`skills/video/`) & Coding Agent (`skills/core/`, `skills/engines/`) Skills indexed by [skills/INDEX.md](skills/INDEX.md).

## Skill-First Workflow Rule

1. Open [skills/INDEX.md](skills/INDEX.md) first and load only the Skill files for your **Task Phase × Target Engine × Optional Extensions**.
2. Treat the active `Task` JSON (if provided) as the single dynamic handoff of paths, checkpoints, and prior world state.
3. Run `./bin/v2v <group> --help` for exact CLI flags when invoking tools.

## Non-Negotiable Redlines

- Never modify `runtime/`, `v2v/`, or `tests/` to weaken or bypass verification checks (`replay`, `controls`, `look-fit`, `grade-match`, `seam`).
- Never install external npm packages into a game workspace or rely on runtime CDNs; `workspace init` installs offline dependencies into `lib/` and `assets/pbr/`.
- Never fabricate autoplay demos, replay-only teleports, or hidden timing shortcuts to pass verification.
- Never kill host browser processes by global name (`pkill`/`killall chrome/chromium/playwright`).
- Never delete or overwrite `runs/asset-library/`.
