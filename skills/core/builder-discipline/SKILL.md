---
name: builder-discipline
description: Core iterative engineering rules for game builders — token efficiency, incremental safe edits, determinism, and honest evidence handling.
---

# Builder Discipline

1. **Preserve working playability across edits**:
   - Build in focused batches (fix placement/topology and controls first, then materials/lighting, then fine polish).
   - Compare before/after replay metrics and contact sheets after substantive changes; keep edits that improve geometry, controls, or visual fidelity and revert regressions promptly.
   - Before replacing a whole subsystem, verify whether a targeted fix resolves the reproduced failure.

2. **Context & token hygiene**:
   - Inspect contact sheets (`sheet-*.jpg`) first, then full-resolution crops only where detail is unclear.
   - Resize only temporary inspection copies—never downscale the shipped game canvas, textures, or 3D assets purely to save inspection tokens.
   - Keep shell outputs compact (`jq` or short Python selectors instead of dumping multi-megabyte JSON logs).

3. **Procedural & Seed Isolation**:
   - Seed procedural scenery and entity variations by stable local IDs/coordinates so adding a new zone or object never reshuffles previously verified geometry.

4. **Honesty & Gameplay Authenticity**:
   - Never fake completion with replay-only teleports, autoplay demos, or relaxed thresholds.
   - Keep `Math.random()` / timers compatible with deterministic replay (avoid unseeded nondeterminism on startup paths verified by replay).
   - Never modify `lib/render-kit/` files directly—configure through options in your game code.
