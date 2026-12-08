---
name: threejs-core
description: Build standalone offline Three.js web games compatible with fixed-step browser replay, WASD + pointer-lock controls, and ?checkpoint=<id> startup.
---

# Three.js Engine Core

1. **Offline-Self-Contained Bundling (`node_modules` is NOT served)**:
   - `v2v workspace init` installs `lib/three.module.js`, `lib/three.core.js`, `lib/addons/...`, and `lib/render-kit/...` inside the game directory.
   - Import Three.js via `./lib/three.module.js` (or an explicit `<script type="importmap">` pointing `"three"` to `"./lib/three.module.js"` and `"three/addons/"` to `"./lib/addons/"`). Never use external CDNs (`https://...`) or `node_modules/` imports in shipped HTML/JS—verification runs under an offline loopback network guard.

2. **First-Person / Third-Person Player Controls**:
   - Bind `WASD` (`KeyW`, `KeyA`, `KeyS`, `KeyD`) relative to the camera heading (+X right, -Z forward, +Y up), plus `Space`/`ShiftLeft` or interact keys (`KeyE`, `KeyF`) where appropriate.
   - Clicking the visible `<canvas>` must call `canvas.requestPointerLock()`.
   - When pointer-locked, use `MouseEvent.movementX` / `movementY` for yaw and pitch (positive `movementX` turns right; clamp pitch safely before flipping past ±85 deg).
   - Zero movement when no input is pressed; clamp movement deltas promptly on key release (`stop time < 1.0 s`) and normalize diagonal movement (`W+A/D`, `S+A/D`) so diagonals are not faster than cardinal walking.

3. **Checkpoints (`?checkpoint=<id>`)**:
   - Read `new URLSearchParams(location.search).get('checkpoint')` on startup before the first rendered frame.
   - If absent: initialize the normal playable opening spawn.
   - If present: immediately restore the exact player position, yaw, pitch, and relevant zone state for `<id>`.

4. **Deterministic Timing (`requestAnimationFrame` delta clamping)**:
   - Drive simulation from frame timestamps (`dt = Math.min((now - last) / 1000, 0.05)`) so fixed-step logical clocks (`30 Hz` during `verify replay`, `60 Hz` during `verify controls`) produce identical motion every run.
