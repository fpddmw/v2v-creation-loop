---
name: threejs-render-kit
description: Use lib/render-kit (`createRenderKit`, `createLook`, PBR material library, HDR environments, worldUV, and humanoid.js) in Three.js games.
---

# Three.js Render Kit SDK

`v2v workspace init` installs the Render Kit into `lib/render-kit/` and cached CC0 Poly Haven assets into `assets/pbr/`. Configure it via options rather than modifying files inside `lib/render-kit/`.

## 1. Option A — Physical Lighting & Postprocessing (`render-kit.js`)

```js
import { createRenderKit, qualityFromQuery } from './lib/render-kit/render-kit.js';

const kit = await createRenderKit({
  renderer, scene, camera,
  width, height,
  maxPixelRatio: devicePixelRatio,
  assetBase: new URL('./assets/', import.meta.url).href,
  quality: qualityFromQuery(location.search),   // auto | off | low | medium | high | ultra
  environment: '<id from assets/pbr/library.json>',
  environmentIntensity: 1,
  toneMapping: 'aces',                          // aces | agx | neutral | none
  exposure: 1,
  ao: { radius: 0.6, intensity: 1 },            // or false
  bloom: { strength: 0.2, threshold: 2.5 },     // or false
  lut: null,                                    // optional .cube URL (e.g., from verify grade-match)
});
```

- Call `kit.render(dt)` per frame instead of `renderer.render(scene, camera)`; call `kit.setSize(w, h, devicePixelRatio)` on resize and `kit.setCamera(cam)` on camera swap.
- Materials: `kit.pbr(id, { tileMeters: 3, tint: 0xe8dcc4 })` returns a `MeshStandardMaterial`; call `kit.worldUV(mesh)` after scaling/placing boxes so texel density stays uniform.
- `kit.standardize(root, { roughness: 0.85 })` upgrades Lambert/Phong meshes to `MeshStandardMaterial`.
- Environment lighting replaces harsh ambient/hemisphere lights—lower/remove redundant ambient lights to avoid washout. Use `kit.configureSun(sun, { extent: 60 })` + `kit.followSun(sun, player.position)` for crisp shadow following.

## 2. Option B — Parameterized Look + Automatic Fitting (`look.js`)

Use `createLook()` when calibrating lighting, sky/room mood, haze, exposure, and surface roughness/wear against reference visuals with `v2v verify look-fit`:

```js
import { createLook, qualityFromQuery } from './lib/render-kit/look.js';

const look = await createLook({
  renderer, scene, camera, width, height,
  maxPixelRatio: devicePixelRatio,
  quality: qualityFromQuery(location.search),
  look: 'look.json',   // written by `v2v verify look-fit`; missing file uses neutral defaults
});
road.material = look.surface('road', { type: 'asphalt', color: 0x55585c });
look.adopt(scene);     // converts remaining plain materials to named surfaces (`globalThis.__look` exposed)
```

Supported surface types: `generic`, `concrete`, `asphalt`, `plaster`, `painted_metal`, `bare_metal`, `brick`, `tile`, `wood`, `glass`, `ground`, `grass`, `fabric` (pass `space: 'object'` for moving entities). Remove duplicate manual suns/fog/background colours when `createLook` owns the sky/room.

## 3. Procedural Skinned Characters (`humanoid.js`)

```js
import { createHumanoid } from './lib/render-kit/humanoid.js';

const npc = createHumanoid({
  height: 1.75, build: 0.5, seed: 3,
  colors: { skin: 0xc58c66, hair: 0x2a1d15, top: 0x4b6b8c, bottom: 0x2f3542, shoes: 0x1d1d20 },
  hair: 'short', sleeves: 'long',
});
scene.add(npc.root);
// Per frame: move root at `speed` (m/s along -Z), then sync animation:
npc.set({ speed, turn, action: 'none', aimPitch: 0, lookAt: null });
npc.update(dt);
```
