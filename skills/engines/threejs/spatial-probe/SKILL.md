---
name: threejs-spatial-probe
description: Instrument Three.js scenes with `lib/render-kit/spatial.js` probes, landmark tagging, and top-down captures for `v2v verify`.
---

# Three.js Spatial Helpers & Scene Probes

Coordinate conventions: **metres, +Y up, +X right, -Z forward**; yaw `0` faces `-Z`, positive yaw turns right; negative pitch looks down; normalized screen boxes use `x: 0..1` left-to-right and `y: 0..1` top-to-bottom.

## Required Verification Instrumentation

Every verified Three.js game must import `./lib/render-kit/spatial.js` and expose:

```js
import * as spatial from './lib/render-kit/spatial.js';

// 1. Tag every distinctive landmark / key structure / vehicle / NPC so `replay` and `seam` can measure continuity:
spatial.tagObject(archMesh, 'stone-arch', 'r000-arch-01');

// 2. Install the scene probe (`window.__gbbSceneProbe`):
const probe = spatial.installSceneProbe({
  getCamera: () => activeCamera,
  scene,
  getShot: () => currentCheckpointId || 'spawn',
  groundHeightAt: (x, z) => groundY(x, z),
});

// 3. Install the top-down orthographic probe (`window.__gbbTopDown`):
spatial.installTopDownProbe({
  renderer,
  scene,
  getCentre: () => player.position,
});
```

- When dynamically replacing mesh geometry on a tagged object, call `probe.invalidate(object)` so bounding boxes update.
- Avoid blocking the main loop inside probe callbacks; `installSceneProbe` caches bounds and executes in well under 1 ms for 200 tagged objects.
- Optional procedural builders available in `spatial.js` when needed: `buildRoad`, `roadFrameAt`, `buildFrontage`, `buildCabin`, `buildRooms`, `resolveWalls`, `roomAt`, `placeShotCamera`, `rigAt`.
