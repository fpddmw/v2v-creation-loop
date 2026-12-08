---
name: tripo3d
description: Generate textured, rigged, and animated 3D GLB assets via `v2v tripo` (`Tripo3DProvider`) when procedural geometry or Three.js primitives are insufficient.
---

# Tripo3D Asset Generation (`v2v tripo`)

All API calls run through `v2v tripo ...` (backed by `Tripo3DProvider`). Credentials remain on the host (`TRIPO_API_KEY` or `V2V_TRIPO_ENV`); downloaded files are saved under `<game_dir>/assets/tripo/<name>/`.

## When to Use vs Skip

- **Use** for recognizable characters/NPCs, hero props, vehicles, weapons, or intricate architectural centerpieces.
- **Skip** for walls, floors, terrain blocks, or simple geometric trim—build those in code with Three.js + `kit.pbr()` / `look.surface()`.
- Describe visual silhouette, materials, colors, and wear directly ("isolated, no background", add "flat bottom" for grounded props). Never include copyrighted game, character, or brand names.

## CLI Workflow

1. Check balance & existing tasks: `./bin/v2v tripo balance --game <game_dir>` and `./bin/v2v tripo list --game <game_dir>`.
2. Optional concept sheet (5 credits; recommended before rigging characters):
   ```sh
   ./bin/v2v tripo concept --game <game_dir> --name companion --prompt "..." --ref-image verification/crops/ref.png --template t_pose
   ```
3. Generate model (`h3.1`, face limit 500–200,000):
   ```sh
   ./bin/v2v tripo generate --game <game_dir> --name companion --prompt "..." --face-limit 20000 --texture-quality standard
   ```
4. Poll & download (`wait`):
   ```sh
   ./bin/v2v tripo wait --game <game_dir> --task-ids <task_id> --timeout 90
   ```
5. Optional auto-rig & animations for characters (`rig-check` -> `rig` -> `animate` with presets `idle walk run dive climb jump slash shoot hurt fall turn`).
6. Optimize GLB for web delivery (1024 px default; 2048 px for first-person hero items):
   ```sh
   ./bin/v2v tripo optimize --game <game_dir> --path assets/tripo/companion/model.glb
   ```
   Or normalize ground pivot & orientation via `./bin/v2v workspace normalize-glb <src.glb> --out <dst.glb>`.

## Loading in Three.js

Import `GLTFLoader` from `./lib/addons/loaders/GLTFLoader.js` (and `SkeletonUtils` from `./lib/addons/utils/SkeletonUtils.js` when instancing rigged characters). Ground raw models cleanly using `THREE.Box3` (`-box.min.y`).
