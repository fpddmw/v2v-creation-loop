# Style Pack: `ancient-ruins` (Art Bible)

Shared visual specification for both **Video Agent** (anchor design & buildability review) and **Coding Agent** (Three.js scene assembly, kit selection, and lighting).

## 1. Visual Target & Core Thesis
- **Aesthetic**: Stylized low-poly carved-stone dungeon ruins with clean chunky silhouettes, beveled masonry blocks, and readable modular proportions matching `KayKit Dungeon Remastered 1.0`.
- **Goal**: Keep Video Model output directly buildable by Three.js + curated CC0 GLB modules so iterative rounds accumulate one seamless world without photoreal visual degradation.

## 2. Shared Color Palette
| Role | Hex | Usage |
| :--- | :--- | :--- |
| Deep Slate Shadow | `#383E47` | Background dusk sky horizon, deep stone recesses, shaded slabs |
| Weathered Masonry | `#727980` | Primary walls, arches, rubble, stone foundation slabs |
| Warm Limestone Highlight | `#B5A18A` | Lit trim stones, steps, floor slabs, pillar caps |
| Antique Bronze / Sandstone | `#D4B879` | Gate frames, carved trim, chest trim, doorway jambs |
| Warm Torch Accent | `#E89947` | Lit sconces, braziers, focal rim highlights guiding the path |

## 3. Geometry & Modular Kit Budget
- Build rooms, corridors, doorways, and sanctuaries from `library/assets/catalog.json` (`kaykit-dungeon` GLBs copied to `assets/kit/<id>.glb` via `workspace init --style ancient-ruins`), supplemented with clean procedural boxes for broad floors/enclosures.
- Standard modular grid: **4 m wall span** (`wall_solid`, `wall_arched`, `wall_doorway`), pillars (`pillar`, `pillar_decorated`, `column`), walkable floor tiles (`floor_tile_large`, `floor_foundation`).
- Interactive gate anchor: use `wall_doorway.glb` (has movable child node `wall_doorway_door`) or `wall_gated` paired with an explicit `KeyE`-triggered collision barrier.

## 4. Materials, Lighting & Render Preset
- Render preset (`render-preset.json` -> copied to `look.json`): cool dusk twilight sky (`sunElevation: 16`, `sunAzimuth: 145`, subtle haze `0.12`), light atmospheric fog (`density: 0.012`), `agx` tone mapping, `exposure: 1.05`, crisp shadow frustum (`extent: 60`).
- Local warm accent points near `torch_lit` / `torch_mounted` (`#e89947`, short attenuation radius) guide player sightlines toward arches and interactive gates.
- Optional PBR surface textures (already cached CC0 Poly Haven): `concrete_wall_007`, `cracked_concrete_wall`, `concrete_floor_worn_001`, `metal_grate_rusty`, `concrete_wall_003`.

## 5. First-Person Framing Rules
- Eye height **`1.65 m`**, `hfov_deg` **`60°–70°`**, pitch near level (`0°` to `-5°`).
- Foreground must always show an unobstructed walkable floor leading toward a clear architectural opening, archway, or gate—never clip right up against a blank flat wall.

## 6. Explicit Avoid List
- Photorealistic micro-noise, photogrammetry rubble piles, ultra-dense grass/foliage.
- Crowded NPCs, animals, intricate carved reliefs, particles covering the screen.
- HUD overlays, floating text/arrows, UI borders, watermarks, jump cuts, aerial concept panoramas.
