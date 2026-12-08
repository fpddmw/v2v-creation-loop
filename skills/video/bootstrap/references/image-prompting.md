# Image Prompting Reference (First-Person Cold-Start Anchors)

Distilled from `fal-ai-community/skills` (MIT), `studioigor/studioigor-skill` (MIT), and `library/styles/ancient-ruins/prompt.json`.

## 1. Visual Direction Ordering (SCLCAM)
Order every cold-start anchor prompt cleanly so the image model resolves camera space before surface mood:
1. **Subject & Opening Architecture**: Primary navigable corridor/archway and 1–2 focal landmarks (pillar, brazier, stone doorway).
2. **Spatial Context**: Ground plane extending forward with clear walking clearance; depth cues beyond the opening arch.
3. **Framing & Lens**: Grounded eye-level first-person gameplay screenshot (`1.65 m` camera height, natural ~65° horizontal FOV, `16:9` / `640×352` safe central framing).
4. **Lighting & Mood**: Cool ambient twilight sky/shadows balanced with warm local torch/brazier pools (`#E89947`) and light depth haze.
5. **Surface & Art Style Discipline**: Stylized low-poly carved masonry matching `STYLE.md` palette (`#383E47`, `#727980`, `#B5A18A`, `#D4B879`) and clean beveled silhouettes.
6. **Hard Exclusions**: Explicitly exclude photoreal micro-clutter, characters/crowds, HUD elements, floating icons, subtitles, or watermarks.

## 2. Kit-Aligned Art Bible Coherence
- Anchor visuals must look buildable with modular pieces from `library/assets/catalog.json` (`wall_arched`, `wall_solid`, `pillar_decorated`, `floor_tile_large`, `torch_lit`, `wall_doorway`).
- Avoid prompting hyper-ornate gothic filigree, reflective puddle shaders, or hundreds of loose pebbles—those amplify the Video-to-Three.js Visual Gap.
- Prefer bold color contrast between walkable floor (`#727980`), lit archways (`#B5A18A`), and warm point beacons (`#E89947`) so Matrix-Game tracks depth cleanly when walking forward.
