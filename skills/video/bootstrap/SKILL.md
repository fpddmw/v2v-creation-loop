---
name: video-bootstrap
description: Round 0 cold-start skill — turn an abstract game idea and shared Style Pack into a buildable first-person gameplay anchor specification (`WorldIntent` brief).
---

# Video Bootstrap (Round 0 Cold Start)

Design a **buildable first-person game observation**, never distant cinematic concept art.

## 1. Required Inputs
Read these before authoring `brief.json`:
1. User `game_idea` (premise and core interactive fantasy).
2. Active Style Pack under `library/styles/<style>/` (`STYLE.md`, `prompt.json`, `references/`).
3. Available curated 3D kit catalog (`library/assets/catalog.json`).
4. Detailed visual framing rules in `references/image-prompting.md`.

## 2. Rules
- **First-person gameplay viewpoint**: eye level (`1.65 m`), level or slight downward horizon, unobstructed walkable stone/ground path directly in front of the camera.
- **Foreground-to-frontier composition**: frame a navigable opening corridor or archway leading toward unexplored depth (never seal the camera against a flat wall or show an aerial diorama).
- **Grounded landmarks**: anchor the composition with 1–2 readable architectural landmarks present in the active kit catalog (e.g., `wall_arched`, `pillar_decorated`, `torch_lit`) so Round 0 builds cleanly.
- **Bounded visual complexity**: follow `STYLE.md` geometry, palette, and lighting limits—keep geometry chunkier and cleaner than photoreal film stills so Three.js builds match without visual collapse.
- **No HUD or cuts**: zero UI bars, crosshairs, floating text, split screens, or montage borders.
- **Role boundary**: NEVER write Three.js source files (`index.html`). Inside a Round 0 Video Station session, write `brief.json` and run `./bin/v2v imagine anchor --brief <brief.json> --out <bootstrap_dir>` (passing `--source-image` if provided), inspect the generated `anchor.png`, then proceed directly to `skills/video/director/SKILL.md`.

## 3. Output (`brief.json`)
Produce a valid JSON object matching `WorldIntent`:
- `premise`: concise game world thesis grounded in the idea.
- `player_experience`: first-person exploration experience restricted to `WASD`, mouse look, and `KeyE`.
- `constraints`: explicit gameplay/visual guardrails aligned with `STYLE.md`.
- `style_pack`: style directory id (e.g., `"ancient-ruins"`).
- `visual_style`: concise summary of palette, geometry scale, and lighting.
- `image_prompt`: single cohesive landscape image prompt composed from `prompt.json` template + first-person sightline + landmark cues.
- `landmarks`: 2–4 expected architectural landmark identifiers.
- `exploration_goal`: immediate Round 0 forward spatial discovery intent.
- `initial_motion_template`: one of `advance`, `reveal-left`, `reveal-right`, `cross-threshold` (default `"advance"`).
