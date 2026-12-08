# Shared Knowledge & Asset Licenses

All external skills, guidelines, and 3D assets referenced or cached by `v2v` are tracked below with exact upstream URLs, commit SHAs, and license compliance notes.

## 1. 3D Models, Materials & Environments (Curated Runtime Assets)

| Asset Pack | Upstream URL & Revision | License | Storage & Usage |
| :--- | :--- | :--- | :--- |
| **KayKit Dungeon Remastered 1.0** | https://github.com/KayKit-Game-Assets/KayKit-Dungeon-Remastered-1.0 (commit `b0ca9bd96a80`, verified `LICENSE.txt`) | **CC0-1.0 Universal** | 26 architectural/dungeon GLBs pinned by SHA-256 in `library/assets/catalog.json`; binaries cached in gitignored `runs/asset-library/kits/kaykit-dungeon/` and copied to `<game>/assets/kit/` on demand. |
| **Poly Haven PBR & HDRI** | https://polyhaven.com | **CC0-1.0 Universal** | Pinned in `runtime/threejs/library.json` (`concrete_wall_007`, `cracked_concrete_wall`, `concrete_floor_worn_001`, `metal_grate_rusty`, `concrete_tunnel_02`, `wide_street_01`, etc.); cached in gitignored `runs/asset-library/pbr-library/`. |

### Future Optional CC0 Packs (Not Downloaded in v1)
- Kenney Castle Kit — https://kenney.nl/assets/castle-kit (**CC0-1.0**)
- Quaternius Modular Dungeons — https://quaternius.com/packs/modulardungeon.html (**CC0-1.0**)
- ambientCG PBR Materials — https://ambientcg.com/ (**CC0-1.0**)

## 2. World Model & Skill References (Audited 2026-12-08)

| Source | Upstream URL & Revision | License | How Used in `v2v` |
| :--- | :--- | :--- | :--- |
| **SkyworkAI Matrix-Game 2.0** | https://github.com/SkyworkAI/Matrix-Game (commit `51913b2bfa78`) | **MIT** | Technical constraints distilled into `skills/video/director/references/matrix-game-2.md` and `v2v/core/imagine.py` (`provider_capabilities`). |
| **fal-ai-community/skills** | https://github.com/fal-ai-community/skills (commit `e3419a0ee894`) | **MIT** | Distilled shot-size, angle, camera-motion, and SCLCAM visual-direction discipline into `skills/video/` (no external CLI dependencies copied). |
| **cajias/agentic-video-skills** | https://github.com/cajias/agentic-video-skills (commit `204cefd08bbb`, `SKILL.md` frontmatter `license: MIT`) | **MIT** | Distilled single-action-per-shot rule and structured failure QC / repair diagnosis into `skills/video/director/` and `skills/video/review/`. |
| **studioigor/studioigor-skill** | https://github.com/studioigor/studioigor-skill (commit `14d9d09b9a36`) | **MIT** | Distilled Art Bible alignment, modular kit card schema (`catalog.json`), and shared palette-atlas coherence into `library/styles/ancient-ruins/`. |
| **Google DeepMind Veo & Cloud I2V Guides** | https://deepmind.google/models/veo/prompt-guide/<br>https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/video/best-practice | Web documentation | Distilled "prompt for motion only when conditioning on an anchor image" and camera framing vocabulary. |
| **lllyasviel/Fooocus** | https://github.com/lllyasviel/Fooocus (commit `ae05379cc97b`) | **GPL-3.0** | **Not redistributed or copied.** Inspected only for high-level game-art style categories; legacy SDXL buzzwords were omitted. |
| **inference-sh/skills** | https://github.com/inference-sh/skills (commit `7d428d0d2498`) | Unspecified | **Not redistributed or copied.** Cited by upstream URL only; zero verbatim text included. |
| **replicate/skills** | https://github.com/replicate/skills | Unknown (HTTP 404 at audit time `2026-12-08`) | Recorded as unreachable during audit; excluded from distilled text. |
