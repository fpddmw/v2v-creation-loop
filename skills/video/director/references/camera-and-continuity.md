# Camera Motion & Spatial Continuity Reference

Distilled from Google DeepMind Veo & Cloud I2V Best Practices, `fal-ai-community/skills/references/shot-language.md` (MIT), and `cajias/agentic-video-skills` (MIT).

## 1. Image-Conditioned Exploration Principles
- **Anchor owns appearance; motion drives discovery**: The conditioning `anchor.png` already locks scene style, stone materials, lighting, and foreground geometry. The exploration role is purely camera trajectory (`advance`, `reveal-left`, `reveal-right`, `cross-threshold`).
- **One primary motion behavior per rollout**: Avoid combining rapid spin, pitch swings, and side strafes in a 4.75 s clip. Smooth forward travel + at most one gentle horizontal reveal keeps geometry reconstructable in Three.js.
- **Avoid rotational shear**: Excessive mouse yaw without forward translation produces panorama distortion and breaks historical landmark triangulation. Prefer forward displacement first (`weight >= 2`), followed by subtle reveal pan.

## 2. Spatial Decision Mapping
- Use `frontier_topdown.png` and `frontier_left/right.png` to verify clear floor clearance before picking `advance` vs `reveal-left` / `reveal-right`.
- Use `cross-threshold` immediately after a door/gate opens (`anchor_policy: "capture_after_interaction"`) so the camera walks cleanly past the threshold frame into newly unoccluded room depth.
- Keep camera pitch `still` (`0`) during exploration rollouts unless climbing `stairs_wide`, so horizon continuity stays intact across rounds.
