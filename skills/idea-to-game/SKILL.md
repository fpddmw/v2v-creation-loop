---
name: idea-to-game
description: Build an original playable browser world from an idea using the Recreate-AAA visual-first creation workflow and native per-round tools.
---

# Create an original game

Work in the Recreate-AAA checkout. Start with a game idea and an unused run directory.

- Initialize with `uv run python -m recreate create init --idea "…" --run-dir PATH`.
- Collect the conditioning view with `create explore --run-dir PATH` and generate the target video with `create imagine --run-dir PATH`. The first conditioning view comes from OpenAI Images. After acceptance, it comes from the running game.
- Use `create analyze --run-dir PATH` to register and analyze the synthetic recording. The per-round Recreate-AAA project provides its footage tools and the accepted creation delta.
- Use `create build --run-dir PATH` to prepare the inherited native candidate and run the builder. Add `--prepare-only` to drive the native workspace yourself. The round's `BUILD.md` identifies the actual workspace. Use `recreate tool ROUND_NAME replay_compare`, `look_fit`, `controls_check`, and `update_progress` to inspect and iterate on the candidate. Implement the native checkpoint and scene probes required by these tools.
- Use `create verify --run-dir PATH` to check the recording's native replay, load historical checkpoints, and walk the new connection in both directions. After acceptance, continue with Explore.
- Use `create status --run-dir PATH` to inspect the native task and accepted version. Use `create deliver --run-dir PATH` to package the last accepted game.
- Use `create run --resume --run-dir PATH` for automated continuation.

Give visual precedence to the generated target. Keep shared landmarks and earlier accepted mechanics while filling unseen space only where needed for the connected playable result. Treat measured camera motion as approximate when the reference shifts or deforms.
