"""python -m recreate COMMAND ...: see recreate/__init__.py and skills/recording-to-game/SKILL.md."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "create": ("recreate.creation.loop", "main"),        # visual-first game creation loop
    "doctor": ("recreate.doctor", "main"),
    "init": ("recreate.config", "init"),
    "check": ("recreate.config", "check"),
    "confirm": ("recreate.config", "confirm"),          # the user's yes: analyze and build need it
    "prepare": ("recreate.config", "prepare"),          # prepare, analyze and build take their options from
    "analyze": ("recreate.config", "analyze"),          # recreate.toml at the repository root
    "handoff": ("recreate.analysis", "handoff"),
    "build": ("recreate.config", "build"),
    "tool": ("recreate.tools", "main"),
    "status": ("recreate.building", "status"),
    "review": ("recreate.review", "main"),            # strict completion: your subagents are the reviewers
    "deliver": ("recreate.deliver", "main"),
    "wait": ("recreate.inbox", "wait"),               # what the page asks the agent to do (recreate/inbox.py)
    "inbox": ("recreate.inbox", "inbox"),
    "done": ("recreate.inbox", "done"),
    "serve": ("recreate.web", "serve"),               # the pipeline's pages, for watching and sending work
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        import recreate

        print(recreate.__doc__)
        return 2
    module, function = COMMANDS[sys.argv[1]]
    return getattr(importlib.import_module(module), function)(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
