"""Thin CLI adapter over `v2v.core` and `v2v.providers`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from v2v.cli import imagine_cmd, loop_cmd, tripo_cmd, verify_cmd, vision_cmd, workspace_cmd
from v2v.core import workspace


def _emit(payload: Any) -> int:
    data = payload.to_dict() if hasattr(payload, "to_dict") else payload
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="v2v", description="v2v clean core CLI for Agents & Automation")
    sub = parser.add_subparsers(dest="group", required=True)
    vision_cmd.register(sub.add_parser("vision", help="Video metadata, sampling, view, and camera motion"))
    verify_cmd.register(sub.add_parser("verify", help="Browser replay, controls, look-fit, grade-match, and seam checks"))
    workspace_cmd.register(sub.add_parser("workspace", help="Init/inherit SDK workspace, compile trace, snapshot, deliver"))
    imagine_cmd.register(sub.add_parser("imagine", help="Action compilation, anchor image, and world-model rollout"))
    loop_cmd.register(sub.add_parser("loop", help="Agent-Native creation loop stations (run, step, status, deliver)"))
    tripo_cmd.register(sub.add_parser("tripo", help="Optional Tripo3D asset generation tools"))
    doc = sub.add_parser("doctor", help="Check ffmpeg, GameGym, Playwright/WebGL, runtime SDK, and PBR cache")
    doc.set_defaults(handler=lambda _args: workspace.doctor())
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = args.handler(args)
        return _emit(result)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1
