"""CLI subcommands for `v2v.core.verify`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from v2v.core import verify


def _run_seam(args: argparse.Namespace) -> Any:
    ckpt: Any = args.checkpoint
    if args.checkpoint.endswith(".json") and Path(args.checkpoint).is_file():
        ckpt = json.loads(Path(args.checkpoint).read_text(encoding="utf-8"))
    hist: list[dict[str, Any]] = []
    hist_routes: list[list[dict[str, Any]]] = []
    if args.historical_json:
        payload = json.loads(args.historical_json.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            hist = payload
        else:
            hist = list(payload.get("checkpoints") or [])
            hist_routes = list(payload.get("routes") or [])
    return verify.seam(
        args.game,
        ckpt,
        routes_path=args.routes,
        historical=hist,
        historical_routes=hist_routes,
        out_dir=args.out,
        require_interaction=args.require_interaction,
    )


def _run_capture_anchor(args: argparse.Namespace) -> Any:
    interaction = json.loads(args.interaction_json.read_text(encoding="utf-8")) if args.interaction_json else None
    return verify.capture_interaction_anchor(
        args.game,
        args.checkpoint,
        args.out,
        routes_path=args.routes,
        interaction=interaction,
        after_pass=bool(args.after_pass),
    )


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("replay", help="Replay trace in headless Chromium and compare against reference video")
    p_rep.add_argument("--game", type=Path, required=True)
    p_rep.add_argument("--session", type=Path, required=True)
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument("--checkpoint", default=None)
    p_rep.add_argument("--seconds", type=int, default=None)
    p_rep.add_argument("--every", type=int, default=2)
    p_rep.add_argument("--no-align", action="store_true")
    p_rep.set_defaults(
        handler=lambda a: verify.replay(
            a.game, a.session, a.out, checkpoint=a.checkpoint, seconds=a.seconds,
            every_seconds=a.every, align_videos=not a.no_align,
        )
    )

    p_ctrl = sub.add_parser("controls", help="Scripted mouse+WASD responsiveness and physics probe")
    p_ctrl.add_argument("--game", type=Path, required=True)
    p_ctrl.add_argument("--out", type=Path, required=True)
    p_ctrl.add_argument("--mode", default="first_person", choices=("first_person", "third_person"))
    p_ctrl.add_argument("--walk-speed", type=float, default=None)
    p_ctrl.add_argument("--checkpoint", default=None)
    p_ctrl.add_argument("--include-gamepad", action="store_true")
    p_ctrl.set_defaults(
        handler=lambda a: verify.controls(
            a.game, a.out, mode=a.mode, walk_speed_mps=a.walk_speed, checkpoint=a.checkpoint, include_gamepad=a.include_gamepad
        )
    )

    p_look = sub.add_parser("look-fit", help="Fit createLook() lighting/surface parameters (`look.json`)")
    p_look.add_argument("--game", type=Path, required=True)
    p_look.add_argument("--replay-dir", type=Path, required=True)
    p_look.add_argument("--out", type=Path, required=True)
    p_look.add_argument("--ref-video", type=Path, default=None)
    p_look.add_argument("--times", type=float, nargs="+", default=None)
    p_look.add_argument("--query", default="")
    p_look.set_defaults(
        handler=lambda a: verify.look_fit(
            a.game, a.replay_dir, a.out, ref_video=a.ref_video, times=a.times, query=a.query,
        )
    )

    p_grade = sub.add_parser("grade-match", help="Fit 17^3 colour LUT & exposure grade")
    p_grade.add_argument("--game", type=Path, required=True)
    p_grade.add_argument("--replay-dir", type=Path, required=True)
    p_grade.add_argument("--out", type=Path, required=True)
    p_grade.add_argument("--ref-video", type=Path, default=None)
    p_grade.add_argument("--every", type=float, default=2.0)
    p_grade.set_defaults(
        handler=lambda a: verify.grade_match(
            a.game, a.replay_dir, a.out, ref_video=a.ref_video, every_seconds=a.every,
        )
    )

    p_seam = sub.add_parser("seam", help="Verify checkpoints, landmarks, outbound/return routes, and frontier captures")
    p_seam.add_argument("--game", type=Path, required=True)
    p_seam.add_argument("--checkpoint", required=True)
    p_seam.add_argument("--out", type=Path, required=True)
    p_seam.add_argument("--routes", type=Path, default=None)
    p_seam.add_argument("--historical-json", type=Path, default=None)
    p_seam.add_argument("--require-interaction", action="store_true")
    p_seam.set_defaults(handler=_run_seam)

    p_cap = sub.add_parser("capture-anchor", help="Execute KeyE interaction in-game and capture post-open anchor & views")
    p_cap.add_argument("--game", type=Path, required=True)
    p_cap.add_argument("--checkpoint", required=True)
    p_cap.add_argument("--out", type=Path, required=True)
    p_cap.add_argument("--routes", type=Path, default=None)
    p_cap.add_argument("--interaction-json", type=Path, default=None)
    p_cap.add_argument("--after-pass", action="store_true", help="Also walk verified pass_probe past the opened gate before capturing anchor")
    p_cap.set_defaults(handler=_run_capture_anchor)

    p_play = sub.add_parser("playthrough", help="Record continuous real-player playthrough video from root spawn")
    p_play.add_argument("--game", type=Path, required=True)
    p_play.add_argument("--out", type=Path, required=True)
    p_play.add_argument("--routes", type=Path, default=None)
    p_play.set_defaults(handler=lambda a: verify.record_playthrough(a.game, a.out, routes_path=a.routes))
