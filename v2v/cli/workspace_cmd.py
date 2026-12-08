"""CLI subcommands for `v2v.core.workspace`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v2v.core import workspace


def _compile_trace(args: argparse.Namespace) -> dict:
    motion = json.loads(args.motion_json.read_text(encoding="utf-8")) if args.motion_json else None
    trace = workspace.compile_trace(
        args.actions,
        args.video,
        motion=motion,
        session_dir=args.session_dir,
        origin=args.origin,
        title=args.title,
    )
    return trace.to_dict()


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize or inherit a standalone workspace + Engine Runtime SDK")
    p_init.add_argument("--out", type=Path, required=True)
    p_init.add_argument("--engine", default="threejs")
    p_init.add_argument("--from", dest="from_game", type=Path, default=None)
    p_init.add_argument("--pbr-cache", type=Path, default=None)
    p_init.add_argument("--kit-cache", type=Path, default=None)
    p_init.add_argument("--style", default=None, help="Shared Style Pack id (e.g., ancient-ruins)")
    p_init.add_argument("--allow-fetch", action="store_true")
    p_init.set_defaults(
        handler=lambda a: workspace.init(
            a.out,
            engine=a.engine,
            from_game=a.from_game,
            pbr_cache=a.pbr_cache,
            allow_fetch=a.allow_fetch,
            style=a.style,
            kit_cache=a.kit_cache,
        )
    )

    p_fetch = sub.add_parser("fetch-pbr", help="Fetch pinned CC0 PBR assets into local cache")
    p_fetch.add_argument("--cache", type=Path, default=None)
    p_fetch.set_defaults(handler=lambda a: workspace.fetch_pbr(a.cache))

    p_fkit = sub.add_parser("fetch-kit", help="Fetch curated CC0 3D kit GLBs into local cache")
    p_fkit.add_argument("--pack", default="kaykit-dungeon")
    p_fkit.add_argument("--cache", type=Path, default=None)
    p_fkit.add_argument("--asset-ids", nargs="+", default=None)
    p_fkit.set_defaults(handler=lambda a: workspace.fetch_kit(a.pack, cache=a.cache, asset_ids=a.asset_ids))

    p_style = sub.add_parser("style-info", help="Inspect shared Style Pack metadata and asset catalog")
    p_style.add_argument("--style", default="ancient-ruins")
    p_style.set_defaults(handler=lambda a: workspace.load_style_pack(a.style))

    p_trace = sub.add_parser("compile-trace", help="Compile actions.json + video/motion into GameGym replay session")
    p_trace.add_argument("--actions", type=Path, required=True)
    p_trace.add_argument("--video", type=Path, required=True)
    p_trace.add_argument("--session-dir", type=Path, required=True)
    p_trace.add_argument("--motion-json", type=Path, default=None)
    p_trace.add_argument("--origin", default="matrix-game")
    p_trace.add_argument("--title", default="")
    p_trace.set_defaults(handler=_compile_trace)

    p_snap = sub.add_parser("snapshot", help="Create idempotent git snapshot commit in game workspace")
    p_snap.add_argument("--game", type=Path, required=True)
    p_snap.add_argument("--round-id", type=int, default=0)
    p_snap.add_argument("--message", default=None)
    p_snap.set_defaults(handler=lambda a: {"commit": workspace.snapshot(a.game, round_id=a.round_id, message=a.message)})

    p_del = sub.add_parser("deliver", help="Package standalone game without verification/VCS artifacts")
    p_del.add_argument("--game", type=Path, required=True)
    p_del.add_argument("--out", type=Path, required=True)
    p_del.set_defaults(handler=lambda a: workspace.deliver(a.game, a.out))

    p_glb = sub.add_parser("normalize-glb", help="Normalize GLB ground contact, scale, and -Z forward orientation")
    p_glb.add_argument("source", type=Path)
    p_glb.add_argument("--out", type=Path, default=None)
    p_glb.add_argument("--kind", default="prop")
    p_glb.add_argument("--forward", default="none")
    p_glb.add_argument("--pivot", default="base")
    p_glb.add_argument("--target-height", type=float, default=None)
    p_glb.set_defaults(
        handler=lambda a: workspace.normalize_glb(
            a.source,
            a.out,
            kind=a.kind,
            forward=a.forward,
            pivot=a.pivot,
            expected_size_m={"height": a.target_height} if a.target_height is not None else None,
        )
    )
