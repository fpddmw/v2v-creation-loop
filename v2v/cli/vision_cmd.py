"""CLI subcommands for `v2v.core.vision`."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from v2v.core import vision


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="command", required=True)

    p_meta = sub.add_parser("meta", help="Inspect video metadata")
    p_meta.add_argument("video", type=Path)
    p_meta.set_defaults(handler=lambda a: vision.meta(a.video))

    p_sample = sub.add_parser("sample", help="Sample frames with exact PTS timestamps")
    p_sample.add_argument("video", type=Path)
    p_sample.add_argument("--out", type=Path, required=True)
    p_sample.add_argument("--start", type=float, default=0.0)
    p_sample.add_argument("--end", type=float, default=None)
    p_sample.add_argument("--count", type=int, default=8)
    p_sample.add_argument("--width", type=int, default=None)
    p_sample.add_argument("--height", type=int, default=None)
    p_sample.add_argument("--sheet", type=Path, default=None)
    p_sample.set_defaults(
        handler=lambda a: vision.sample(
            a.video, out_dir=a.out, start_seconds=a.start, end_seconds=a.end, count=a.count,
            width=a.width, height=a.height, sheet_path=a.sheet,
        )
    )

    p_view = sub.add_parser("measure-view", help="Estimate horizon, roll, FOV, and annotated grids")
    p_view.add_argument("video", type=Path)
    p_view.add_argument("--timestamps", type=float, nargs="+", required=True)
    p_view.add_argument("--out", type=Path, required=True)
    p_view.add_argument("--height", type=int, default=300)
    p_view.set_defaults(handler=lambda a: vision.measure_view(a.video, a.timestamps, out_dir=a.out, height=a.height))

    p_motion = sub.add_parser("measure-motion", help="Measure camera rotation rates at 6 fps")
    p_motion.add_argument("video", type=Path)
    p_motion.add_argument("--start", type=float, default=0.0)
    p_motion.add_argument("--end", type=float, default=None)
    p_motion.add_argument("--hfov", type=float, default=None)
    p_motion.set_defaults(
        handler=lambda a: vision.measure_motion(a.video, start_seconds=a.start, end_seconds=a.end, hfov_deg=a.hfov)
    )

    p_track = sub.add_parser("motion-track", help="Compute full optical block-flow motion track")
    p_track.add_argument("video", type=Path)
    p_track.add_argument("--start", type=float, default=0.0)
    p_track.add_argument("--end", type=float, default=None)
    p_track.add_argument("--fps", type=float, default=6.0)
    p_track.add_argument("--out", type=Path, default=None)
    p_track.set_defaults(
        handler=lambda a: vision.motion_track(a.video, start_seconds=a.start, end_seconds=a.end, fps=a.fps, out_path=a.out)
    )

    p_obs = sub.add_parser("observe", help="Run full observation suite and emit Observation contract")
    p_obs.add_argument("video", type=Path)
    p_obs.add_argument("--out", type=Path, required=True)
    p_obs.add_argument("--round-id", type=int, default=0)
    p_obs.add_argument("--count", type=int, default=6)
    p_obs.add_argument("--width", type=int, default=420)
    p_obs.set_defaults(
        handler=lambda a: vision.observe(a.video, round_id=a.round_id, out_dir=a.out, count=a.count, sample_width=a.width)
    )

    p_san = sub.add_parser("sanity", help="Run deterministic decode & static-camera flicker sanity check")
    p_san.add_argument("--observation", type=Path, required=True)
    p_san.add_argument("--out", type=Path, default=None)
    p_san.set_defaults(handler=lambda a: vision.check_sanity(a.observation, out_path=a.out))


def _unused(_: Any) -> None:
    return None
