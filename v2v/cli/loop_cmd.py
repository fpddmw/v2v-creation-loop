"""CLI subcommands for Agent-Native `v2v.loop` (`run`, `step`, `status`, `deliver`)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from v2v.loop import DEFAULT_STYLE_PACK, CreationLoop, LoopConfig, RunState


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path, required=True, help="Creation loop output & checkpoint directory")
    parser.add_argument("--idea", default="", help="Game idea text for Round 0 cold start")
    parser.add_argument("--engine", default="threejs")
    parser.add_argument("--style", default=None, help=f"Shared Style Pack id (default: {DEFAULT_STYLE_PACK})")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--gate-round", type=int, default=None)
    parser.add_argument("--no-gate", action="store_true", help="Disable required KeyE interaction check")
    parser.add_argument("--source-image", type=Path, default=None, help="Optional cold-start anchor PNG/JPEG")
    parser.add_argument("--image-model", default="gpt-image-1.5")
    parser.add_argument("--ssh", default=None, help="Matrix-Game SSH host alias")
    parser.add_argument("--fixture", type=Path, default=None, help="Fixture MP4 clip (for minimal orchestration tests)")
    parser.add_argument("--latent-frames", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--look-fit", action="store_true", help="Run optional non-blocking look-fit per round")
    parser.add_argument("--pbr-cache", type=Path, default=None)
    parser.add_argument("--kit-cache", type=Path, default=None)
    parser.add_argument("--runner", default="manual", choices=("manual", "codex"))
    parser.add_argument("--codex-bin", default=None)
    parser.add_argument("--codex-model", default=None)
    parser.add_argument("--codex-reasoning", default=None)
    parser.add_argument("--pause-after", nargs="*", choices=("video", "coding", "accept"), default=())
    parser.add_argument("--no-resume", action="store_true", help="Restart loop stations from scratch")


def _make_loop(args: argparse.Namespace) -> CreationLoop:
    state_file = args.run_dir / "run_state.json"
    existing = RunState.load(state_file) if state_file.is_file() else None
    rounds = args.rounds if args.rounds is not None else (existing.rounds if existing else 3)
    style = args.style or (existing.style if existing else DEFAULT_STYLE_PACK)
    gate_round: int | None
    if getattr(args, "no_gate", False):
        gate_round = None
    elif args.gate_round is not None:
        gate_round = args.gate_round
    elif existing is not None:
        gate_round = existing.gate_round
    else:
        gate_round = 1 if rounds >= 2 else None

    cfg = LoopConfig(
        run_dir=args.run_dir,
        idea=args.idea or (existing.idea if existing else ""),
        engine=args.engine,
        style=style,
        rounds=rounds,
        gate_round=gate_round,
        source_image=args.source_image,
        image_model=args.image_model,
        world_model_ssh=args.ssh,
        fixture_video=args.fixture,
        latent_frames=args.latent_frames,
        seed=args.seed,
        enable_look_fit=bool(args.look_fit),
        pbr_cache=args.pbr_cache,
        kit_cache=args.kit_cache,
        runner_kind=args.runner,
        codex_bin=args.codex_bin,
        codex_model=args.codex_model,
        codex_reasoning=args.codex_reasoning,
        pause_after=tuple(args.pause_after or ()),
    )
    return CreationLoop(cfg)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the full Agent-Native creation loop (supports --resume)")
    _add_shared_args(p_run)
    p_run.set_defaults(handler=lambda a: _make_loop(a).run(resume=not a.no_resume))

    p_step = sub.add_parser("step", help="Execute one next incomplete or invalidated station")
    _add_shared_args(p_step)
    p_step.set_defaults(handler=lambda a: _make_loop(a).step(resume=not a.no_resume))

    p_stat = sub.add_parser("status", help="Inspect current run_state.json stations")
    p_stat.add_argument("--run-dir", type=Path, required=True)
    p_stat.set_defaults(handler=lambda a: CreationLoop(LoopConfig(run_dir=a.run_dir)).status())

    p_del = sub.add_parser("deliver", help="Package final accepted game and record continuous playthrough MP4")
    p_del.add_argument("--run-dir", type=Path, required=True)
    p_del.set_defaults(handler=lambda a: CreationLoop(LoopConfig(run_dir=a.run_dir)).deliver_now())
