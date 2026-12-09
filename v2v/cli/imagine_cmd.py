"""CLI subcommands for `v2v.core.imagine`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from v2v.core import imagine


def _compile_actions(args: argparse.Namespace) -> Any:
    raw = json.loads(args.segments_json.read_text(encoding="utf-8"))
    segments = raw["segments"] if isinstance(raw, dict) else raw
    goal = raw.get("goal", "") if isinstance(raw, dict) else args.goal
    return imagine.compile_actions(
        segments, latent_frames=args.latent_frames, retry=args.retry, goal=args.goal or goal, out_path=args.out
    )


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="command", required=True)

    p_act = sub.add_parser("compile-actions", help="Compile 1-6 segments into an ActionSchedule")
    p_act.add_argument("--segments-json", type=Path, required=True)
    p_act.add_argument("--out", type=Path, required=True)
    p_act.add_argument("--latent-frames", type=int, default=15)
    p_act.add_argument("--retry", type=int, default=0)
    p_act.add_argument("--goal", default="")
    p_act.set_defaults(handler=_compile_actions)

    p_anc = sub.add_parser("anchor", help="Generate or crop a 640x352 Matrix-Game anchor image")
    p_anc.add_argument("--prompt", default="")
    p_anc.add_argument("--brief", type=Path, default=None, help="Optional brief.json (WorldIntent) to generate from")
    p_anc.add_argument("--out", type=Path, required=True)
    p_anc.add_argument("--model", default="gpt-image-1.5")
    p_anc.add_argument("--base-url", default=None)
    p_anc.add_argument("--source-image", type=Path, default=None)
    p_anc.set_defaults(
        handler=lambda a: (lambda r: {
            "imagined_path": str(r.imagined_path),
            "anchor_path": str(r.anchor_path),
            "provider": r.provider,
            "model": r.model,
            "anchor_sha256": r.anchor_sha256,
        })(
            imagine.anchor_from_brief(a.brief, a.out, model=a.model, base_url=a.base_url, source_image=a.source_image)
            if a.brief is not None
            else imagine.anchor(a.prompt, a.out, model=a.model, base_url=a.base_url, source_image=a.source_image)
        )
    )

    p_cap = sub.add_parser("capabilities", help="Inspect supported world-model provider capabilities")
    p_cap.add_argument("--provider", default="matrix-game-2")
    p_cap.set_defaults(handler=lambda a: imagine.provider_capabilities(a.provider))

    p_vplan = sub.add_parser("validate-plan", help="Validate an ExplorationPlan against provider & primitive limits")
    p_vplan.add_argument("--plan", type=Path, required=True)
    p_vplan.set_defaults(handler=lambda a: imagine.validate_plan(a.plan))

    p_cplan = sub.add_parser("compile-plan", help="Compile an ExplorationPlan into an ActionSchedule")
    p_cplan.add_argument("--plan", type=Path, required=True)
    p_cplan.add_argument("--out", type=Path, required=True)
    p_cplan.add_argument("--retry", type=int, default=0)
    p_cplan.set_defaults(handler=lambda a: imagine.compile_from_plan(a.plan, retry=a.retry, out_path=a.out))

    p_pre = sub.add_parser("preflight", help="Check Matrix-Game (local or SSH) or fixture readiness")
    p_pre.add_argument("--ssh", default=None)
    p_pre.add_argument("--fixture", type=Path, default=None)
    p_pre.set_defaults(handler=lambda a: imagine.preflight(ssh_host=a.ssh, fixture_video=a.fixture))

    p_roll = sub.add_parser("rollout", help="Run Matrix-Game (local or SSH) or fixture video rollout")
    p_roll.add_argument("--anchor", type=Path, required=True)
    p_roll.add_argument("--actions", type=Path, required=True)
    p_roll.add_argument("--out", type=Path, required=True)
    p_roll.add_argument("--fixture", type=Path, default=None)
    p_roll.add_argument("--ssh", default=None)
    p_roll.add_argument("--latent-frames", type=int, default=15)
    p_roll.add_argument("--seed", type=int, default=42)
    p_roll.add_argument("--budget", type=Path, default=None, help="Optional rollout budget ledger JSON")
    p_roll.set_defaults(
        handler=lambda a: (lambda r: {
            "video_path": str(r.video_path),
            "provider": r.provider,
            "model": r.model,
            "seed": r.seed,
            "latent_frames": r.latent_frames,
        })(
            imagine.rollout(
                a.anchor,
                a.actions,
                a.out,
                fixture_video=a.fixture,
                ssh_host=a.ssh,
                latent_frames=a.latent_frames,
                seed=a.seed,
                budget_file=a.budget,
            )
        )
    )
