"""CLI subcommands for optional `v2v.providers.asset_3d.Tripo3DProvider`."""

from __future__ import annotations

import argparse
from pathlib import Path

from v2v.providers import Tripo3DProvider


def _svc(args: argparse.Namespace) -> Tripo3DProvider:
    return Tripo3DProvider(args.game, ledger_path=args.ledger)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, desc in (
        ("balance", "Query account balance and ledger commitments"),
        ("list", "List ledger Tripo tasks"),
        ("concept", "Generate concept image"),
        ("generate", "Generate 3D GLB model"),
        ("retexture", "Retexture an existing model"),
        ("rig-check", "Check if a model can be rigged"),
        ("rig", "Auto-rig a biped/quadruped model"),
        ("animate", "Apply animation preset to a rigged model"),
        ("wait", "Wait for Tripo task completion and download files"),
        ("optimize", "Optimize a local GLB into .web.glb"),
    ):
        p = sub.add_parser(cmd, help=desc)
        p.add_argument("--game", type=Path, required=True)
        p.add_argument("--ledger", type=Path, default=None)
        if cmd == "balance":
            p.set_defaults(handler=lambda a: _svc(a).balance())
        elif cmd == "list":
            p.set_defaults(handler=lambda a: _svc(a).assets_list())
        elif cmd == "concept":
            p.add_argument("--name", required=True)
            p.add_argument("--prompt", required=True)
            p.add_argument("--ref-image", default="")
            p.add_argument("--template", default="t_pose")
            p.set_defaults(handler=lambda a: _svc(a).concept_image(a.name, a.prompt, a.ref_image, a.template))
        elif cmd == "generate":
            p.add_argument("--name", required=True)
            p.add_argument("--prompt", default="")
            p.add_argument("--image-path", default="")
            p.add_argument("--image-task-id", default="")
            p.add_argument("--series", default="h3.1")
            p.add_argument("--face-limit", type=int, default=20000)
            p.add_argument("--texture-quality", default="standard")
            p.add_argument("--smart-low-poly", action="store_true")
            p.set_defaults(
                handler=lambda a: _svc(a).generate_model(
                    a.name, prompt=a.prompt, image_path=a.image_path, image_task_id=a.image_task_id,
                    series=a.series, face_limit=a.face_limit, texture_quality=a.texture_quality,
                    smart_low_poly=a.smart_low_poly,
                )
            )
        elif cmd == "retexture":
            p.add_argument("--name", required=True)
            p.add_argument("--model-task-id", required=True)
            p.add_argument("--texture-quality", default="standard")
            p.add_argument("--ref-image", default="")
            p.set_defaults(handler=lambda a: _svc(a).retexture_model(a.name, a.model_task_id, a.texture_quality, a.ref_image))
        elif cmd == "rig-check":
            p.add_argument("--model-task-id", required=True)
            p.set_defaults(handler=lambda a: _svc(a).rig_check(a.model_task_id))
        elif cmd == "rig":
            p.add_argument("--name", required=True)
            p.add_argument("--model-task-id", required=True)
            p.add_argument("--rig-type", default="biped")
            p.set_defaults(handler=lambda a: _svc(a).rig(a.name, a.model_task_id, a.rig_type))
        elif cmd == "animate":
            p.add_argument("--name", required=True)
            p.add_argument("--rig-task-id", required=True)
            p.add_argument("--animation", required=True)
            p.add_argument("--in-place", action="store_true")
            p.set_defaults(handler=lambda a: _svc(a).animate(a.name, a.rig_task_id, a.animation, a.in_place))
        elif cmd == "wait":
            p.add_argument("--task-ids", nargs="+", required=True)
            p.add_argument("--timeout", type=int, default=90)
            p.set_defaults(handler=lambda a: _svc(a).wait(a.task_ids, timeout_seconds=a.timeout))
        elif cmd == "optimize":
            p.add_argument("--path", required=True)
            p.add_argument("--texture-size", type=int, default=1024)
            p.set_defaults(handler=lambda a: _svc(a).optimize(a.path, texture_size=a.texture_size))
