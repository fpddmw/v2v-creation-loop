"""Standalone Matrix-Game 2.0 Universal inference entrypoint (copied standalone to remote GPU hosts)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys


def load_actions(path: Path | str, latent_frames: int) -> dict:
    if latent_frames <= 0 or latent_frames % 3:
        raise ValueError("Universal latent frames must be a positive multiple of three")
    count = 4 * (latent_frames - 1) + 1
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for channel, width in (("keyboard", 4), ("mouse", 2)):
        rows = data[channel]
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(f"{channel} must contain {count} rows")
        for row in rows:
            if not isinstance(row, list) or len(row) != width:
                raise ValueError(f"{channel} must have {width} values per row")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in row):
                raise ValueError(f"{channel} values must be finite numbers")
            if channel == "keyboard" and any(value not in (0, 1) for value in row):
                raise ValueError("Keyboard conditions must be binary")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vae-dir", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-frames", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = load_actions(args.actions, args.latent_frames)
    upstream = args.upstream.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    vae_dir = args.vae_dir.resolve(strict=True)
    anchor = args.anchor.resolve(strict=True)
    output = args.output.resolve()
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Matrix-Game 2.0 Universal requires a working CUDA environment")
    import inference

    def explicit_actions(frame_count: int):
        if frame_count != len(data["keyboard"]):
            raise ValueError("Action rows do not match pipeline frame count")
        return {
            "keyboard_condition": torch.tensor(data["keyboard"], dtype=torch.float32),
            "mouse_condition": torch.tensor(data["mouse"], dtype=torch.float32),
        }

    inference.Bench_actions_universal = explicit_actions
    export = inference.process_video
    clean_videos: list[Path] = []

    def record_export(*pos_args, **kwargs):
        result = export(*pos_args, **kwargs)
        if kwargs.get("process_icon") is False:
            clean_videos.append(Path(pos_args[1]).resolve())
        return result

    inference.process_video = record_export
    sys.argv = [
        str(upstream / "inference.py"),
        "--config_path",
        "configs/inference_yaml/inference_universal.yaml",
        "--checkpoint_path",
        str(checkpoint),
        "--pretrained_model_path",
        str(vae_dir),
        "--img_path",
        str(anchor),
        "--output_folder",
        str(output),
        "--num_output_frames",
        str(args.latent_frames),
        "--seed",
        str(args.seed),
    ]
    inference.main()
    if len(clean_videos) != 1 or not clean_videos[0].is_file():
        raise RuntimeError("Matrix-Game did not export one clean exploration video")
    name = clean_videos[0].relative_to(output).as_posix()
    (output / "result.json").write_text(json.dumps({"video": name}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
