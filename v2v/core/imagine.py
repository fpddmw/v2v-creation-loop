"""Core Imagine Python API: action schedule compilation, anchor synthesis, and world-model rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from v2v.contracts import (
    MOVEMENT_KEYS,
    PITCH_RATES,
    YAW_RATES,
    ActionSchedule,
    ActionSegment,
    atomic_write_json,
)
from v2v.providers import (
    FixtureVideoProvider,
    ImageGenProvider,
    ImageResult,
    LocalImageProvider,
    MatrixGameLocalProvider,
    MatrixGameSSHProvider,
    OpenAIImageProvider,
    RolloutResult,
    WorldModelProvider,
)


def compile_actions(
    segments: Sequence[ActionSegment | Mapping[str, Any]],
    latent_frames: int = 15,
    *,
    retry: int = 0,
    goal: str = "",
    fps: float = 12.0,
    out_path: Path | str | None = None,
) -> ActionSchedule:
    """Compile 1-6 weighted action segments into an explicit Matrix-Game per-frame schedule."""
    if latent_frames <= 0 or latent_frames % 3:
        raise ValueError("latent_frames must be a positive multiple of three")
    parsed = [
        item if isinstance(item, ActionSegment) else ActionSegment.from_dict(item)
        for item in segments
    ]
    if not 1 <= len(parsed) <= 6:
        raise ValueError("Use one to six exploration segments with weights from one to eight")

    count = 4 * (latent_frames - 1) + 1
    total_weight = sum(item.weight for item in parsed)
    consumed = 0
    keyboard: list[list[int]] = []
    mouse: list[list[float]] = []
    attenuation = 1.0 - retry * 0.2
    for item in parsed:
        end = round(count * (consumed + item.weight) / total_weight)
        span = end - len(keyboard)
        keyboard += [list(MOVEMENT_KEYS[item.movement]) for _ in range(span)]
        yaw = YAW_RATES[item.yaw]
        pitch = PITCH_RATES[item.pitch]
        mouse += [[pitch * attenuation, yaw * attenuation] for _ in range(span)]
        consumed += item.weight

    if not any(row[0] or row[1] or row[2] or row[3] for row in keyboard):
        raise ValueError("Exploration segments must include movement so a new frontier opens")

    schedule = ActionSchedule(
        keyboard=keyboard,
        mouse=mouse,
        latent_frames=latent_frames,
        fps=fps,
        goal=goal,
        segments=parsed,
    )
    if out_path is not None:
        schedule.save(out_path)
    return schedule


def anchor(
    prompt: str,
    out_dir: Path | str,
    *,
    provider: ImageGenProvider | None = None,
    model: str = "gpt-image-1.5",
    base_url: str | None = None,
    source_image: Path | str | None = None,
) -> ImageResult:
    """Produce a cold-start conditioning `anchor.png` via OpenAI Images or a local image."""
    resolved: ImageGenProvider
    if provider is not None:
        resolved = provider
    elif source_image is not None:
        resolved = LocalImageProvider(source_image)
    else:
        resolved = OpenAIImageProvider(model=model, base_url=base_url)
    return resolved.generate(prompt, Path(out_dir))


def rollout(
    anchor_path: Path | str,
    actions_path: Path | str,
    out_dir: Path | str,
    *,
    provider: WorldModelProvider | None = None,
    fixture_video: Path | str | None = None,
    latent_frames: int = 15,
    seed: int = 42,
    ssh_host: str | None = None,
    matrix_dir: str | None = None,
    checkpoint: str | None = None,
    vae_dir: str | None = None,
    python_bin: str | None = None,
) -> RolloutResult:
    """Execute one world-model rollout (`fixture`, `matrix-ssh`, `matrix-local`, or injected provider)."""
    resolved: WorldModelProvider
    if provider is not None:
        resolved = provider
    elif fixture_video is not None:
        resolved = FixtureVideoProvider(fixture_video)
    elif ssh_host:
        resolved = MatrixGameSSHProvider(
            ssh_host, matrix_dir=matrix_dir, checkpoint=checkpoint, vae_dir=vae_dir, python_bin=python_bin
        )
    else:
        resolved = MatrixGameLocalProvider(
            matrix_dir=matrix_dir, checkpoint=checkpoint, vae_dir=vae_dir, python_bin=python_bin
        )
    result = resolved.rollout(
        Path(anchor_path),
        Path(actions_path),
        Path(out_dir),
        latent_frames=latent_frames,
        seed=seed,
    )
    atomic_write_json(
        Path(out_dir) / "rollout_result.json",
        {
            "video_path": str(result.video_path),
            "provider": result.provider,
            "model": result.model,
            "seed": result.seed,
            "latent_frames": result.latent_frames,
        },
    )
    return result
