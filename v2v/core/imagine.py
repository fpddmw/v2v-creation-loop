"""Core Imagine Python API: action schedule compilation, anchor synthesis, and world-model rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from v2v.contracts import (
    MOTION_PRIMITIVES,
    MOVEMENT_KEYS,
    PITCH_RATES,
    YAW_RATES,
    ActionSchedule,
    ActionSegment,
    ExplorationPlan,
    WorldIntent,
    atomic_write_json,
    read_json,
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


LIBRARY_ROOT = Path(__file__).resolve().parents[2] / "library"
MOTION_DIR = LIBRARY_ROOT / "motion"


def provider_capabilities(provider: str = "matrix-game-2") -> dict[str, Any]:
    """Return hard interface limits for the supported world-model provider."""
    if provider != "matrix-game-2":
        raise ValueError(f"Unsupported world-model provider: {provider!r} (supported: 'matrix-game-2')")
    return {
        "schema_version": "v2v.provider_capabilities.v1",
        "provider": "matrix-game-2",
        "model": "Matrix-Game 2.0 Universal",
        "supports_text_prompt": False,
        "max_anchor_images": 1,
        "resolution": [640, 352],
        "fps": 12.0,
        "latent_frames_min": 6,
        "latent_frames_max": 18,
        "latent_frames_step": 3,
        "keyboard_channels": ["W", "S", "A", "D"],
        "mouse_channels": ["pitch", "yaw"],
        "motion_templates": list(MOTION_PRIMITIVES),
        "allowed_generation_keys": ["provider", "latent_frames", "seed"],
    }


def load_motion_primitive(name: str) -> dict[str, Any]:
    """Load one semantic motion primitive JSON from `library/motion/`."""
    if name not in MOTION_PRIMITIVES:
        raise ValueError(f"Unknown motion primitive {name!r}; expected one of {MOTION_PRIMITIVES}")
    path = MOTION_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing motion primitive definition: {path}")
    return dict(read_json(path))


def validate_plan(plan: ExplorationPlan | Mapping[str, Any] | Path | str) -> ExplorationPlan:
    """Validate an `ExplorationPlan` against schema, Matrix-Game capabilities, and motion primitive files."""
    if isinstance(plan, (Path, str)):
        parsed = ExplorationPlan.load(plan)
    elif isinstance(plan, ExplorationPlan):
        parsed = plan
        parsed.__post_init__()
    else:
        parsed = ExplorationPlan.from_dict(plan)

    caps = provider_capabilities(str(parsed.generation["provider"]))
    primitive = load_motion_primitive(parsed.motion_template)
    segments = primitive.get("reduced_rotation_segments") if parsed.reduce_rotation else primitive.get("segments")
    if not segments:
        raise ValueError(f"Motion primitive {parsed.motion_template!r} has no segments")
    # Dry-run compile to confirm schedule validity before invoking the world model.
    compile_actions(
        segments,
        latent_frames=int(parsed.generation["latent_frames"]),
        goal=parsed.goal,
        fps=float(caps["fps"]),
    )
    return parsed


def compile_from_plan(
    plan: ExplorationPlan | Mapping[str, Any] | Path | str,
    *,
    retry: int = 0,
    out_path: Path | str | None = None,
) -> ActionSchedule:
    """Deterministically compile a validated `ExplorationPlan` into a Matrix-Game `ActionSchedule`."""
    validated = validate_plan(plan)
    primitive = load_motion_primitive(validated.motion_template)
    segments = (
        primitive.get("reduced_rotation_segments")
        if validated.reduce_rotation
        else primitive.get("segments")
    ) or primitive["segments"]
    return compile_actions(
        segments,
        latent_frames=int(validated.generation["latent_frames"]),
        retry=retry,
        goal=validated.goal,
        fps=float(provider_capabilities(validated.generation["provider"])["fps"]),
        out_path=out_path,
    )


def anchor_from_brief(
    brief_path: Path | str,
    out_dir: Path | str,
    *,
    provider: ImageGenProvider | None = None,
    model: str = "gpt-image-1.5",
    base_url: str | None = None,
    source_image: Path | str | None = None,
) -> ImageResult:
    """Generate or crop the Round 0 `anchor.png` from a validated `brief.json` (`WorldIntent`)."""
    intent = WorldIntent.from_dict(read_json(brief_path))
    if not intent.image_prompt.strip() and source_image is None and provider is None:
        raise ValueError("brief.json must define a non-empty image_prompt when generating a cold-start image")
    return anchor(
        intent.image_prompt,
        out_dir,
        provider=provider,
        model=model,
        base_url=base_url,
        source_image=source_image,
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


def _resolve_world_model_provider(
    *,
    provider: WorldModelProvider | None = None,
    fixture_video: Path | str | None = None,
    ssh_host: str | None = None,
    matrix_dir: str | None = None,
    checkpoint: str | None = None,
    vae_dir: str | None = None,
    python_bin: str | None = None,
) -> WorldModelProvider:
    if provider is not None:
        return provider
    if fixture_video is not None:
        return FixtureVideoProvider(fixture_video)
    if ssh_host:
        return MatrixGameSSHProvider(
            ssh_host, matrix_dir=matrix_dir, checkpoint=checkpoint, vae_dir=vae_dir, python_bin=python_bin
        )
    return MatrixGameLocalProvider(
        matrix_dir=matrix_dir, checkpoint=checkpoint, vae_dir=vae_dir, python_bin=python_bin
    )


def preflight(
    *,
    provider: WorldModelProvider | None = None,
    fixture_video: Path | str | None = None,
    ssh_host: str | None = None,
    matrix_dir: str | None = None,
    checkpoint: str | None = None,
    vae_dir: str | None = None,
    python_bin: str | None = None,
) -> dict[str, Any]:
    """Validate configuration and host readiness for the selected world-model provider."""
    resolved = _resolve_world_model_provider(
        provider=provider,
        fixture_video=fixture_video,
        ssh_host=ssh_host,
        matrix_dir=matrix_dir,
        checkpoint=checkpoint,
        vae_dir=vae_dir,
        python_bin=python_bin,
    )
    return resolved.preflight()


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
    budget_file: Path | str | None = None,
) -> RolloutResult:
    """Execute one world-model rollout (`fixture`, `matrix-ssh`, `matrix-local`, or injected provider)."""
    budget_path = Path(budget_file).resolve() if budget_file is not None else None
    budget_data: dict[str, Any] | None = None
    if budget_path is not None:
        if not budget_path.is_file():
            raise FileNotFoundError(f"Rollout budget file missing: {budget_path}")
        budget_data = dict(read_json(budget_path))
        used = int(budget_data.get("used") or 0)
        max_rollouts = int(budget_data.get("max_rollouts") or 2)
        if used >= max_rollouts:
            raise RuntimeError(f"Rollout budget exhausted ({used}/{max_rollouts})")
        budget_data["used"] = used + 1
        atomic_write_json(budget_path, budget_data)

    resolved = _resolve_world_model_provider(
        provider=provider,
        fixture_video=fixture_video,
        ssh_host=ssh_host,
        matrix_dir=matrix_dir,
        checkpoint=checkpoint,
        vae_dir=vae_dir,
        python_bin=python_bin,
    )
    result = resolved.rollout(
        Path(anchor_path),
        Path(actions_path),
        Path(out_dir),
        latent_frames=latent_frames,
        seed=seed,
    )
    if budget_path is not None and budget_data is not None:
        history = list(budget_data.get("history") or [])
        history.append(
            {
                "attempt": budget_data["used"],
                "provider": result.provider,
                "model": result.model,
                "seed": result.seed,
                "latent_frames": result.latent_frames,
                "video_path": str(result.video_path),
                "out_dir": str(Path(out_dir).resolve()),
            }
        )
        budget_data["history"] = history
        atomic_write_json(budget_path, budget_data)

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
