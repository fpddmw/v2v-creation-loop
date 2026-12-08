"""Action schedule and time-synchronized browser input trace contracts (`v2v.action_trace.v1`)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, ClassVar, Mapping

from .base import ContractError, ContractModel, atomic_write_json, read_json, utc_now_iso
from .checkpoint import CONTROL_KEYS

SESSION_SCHEMA = "gamegym.browser.session.v1"
ANCHOR_POLICIES = ("bootstrap_image", "current_frontier", "capture_after_interaction")
MOTION_PRIMITIVES = ("advance", "reveal-left", "reveal-right", "cross-threshold")
MOVEMENT_KEYS = {
    "idle": (0, 0, 0, 0),
    "forward": (1, 0, 0, 0),
    "back": (0, 1, 0, 0),
    "left": (0, 0, 1, 0),
    "right": (0, 0, 0, 1),
    "forward_left": (1, 0, 1, 0),
    "forward_right": (1, 0, 0, 1),
}
YAW_RATES = {"still": 0.0, "gentle_left": -0.04, "left": -0.1, "gentle_right": 0.04, "right": 0.1}
PITCH_RATES = {"still": 0.0, "gentle_down": -0.04, "down": -0.1, "gentle_up": 0.04, "up": 0.1}


@dataclass
class ActionSegment:
    movement: str
    yaw: str = "still"
    pitch: str = "still"
    weight: int = 1

    def __post_init__(self) -> None:
        if self.movement not in MOVEMENT_KEYS:
            raise ContractError(f"Unsupported movement {self.movement!r}")
        if self.yaw not in YAW_RATES:
            raise ContractError(f"Unsupported yaw {self.yaw!r}")
        if self.pitch not in PITCH_RATES:
            raise ContractError(f"Unsupported pitch {self.pitch!r}")
        if type(self.weight) is not int or not 1 <= self.weight <= 8:
            raise ContractError("ActionSegment.weight must be an integer in [1, 8]")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionSegment:
        return cls(
            movement=str(data["movement"]),
            yaw=str(data.get("yaw") or "still"),
            pitch=str(data.get("pitch") or "still"),
            weight=data.get("weight", 1),  # type: ignore[arg-type]
        )


@dataclass
class ActionSchedule(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.action_schedule.v1"

    keyboard: list[list[int]]
    mouse: list[list[float]]
    latent_frames: int = 15
    fps: float = 12.0
    goal: str = ""
    segments: list[ActionSegment] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if self.latent_frames <= 0 or self.latent_frames % 3:
            raise ContractError("ActionSchedule.latent_frames must be a positive multiple of 3")
        expected = 4 * (self.latent_frames - 1) + 1
        if len(self.keyboard) != expected or len(self.mouse) != expected:
            raise ContractError(f"ActionSchedule rows must have length {expected}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionSchedule:
        cls.check_schema(data)
        return cls(
            keyboard=[list(row) for row in data["keyboard"]],
            mouse=[list(row) for row in data["mouse"]],
            latent_frames=int(data.get("latent_frames", 15)),
            fps=float(data.get("fps", 12.0)),
            goal=str(data.get("goal") or ""),
            segments=[ActionSegment.from_dict(item) for item in data.get("segments") or []],
            schema_version=str(data["schema_version"]),
        )


@dataclass
class ActionTrace(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.action_trace.v1"

    events: list[dict[str, Any]]
    fps: float
    duration_seconds: float
    mouse_deg_per_px: float = 0.1
    mouse_calibration: list[dict[str, Any]] = field(default_factory=list)
    origin: str = "matrix-game"
    width: int = 640
    height: int = 352
    audio: bool = False
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if not any(event.get("event") in {"key_press", "mouse_move"} for event in self.events):
            raise ContractError("ActionTrace must contain at least one key_press or mouse_move event")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionTrace:
        cls.check_schema(data)
        return cls(
            events=[dict(event) for event in data["events"]],
            fps=float(data["fps"]),
            duration_seconds=float(data["duration_seconds"]),
            mouse_deg_per_px=float(data.get("mouse_deg_per_px", 0.1)),
            mouse_calibration=[dict(row) for row in data.get("mouse_calibration") or []],
            origin=str(data.get("origin") or "matrix-game"),
            width=int(data.get("width", 640)),
            height=int(data.get("height", 352)),
            audio=bool(data.get("audio", False)),
            schema_version=str(data["schema_version"]),
        )

    def to_gamegym_session(self, video_path: Path | str, session_dir: Path | str, *, title: str = "", url: str = "") -> Path:
        """Materialize a standard GameGym replay session directory (`input.jsonl` + `session_metadata.json`)."""
        from v2v.internal.ffmpeg import clip_info

        clip = Path(video_path)
        session = Path(session_dir)
        info = clip_info(clip)
        session.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clip, session / "recording.mp4")
        now = utc_now_iso()
        fps = float(info["fps"] or self.fps or 12.0)
        duration = float(info["duration"] or self.duration_seconds)
        rate = f"{fps:g}"
        metadata = {
            "schema": SESSION_SCHEMA,
            "status": "complete",
            "mode": "import",
            "created_at_utc": now,
            "completed_at_utc": now,
            "started_at": now,
            "source": {
                "kind": "gameplay",
                "creation_origin": self.origin,
                "title": title or clip.stem,
                "url": url,
            },
            "viewport": {"width": int(info["width"]), "height": int(info["height"])},
            "video": {
                "filename": "recording.mp4",
                "format": "mp4",
                "audio": bool(info["audio"]),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "duration_seconds": duration,
                "frame_count": round(duration * fps),
                "frame_rate": rate,
            },
            "timing": {
                "duration_seconds": duration,
                "source_duration_seconds": duration,
                "frame_rate": rate,
                "time_origin": "first frame of the clip; frame i starts at i / frame_rate seconds",
            },
            "input": {
                "event_count": len(self.events),
                "event_counts": dict(Counter(row["event"] for row in self.events)),
                "device": "keyboard_mouse",
                "derived_from": (
                    "test fixture action schedule and measured fixture video motion"
                    if self.origin == "fixture"
                    else "Matrix-Game conditioning and measured video motion"
                ),
                "mouse_deg_per_px": self.mouse_deg_per_px,
                "mouse_calibration": self.mouse_calibration,
            },
        }
        atomic_write_json(session / "session_metadata.json", metadata)
        (session / "input.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.events), encoding="utf-8"
        )
        return session

    @classmethod
    def from_gamegym_session(cls, session_dir: Path | str) -> ActionTrace:
        root = Path(session_dir)
        metadata = read_json(root / "session_metadata.json")
        events = [
            json.loads(line)
            for line in (root / "input.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        video = metadata.get("video") or {}
        timing = metadata.get("timing") or {}
        inp = metadata.get("input") or {}
        viewport = metadata.get("viewport") or {}
        fps = float(video.get("frame_rate") or timing.get("frame_rate") or 12.0)
        duration = float(timing.get("duration_seconds") or video.get("duration_seconds") or 0.0)
        return cls(
            events=events,
            fps=fps,
            duration_seconds=duration,
            mouse_deg_per_px=float(inp.get("mouse_deg_per_px") or 0.1),
            mouse_calibration=[dict(row) for row in inp.get("mouse_calibration") or []],
            origin=str((metadata.get("source") or {}).get("creation_origin") or "matrix-game"),
            width=int(viewport.get("width") or video.get("width") or 640),
            height=int(viewport.get("height") or video.get("height") or 352),
            audio=bool(video.get("audio") or False),
        )


@dataclass
class ExplorationPlan(ContractModel):
    """Structured Video Director plan compiled deterministically to `ActionSchedule`."""

    SCHEMA_VERSION: ClassVar[str] = "v2v.exploration_plan.v1"

    round_id: int
    goal: str
    frontier_id: str
    motion_template: str
    anchor_policy: str = "current_frontier"
    pre_interaction: dict[str, Any] | None = None
    reduce_rotation: bool = False
    preserve_landmarks: list[str] = field(default_factory=list)
    expected_novelty: str = "one_connected_space"
    generation: dict[str, Any] = field(
        default_factory=lambda: {"provider": "matrix-game-2", "latent_frames": 15, "seed": 42}
    )
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if type(self.round_id) is not int or self.round_id < 0:
            raise ContractError("ExplorationPlan.round_id must be a non-negative integer")
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ContractError("ExplorationPlan.goal must be a non-empty string")
        if not isinstance(self.frontier_id, str) or not self.frontier_id.strip():
            raise ContractError("ExplorationPlan.frontier_id must be a non-empty string")
        if self.motion_template not in MOTION_PRIMITIVES:
            raise ContractError(f"ExplorationPlan.motion_template must be one of {MOTION_PRIMITIVES}")
        if self.anchor_policy not in ANCHOR_POLICIES:
            raise ContractError(f"ExplorationPlan.anchor_policy must be one of {ANCHOR_POLICIES}")
        if self.anchor_policy == "capture_after_interaction" and self.pre_interaction is None:
            raise ContractError("ExplorationPlan.pre_interaction is required when anchor_policy is 'capture_after_interaction'")
        if self.pre_interaction is not None:
            if not isinstance(self.pre_interaction, Mapping):
                raise ContractError("ExplorationPlan.pre_interaction must be an object")
            entity = str(self.pre_interaction.get("entity") or "").strip()
            action = str(self.pre_interaction.get("action") or "").strip()
            if not entity:
                raise ContractError("ExplorationPlan.pre_interaction.entity must be a non-empty string")
            if action not in CONTROL_KEYS:
                raise ContractError(f"ExplorationPlan.pre_interaction.action must be one of {sorted(CONTROL_KEYS)}")

        if not isinstance(self.generation, Mapping):
            raise ContractError("ExplorationPlan.generation must be an object")
        provider = str(self.generation.get("provider") or "matrix-game-2")
        if provider != "matrix-game-2":
            raise ContractError(f"Unsupported generation.provider {provider!r} (only 'matrix-game-2' supported)")
        allowed_keys = {"provider", "latent_frames", "seed"}
        extra_keys = set(self.generation.keys()) - allowed_keys
        if extra_keys:
            raise ContractError(
                f"Matrix-Game does not accept extra conditioning keys: {sorted(extra_keys)}"
            )
        latent_frames = self.generation.get("latent_frames", 15)
        if type(latent_frames) is not int or not 6 <= latent_frames <= 18 or latent_frames % 3 != 0:
            raise ContractError("generation.latent_frames must be an integer multiple of 3 in [6, 18]")
        seed = self.generation.get("seed", 42)
        if type(seed) is not int:
            raise ContractError("generation.seed must be an integer")
        self.generation = {"provider": provider, "latent_frames": latent_frames, "seed": seed}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExplorationPlan:
        cls.check_schema(data)
        pre_raw = data.get("pre_interaction")
        gen_raw = data.get("generation")
        return cls(
            round_id=data.get("round_id"),  # type: ignore[arg-type]
            goal=str(data.get("goal") or ""),
            frontier_id=str(data.get("frontier_id") or ""),
            motion_template=str(data.get("motion_template") or ""),
            anchor_policy=str(data.get("anchor_policy") or "current_frontier"),
            pre_interaction=dict(pre_raw) if pre_raw is not None else None,  # type: ignore[arg-type]
            reduce_rotation=bool(data.get("reduce_rotation", False)),
            preserve_landmarks=[str(x) for x in data.get("preserve_landmarks") or []],
            expected_novelty=str(data.get("expected_novelty") or "one_connected_space"),
            generation=dict(gen_raw) if gen_raw is not None else {"provider": "matrix-game-2", "latent_frames": 15, "seed": 42},  # type: ignore[arg-type]
            schema_version=str(data["schema_version"]),
        )
