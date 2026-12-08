"""Video observation and creation delta contracts (`v2v.observation.v1`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

from .base import ContractError, ContractModel

VERDICT_VALUES = frozenset({"pass", "weak", "fail"})
FAILURE_TYPES = frozenset(
    {
        "insufficient_exploration",
        "anchor_disconnect",
        "severe_artifact",
        "unbuildable_complexity",
        "no_post_interaction_change",
        "video_corrupted",
    }
)


@dataclass
class VideoMeta:
    id: str
    path: str
    duration_seconds: float
    fps: float
    width: int
    height: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VideoMeta:
        if not isinstance(data, Mapping) or not str(data.get("id") or "").strip():
            raise ContractError("VideoMeta.id must be a non-empty string")
        return cls(
            id=str(data["id"]),
            path=str(data.get("path") or ""),
            duration_seconds=float(data.get("duration_seconds") or 0.0),
            fps=float(data.get("fps") or 0.0),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
        )


@dataclass
class SampleFrame:
    index: int
    timestamp_seconds: float
    path: str
    image_size: list[int]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SampleFrame:
        return cls(
            index=int(data.get("index", 0)),
            timestamp_seconds=float(data["timestamp_seconds"]),
            path=str(data["path"]),
            image_size=[int(x) for x in data.get("image_size") or []],
        )


@dataclass
class CreationDelta:
    usable: bool
    reason: str
    connection: str
    shared_landmarks: list[str] = field(default_factory=list)
    visible_additions: list[dict[str, Any]] = field(default_factory=list)
    inferred_fill: list[str] = field(default_factory=list)
    ignored_artifacts: list[str] = field(default_factory=list)
    verdict: dict[str, str] = field(default_factory=dict)
    failure_type: str | None = None
    evidence_frames: list[int] = field(default_factory=list)
    retry_hint: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.usable and not 1 <= len(self.visible_additions) <= 8:
            raise ContractError("Usable CreationDelta must cite 1 to 8 visible_additions")
        if self.verdict:
            invalid = {k: v for k, v in self.verdict.items() if v not in VERDICT_VALUES}
            if invalid:
                raise ContractError(f"CreationDelta.verdict values must be in {sorted(VERDICT_VALUES)}, got {invalid}")
        if self.failure_type is not None and self.failure_type not in FAILURE_TYPES:
            raise ContractError(f"CreationDelta.failure_type must be one of {sorted(FAILURE_TYPES)}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CreationDelta:
        if not isinstance(data, Mapping):
            raise ContractError("CreationDelta must be an object")
        retry_raw = data.get("retry_hint")
        failure_raw = data.get("failure_type")
        return cls(
            usable=bool(data["usable"]),
            reason=str(data.get("reason") or ""),
            connection=str(data.get("connection") or ""),
            shared_landmarks=[str(x) for x in data.get("shared_landmarks") or []],
            visible_additions=[dict(x) for x in data.get("visible_additions") or []],
            inferred_fill=[str(x) for x in data.get("inferred_fill") or []],
            ignored_artifacts=[str(x) for x in data.get("ignored_artifacts") or []],
            verdict={str(k): str(v) for k, v in (data.get("verdict") or {}).items()},
            failure_type=str(failure_raw) if failure_raw is not None and str(failure_raw).strip() else None,
            evidence_frames=[int(x) for x in data.get("evidence_frames") or []],
            retry_hint=dict(retry_raw) if isinstance(retry_raw, Mapping) else None,
        )


@dataclass
class Observation(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.observation.v1"

    round_id: int
    video: VideoMeta
    frames: list[SampleFrame] = field(default_factory=list)
    view: dict[str, Any] = field(default_factory=dict)
    motion: dict[str, Any] = field(default_factory=dict)
    motion_track: dict[str, Any] = field(default_factory=dict)
    delta: CreationDelta | None = None
    player_camera: dict[str, Any] = field(default_factory=lambda: {"mode": "first_person", "eye_height_m": 1.65})
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if type(self.round_id) is not int or self.round_id < 0:
            raise ContractError("Observation.round_id must be a non-negative integer")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Observation:
        cls.check_schema(data)
        delta_raw = data.get("delta")
        return cls(
            round_id=int(data["round_id"]),
            video=VideoMeta.from_dict(data["video"]),
            frames=[SampleFrame.from_dict(item) for item in data.get("frames") or []],
            view=dict(data.get("view") or {}),
            motion=dict(data.get("motion") or {}),
            motion_track=dict(data.get("motion_track") or {}),
            delta=CreationDelta.from_dict(delta_raw) if isinstance(delta_raw, Mapping) else None,
            player_camera=dict(data.get("player_camera") or {"mode": "first_person", "eye_height_m": 1.65}),
            schema_version=str(data["schema_version"]),
        )
