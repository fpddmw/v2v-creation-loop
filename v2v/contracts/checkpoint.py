"""Checkpoint, camera pose, and seam route contracts (`v2v.checkpoint.v1`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping, Sequence

from .base import ContractError, ContractModel

CONTROL_KEYS = frozenset({"KeyW", "KeyA", "KeyS", "KeyD", "Space", "ShiftLeft", "KeyE", "KeyF"})


@dataclass
class CameraPose:
    position: list[float]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float = 0.0
    hfov_deg: float | None = None

    def __post_init__(self) -> None:
        if len(self.position) != 3:
            raise ContractError("CameraPose.position must have 3 coordinates [x, y, z]")
        self.position = [float(v) for v in self.position]
        self.yaw_deg = float(self.yaw_deg)
        self.pitch_deg = float(self.pitch_deg)
        self.roll_deg = float(self.roll_deg)
        self.hfov_deg = float(self.hfov_deg) if self.hfov_deg is not None else None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraPose:
        if not isinstance(data, Mapping):
            raise ContractError("CameraPose must be an object")
        return cls(
            position=list(data.get("position") or ()),
            yaw_deg=float(data.get("yaw_deg", 0.0)),
            pitch_deg=float(data.get("pitch_deg", 0.0)),
            roll_deg=float(data.get("roll_deg", 0.0)),
            hfov_deg=float(data["hfov_deg"]) if data.get("hfov_deg") is not None else None,
        )


@dataclass
class RouteStep:
    keys: list[str]
    ms: int
    dx: int = 0
    dy: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.keys, list) or any(k not in CONTROL_KEYS for k in self.keys):
            raise ContractError(f"RouteStep.keys must be a subset of {sorted(CONTROL_KEYS)}")
        if type(self.ms) is not int or not 20 <= self.ms <= 2500:
            raise ContractError("RouteStep.ms must be an integer in [20, 2500]")
        if type(self.dx) is not int or not -2000 <= self.dx <= 2000:
            raise ContractError("RouteStep.dx must be an integer in [-2000, 2000]")
        if type(self.dy) is not int or not -2000 <= self.dy <= 2000:
            raise ContractError("RouteStep.dy must be an integer in [-2000, 2000]")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RouteStep:
        if not isinstance(data, Mapping):
            raise ContractError("RouteStep must be an object")
        return cls(
            keys=[str(k) for k in data.get("keys") or []],
            ms=data.get("ms"),  # type: ignore[arg-type]
            dx=data.get("dx", 0),  # type: ignore[arg-type]
            dy=data.get("dy", 0),  # type: ignore[arg-type]
        )


@dataclass
class CreationRoutes:
    outbound: list[RouteStep]
    return_path: list[RouteStep]
    from_spawn: list[RouteStep] | None = None

    def __post_init__(self) -> None:
        for name, limit in (("outbound", 20), ("return_path", 20)):
            steps = getattr(self, name)
            if not isinstance(steps, list) or not 1 <= len(steps) <= limit:
                raise ContractError(f"CreationRoutes.{name} must have 1 to {limit} steps")
        if self.from_spawn is not None:
            if not isinstance(self.from_spawn, list) or not 1 <= len(self.from_spawn) <= 60:
                raise ContractError("CreationRoutes.from_spawn must have 1 to 60 steps when present")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CreationRoutes:
        if not isinstance(data, Mapping):
            raise ContractError("CreationRoutes must be an object")
        def parse_list(items: Any, field_name: str) -> list[RouteStep]:
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
                raise ContractError(f"CreationRoutes.{field_name} must be an array")
            return [RouteStep.from_dict(item) for item in items]

        return cls(
            outbound=parse_list(data.get("outbound"), "outbound"),
            return_path=parse_list(data.get("return_path"), "return_path"),
            from_spawn=parse_list(data["from_spawn"], "from_spawn") if data.get("from_spawn") is not None else None,
        )


@dataclass
class Checkpoint(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.checkpoint.v1"

    id: str
    description: str
    pose: CameraPose | None = None
    objects: list[str] = field(default_factory=list)
    t: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if not isinstance(self.id, str) or not self.id.strip():
            raise ContractError("Checkpoint.id must be a non-empty string")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Checkpoint:
        cls.check_schema(data)
        pose_raw = data.get("pose")
        return cls(
            id=str(data["id"]),
            description=str(data.get("description") or ""),
            pose=CameraPose.from_dict(pose_raw) if isinstance(pose_raw, Mapping) else None,
            objects=[str(obj) for obj in data.get("objects") or []],
            t=float(data.get("t", 0.0)),
            schema_version=str(data["schema_version"]),
        )
