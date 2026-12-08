"""Persistent world state contract (`v2v.world_state.v1`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

from .base import ContractError, ContractModel


@dataclass
class WorldIntent:
    premise: str
    player_experience: str
    constraints: list[str] = field(default_factory=list)
    image_prompt: str = ""
    style_pack: str = ""
    visual_style: str = ""
    landmarks: list[str] = field(default_factory=list)
    exploration_goal: str = ""
    initial_motion_template: str = "advance"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldIntent:
        if not isinstance(data, Mapping) or not str(data.get("premise") or "").strip():
            raise ContractError("WorldIntent.premise must be a non-empty string")
        return cls(
            premise=str(data["premise"]),
            player_experience=str(data.get("player_experience") or ""),
            constraints=[str(c) for c in data.get("constraints") or []],
            image_prompt=str(data.get("image_prompt") or ""),
            style_pack=str(data.get("style_pack") or ""),
            visual_style=str(data.get("visual_style") or ""),
            landmarks=[str(x) for x in data.get("landmarks") or []],
            exploration_goal=str(data.get("exploration_goal") or ""),
            initial_motion_template=str(data.get("initial_motion_template") or "advance"),
        )


@dataclass
class PlaceRecord:
    round_id: int
    name: str
    checkpoint_id: str
    description: str = ""
    outbound: dict[str, Any] | None = None
    landmarks: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlaceRecord:
        if not isinstance(data, Mapping) or not str(data.get("checkpoint_id") or "").strip():
            raise ContractError("PlaceRecord.checkpoint_id must be a non-empty string")
        return cls(
            round_id=int(data.get("round_id", 0)),
            name=str(data.get("name") or data["checkpoint_id"]),
            checkpoint_id=str(data["checkpoint_id"]),
            description=str(data.get("description") or ""),
            outbound=dict(data["outbound"]) if isinstance(data.get("outbound"), Mapping) else None,
            landmarks=[str(x) for x in data.get("landmarks") or []],
        )


@dataclass
class WorldState(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.world_state.v1"

    idea: str
    engine: str = "threejs"
    style_pack: str = ""
    intent: WorldIntent | None = None
    places: list[PlaceRecord] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    features: list[dict[str, Any]] = field(default_factory=list)
    accepted_rounds: list[int] = field(default_factory=list)
    frontier: dict[str, Any] | None = None
    interactions: list[dict[str, Any]] = field(default_factory=list)
    round_feedback: list[dict[str, Any]] = field(default_factory=list)
    game_dir: str | None = None
    game_commit: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if not isinstance(self.idea, str) or not self.idea.strip():
            raise ContractError("WorldState.idea must be a non-empty string")
        if not isinstance(self.engine, str) or not self.engine.strip():
            raise ContractError("WorldState.engine must be a non-empty string")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldState:
        cls.check_schema(data)
        intent_raw = data.get("intent")
        frontier_raw = data.get("frontier")
        return cls(
            idea=str(data["idea"]),
            engine=str(data.get("engine") or "threejs"),
            style_pack=str(data.get("style_pack") or ""),
            intent=WorldIntent.from_dict(intent_raw) if isinstance(intent_raw, Mapping) else None,
            places=[PlaceRecord.from_dict(p) for p in data.get("places") or []],
            checkpoints=[dict(c) for c in data.get("checkpoints") or []],
            features=[dict(f) for f in data.get("features") or []],
            accepted_rounds=[int(r) for r in data.get("accepted_rounds") or []],
            frontier=dict(frontier_raw) if isinstance(frontier_raw, Mapping) else None,
            interactions=[dict(item) for item in data.get("interactions") or []],
            round_feedback=[dict(item) for item in data.get("round_feedback") or []],
            game_dir=str(data["game_dir"]) if data.get("game_dir") is not None else None,
            game_commit=str(data["game_commit"]) if data.get("game_commit") is not None else None,
            schema_version=str(data["schema_version"]),
        )
