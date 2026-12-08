"""Agent task handoff contract (`v2v.task.v1`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

from .base import ContractError, ContractModel

VALID_PHASES = ("bootstrap", "plan", "imagine", "analyze", "build", "verify")


@dataclass
class Task(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.task.v1"

    phase: str
    engine: str
    round_id: int
    inherited: bool
    workspace_dir: str
    skills: list[str] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    checkpoint_id: str | None = None
    previous_failure: str = ""
    notes: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if self.phase not in VALID_PHASES:
            raise ContractError(f"Task.phase must be one of {VALID_PHASES}, got {self.phase!r}")
        if not isinstance(self.engine, str) or not self.engine.strip():
            raise ContractError("Task.engine must be a non-empty string")
        if type(self.round_id) is not int or self.round_id < 0:
            raise ContractError("Task.round_id must be a non-negative integer")
        if not isinstance(self.workspace_dir, str) or not self.workspace_dir.strip():
            raise ContractError("Task.workspace_dir must be a non-empty string")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Task:
        cls.check_schema(data)
        return cls(
            phase=str(data["phase"]),
            engine=str(data["engine"]),
            round_id=int(data["round_id"]),
            inherited=bool(data.get("inherited", False)),
            workspace_dir=str(data["workspace_dir"]),
            skills=[str(s) for s in data.get("skills") or []],
            inputs={str(k): str(v) for k, v in (data.get("inputs") or {}).items()},
            outputs={str(k): str(v) for k, v in (data.get("outputs") or {}).items()},
            checkpoint_id=str(data["checkpoint_id"]) if data.get("checkpoint_id") is not None else None,
            previous_failure=str(data.get("previous_failure") or ""),
            notes=[str(n) for n in data.get("notes") or []],
            schema_version=str(data["schema_version"]),
        )
