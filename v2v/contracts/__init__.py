"""Versioned data contracts shared across Skills, CLI, Providers, Core API, and Loop."""

from pathlib import Path
from typing import Any

from .action_trace import (
    ANCHOR_POLICIES,
    MOTION_PRIMITIVES,
    MOVEMENT_KEYS,
    PITCH_RATES,
    YAW_RATES,
    ActionSchedule,
    ActionSegment,
    ActionTrace,
    ExplorationPlan,
)
from .base import ContractError, ContractModel, atomic_write_json, read_json, sha256_file
from .checkpoint import CONTROL_KEYS, CameraPose, Checkpoint, CreationRoutes, InteractionCheck, RouteStep
from .observation import FAILURE_TYPES, VERDICT_VALUES, CreationDelta, Observation, SampleFrame, VideoMeta
from .task import VALID_PHASES, Task
from .verification import VERIFICATION_KINDS, VerificationIssue, VerificationResult
from .world_state import PlaceRecord, WorldIntent, WorldState

SCHEMA_REGISTRY: dict[str, type[ContractModel]] = {
    Task.SCHEMA_VERSION: Task,
    WorldState.SCHEMA_VERSION: WorldState,
    ActionSchedule.SCHEMA_VERSION: ActionSchedule,
    ActionTrace.SCHEMA_VERSION: ActionTrace,
    ExplorationPlan.SCHEMA_VERSION: ExplorationPlan,
    Checkpoint.SCHEMA_VERSION: Checkpoint,
    Observation.SCHEMA_VERSION: Observation,
    VerificationResult.SCHEMA_VERSION: VerificationResult,
}


def load_contract(path: Path | str) -> ContractModel:
    """Load any versioned contract file by inspecting its `schema_version`."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise ContractError(f"Expected JSON object in {path}")
    version = data.get("schema_version")
    model = SCHEMA_REGISTRY.get(str(version))
    if model is None:
        raise ContractError(f"Unknown or unsupported schema_version: {version!r}")
    return model.from_dict(data)


__all__ = [
    "ANCHOR_POLICIES",
    "ActionSchedule",
    "ActionSegment",
    "ActionTrace",
    "CONTROL_KEYS",
    "CameraPose",
    "Checkpoint",
    "ContractError",
    "ContractModel",
    "CreationDelta",
    "CreationRoutes",
    "ExplorationPlan",
    "FAILURE_TYPES",
    "InteractionCheck",
    "MOTION_PRIMITIVES",
    "MOVEMENT_KEYS",
    "Observation",
    "PITCH_RATES",
    "PlaceRecord",
    "RouteStep",
    "SCHEMA_REGISTRY",
    "SampleFrame",
    "Task",
    "VALID_PHASES",
    "VERDICT_VALUES",
    "VERIFICATION_KINDS",
    "VerificationIssue",
    "VerificationResult",
    "VideoMeta",
    "WorldIntent",
    "WorldState",
    "YAW_RATES",
    "atomic_write_json",
    "load_contract",
    "read_json",
    "sha256_file",
]
