"""Agent-Native `v2v.loop` dual-agent harness layer over `v2v.core`, `v2v.contracts`, and `skills/`."""

from .agents import (
    AgentRunner,
    AgentRunResult,
    CodexRunner,
    ManualPause,
    ManualRunner,
    build_station_skills,
    resolve_codex_binary,
)
from .orchestrator import CreationLoop, LoopConfig
from .policies import (
    ALLOWED_PLAYER_CONTROLS,
    DEFAULT_GATE_ROUND,
    DEFAULT_ROUNDS,
    DEFAULT_STYLE_PACK,
    MAX_REPAIRS_PER_ROUND,
    MAX_ROLLOUTS_PER_ROUND,
    LoopPolicy,
    build_round_feedback,
    check_receipt_valid,
    evaluate_verification,
    init_rollout_budget,
)
from .state import RunState, StageRecord, fingerprint_inputs, stage_order

__all__ = [
    "ALLOWED_PLAYER_CONTROLS",
    "AgentRunResult",
    "AgentRunner",
    "CodexRunner",
    "CreationLoop",
    "DEFAULT_GATE_ROUND",
    "DEFAULT_ROUNDS",
    "DEFAULT_STYLE_PACK",
    "LoopConfig",
    "LoopPolicy",
    "MAX_REPAIRS_PER_ROUND",
    "MAX_ROLLOUTS_PER_ROUND",
    "ManualPause",
    "ManualRunner",
    "RunState",
    "StageRecord",
    "build_round_feedback",
    "build_station_skills",
    "check_receipt_valid",
    "evaluate_verification",
    "fingerprint_inputs",
    "init_rollout_budget",
    "resolve_codex_binary",
    "stage_order",
]
