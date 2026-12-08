"""Centralized budgets, verification receipt reuse checks, hard gates, and dual feedback construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from v2v.contracts import (
    CreationDelta,
    ExplorationPlan,
    VerificationResult,
    atomic_write_json,
)
from v2v.contracts.base import utc_now_iso

DEFAULT_ROUNDS = 3
MAX_ROLLOUTS_PER_ROUND = 2
MAX_REPAIRS_PER_ROUND = 1
DEFAULT_GATE_ROUND = 1
DEFAULT_STYLE_PACK = "ancient-ruins"
ALLOWED_PLAYER_CONTROLS = ("WASD", "mouse_look", "KeyE")


@dataclass(frozen=True)
class LoopPolicy:
    """Hard budget limits enforced by Python regardless of agent decisions."""

    rounds: int = DEFAULT_ROUNDS
    max_rollouts_per_round: int = MAX_ROLLOUTS_PER_ROUND
    max_repairs_per_round: int = MAX_REPAIRS_PER_ROUND
    gate_round: int | None = DEFAULT_GATE_ROUND
    required_interaction_key: str = "KeyE"
    style_pack: str = DEFAULT_STYLE_PACK


def init_rollout_budget(
    budget_path: Path | str,
    round_id: int,
    *,
    max_rollouts: int = MAX_ROLLOUTS_PER_ROUND,
) -> Path:
    """Create or reset the per-round rollout budget ledger (`v2v.rollout_budget.v1`)."""
    target = Path(budget_path).resolve()
    atomic_write_json(
        target,
        {
            "schema_version": "v2v.rollout_budget.v1",
            "round_id": int(round_id),
            "max_rollouts": int(max_rollouts),
            "used": 0,
            "history": [],
            "created_at": utc_now_iso(),
        },
    )
    return target


def check_receipt_valid(
    verification_path: Path | str,
    *,
    expected_kind: str,
    expected_tree_sha256: str,
    expected_fields: Mapping[str, Any] = (),
) -> VerificationResult | None:
    """Return VerificationResult if saved receipt is passing and matches the current candidate & parameters."""
    path = Path(verification_path)
    if not path.is_file():
        return None
    try:
        res = VerificationResult.load(path)
    except Exception:  # noqa: BLE001
        return None
    if not res.passed or res.kind != expected_kind:
        return None
    receipt = (res.raw or {}).get("receipt") or {}
    if receipt.get("game_tree_sha256") != expected_tree_sha256:
        return None
    for k, expected_val in dict(expected_fields).items():
        if receipt.get(k) != expected_val:
            return None
    return res


def evaluate_verification(
    replay_res: VerificationResult,
    controls_res: VerificationResult,
    seam_res: VerificationResult,
    *,
    require_interaction: bool,
    look_fit_res: VerificationResult | None = None,
    reused: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Separate non-negotiable hard gates from optional soft signals and receipt reuse status."""
    replay_raw = replay_res.raw or {}
    replay_errors = int((replay_raw.get("page_errors") or {}).get("count") or 0)
    replay_runtime_ok = bool(replay_res.passed and replay_errors == 0)
    controls_ok = bool(controls_res.passed)
    seam_ok = bool(seam_res.passed)
    seam_raw = seam_res.raw or {}
    inter = seam_raw.get("interaction") or {}
    interaction_ok = True if not require_interaction else bool(inter.get("passed"))

    hard_gates = {
        "replay_runtime_ok": replay_runtime_ok,
        "controls_ok": controls_ok,
        "seam_and_landmarks_ok": seam_ok,
        "interaction_ok": interaction_ok,
    }
    passed = all(hard_gates.values())

    motion_score = (replay_raw.get("motion_check") or {}).get("score")
    soft_signals = {
        "scene_fidelity": (replay_res.metrics or {}).get("scene"),
        "control_score": (replay_res.metrics or {}).get("control"),
        "motion_similarity": motion_score,
        "look_fit": look_fit_res.metrics if look_fit_res is not None else None,
    }

    failures: list[str] = []
    if not replay_runtime_ok:
        failures.append(f"replay failed: {replay_res.summary}")
        for issue in replay_res.issues:
            failures.append(f"  - {issue.code}: {issue.message}")
    if not controls_ok:
        failures.append(f"controls failed: {controls_res.summary}")
        for issue in controls_res.issues:
            failures.append(f"  - {issue.code}: {issue.message}")
    if not seam_ok:
        failures.append(f"seam failed: {seam_res.summary}")
        for issue in seam_res.issues:
            failures.append(f"  - {issue.code}: {issue.message}")
    if require_interaction and not interaction_ok:
        failures.append("interaction gate missing or failed in seam_report")

    return {
        "passed": passed,
        "hard_gates": hard_gates,
        "soft_signals": soft_signals,
        "reused_receipts": dict(reused or {}),
        "failure_summary": "\n".join(failures),
    }


def build_round_feedback(
    round_id: int,
    plan: ExplorationPlan,
    delta: CreationDelta,
    verify_summary: Mapping[str, Any],
    seam_report: Mapping[str, Any],
    *,
    budget_used: int,
    coding_attempts: int,
) -> dict[str, Any]:
    """Synthesize Video Feedback + Build Feedback for the next round's Video Agent Station."""
    frontier_objs = [
        obj.get("instance_id") or obj.get("type_id")
        for obj in seam_report.get("frontier_objects") or []
        if obj.get("instance_id") or obj.get("type_id")
    ]
    inter = seam_report.get("interaction")
    return {
        "schema_version": "v2v.round_feedback.v1",
        "round_id": round_id,
        "video_feedback": {
            "goal": plan.goal,
            "motion_template": plan.motion_template,
            "anchor_policy": plan.anchor_policy,
            "reduce_rotation": plan.reduce_rotation,
            "latent_frames": plan.generation.get("latent_frames"),
            "rollouts_used": budget_used,
            "usable": delta.usable,
            "verdict": dict(delta.verdict),
            "ignored_artifacts": list(delta.ignored_artifacts),
        },
        "build_feedback": {
            "passed": bool(verify_summary.get("passed")),
            "coding_attempts": coding_attempts,
            "required_repair": coding_attempts > 1,
            "hard_gates": dict(verify_summary.get("hard_gates") or {}),
            "soft_signals": dict(verify_summary.get("soft_signals") or {}),
            "reused_receipts": dict(verify_summary.get("reused_receipts") or {}),
            "outbound_distance_m": (
                seam_report.get("starting_pose", {}).get("position"),
                seam_report.get("frontier", {}).get("position"),
            ),
            "frontier_landmarks": frontier_objs,
            "interaction_verified": {
                "id": inter.get("id"),
                "required_key": inter.get("required_key"),
                "passed": inter.get("passed"),
            }
            if isinstance(inter, Mapping)
            else None,
        },
    }
