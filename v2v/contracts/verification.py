"""Unified verification result and evidence contract (`v2v.verification.v1`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

from .base import ContractError, ContractModel

VERIFICATION_KINDS = ("replay", "controls", "look_fit", "grade_match", "seam")


@dataclass
class VerificationIssue:
    code: str
    message: str
    severity: str = "error"
    evidence: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerificationIssue:
        return cls(
            code=str(data["code"]),
            message=str(data["message"]),
            severity=str(data.get("severity") or "error"),
            evidence=str(data["evidence"]) if data.get("evidence") is not None else None,
        )


@dataclass
class VerificationResult(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.verification.v1"

    kind: str
    passed: bool
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    issues: list[VerificationIssue] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if self.kind not in VERIFICATION_KINDS:
            raise ContractError(f"VerificationResult.kind must be one of {VERIFICATION_KINDS}, got {self.kind!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerificationResult:
        cls.check_schema(data)
        return cls(
            kind=str(data["kind"]),
            passed=bool(data["passed"]),
            summary=str(data.get("summary") or ""),
            metrics=dict(data.get("metrics") or {}),
            artifacts={str(k): str(v) for k, v in (data.get("artifacts") or {}).items()},
            issues=[VerificationIssue.from_dict(item) for item in data.get("issues") or []],
            raw=dict(data.get("raw") or {}),
            schema_version=str(data["schema_version"]),
        )
