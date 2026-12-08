"""ProgramBench-style task packaging, isolated execution, and scoring.

The public task contains a starter project plus design/assets. Ground-truth
projects, executable checks, and recorded player trajectories are mounted only
inside the evaluator. Agent runs therefore cannot inspect hidden evidence when
the Docker execution mode is used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache, wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from bench_builder import agent_toolchain, recording_clip, reference_frames
from bench_builder.runtime_adapter import (
    AllocatedLoopbackPort,
    ImmutableContainerImage,
    InteractiveRuntimeOperation,
    NonRootContainerUser,
    RuntimeBuildPlan,
    RuntimeOperation,
    RuntimePreflight,
    novnc_token_file_payload,
    novnc_viewer_url,
    runtime_adapter_for_source,
    webgame_runtime_root,
)
from bench_builder.authoring_repository import (
    GitHubTaskWorkflowRecord,
    load_github_task_workflow,
    save_github_task_workflow,
)
from bench_builder.util.paths import same_location
from bench_builder.util.process import run_isolated


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = PROJECT_ROOT / "dataset" / "task"
RUN_ROOT = PROJECT_ROOT / "runs"
ACQUISITION_ROOT = RUN_ROOT / "acquisitions"
SETTINGS_ROOT = PROJECT_ROOT / ".gamedevbench"
AGENT_PROFILE_PATH = SETTINGS_ROOT / "agent_profiles.json"
BUILDER_PROFILE_PATH = SETTINGS_ROOT / "builder_profiles.json"
MANIFEST_NAME = "benchmark.json"
RESULT_NAME = "result.json"
SCHEMA_VERSION = 1
#: The recording-frame approval file gained ordered frame sequences in v2.
RECORDING_FRAME_APPROVAL_SCHEMA_VERSION = 2
CALIBRATION_POLICY_VERSION = 3
WEBGAME_TEMPORAL_GATE_SCHEMA = "program-bench.webgame-temporal-gate.v1"
WEBGAME_TRAJECTORY_QUALITY_POLICY = "temporal-motion.v1"
_AGENT_PROMPT_MAX_BYTES = 256 * 1024
if sys.platform == "darwin":
    _SHELL_AGENT_BACKEND = "macos_seatbelt_codex_v1"
    _SHELL_AGENT_ATTESTATION_SCHEMA = "program-bench.lite-agent-attestation.v2"
else:
    _SHELL_AGENT_BACKEND = "windows_shell_codex_v2"
    _SHELL_AGENT_ATTESTATION_SCHEMA = "program-bench.windows-shell-agent-attestation.v1"
_SHELL_PUBLIC_RELATIVE = "reference_screenshots"
_SHELL_TOOLCHAIN_RELATIVE = ".runtime/toolchain"
_SHELL_GAMEPLAY_RELATIVE = "GAMEPLAY.md"
#: The curator-owned tool area is bound by its own digests, so the candidate
#: tree digest deliberately ignores it.
_SHELL_DIGEST_EXCLUSIONS = (
    ".runtime",
    "reference_screenshots",
)
# The offline shell vends build and inspection packages beside the candidate.
# A source-root preview only needs Three.js in the browser; copying Playwright,
# Vite, pngjs, and their native bindings is both unnecessary and brittle on
# Windows because their deeply nested paths can exceed MAX_PATH.
_CANDIDATE_PREVIEW_THREE_PATHS = ("build", "examples/jsm")
AUTOMATIC_APPROVAL_POLICY_IDS = frozenset(
    {
        "github-repo-public-pack-auto-v1",
        "github-repo-public-pack-auto-v2",
        # v3 publishes an ordered play sequence plus a motion-selected design
        # still instead of the session's final screenshot, so what a v2 approval
        # attested to is not what a v3 approval attests to.
        "github-repo-public-pack-auto-v3",
        # v4 exposes the full GameGym-style screenshot/input reference bundle.
        "github-repo-public-pack-auto-v4",
        "github-repo-evaluator-auto-v1",
    }
)
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
IMMUTABLE_IMAGE = re.compile(
    r"(?:sha256:[a-f0-9]{64}|[A-Za-z0-9][A-Za-z0-9._./:-]*@sha256:[a-f0-9]{64})"
)


class ProgramBenchError(RuntimeError):
    """The benchmark definition or execution environment is unusable."""


class AcquisitionCancelled(ProgramBenchError):
    """The curator requested cancellation before package promotion."""


class AcquisitionPackageAccessError(ProgramBenchError):
    """The retained package exists but a temporary Windows ACL blocks access."""


_ACQUISITION_WORKERS: set[str] = set()
_ACQUISITION_LOCK = threading.RLock()


@dataclass(frozen=True)
class ProcessOutcome:
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    container_evidence: dict[str, Any] | None = None

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": list(self.command),
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "timed_out": self.timed_out,
            "container_evidence": self.container_evidence,
        }


@dataclass(frozen=True)
class AgentProfile:
    """A non-secret, administrator-provided coding-agent container profile."""

    profile_id: str
    display_name: str
    image: str
    argv: tuple[str, ...]
    enabled: bool
    runtime_engines: tuple[str, ...]


@dataclass(frozen=True)
class BuilderProfile:
    """Administrator-approved image for manifest-only resolution and offline builds."""

    profile_id: str
    display_name: str
    image: str
    enabled: bool
    runtime_engines: tuple[str, ...]
    allowed_registries: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeEnvironmentStatus:
    """Frontend-safe readiness summary for the accepted benchmark path."""

    docker_ready: bool
    browser_ready: bool
    builder_required: bool
    builder_profile: BuilderProfile | None
    evaluator_image: str | None
    agent_profile: AgentProfile | None
    blockers: tuple[str, ...]

    @property
    def configured(self) -> bool:
        return (
            (not self.builder_required or self.builder_profile is not None)
            and self.evaluator_image is not None
            and self.agent_profile is not None
        )


@dataclass(frozen=True)
class SandboxPolicy:
    network: str
    user: str
    cpus: float
    memory_mb: int
    pids_limit: int
    timeout_seconds: int
    read_only_root: bool
    tmpfs: tuple[str, ...]
    mounts: tuple[tuple[Path, str, bool], ...]
    secret_env_names: tuple[str, ...]
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProgramBenchTask:
    package_dir: Path
    manifest: dict[str, Any]
    development_inputs: Path | None = None

    @property
    def manifest_path(self) -> Path:
        return self.package_dir / MANIFEST_NAME

    @property
    def task_id(self) -> str:
        return str(self.manifest.get("task_id") or self.package_dir.name)

    @property
    def name(self) -> str:
        return str(self.manifest.get("name") or self.task_id)

    @property
    def engine(self) -> str:
        return str(self.manifest.get("engine") or "unknown")

    @property
    def instruction(self) -> str:
        return str(self.manifest.get("instruction") or "")

    @property
    def starter_dir(self) -> Path:
        return _inside(self.package_dir, self.manifest["inputs"]["starter"])

    @property
    def reference_dir(self) -> Path:
        return _inside(self.package_dir, self.manifest.get("ground_truth", {}).get("project") or "task_gt")

    @property
    def reference_runtime_dir(self) -> Path:
        runtime = self.manifest.get("ground_truth", {}).get("runtime")
        if isinstance(runtime, Mapping) and runtime.get("status") == "ready" and runtime.get("path"):
            return _inside(self.package_dir, str(runtime["path"]))
        return self.reference_dir

    @property
    def evaluator_dir(self) -> Path:
        relative = self.manifest.get("evaluator", {}).get("path", "evaluator")
        return _inside(self.package_dir, relative)

    @property
    def tests(self) -> tuple[dict[str, Any], ...]:
        value = self.manifest.get("evaluator", {}).get("tests", [])
        return tuple(dict(item) for item in value if isinstance(item, dict))

    @property
    def trajectories(self) -> tuple[dict[str, Any], ...]:
        value = self.manifest.get("evaluator", {}).get("trajectories", [])
        return tuple(dict(item) for item in value if isinstance(item, dict))

    @property
    def validation_errors(self) -> tuple[str, ...]:
        return validate_manifest(self.package_dir, self.manifest)


@dataclass(frozen=True)
class ReferenceRecordingSession:
    """One durable curator recording, including judge-compatible evidence."""

    session_id: str
    track_id: str
    status: str
    started_at: str
    stopped_at: str
    session_dir: Path
    video_path: Path
    trajectory_path: Path
    judge_trajectory_path: Path
    metadata_path: Path
    screenshot_path: Path
    trace_path: Path
    reference_build_id: str = ""
    reference_output_sha256: str = ""
    clip: recording_clip.RecordingClip | None = None
    clip_error: str = ""

    @property
    def playable(self) -> bool:
        return self.status == "complete" and self.effective_video_path.is_file()

    @property
    def effective_video_path(self) -> Path:
        return self.clip.video_path if self.clip is not None else self.video_path

    @property
    def effective_judge_trajectory_path(self) -> Path:
        return (
            self.clip.input_path
            if self.clip is not None
            else self.judge_trajectory_path
        )

    @property
    def effective_metadata_path(self) -> Path:
        return self.clip.metadata_path if self.clip is not None else self.metadata_path

    @property
    def effective_screenshot_path(self) -> Path:
        return (
            self.clip.screenshot_path
            if self.clip is not None
            else self.screenshot_path
        )


@dataclass(frozen=True)
class ReferenceBrowserSession:
    """Credential-free state for one isolated curator browser session."""

    session_id: str
    mode: str
    status: str
    track_id: str
    started_at: str
    stopped_at: str
    container_id: str
    network_id: str
    container_name: str
    network_name: str
    host_port: int
    session_dir: Path
    control_dir: Path
    reference_build_id: str
    reference_output_sha256: str
    error: str = ""

    @property
    def active(self) -> bool:
        return self.status in {"starting", "running", "stop_requested"}


@dataclass(frozen=True)
class ReferencePlaySession:
    """Unified, non-persisted view of an embedded WebGame play session."""

    session_id: str
    execution_mode: str
    viewer_kind: str
    status: str
    host_port: int
    viewer_url: str = field(repr=False)
    started_at: str = ""
    stopped_at: str = ""
    session_dir: Path | None = None
    reference_build_id: str = ""
    reference_output_sha256: str = ""
    error: str = ""
    subject: str = "reference"
    task_id: str = ""
    run_id: str = ""
    content_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.content_sha256 and self.reference_output_sha256:
            object.__setattr__(self, "content_sha256", self.reference_output_sha256)

    @property
    def active(self) -> bool:
        return self.status in {"starting", "running", "stop_requested"}

    @property
    def isolated(self) -> bool:
        return self.viewer_kind == "novnc"


@dataclass(frozen=True)
class AssetInventoryItem:
    """One curator-reviewable candidate asset from hidden ground truth."""

    source_path: str
    destination_path: str
    asset_type: str
    size_bytes: int
    sha256: str
    suggested: bool
    included: bool
    rights_status: str
    license: str
    attribution: str
    blocked_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "destination_path": self.destination_path,
            "asset_type": self.asset_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "suggested": self.suggested,
            "included": self.included,
            "rights_status": self.rights_status,
            "license": self.license,
            "attribution": self.attribution,
            "blocked_reason": self.blocked_reason,
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Return the candidate-visible row, which must not leak the source tree.

        ``source_path`` is the hidden reference layout; publishing it would hand
        the agent the original project's directory structure.
        """

        return {
            "destination_path": self.destination_path,
            "asset_type": self.asset_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "license": self.license,
            "attribution": self.attribution,
        }

@dataclass(frozen=True)
class PublicPackReview:
    """Curator-authored public-design proposal, saved before any copy occurs."""

    brief: str
    screenshots: tuple[str, ...]
    assets: tuple[AssetInventoryItem, ...]
    recording_frames: tuple[RecordingFrameApproval, ...] = ()
    recording_frame_sequences: tuple["RecordingFrameSequenceApproval", ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "brief": self.brief,
            "screenshots": list(self.screenshots),
            "assets": [item.to_dict() for item in self.assets],
            "recording_frames": [item.to_dict() for item in self.recording_frames],
            "recording_frame_sequences": [
                item.to_dict() for item in self.recording_frame_sequences
            ],
        }


@dataclass(frozen=True)
class RecordingFrameApproval:
    """Private rights and integrity evidence for one public recording frame."""

    session_id: str
    sha256: str
    size_bytes: int
    rights_status: str
    license: str
    attribution: str
    approved_at: str
    approval_kind: str = "curator"
    actor_type: str = "human"
    policy_id: str = ""
    policy_evidence_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "rights_status": self.rights_status,
            "license": self.license,
            "attribution": self.attribution,
            "approved_at": self.approved_at,
            "approval_kind": self.approval_kind,
            "actor_type": self.actor_type,
            "policy_id": self.policy_id,
            "policy_evidence_sha256": self.policy_evidence_sha256,
        }


@dataclass(frozen=True)
class RecordingFrameSequenceApproval:
    """Rights and ordered integrity evidence for one public frame sequence.

    ``RecordingFrameApproval`` models exactly one image per session and cannot
    carry an order, so a published sequence gets its own record whose identity is
    the ordered per-frame digest list plus ``sequence_sha256``.
    """

    session_id: str
    sequence_sha256: str
    frames: tuple[tuple[str, str], ...]
    interval_seconds: float
    width: int
    height: int
    total_bytes: int
    rights_status: str
    license: str
    attribution: str
    approved_at: str
    approval_kind: str = "curator"
    actor_type: str = "human"
    policy_id: str = ""
    policy_evidence_sha256: str = ""
    design_still_sha256: str = ""
    design_still_index: int = -1
    design_still_size_bytes: int = 0
    trajectory_sha256: str = ""
    trajectory_size_bytes: int = 0

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def design_still_name(self) -> str:
        return reference_frames.DESIGN_STILL_NAME if self.design_still_sha256 else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "sequence_sha256": self.sequence_sha256,
            "frames": [{"name": name, "sha256": digest} for name, digest in self.frames],
            "frame_count": self.frame_count,
            "interval_seconds": self.interval_seconds,
            "width": self.width,
            "height": self.height,
            "total_bytes": self.total_bytes,
            "design_still_sha256": self.design_still_sha256,
            "design_still_index": self.design_still_index,
            "design_still_size_bytes": self.design_still_size_bytes,
            "trajectory_sha256": self.trajectory_sha256,
            "trajectory_size_bytes": self.trajectory_size_bytes,
            "rights_status": self.rights_status,
            "license": self.license,
            "attribution": self.attribution,
            "approved_at": self.approved_at,
            "approval_kind": self.approval_kind,
            "actor_type": self.actor_type,
            "policy_id": self.policy_id,
            "policy_evidence_sha256": self.policy_evidence_sha256,
        }


@dataclass(frozen=True)
class CalibrationReport:
    path: Path
    status: str
    repetitions: int
    seed: int
    minimum_reference_score: float
    minimum_score_gap: float
    reference_runs: tuple[dict[str, Any], ...]
    starter_run: dict[str, Any] | None
    artifacts: dict[str, Any]


@dataclass(frozen=True)
class ReferenceBuildRecord:
    path: Path
    build_id: str
    status: str
    runtime_dir: Path
    source_sha256: str
    output_sha256: str
    profile_id: str | None
    image: str | None


_PUBLIC_ASSET_TYPES = {
    ".png": "texture",
    ".jpg": "texture",
    ".jpeg": "texture",
    ".webp": "texture",
    ".avif": "texture",
    ".svg": "texture",
    ".hdr": "texture",
    ".exr": "texture",
    ".ktx2": "texture",
    ".basis": "texture",
    ".dds": "texture",
    ".tga": "texture",
    ".mp3": "audio",
    ".wav": "audio",
    ".ogg": "audio",
    ".flac": "audio",
    ".m4a": "audio",
    ".aac": "audio",
    ".opus": "audio",
    ".glb": "model",
    ".gltf": "model",
    ".obj": "model",
    ".fbx": "model",
    ".bin": "model",
    ".ttf": "font",
    ".otf": "font",
    ".woff": "font",
    ".woff2": "font",
}
# ``.bin`` only names a payload; it is eligible when a sibling ``.gltf`` claims it
# and inert otherwise, so eligibility is decided per file rather than per suffix.
_SIBLING_QUALIFIED_ASSET_SUFFIXES = {".bin": (".gltf",)}
_BLOCKED_PUBLIC_PARTS = {
    ".git",
    ".godot",
    ".import",
    "evaluator",
    "import",
    "node_modules",
    "private",
    "reference",
    "task_gt",
    "tracks",
}
_BLOCKED_PUBLIC_SUFFIXES = {
    ".cs",
    ".gd",
    ".js",
    ".json",
    ".py",
    ".sh",
    ".ts",
    ".tscn",
    ".unity",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_revision(path: Path) -> tuple[str, int, int, int, int, int]:
    """Return the identity and metadata that invalidate a cached file digest."""

    try:
        if path.is_symlink():
            raise ProgramBenchError("cannot hash symlinked recording evidence")
        resolved = path.resolve(strict=True)
        if not resolved.is_file() or resolved.is_symlink():
            raise ProgramBenchError("recording evidence is not a regular file")
        details = resolved.stat()
    except OSError as exc:
        raise ProgramBenchError("recording evidence is unavailable") from exc
    return (
        str(resolved),
        details.st_dev,
        details.st_ino,
        details.st_size,
        details.st_mtime_ns,
        details.st_ctime_ns,
    )


@lru_cache(maxsize=512)
def _sha256_file_revision_cached(
    resolved_path: str,
    st_dev: int,
    st_ino: int,
    st_size: int,
    st_mtime_ns: int,
    st_ctime_ns: int,
) -> str:
    """Hash one exact file revision and reject changes that race the read."""

    path = Path(resolved_path)
    expected = (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)

    def current_revision() -> tuple[int, int, int, int, int]:
        if path.is_symlink() or not path.is_file():
            raise ProgramBenchError("recording evidence changed while hashing")
        details = path.stat()
        return (
            details.st_dev,
            details.st_ino,
            details.st_size,
            details.st_mtime_ns,
            details.st_ctime_ns,
        )

    try:
        if current_revision() != expected:
            raise ProgramBenchError("recording evidence changed while hashing")
        digest = _sha256_file(path)
        if current_revision() != expected:
            raise ProgramBenchError("recording evidence changed while hashing")
    except OSError as exc:
        raise ProgramBenchError("recording evidence changed while hashing") from exc
    return digest


def _sha256_stable_file(path: Path) -> str:
    """Reuse a digest only while the file's immutable revision key still matches."""

    return _sha256_file_revision_cached(*_file_revision(path))


def _has_sibling_suffix(source: Path, suffixes: Sequence[str]) -> bool:
    lowered = {suffix.casefold() for suffix in suffixes}
    try:
        siblings = list(source.parent.iterdir())
    except OSError:
        return False
    return any(
        sibling.is_file()
        and not sibling.is_symlink()
        and sibling.suffix.casefold() in lowered
        for sibling in siblings
    )


def _asset_inventory_item(reference_root: Path, source: Path) -> AssetInventoryItem:
    relative = source.relative_to(reference_root).as_posix()
    relative_parts = Path(relative).parts
    lowered_parts = {part.casefold() for part in relative_parts}
    suffix = source.suffix.casefold()
    blocked_reason: str | None = None
    asset_type = _PUBLIC_ASSET_TYPES.get(suffix, "unknown")
    if source.is_symlink():
        blocked_reason = "symlinked content is never candidate-visible"
    elif lowered_parts & _BLOCKED_PUBLIC_PARTS:
        blocked_reason = "private, generated, cache, or evaluator path"
    elif suffix in _BLOCKED_PUBLIC_SUFFIXES:
        blocked_reason = "source code or solution-bearing resource"
    elif asset_type == "unknown":
        blocked_reason = "not an eligible data asset"
    elif suffix in _SIBLING_QUALIFIED_ASSET_SUFFIXES and not _has_sibling_suffix(
        source, _SIBLING_QUALIFIED_ASSET_SUFFIXES[suffix]
    ):
        required = " or ".join(_SIBLING_QUALIFIED_ASSET_SUFFIXES[suffix])
        blocked_reason = f"{suffix} payload without a sibling {required} descriptor"
    public_parts = relative_parts
    if tuple(part.casefold() for part in public_parts[:2]) == ("public", "assets"):
        public_parts = public_parts[2:]
    elif public_parts and public_parts[0].casefold() in {"public", "assets"}:
        public_parts = public_parts[1:]
    destination = (Path("public/assets") / Path(*public_parts)).as_posix()
    return AssetInventoryItem(
        source_path=relative,
        destination_path=destination,
        asset_type=asset_type,
        size_bytes=source.stat().st_size,
        sha256=_sha256_file(source),
        suggested=blocked_reason is None,
        included=False,
        rights_status="unknown",
        license="",
        attribution="",
        blocked_reason=blocked_reason,
    )


def build_asset_inventory(task: ProgramBenchTask) -> tuple[AssetInventoryItem, ...]:
    """Classify hidden-reference files without creating or copying public inputs."""

    reference_root = task.reference_dir
    if not reference_root.is_dir():
        raise ProgramBenchError("hidden reference project does not exist")
    return tuple(
        _asset_inventory_item(reference_root, source)
        for source in sorted(reference_root.rglob("*"), key=lambda item: item.as_posix())
        if source.is_file() or source.is_symlink()
    )


def _review_rights_errors(review: PublicPackReview) -> tuple[str, ...]:
    errors: list[str] = []
    for item in review.assets:
        if not item.included:
            continue
        if item.blocked_reason:
            errors.append(f"{item.destination_path}: {item.blocked_reason}")
    for frame in review.recording_frames:
        label = f"recording frame {frame.sha256[:12]}"
        if frame.rights_status != "approved":
            errors.append(f"{label}: explicit approved rights evidence is required")
        if not frame.license.strip():
            errors.append(f"{label}: license is required")
        if not frame.attribution.strip():
            errors.append(f"{label}: attribution is required")
    for sequence in review.recording_frame_sequences:
        label = f"recording frame sequence {sequence.sequence_sha256[:12]}"
        if sequence.rights_status != "approved":
            errors.append(f"{label}: explicit approved rights evidence is required")
        if not sequence.license.strip():
            errors.append(f"{label}: license is required")
        if not sequence.attribution.strip():
            errors.append(f"{label}: attribution is required")
        if not sequence.frames:
            errors.append(f"{label}: at least one ordered frame is required")
    return tuple(errors)


def _public_pack_review_provenance(review: PublicPackReview) -> dict[str, str]:
    records: tuple[RecordingFrameApproval | RecordingFrameSequenceApproval, ...] = (
        *review.recording_frames,
        *review.recording_frame_sequences,
    )
    if not records:
        return _approval_provenance(
            {"approval_kind": "curator", "actor_type": "human"}
        )
    first = records[0]
    expected = (
        first.approval_kind,
        first.actor_type,
        first.policy_id,
        first.policy_evidence_sha256,
    )
    if any(
        (
            item.approval_kind,
            item.actor_type,
            item.policy_id,
            item.policy_evidence_sha256,
        )
        != expected
        for item in records
    ):
        raise ProgramBenchError(
            "public-pack recording frames must share one approval provenance"
        )
    # The automatic policy renders its own frames and may publish repository
    # assets whose licence it verified, but it never republishes an arbitrary
    # curator-chosen image out of the hidden reference tree.
    if first.approval_kind == "policy" and review.screenshots:
        raise ProgramBenchError(
            "automatic public-pack policy permits only its governed rendered frames and licensed assets"
        )
    return _approval_provenance(
        {
            "approval_kind": first.approval_kind,
            "actor_type": first.actor_type,
            "policy_id": first.policy_id,
            "policy_evidence_sha256": first.policy_evidence_sha256,
        }
    )


def _save_public_pack_workflow(
    task: ProgramBenchTask, review: PublicPackReview, *, status: str
) -> None:
    workflow_path = task.package_dir / "workflow.json"
    workflow = load_github_task_workflow(workflow_path)
    if workflow.steps.get("download_fingerprint") != "passed":
        raise ProgramBenchError("public-pack review requires a completed repository download")
    steps = dict(workflow.steps)
    steps["public_pack"] = status
    approvals = dict(workflow.approvals)
    provenance = _public_pack_review_provenance(review)
    approvals["public_pack"] = {
        "status": status,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "review": review.to_dict(),
        **provenance,
    }
    save_github_task_workflow(
        workflow_path,
        replace(workflow, steps=steps, approvals=approvals),
    )


def save_public_pack_review(task: ProgramBenchTask, review: PublicPackReview) -> None:
    """Persist a proposed pack; only ineligible selections are blocking."""

    rights_errors = _review_rights_errors(review)
    review_digest = hashlib.sha256(
        json.dumps(review.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    _save_public_pack_workflow(
        task,
        review,
        status="blocked" if rights_errors else "needs_review",
    )
    manifest = json.loads(json.dumps(task.manifest))
    public_pack = manifest.get("public_pack")
    if isinstance(public_pack, dict) and public_pack.get("review_digest") != review_digest:
        public_pack["approval_status"] = "needs_review"
        public_pack["pending_review_digest"] = review_digest
        manifest["public_pack"] = public_pack
        manifest.pop("calibration", None)
        manifest.pop("finalization", None)
        manifest["agent_ready"] = False
        _write_json(task.manifest_path, manifest)
    if rights_errors:
        raise ProgramBenchError("public-pack selection is blocked: " + "; ".join(rights_errors))


def _approval_provenance(
    value: Mapping[str, Any], *, legacy_curator: bool = False
) -> dict[str, str]:
    approval_kind = str(
        value.get("approval_kind") or ("curator" if legacy_curator else "")
    )
    actor_type = str(value.get("actor_type") or ("human" if legacy_curator else ""))
    policy_id = str(value.get("policy_id") or "")
    policy_evidence_sha256 = str(value.get("policy_evidence_sha256") or "").casefold()
    if approval_kind == "curator" and actor_type == "human":
        if policy_id or policy_evidence_sha256:
            raise ProgramBenchError("curator approval cannot claim automatic policy evidence")
    elif approval_kind == "policy" and actor_type == "policy_engine":
        if policy_id not in AUTOMATIC_APPROVAL_POLICY_IDS:
            raise ProgramBenchError("automatic approval policy is not allowlisted")
        if not re.fullmatch(r"[a-f0-9]{64}", policy_evidence_sha256):
            raise ProgramBenchError("automatic approval policy evidence digest is invalid")
    else:
        raise ProgramBenchError("approval provenance is invalid")
    return {
        "approval_kind": approval_kind,
        "actor_type": actor_type,
        "policy_id": policy_id,
        "policy_evidence_sha256": policy_evidence_sha256,
    }


def _recording_frame_approval_from_dict(value: Mapping[str, Any]) -> RecordingFrameApproval:
    session_id = _safe_id(str(value.get("session_id") or ""), "recording session id")
    sha256 = str(value.get("sha256") or "").casefold()
    if not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ProgramBenchError("recording frame approval has an invalid sha256")
    try:
        size_bytes = int(value.get("size_bytes"))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("recording frame approval has an invalid size") from exc
    if size_bytes < 1:
        raise ProgramBenchError("recording frame approval has an invalid size")
    provenance = _approval_provenance(value, legacy_curator=True)
    return RecordingFrameApproval(
        session_id=session_id,
        sha256=sha256,
        size_bytes=size_bytes,
        rights_status=str(value.get("rights_status") or "unknown"),
        license=str(value.get("license") or ""),
        attribution=str(value.get("attribution") or ""),
        approved_at=str(value.get("approved_at") or ""),
        **provenance,
    )


def _design_still_identity(
    approval: RecordingFrameSequenceApproval,
) -> reference_frames.DesignStill | None:
    """Rebuild only the still fields ``sequence_sha256`` binds, for re-derivation."""

    if not approval.design_still_sha256:
        return None
    return reference_frames.DesignStill(
        index=approval.design_still_index,
        name=approval.design_still_name,
        timestamp_seconds=0.0,
        sha256=approval.design_still_sha256,
        size_bytes=approval.design_still_size_bytes,
        width=approval.width,
        height=approval.height,
        motion=0.0,
        held_keys=(),
    )


def _recording_frame_sequence_approval_from_dict(
    value: Mapping[str, Any],
) -> RecordingFrameSequenceApproval:
    session_id = _safe_id(str(value.get("session_id") or ""), "recording session id")
    sequence_sha256 = str(value.get("sequence_sha256") or "").casefold()
    if not re.fullmatch(r"[a-f0-9]{64}", sequence_sha256):
        raise ProgramBenchError("recording frame sequence approval has an invalid digest")
    raw_frames = value.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ProgramBenchError("recording frame sequence approval has no frames")
    frames: list[tuple[str, str]] = []
    for index, item in enumerate(raw_frames):
        if not isinstance(item, Mapping):
            raise ProgramBenchError("recording frame sequence approval is malformed")
        name = str(item.get("name") or "")
        digest = str(item.get("sha256") or "").casefold()
        if name != f"frame-{index:04d}.png" or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ProgramBenchError("recording frame sequence approval is malformed")
        frames.append((name, digest))
    try:
        interval_seconds = float(value.get("interval_seconds"))
        width = int(value.get("width"))
        height = int(value.get("height"))
        total_bytes = int(value.get("total_bytes"))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("recording frame sequence approval has invalid geometry") from exc
    if interval_seconds <= 0 or width < 64 or height < 64 or total_bytes < 1:
        raise ProgramBenchError("recording frame sequence approval has invalid geometry")
    still_sha256 = str(value.get("design_still_sha256") or "").casefold()
    if still_sha256 and not re.fullmatch(r"[a-f0-9]{64}", still_sha256):
        raise ProgramBenchError("recording frame sequence approval has an invalid still digest")
    try:
        still_index = int(value.get("design_still_index", -1))
        still_size_bytes = int(value.get("design_still_size_bytes", 0))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("recording frame sequence approval has an invalid still") from exc
    if still_sha256:
        if not 0 <= still_index < len(frames) or still_size_bytes < 1:
            raise ProgramBenchError("recording frame sequence approval has an invalid still")
    elif still_index != -1 or still_size_bytes:
        raise ProgramBenchError("recording frame sequence approval has an invalid still")
    trajectory_sha256 = str(value.get("trajectory_sha256") or "").casefold()
    try:
        trajectory_size_bytes = int(value.get("trajectory_size_bytes", 0))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("recording frame sequence approval has an invalid input log") from exc
    if trajectory_sha256:
        if not re.fullmatch(r"[a-f0-9]{64}", trajectory_sha256) or trajectory_size_bytes < 1:
            raise ProgramBenchError("recording frame sequence approval has an invalid input log")
    elif trajectory_size_bytes:
        raise ProgramBenchError("recording frame sequence approval has an invalid input log")
    approval = RecordingFrameSequenceApproval(
        session_id=session_id,
        sequence_sha256=sequence_sha256,
        frames=tuple(frames),
        interval_seconds=interval_seconds,
        width=width,
        height=height,
        total_bytes=total_bytes,
        design_still_sha256=still_sha256,
        design_still_index=still_index if still_sha256 else -1,
        design_still_size_bytes=still_size_bytes if still_sha256 else 0,
        trajectory_sha256=trajectory_sha256,
        trajectory_size_bytes=trajectory_size_bytes,
        rights_status=str(value.get("rights_status") or "unknown"),
        license=str(value.get("license") or ""),
        attribution=str(value.get("attribution") or ""),
        approved_at=str(value.get("approved_at") or ""),
        **_approval_provenance(value, legacy_curator=True),
    )
    expected = reference_frames.sequence_sha256(
        session_id,
        [
            reference_frames.ReferenceFrame(
                index=index,
                name=name,
                timestamp_seconds=0.0,
                sha256=digest,
                size_bytes=1,
                held_keys=(),
            )
            for index, (name, digest) in enumerate(frames)
        ],
        _design_still_identity(approval),
    )
    if expected != sequence_sha256:
        raise ProgramBenchError(
            "recording frame sequence digest does not bind its ordered frames"
        )
    return approval


def load_public_pack_review(task: ProgramBenchTask) -> PublicPackReview | None:
    """Load the latest private curator review, including legacy review records."""

    workflow_path = task.package_dir / "workflow.json"
    if not workflow_path.is_file():
        return None
    workflow = load_github_task_workflow(workflow_path)
    approval = workflow.approvals.get("public_pack")
    raw = approval.get("review") if isinstance(approval, Mapping) else None
    if not isinstance(raw, Mapping):
        return None
    raw_assets = raw.get("assets", [])
    raw_frames = raw.get("recording_frames", [])
    raw_sequences = raw.get("recording_frame_sequences", [])
    controls = raw.get("controls", [])
    observable_states = raw.get("observable_states", [])
    screenshots = raw.get("screenshots", [])
    if (
        not isinstance(raw_assets, list)
        or not all(isinstance(item, Mapping) for item in raw_assets)
        or not isinstance(raw_frames, list)
        or not all(isinstance(item, Mapping) for item in raw_frames)
        or not isinstance(raw_sequences, list)
        or not all(isinstance(item, Mapping) for item in raw_sequences)
        or not isinstance(controls, list)
        or not isinstance(observable_states, list)
        or not isinstance(screenshots, list)
    ):
        raise ProgramBenchError("saved public-pack review is malformed")
    try:
        assets = tuple(
            AssetInventoryItem(
                source_path=str(item.get("source_path") or ""),
                destination_path=str(item.get("destination_path") or ""),
                asset_type=str(item.get("asset_type") or "unknown"),
                size_bytes=int(item.get("size_bytes")),
                sha256=str(item.get("sha256") or ""),
                suggested=bool(item.get("suggested")),
                included=bool(item.get("included")),
                rights_status=str(item.get("rights_status") or "unknown"),
                license=str(item.get("license") or ""),
                attribution=str(item.get("attribution") or ""),
                blocked_reason=(
                    str(item.get("blocked_reason")) if item.get("blocked_reason") else None
                ),
            )
            for item in raw_assets
        )
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("saved public-pack asset review is malformed") from exc
    frames = tuple(
        _recording_frame_approval_from_dict(item)
        for item in raw_frames
    )
    sequences = tuple(
        _recording_frame_sequence_approval_from_dict(item) for item in raw_sequences
    )
    brief = str(raw.get("brief") or "").strip()
    legacy_controls = tuple(str(item).strip() for item in controls if str(item).strip())
    legacy_states = tuple(
        str(item).strip() for item in observable_states if str(item).strip()
    )
    if legacy_controls:
        brief += ("\n\n" if brief else "") + "## Controls\n" + "\n".join(
            f"- {item}" for item in legacy_controls
        )
    if legacy_states:
        brief += ("\n\n" if brief else "") + "## Target observable states\n" + "\n".join(
            f"- {item}" for item in legacy_states
        )
    return PublicPackReview(
        brief=brief,
        screenshots=tuple(
            str(item) for item in screenshots if str(item).strip()
        ),
        assets=assets,
        recording_frames=frames,
        recording_frame_sequences=sequences,
    )


def remove_public_recording_frame(
    task: ProgramBenchTask, session_id: str
) -> ProgramBenchTask:
    """Revoke one public-frame choice while retaining the private recording itself."""

    identifier = _safe_id(session_id, "recording session id")
    review = load_public_pack_review(task)
    if review is None or not any(
        frame.session_id == identifier for frame in review.recording_frames
    ):
        raise ProgramBenchError(f"public recording frame does not exist: {identifier}")
    updated_review = replace(
        review,
        recording_frames=tuple(
            frame
            for frame in review.recording_frames
            if frame.session_id != identifier
        ),
    )
    save_public_pack_review(task, updated_review)
    manifest = json.loads(task.manifest_path.read_text(encoding="utf-8"))
    public_pack = manifest.get("public_pack")
    if isinstance(public_pack, dict):
        public_pack["approval_status"] = "needs_review"
        public_pack.pop("approved_digest", None)
        public_pack.pop("approved_at", None)
        manifest["public_pack"] = public_pack
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def _validated_public_destination(task: ProgramBenchTask, destination_path: str) -> Path:
    try:
        destination = _inside(task.package_dir, destination_path)
    except ValueError as exc:
        raise ValueError("public asset destination must be a safe relative path") from exc
    public_assets = _inside(task.package_dir, "public/assets")
    if not destination.is_relative_to(public_assets) or destination == public_assets:
        raise ValueError("public asset destinations must be relative paths under public/assets")
    return destination


def _validated_review_sources(
    task: ProgramBenchTask, review: PublicPackReview
) -> tuple[tuple[AssetInventoryItem, Path], ...]:
    rights_errors = _review_rights_errors(review)
    if rights_errors:
        raise ProgramBenchError("public-pack selection is blocked: " + "; ".join(rights_errors))
    destinations: set[Path] = set()
    sources: list[tuple[AssetInventoryItem, Path]] = []
    for item in review.assets:
        if not item.included:
            continue
        source = _inside(task.reference_dir, item.source_path)
        inspected = _asset_inventory_item(task.reference_dir, source)
        destination = _validated_public_destination(task, item.destination_path)
        if destination in destinations:
            raise ValueError(f"public asset destination collides: {item.destination_path}")
        if inspected.blocked_reason:
            raise ProgramBenchError(f"public asset is ineligible: {item.source_path}")
        if inspected.sha256 != item.sha256 or inspected.size_bytes != item.size_bytes:
            raise ProgramBenchError(f"reviewed asset hash changed: {item.source_path}")
        destinations.add(destination)
        sources.append((item, source))
    return tuple(sources)


def _validated_recording_frame_sources(
    task: ProgramBenchTask,
    review: PublicPackReview,
    *,
    root: Path,
) -> tuple[tuple[RecordingFrameApproval, Path], ...]:
    durable_approvals = {
        approval.session_id: approval
        for approval in load_recording_frame_approvals(task)
    }
    sessions = {
        session.session_id: session
        for session in discover_reference_recordings(task, root=root)
    }
    sources: list[tuple[RecordingFrameApproval, Path]] = []
    for approval in review.recording_frames:
        if durable_approvals.get(approval.session_id) != approval:
            raise ProgramBenchError("recording frame does not match its durable rights approval")
        session = sessions.get(approval.session_id)
        if session is None or session.status != "complete":
            raise ProgramBenchError("only a completed reference recording can provide a public frame")
        if session.clip_error:
            raise ProgramBenchError(f"active recording clip is invalid: {session.clip_error}")
        _require_recording_matches_current_reference(task, session)
        _require_reference_browser_attestation(task, session)
        _reject_links(session.session_dir, label="public recording frame evidence")
        source = session.effective_screenshot_path
        if not source.is_file():
            raise ProgramBenchError("approved recording frame is missing recording.png")
        current_size = source.stat().st_size
        current_sha256 = _sha256_file(source)
        if current_size != approval.size_bytes or current_sha256 != approval.sha256:
            raise ProgramBenchError("approved recording frame hash changed")
        sources.append((approval, source))
    return tuple(sources)


def _validated_recording_frame_sequence_sources(
    task: ProgramBenchTask,
    review: PublicPackReview,
    *,
    root: Path,
) -> tuple[tuple[RecordingFrameSequenceApproval, Path], ...]:
    """Re-verify every ordered frame against its durable approval before copying."""

    durable = {
        approval.session_id: approval
        for approval in load_recording_frame_sequence_approvals(task)
    }
    sessions = {
        session.session_id: session
        for session in discover_reference_recordings(task, root=root)
    }
    sources: list[tuple[RecordingFrameSequenceApproval, Path]] = []
    for approval in review.recording_frame_sequences:
        if durable.get(approval.session_id) != approval:
            raise ProgramBenchError(
                "recording frame sequence does not match its durable rights approval"
            )
        session = sessions.get(approval.session_id)
        if session is None or session.status != "complete":
            raise ProgramBenchError(
                "only a completed reference recording can provide a public frame sequence"
            )
        if session.clip_error:
            raise ProgramBenchError(f"active recording clip is invalid: {session.clip_error}")
        _require_recording_matches_current_reference(task, session)
        _require_reference_browser_attestation(task, session)
        export_dir = _frame_sequence_export_dir(root, task, approval.session_id)
        _reject_links(export_dir, label="public frame sequence evidence")
        exported = reference_frames.load_frame_manifest(export_dir)
        if exported is None or exported.sequence_sha256 != approval.sequence_sha256:
            raise ProgramBenchError("exported public frame sequence changed after approval")
        still = exported.design_still
        if (still.sha256 if still is not None else "") != approval.design_still_sha256:
            raise ProgramBenchError("exported public design still changed after approval")
        if approval.trajectory_sha256 and (
            not session.effective_judge_trajectory_path.is_file()
            or session.effective_judge_trajectory_path.stat().st_size
            != approval.trajectory_size_bytes
            or _sha256_file(session.effective_judge_trajectory_path)
            != approval.trajectory_sha256
        ):
            raise ProgramBenchError("recorded public input log changed after approval")
        sources.append((approval, export_dir))
    return tuple(sources)


_PUBLIC_LEAKAGE_PATH_PATTERN = re.compile(
    r"(?:^|[/_.-])(?:evaluator|expected_value|gold_patch|ground_truth|private|secret|solution|task_gt)(?=$|[/_.-])",
    re.IGNORECASE,
)
_PUBLIC_LEAKAGE_JSON_KEYS = {
    "evaluator",
    "expected_value",
    "gold_patch",
    "ground_truth",
    "private",
    "secret",
    "solution",
    "task_gt",
    "track_path",
    "trajectory_path",
}
_PUBLIC_LEAKAGE_VALUE_PATTERN = re.compile(
    r"(?:^|[/\\])(?:evaluator|task_gt|tracks?)(?:[/\\]|$)|"
    r"\b(?:expected_value|gold_patch|ground_truth|task_gt)\b",
    re.IGNORECASE,
)


def _public_json_contains_hidden_reference(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().casefold().replace("-", "_").replace(" ", "_")
            if normalized in _PUBLIC_LEAKAGE_JSON_KEYS:
                return True
            if _public_json_contains_hidden_reference(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_public_json_contains_hidden_reference(item) for item in value)
    return isinstance(value, str) and bool(_PUBLIC_LEAKAGE_VALUE_PATTERN.search(value))


def _public_file_contains_hidden_reference(path: Path) -> bool:
    """Inspect structured public metadata without substring-scanning binary assets."""

    if path.suffix.casefold() != ".json":
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProgramBenchError(f"public JSON is invalid: {path.name}") from exc
    return _public_json_contains_hidden_reference(payload)


def scan_public_partition(task: ProgramBenchTask) -> dict[str, Any]:
    """Fail closed if candidate-visible public files resemble hidden evidence."""

    public_root = _inside(task.package_dir, "public")
    if not public_root.is_dir():
        raise ProgramBenchError("public pack does not exist")
    scanned: list[dict[str, Any]] = []
    for path in sorted(public_root.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file() or path.is_symlink():
            if path.is_symlink():
                raise ProgramBenchError(f"public pack contains a symlink: {path.name}")
            continue
        relative = path.relative_to(task.package_dir).as_posix()
        if _PUBLIC_LEAKAGE_PATH_PATTERN.search(relative):
            raise ProgramBenchError(f"public pack leakage path: {relative}")
        if path.suffix.casefold() in _BLOCKED_PUBLIC_SUFFIXES and path.name not in {
            "asset-manifest.json",
            "design.json",
            "reference-manifest.json",
        }:
            raise ProgramBenchError(f"public pack contains source or solution content: {relative}")
        if _public_file_contains_hidden_reference(path):
            raise ProgramBenchError(f"public pack leakage content: {relative}")
        scanned.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    digest = hashlib.sha256(
        json.dumps(scanned, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {"status": "passed", "files": scanned, "sha256": digest}


#: Windows briefly reports a sharing violation on a freshly written asset tree
#: while an antivirus or the search indexer still holds a handle on it.
_PUBLIC_PACK_MOVE_ATTEMPTS = 3
_PUBLIC_PACK_MOVE_BACKOFF_SECONDS = 0.25


def _promote_public_directory(source: Path, destination: Path) -> None:
    """Move a governed public directory, retrying transient Windows share locks.

    The move is the last step of an approved review and is idempotent, so a short
    backoff is safer than aborting the approval; a lock that outlives the backoff
    still propagates and the caller restores the previous pack.
    """

    for attempt in range(_PUBLIC_PACK_MOVE_ATTEMPTS):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == _PUBLIC_PACK_MOVE_ATTEMPTS - 1:
                raise
            time.sleep(_PUBLIC_PACK_MOVE_BACKOFF_SECONDS * (attempt + 1))


def materialize_public_pack(
    task: ProgramBenchTask,
    review: PublicPackReview,
    *,
    recording_root: Path = RUN_ROOT,
) -> ProgramBenchTask:
    """Atomically promote a reviewed design/assets partition after a leakage scan."""

    included_assets = tuple(item for item in review.assets if item.included)
    if not (
        review.screenshots
        or review.recording_frames
        or review.recording_frame_sequences
        or included_assets
    ):
        raise ProgramBenchError(
            "public pack requires at least one selected asset or recording reference"
        )
    sources = _validated_review_sources(task, review)
    frame_sources = _validated_recording_frame_sources(
        task, review, root=recording_root
    )
    sequence_sources = _validated_recording_frame_sequence_sources(
        task, review, root=recording_root
    )
    package = task.package_dir
    staging_root = Path(tempfile.mkdtemp(prefix=".public-pack-", dir=package))
    staging_public = staging_root / "public"
    public_root = package / "public"
    backup_root = package / ".public-pack-backup"
    promoted = False
    try:
        screenshots_root = staging_public / "screenshots"
        manifest_assets: list[dict[str, Any]] = []
        for item, source in sources:
            destination = _validated_public_destination(task, item.destination_path)
            staged_destination = staging_public / destination.relative_to(public_root)
            staged_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, staged_destination)
            if _sha256_file(staged_destination) != item.sha256:
                raise ProgramBenchError(f"copied asset hash mismatch: {item.source_path}")
            manifest_assets.append(item.to_public_dict())
        screenshot_paths: list[str] = []
        screenshot_destinations: dict[str, str] = {}
        # The selected still leads the screenshot list because it is the frame
        # chosen for showing play rather than a menu.
        for ordinal, (approval, export_dir) in enumerate(sequence_sources):
            if not approval.design_still_sha256:
                continue
            name = (
                reference_frames.DESIGN_STILL_NAME
                if len(sequence_sources) == 1
                else f"design-still-{ordinal:02d}.png"
            )
            public_path = f"public/screenshots/{name}"
            destination = screenshots_root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(export_dir / reference_frames.DESIGN_STILL_NAME, destination)
            if _sha256_file(destination) != approval.design_still_sha256:
                raise ProgramBenchError("copied public design still hash mismatch")
            screenshot_destinations[public_path] = approval.design_still_sha256
            screenshot_paths.append(public_path)
        for screenshot in review.screenshots:
            source = _inside(task.reference_dir, screenshot)
            inspected = _asset_inventory_item(task.reference_dir, source)
            if inspected.asset_type != "texture" or inspected.blocked_reason:
                raise ProgramBenchError(f"screenshot must be an eligible image: {screenshot}")
            destination = screenshots_root / source.relative_to(task.reference_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied_sha256 = _sha256_file(destination)
            if copied_sha256 != inspected.sha256:
                raise ProgramBenchError(f"copied screenshot hash mismatch: {screenshot}")
            public_path = "public/screenshots/" + source.relative_to(task.reference_dir).as_posix()
            previous = screenshot_destinations.get(public_path)
            if previous is not None and previous != copied_sha256:
                raise ProgramBenchError(f"public screenshot destination collides: {public_path}")
            screenshot_destinations[public_path] = copied_sha256
            if public_path not in screenshot_paths:
                screenshot_paths.append(public_path)
        for approval, source in frame_sources:
            public_path = f"public/screenshots/frame-{approval.sha256}.png"
            destination = staging_public / public_path.removeprefix("public/")
            previous = screenshot_destinations.get(public_path)
            if previous is not None and previous != approval.sha256:
                raise ProgramBenchError(f"public screenshot destination collides: {public_path}")
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            if _sha256_file(destination) != approval.sha256:
                raise ProgramBenchError("copied recording frame hash mismatch")
            screenshot_destinations[public_path] = approval.sha256
            if public_path not in screenshot_paths:
                screenshot_paths.append(public_path)
        # Publish the recording in the same shape GameGym agents consume: one
        # reference root, a full trajectory, timestamped screenshots, and clipped
        # input logs beside each footage bucket.
        frame_paths: list[str] = []
        reference_manifest: dict[str, Any] = {
            "schema": "program-bench.public-reference.v1",
            "sequences": [],
        }
        recording_sessions = {
            session.session_id: session
            for session in discover_reference_recordings(task, root=recording_root)
        }
        for ordinal, (approval, export_dir) in enumerate(sequence_sources):
            exported = reference_frames.load_frame_manifest(export_dir)
            session = recording_sessions.get(approval.session_id)
            if exported is None or session is None:
                raise ProgramBenchError("approved public recording reference is unavailable")
            prefix = "" if len(sequence_sources) == 1 else f"sequence-{ordinal:02d}/"
            sequence_root = staging_public / "reference" / prefix
            input_public_path = f"public/reference/{prefix}trajectory.jsonl"
            input_destination = sequence_root / "trajectory.jsonl"
            input_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(session.effective_judge_trajectory_path, input_destination)
            if approval.trajectory_sha256 and (
                _sha256_file(input_destination) != approval.trajectory_sha256
            ):
                raise ProgramBenchError("copied public input log hash mismatch")
            events = reference_frames.load_input_events(
                session.effective_judge_trajectory_path
            )
            bucket_events: dict[int, list[dict[str, Any]]] = {}
            sequence_frames: list[dict[str, Any]] = []
            for frame in exported.frames:
                bucket_index = max(0, int(frame.timestamp_seconds // 60.0))
                bucket_prefix = (
                    f"public/reference/{prefix}playtest_footage/"
                    f"bucket_{bucket_index:04d}"
                )
                public_path = f"{bucket_prefix}/screenshots/{frame.name}"
                destination = staging_public / public_path.removeprefix("public/")
                if public_path in frame_paths:
                    raise ProgramBenchError(
                        f"public frame destination collides: {public_path}"
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(export_dir / frame.name, destination)
                if _sha256_file(destination) != frame.sha256:
                    raise ProgramBenchError("copied reference frame hash mismatch")
                frame_paths.append(public_path)
                sequence_frames.append(
                    {
                        "path": public_path,
                        "timestamp_seconds": round(frame.timestamp_seconds, 6),
                        "held_keys": list(frame.held_keys),
                    }
                )
                bucket_events.setdefault(bucket_index, [])
            for event in events:
                timestamp = float(event["video_time_seconds"])
                bucket_index = max(0, int(timestamp // 60.0))
                bucket_events.setdefault(bucket_index, []).append(dict(event))
            for bucket_index in sorted(bucket_events):
                bucket_start = bucket_index * 60.0
                clipped_path = (
                    sequence_root
                    / "playtest_footage"
                    / f"bucket_{bucket_index:04d}"
                    / "input_clipped.jsonl"
                )
                clipped_path.parent.mkdir(parents=True, exist_ok=True)
                records: list[str] = []
                for event in bucket_events[bucket_index]:
                    clipped = {
                        key: value
                        for key, value in event.items()
                        if key != "video_time_seconds"
                    }
                    clipped["bucket_relative_time_seconds"] = round(
                        float(event["video_time_seconds"]) - bucket_start, 6
                    )
                    records.append(json.dumps(clipped, ensure_ascii=False, separators=(",", ":")))
                clipped_path.write_text(
                    "\n".join(records) + ("\n" if records else ""), encoding="utf-8"
                )
            reference_manifest["sequences"].append(
                {
                    "input_path": input_public_path,
                    "frame_count": len(sequence_frames),
                    "interval_seconds": exported.interval_seconds,
                    "frames": sequence_frames,
                }
            )
        reference_paths: list[str] = []
        if sequence_sources:
            reference_manifest_path = staging_public / "reference" / "reference-manifest.json"
            _write_json(reference_manifest_path, reference_manifest)
            reference_paths.append("public/reference")
        design_path = staging_public / "design.json"
        _write_json(
            design_path,
            {
                "brief": review.brief,
                "screenshots": screenshot_paths,
                "frames": frame_paths,
                "reference_path": "public/reference" if sequence_sources else "",
            },
        )
        asset_manifest_path = staging_public / "asset-manifest.json"
        _write_json(asset_manifest_path, {"assets": manifest_assets})

        # Inspect the staged tree through the same package-relative boundary used at runtime.
        # The temporary tree only contains public files, so validate paths and structured metadata
        # before promotion. Binary assets are governed by rights approval and content hashes.
        for path in sorted(staging_public.rglob("*"), key=lambda item: item.as_posix()):
            if not path.is_file():
                continue
            relative = path.relative_to(staging_public).as_posix()
            if _PUBLIC_LEAKAGE_PATH_PATTERN.search(relative):
                raise ProgramBenchError(f"public pack leakage path: {relative}")
            if _public_file_contains_hidden_reference(path):
                raise ProgramBenchError(f"public pack leakage content: {relative}")

        if backup_root.exists():
            shutil.rmtree(backup_root)
        if public_root.exists():
            _promote_public_directory(public_root, backup_root)
        _promote_public_directory(staging_public, public_root)
        promoted = True
        updated_manifest = dict(task.manifest)
        updated_inputs = dict(updated_manifest.get("inputs") or {})
        updated_inputs["design"] = ["public/design.json", *screenshot_paths]
        updated_inputs["assets"] = [item.destination_path for item, _source in sources]
        updated_inputs["frames"] = frame_paths
        updated_inputs["reference"] = reference_paths
        updated_manifest["inputs"] = updated_inputs
        leakage_scan = scan_public_partition(task)
        approval_digest = hashlib.sha256(
            json.dumps(
                {"review": review.to_dict(), "leakage_scan": leakage_scan},
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        review_digest = hashlib.sha256(
            json.dumps(
                review.to_dict(), ensure_ascii=False, sort_keys=True
            ).encode("utf-8")
        ).hexdigest()
        updated_manifest["public_pack"] = {
            "design_path": "public/design.json",
            "asset_manifest_path": "public/asset-manifest.json",
            "approval_status": "approved",
            "approved_at": datetime.now(timezone.utc).isoformat(),
            "approved_digest": approval_digest,
            "review_digest": review_digest,
            "leakage_scan": leakage_scan,
            **_public_pack_review_provenance(review),
        }
        updated_manifest.pop("calibration", None)
        updated_manifest.pop("finalization", None)
        updated_manifest["agent_ready"] = False
        _write_json(task.manifest_path, updated_manifest)
        (package / "prompt.md").write_text(_prompt_text(updated_manifest), encoding="utf-8")
        _save_public_pack_workflow(task, review, status="passed")
        if backup_root.exists():
            shutil.rmtree(backup_root)
        return load_task(package)
    except Exception:
        if promoted and public_root.exists():
            shutil.rmtree(public_root)
        if backup_root.exists():
            backup_root.replace(public_root)
        raise
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


@dataclass(frozen=True)
class ProgramBenchRun:
    result_path: Path
    result: dict[str, Any]

    @property
    def run_dir(self) -> Path:
        return self.result_path.parent

    @property
    def task_id(self) -> str:
        return str(self.result.get("task_id") or "unknown")

    @property
    def run_id(self) -> str:
        return str(self.result.get("run_id") or self.run_dir.name)

    @property
    def status(self) -> str:
        return str(self.result.get("status") or "unknown")

    @property
    def agent(self) -> str:
        value = self.result.get("agent", {})
        return str(value.get("name") or "unknown") if isinstance(value, dict) else "unknown"

    @property
    def overall_score(self) -> float:
        value = self.result.get("scores", {})
        if not isinstance(value, dict):
            return 0.0
        try:
            return float(value.get("overall") or 0.0)
        except (TypeError, ValueError):
            return 0.0


def _safe_id(value: str, field_name: str) -> str:
    normalized = str(value).strip()
    if not SAFE_ID.fullmatch(normalized):
        raise ValueError(f"{field_name} must be one safe path segment")
    return normalized


def _inside_resolved(resolved_root: Path, relative: str | Path, directories: dict[str, str] | None = None) -> Path:
    """``relative`` resolved inside ``resolved_root``.

    With a ``directories`` cache (one validation pass), each parent directory is resolved once
    and only a leaf that is itself a link is resolved separately: resolving opens every file on
    Windows, and a manifest can list thousands of frames in a few folders.
    """
    path = Path(relative)
    if path.is_absolute() or "\x00" in str(path):
        raise ValueError(f"task paths must be relative: {relative}")
    joined = resolved_root / path
    if directories is None or joined.name in {"", ".", ".."} or _leaf_is_link(joined):
        resolved = joined.resolve()
    else:
        parent = str(joined.parent)
        if parent not in directories:
            directories[parent] = os.path.realpath(parent)
        resolved = Path(directories[parent]) / joined.name
    # Same test as resolved.is_relative_to(resolved_root), which builds a Path per
    # parent and dominated manifest validation.
    root = os.path.normcase(resolved_root)
    target = os.path.normcase(resolved)
    if target != root and not target.startswith(root.rstrip(os.sep) + os.sep):
        raise ValueError(f"task path escapes its package: {relative}")
    return resolved


def _leaf_is_link(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except OSError:
        return False  # missing: nothing to follow
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _inside(root: Path, relative: str | Path) -> Path:
    return _inside_resolved(root.resolve(), relative)


def _host_io_path(path: Path) -> Path:
    """Return a host path that remains inspectable beyond Windows MAX_PATH."""

    if os.name != "nt":
        return path
    value = str(path if path.is_absolute() else path.absolute())
    if value.startswith("\\\\?\\"):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def _is_link_or_reparse(path: Path) -> bool:
    try:
        metadata = _host_io_path(path).lstat()
    except OSError as exc:
        raise ProgramBenchError(f"cannot inspect sandbox input {path}: {exc}") from exc
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    file_attributes = getattr(metadata, "st_file_attributes", 0)
    return stat.S_ISLNK(metadata.st_mode) or bool(reparse_flag and file_attributes & reparse_flag)


def _links_below(path: Path):
    """Links and reparse points under ``path``, which is not descended through them.

    Directory listings already carry what the check needs (the file attributes on Windows),
    so a large tree such as ``node_modules`` costs no extra system call per file.
    """
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    folders = [str(path)]
    while folders:
        try:
            with os.scandir(folders.pop()) as listing:
                entries = list(listing)
        except OSError:
            continue  # as with os.walk, an unreadable folder has nothing to inspect
        for entry in entries:
            try:
                linked = entry.is_symlink() or bool(
                    reparse_flag and getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0) & reparse_flag)
            except OSError as exc:
                raise ProgramBenchError(f"cannot inspect sandbox input {entry.path}: {exc}") from exc
            if linked:
                yield Path(entry.path)
            elif entry.is_dir(follow_symlinks=False):
                folders.append(entry.path)


def _reject_links(path: Path, *, label: str) -> None:
    """Reject links/reparse points so allowlisted trees cannot resolve into hidden data."""

    root = path.resolve(strict=False)
    if not path.exists():
        raise ProgramBenchError(f"{label} does not exist")
    if _is_link_or_reparse(path):
        raise ProgramBenchError(f"{label} contains a link or reparse point: {path}")
    if not path.is_dir():
        return
    for entry in _links_below(path):
        raise ProgramBenchError(f"{label} contains a link or reparse point: {entry}")
    if path.resolve() != root:
        raise ProgramBenchError(f"{label} changed while it was being inspected")


def _reject_escaping_links(path: Path, *, label: str) -> None:
    """Allow ordinary internal POSIX links while rejecting workspace escapes.

    npm exposes package executables through relative links in ``node_modules/.bin``.
    They are safe for the writable Agent workspace when their resolved target stays
    inside that same workspace. Windows reparse points remain forbidden because
    their resolution semantics are broader than POSIX symbolic links.
    """

    if os.name == "nt":
        _reject_links(path, label=label)
        return
    if not path.exists():
        raise ProgramBenchError(f"{label} does not exist")
    if _is_link_or_reparse(path):
        raise ProgramBenchError(f"{label} must not be a link or reparse point: {path}")
    root = path.resolve(strict=True)
    if not path.is_dir():
        return
    for entry in _links_below(path):
        try:
            target = entry.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ProgramBenchError(
                f"{label} contains a broken link or reparse point: {entry}"
            ) from exc
        if not target.is_relative_to(root):
            raise ProgramBenchError(
                f"{label} contains an escaping link or reparse point: {entry}"
            )
    if path.resolve() != root:
        raise ProgramBenchError(f"{label} changed while it was being inspected")


def _container_user() -> str:
    getuid = getattr(os, "getuid", None)
    getgid = getattr(os, "getgid", None)
    if callable(getuid) and callable(getgid):
        uid = int(getuid())
        gid = int(getgid())
        if uid > 0:
            return f"{uid}:{gid}"
    return "65532:65532"


def _make_unprivileged_tree_writable(path: Path, *, user: str) -> None:
    """Make one disposable output tree writable without opening it to other host users."""

    uid, gid = (int(value) for value in user.split(":", 1))
    host_is_root = callable(getattr(os, "getuid", None)) and os.getuid() == 0
    for current_root, directory_names, file_names in os.walk(path, topdown=True, followlinks=False):
        current = Path(current_root)
        entries = [current, *(current / name for name in directory_names), *(current / name for name in file_names)]
        for entry in entries:
            mode = entry.stat().st_mode | stat.S_IWUSR
            if entry.is_dir():
                mode |= stat.S_IXUSR
            entry.chmod(mode)
            if host_is_root:
                os.chown(entry, uid, gid)


def _docker_server_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        completed = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and bool(completed.stdout.strip())


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProgramBenchError(f"invalid JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ProgramBenchError(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))
    return path


def _write_text_atomic(path: Path, value: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))
    return path


def _command(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field_name} must be a non-empty JSON string array")
    if any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{field_name} must contain only non-empty strings")
    return tuple(value)


def _profile_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProgramBenchError(f"agent profile {field_name} is required")
    return value.strip()


def _profile_has_secret_or_host_value(value: Any, *, key: str = "") -> bool:
    lowered = key.casefold()
    if any(marker in lowered for marker in ("secret", "token", "password", "credential", "api_key")):
        return True
    if isinstance(value, dict):
        return any(
            _profile_has_secret_or_host_value(item, key=str(item_key))
            for item_key, item in value.items()
        )
    if isinstance(value, list):
        return any(_profile_has_secret_or_host_value(item, key=key) for item in value)
    if isinstance(value, str):
        if key == "argv" and value in {
            "/workspace",
            "/inputs",
            "/task/prompt.md",
            "{workspace}",
            "{inputs}",
            "{prompt}",
        }:
            return False
        return value.startswith(("/", "\\")) or bool(re.match(r"^[A-Za-z]:[\\/]", value))
    return False


def load_agent_profiles(
    path: str | Path = AGENT_PROFILE_PATH, *, runtime_engine: str | None = None
) -> tuple[AgentProfile, ...]:
    """Load enabled, immutable, non-secret profiles from the local registry."""

    registry = Path(path)
    if not registry.is_file():
        return ()
    try:
        payload = json.loads(registry.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProgramBenchError(f"agent profile registry is invalid JSON: {registry}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("profiles"), list):
        raise ProgramBenchError("agent profile registry must contain a profiles array")

    selected: list[AgentProfile] = []
    seen: set[str] = set()
    for item in payload["profiles"]:
        if not isinstance(item, dict):
            raise ProgramBenchError("each agent profile must be an object")
        if _profile_has_secret_or_host_value(item):
            raise ProgramBenchError("agent profiles cannot contain secrets or host paths")
        profile_id = _safe_id(_profile_string(item.get("profile_id"), "profile_id"), "profile_id")
        if profile_id in seen:
            raise ProgramBenchError(f"duplicate agent profile ID: {profile_id}")
        seen.add(profile_id)
        image = _profile_string(item.get("image"), "image")
        if not IMMUTABLE_IMAGE.fullmatch(image):
            raise ProgramBenchError("agent profile image must use an immutable digest")
        try:
            argv = _command(item.get("argv"), "agent profile argv")
        except ValueError as exc:
            raise ProgramBenchError(str(exc)) from exc
        engines_value = item.get("runtime_engines")
        if not isinstance(engines_value, list) or not engines_value:
            raise ProgramBenchError("agent profile runtime_engines must be a non-empty array")
        engines = tuple(_safe_id(str(engine).casefold(), "runtime engine") for engine in engines_value)
        profile = AgentProfile(
            profile_id=profile_id,
            display_name=_profile_string(item.get("display_name"), "display_name"),
            image=image,
            argv=argv,
            enabled=bool(item.get("enabled")),
            runtime_engines=engines,
        )
        if profile.enabled and (runtime_engine is None or runtime_engine.casefold() in engines):
            selected.append(profile)
    return tuple(selected)


def save_agent_profile(
    profile: AgentProfile, path: str | Path = AGENT_PROFILE_PATH
) -> AgentProfile:
    """Persist one frontend-selected, adapter-owned agent preset."""

    if not profile.enabled or not profile.runtime_engines:
        raise ProgramBenchError("agent profile must be enabled for at least one runtime")
    if not IMMUTABLE_IMAGE.fullmatch(profile.image):
        raise ProgramBenchError("agent profile image must use an immutable digest")
    if _profile_has_secret_or_host_value(
        {
            "profile_id": profile.profile_id,
            "display_name": profile.display_name,
            "image": profile.image,
            "argv": list(profile.argv),
            "runtime_engines": list(profile.runtime_engines),
        }
    ):
        raise ProgramBenchError("agent profiles cannot contain secrets or host paths")
    registry = Path(path)
    payload: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "profiles": []}
    if registry.is_file():
        try:
            loaded = json.loads(registry.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ProgramBenchError(f"agent profile registry is invalid JSON: {registry}") from exc
        if not isinstance(loaded, dict) or not isinstance(loaded.get("profiles"), list):
            raise ProgramBenchError("agent profile registry must contain a profiles array")
        payload = loaded
    entry = {
        "profile_id": _safe_id(profile.profile_id, "profile_id"),
        "display_name": str(profile.display_name).strip(),
        "image": profile.image,
        "argv": list(_command(list(profile.argv), "agent profile argv")),
        "enabled": True,
        "runtime_engines": [
            _safe_id(str(engine).casefold(), "runtime engine")
            for engine in profile.runtime_engines
        ],
    }
    if not entry["display_name"]:
        raise ProgramBenchError("agent profile display_name is required")
    payload["profiles"] = [
        item
        for item in payload["profiles"]
        if not isinstance(item, dict) or item.get("profile_id") != profile.profile_id
    ] + [entry]
    _write_json(registry, payload)
    return profile


def _validate_agent_profile_definition(
    task: ProgramBenchTask, profile: AgentProfile
) -> None:
    if not profile.enabled or task.engine.casefold() not in profile.runtime_engines:
        raise ProgramBenchError("selected agent profile is not enabled for this runtime")
    if not IMMUTABLE_IMAGE.fullmatch(profile.image):
        raise ProgramBenchError("agent profile image must use an immutable digest")
    try:
        _command(list(profile.argv), "agent profile argv")
    except ValueError as exc:
        raise ProgramBenchError(str(exc)) from exc
    if _profile_has_secret_or_host_value(
        {
            "profile_id": profile.profile_id,
            "display_name": profile.display_name,
            "image": profile.image,
            "argv": list(profile.argv),
            "runtime_engines": list(profile.runtime_engines),
        }
    ):
        raise ProgramBenchError("agent profiles cannot contain secrets or host paths")


def offline_codex_agent_profile(
    *,
    profile_id: str,
    display_name: str,
    image: str,
    runtime_engine: str,
    model: str,
) -> AgentProfile:
    """Create the fixed, doctor-backed offline Agent contract used by the frontend."""

    model_name = str(model).strip()
    if not re.fullmatch(r"[A-Za-z0-9._:/-]+", model_name):
        raise ProgramBenchError("offline model name contains unsupported characters")
    return AgentProfile(
        profile_id=_safe_id(profile_id, "profile_id"),
        display_name=str(display_name).strip(),
        image=str(image).strip(),
        argv=("gbb-agent", "run", "--model", model_name),
        enabled=True,
        runtime_engines=(_safe_id(runtime_engine.casefold(), "runtime engine"),),
    )


def load_builder_profiles(
    path: str | Path = BUILDER_PROFILE_PATH, *, runtime_engine: str | None = None
) -> tuple[BuilderProfile, ...]:
    """Load enabled digest-pinned build images without accepting repository argv."""

    registry = Path(path)
    if not registry.is_file():
        return ()
    try:
        payload = json.loads(registry.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProgramBenchError(f"builder profile registry is invalid JSON: {registry}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("profiles"), list):
        raise ProgramBenchError("builder profile registry must contain a profiles array")
    profiles: list[BuilderProfile] = []
    seen: set[str] = set()
    for item in payload["profiles"]:
        if not isinstance(item, dict):
            raise ProgramBenchError("each builder profile must be an object")
        if _profile_has_secret_or_host_value(item):
            raise ProgramBenchError("builder profiles cannot contain secrets or host paths")
        profile_id = _safe_id(_profile_string(item.get("profile_id"), "profile_id"), "profile_id")
        if profile_id in seen:
            raise ProgramBenchError(f"duplicate builder profile ID: {profile_id}")
        seen.add(profile_id)
        image = _profile_string(item.get("image"), "image")
        if not IMMUTABLE_IMAGE.fullmatch(image):
            raise ProgramBenchError("builder profile image must use an immutable digest")
        engines_value = item.get("runtime_engines")
        if not isinstance(engines_value, list) or not engines_value:
            raise ProgramBenchError("builder profile runtime_engines must be a non-empty array")
        engines = tuple(_safe_id(str(engine).casefold(), "runtime engine") for engine in engines_value)
        registries_value = item.get("allowed_registries", ["https://registry.npmjs.org/"])
        if (
            not isinstance(registries_value, list)
            or not registries_value
            or any(
                not isinstance(value, str)
                or not value.startswith("https://")
                or not value.endswith("/")
                for value in registries_value
            )
        ):
            raise ProgramBenchError(
                "builder profile allowed_registries must be non-empty HTTPS URL prefixes"
            )
        profile = BuilderProfile(
            profile_id=profile_id,
            display_name=_profile_string(item.get("display_name"), "display_name"),
            image=image,
            enabled=bool(item.get("enabled")),
            runtime_engines=engines,
            allowed_registries=tuple(str(value) for value in registries_value),
        )
        if profile.enabled and (runtime_engine is None or runtime_engine.casefold() in engines):
            profiles.append(profile)
    return tuple(profiles)


def save_builder_profile(
    profile: BuilderProfile, path: str | Path = BUILDER_PROFILE_PATH
) -> BuilderProfile:
    """Persist one validated local builder profile from the frontend setup panel."""

    if not profile.enabled:
        raise ProgramBenchError("builder profile must be enabled")
    if not profile.runtime_engines:
        raise ProgramBenchError("builder profile must support at least one runtime")
    if not IMMUTABLE_IMAGE.fullmatch(profile.image):
        raise ProgramBenchError("builder profile image must use an immutable digest")
    if _profile_has_secret_or_host_value(profile.__dict__):
        raise ProgramBenchError("builder profiles cannot contain secrets or host paths")
    if not profile.allowed_registries or any(
        not value.startswith("https://") or not value.endswith("/")
        for value in profile.allowed_registries
    ):
        raise ProgramBenchError("builder profile registry allowlist is invalid")
    registry = Path(path)
    payload: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "profiles": []}
    if registry.is_file():
        try:
            loaded = json.loads(registry.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ProgramBenchError(f"builder profile registry is invalid JSON: {registry}") from exc
        if not isinstance(loaded, dict) or not isinstance(loaded.get("profiles"), list):
            raise ProgramBenchError("builder profile registry must contain a profiles array")
        payload = loaded
    entry = {
        "profile_id": _safe_id(profile.profile_id, "profile_id"),
        "display_name": str(profile.display_name).strip(),
        "image": profile.image,
        "enabled": True,
        "runtime_engines": list(profile.runtime_engines),
        "allowed_registries": list(profile.allowed_registries),
    }
    if not entry["display_name"]:
        raise ProgramBenchError("builder profile display_name is required")
    payload["profiles"] = [
        item
        for item in payload["profiles"]
        if not isinstance(item, dict) or item.get("profile_id") != profile.profile_id
    ] + [entry]
    _write_json(registry, payload)
    return profile


def _agent_policy(task: ProgramBenchTask, mounts: Sequence[tuple[Path, str, bool]]) -> SandboxPolicy:
    sandbox = task.manifest.get("sandbox", {})
    return SandboxPolicy(
        network=str(sandbox.get("agent_network", "none")),
        user=_container_user(),
        cpus=float(sandbox.get("cpus", 2.0)),
        memory_mb=int(sandbox.get("memory_mb", 4096)),
        pids_limit=int(sandbox.get("pids_limit", 512)),
        timeout_seconds=int(sandbox.get("timeout_seconds", 1800)),
        read_only_root=True,
        tmpfs=("/tmp:rw,noexec,nosuid,size=512m",),
        mounts=tuple(mounts),
        secret_env_names=(),
    )


def validate_sandbox_policy(task: ProgramBenchTask, policy: SandboxPolicy) -> SandboxPolicy:
    """Reject any agent container configuration outside the exact public allowlist."""

    violations: list[str] = []
    if policy.network != "none":
        violations.append("network must be none")
    if policy.user != _container_user() or policy.user.split(":", 1)[0] == "0":
        violations.append("agent container must run as the approved unprivileged host-mapped user")
    if not policy.read_only_root:
        violations.append("container root must be read-only")
    if (
        not math.isfinite(policy.cpus)
        or policy.cpus <= 0
        or policy.memory_mb <= 0
        or policy.pids_limit <= 0
        or policy.timeout_seconds <= 0
    ):
        violations.append("CPU, memory, PID, and timeout limits must be positive")
    if policy.tmpfs != ("/tmp:rw,noexec,nosuid,size=512m",):
        violations.append("tmpfs must be scoped to hardened /tmp")
    if policy.secret_env_names:
        violations.append("agent containers cannot receive secret environment variables")
    expected = {"/workspace": False, "/inputs": True, "/task/prompt.md": True}
    mounts = {target: read_only for _host, target, read_only in policy.mounts}
    if mounts != expected or len(policy.mounts) != len(expected):
        violations.append("agent mounts must be exactly candidate rw plus public inputs and prompt ro")
    private_roots = (task.reference_dir, task.evaluator_dir, task.package_dir / "tracks")
    workspace_host = next(
        (host.resolve() for host, target, _read_only in policy.mounts if target == "/workspace"),
        None,
    )
    task_mount_root = workspace_host.parent if workspace_host is not None else None
    expected_hosts = (
        {
            "/workspace": task_mount_root / "candidate",
            "/inputs": task_mount_root / "public-inputs",
            "/task/prompt.md": task_mount_root / "prompt.md",
        }
        if task_mount_root is not None
        else {}
    )
    for host, target, _read_only in policy.mounts:
        resolved = host.resolve()
        if target not in expected:
            violations.append(f"unexpected agent mount target: {target}")
        if any(resolved == root.resolve() or resolved.is_relative_to(root.resolve()) for root in private_roots):
            violations.append(f"private path cannot be mounted in agent container: {resolved}")
        if resolved.name in {"docker.sock", "outputs"}:
            violations.append(f"host path cannot be mounted in agent container: {resolved}")
        expected_host = expected_hosts.get(target)
        if expected_host is not None and resolved != expected_host.resolve():
            violations.append(f"agent mount {target} must use its dedicated per-run path")
        try:
            if target == "/workspace":
                _reject_escaping_links(host, label=f"agent mount {target}")
            else:
                _reject_links(host, label=f"agent mount {target}")
        except ProgramBenchError as exc:
            violations.append(str(exc))
    validated = replace(policy, violations=tuple(dict.fromkeys(violations)))
    if validated.violations:
        raise ProgramBenchError("sandbox policy failed: " + "; ".join(validated.violations))
    return validated


def preflight_calibration(
    task: ProgramBenchTask,
    *,
    docker_available: bool | None = None,
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> tuple[str, ...]:
    """Return actionable blockers for the accepted hidden-evaluator calibration path."""

    if mode not in {"docker", "lite"}:
        raise ValueError("calibration preflight mode must be docker or lite")

    blockers: list[str] = list(task.validation_errors)
    try:
        _require_indexed_workflow(task)
        _require_approved_evaluator(task)
        if _is_indexed_repository_task(task):
            _require_current_public_pack(task)
        _require_indexed_reference_browser_evidence(task, root=root, mode=mode)
    except ProgramBenchError as exc:
        blockers.append(str(exc))
    image = str(task.manifest.get("evaluator", {}).get("image") or "")
    if mode == "docker" and not IMMUTABLE_IMAGE.fullmatch(image):
        blockers.append("evaluator image must use an immutable digest")
    elif mode == "docker" and _is_indexed_repository_task(task):
        try:
            from bench_builder.runtime_bootstrap import validate_runtime_lock

            validate_runtime_lock(task, evaluator_image=image)
        except ProgramBenchError as exc:
            blockers.append(str(exc))
    try:
        runtime = _formal_reference_runtime_root(task)
        adapter = _runtime_adapter(task)
        validator = getattr(adapter, "validate_runtime_output", None)
        if callable(validator) and validator(project=runtime) is None:
            blockers.append("reference runtime is not ready for hidden evaluation")
    except ProgramBenchError as exc:
        blockers.append(str(exc))
    if mode == "docker":
        if docker_available is None:
            docker_available = _docker_server_available()
        if not docker_available:
            blockers.append("Docker is unavailable on this host")
    else:
        try:
            _require_lite_evaluator_contracts(task)
            from bench_builder.lite_runtime import inspect_lite_runtime

            capability = inspect_lite_runtime(PROJECT_ROOT)
            if not capability.static_web_ready:
                blockers.extend(capability.diagnostics)
        except (ProgramBenchError, ValueError) as exc:
            blockers.append(str(exc))
    return tuple(dict.fromkeys(blockers))


def inspect_runtime_environment(
    task: ProgramBenchTask,
    *,
    docker_available: bool | None = None,
    builder_registry: str | Path = BUILDER_PROFILE_PATH,
    agent_registry: str | Path = AGENT_PROFILE_PATH,
) -> RuntimeEnvironmentStatus:
    """Inspect the shared runtime bundle without exposing host paths or commands."""

    plan = _reference_build_plan(task)
    builder_required = plan is None or plan.strategy != "static-copy"
    try:
        builder_profiles = load_builder_profiles(
            builder_registry, runtime_engine=task.engine
        )
    except ProgramBenchError as exc:
        builder_profiles = ()
        builder_error = str(exc)
    else:
        builder_error = ""
    try:
        agent_profiles = load_agent_profiles(agent_registry, runtime_engine=task.engine)
    except ProgramBenchError as exc:
        agent_profiles = ()
        agent_error = str(exc)
    else:
        agent_error = ""
    evaluator_image = str(task.manifest.get("evaluator", {}).get("image") or "").strip()
    if docker_available is None:
        docker_available = _docker_server_available()
    adapter = _runtime_adapter(task)
    isolated_browser = uses_isolated_reference_browser(task)
    browser_ready = False
    browser_diagnostics: tuple[str, ...] = ()
    if isolated_browser:
        try:
            current = current_reference_build(task)
            if current is None:
                raise ProgramBenchError("a current retained reference build is required")
            from bench_builder.runtime_bootstrap import validate_reference_browser_runtime_lock

            validate_reference_browser_runtime_lock(
                task,
                evaluator_image=evaluator_image,
                builder_image=current.image,
            )
            browser_ready = bool(docker_available)
        except ProgramBenchError as exc:
            browser_diagnostics = (str(exc),)
    else:
        browser_preflight = adapter.preflight(
            project=task.starter_dir,
            artifacts=RUN_ROOT / "preflight" / task.task_id / "browser",
        )
        browser_ready = browser_preflight.ready
        browser_diagnostics = tuple(
            browser_preflight.diagnostics or browser_preflight.missing_tools
        )
    blockers: list[str] = []
    if not docker_available:
        blockers.append("Docker daemon is unavailable")
    if builder_error:
        blockers.append(f"builder profile registry is invalid: {builder_error}")
    elif builder_required and not builder_profiles:
        blockers.append("no digest-pinned builder image is configured")
    if not IMMUTABLE_IMAGE.fullmatch(evaluator_image):
        blockers.append("no digest-pinned evaluator image is configured")
        evaluator_image = ""
    if agent_error:
        blockers.append(f"agent profile registry is invalid: {agent_error}")
    elif not agent_profiles:
        blockers.append("no digest-pinned offline Agent image is configured")
    if not browser_ready:
        blockers.extend(browser_diagnostics)
    if _is_indexed_repository_task(task):
        try:
            from bench_builder.runtime_bootstrap import validate_runtime_lock

            validate_runtime_lock(
                task,
                builder_image=(
                    builder_profiles[0].image
                    if builder_required and builder_profiles
                    else None
                ),
                evaluator_image=evaluator_image or None,
                agent_image=agent_profiles[0].image if agent_profiles else None,
            )
        except ProgramBenchError as exc:
            blockers.append(f"trusted runtime bundle is unavailable: {exc}")
    return RuntimeEnvironmentStatus(
        docker_ready=bool(docker_available),
        browser_ready=browser_ready,
        builder_required=builder_required,
        builder_profile=builder_profiles[0] if builder_profiles else None,
        evaluator_image=evaluator_image or None,
        agent_profile=agent_profiles[0] if agent_profiles else None,
        blockers=tuple(dict.fromkeys(blockers)),
    )


def _weight(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be a non-negative number")
    return number


def validate_manifest(package_dir: Path, manifest: Mapping[str, Any]) -> tuple[str, ...]:
    if isinstance(manifest.get("source"), Mapping) and manifest["source"].get("kind") == "recordings":
        return validate_agent_build_inputs(package_dir, manifest)
    errors: list[str] = []
    agent_visible_paths: list[tuple[str, Path]] = []
    private_paths: list[Path] = []
    try:
        resolved_package = package_dir.resolve()
        directories: dict[str, str] = {}

        def manifest_path(relative: str | Path) -> Path:
            return _inside_resolved(resolved_package, relative, directories)

        private_paths.append((resolved_package / "tracks").resolve())
        if manifest.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"schema_version must be {SCHEMA_VERSION}")
        _safe_id(str(manifest.get("task_id") or ""), "task_id")
        if not str(manifest.get("instruction") or "").strip():
            errors.append("instruction is required")
        if "agent_prompt" in manifest:
            try:
                _normalize_agent_prompt(manifest.get("agent_prompt"))
            except ValueError as exc:
                errors.append(str(exc))
        if manifest.get("engine") not in {"godot", "unity", "webgame"}:
            errors.append("engine must be godot, unity, or webgame")

        inputs = manifest.get("inputs")
        if not isinstance(inputs, dict):
            errors.append("inputs must be an object")
        else:
            starter = manifest_path(inputs.get("starter", ""))
            agent_visible_paths.append(("starter", starter))
            if not starter.is_dir():
                errors.append(f"starter project does not exist: {starter}")
            for field_name in ("design", "assets", "frames", "reference"):
                values = inputs.get(field_name, [])
                if not isinstance(values, list):
                    errors.append(f"inputs.{field_name} must be an array")
                    continue
                for value in values:
                    path = manifest_path(value)
                    agent_visible_paths.append((f"inputs.{field_name}", path))
                    if not path.exists():
                        errors.append(f"public input does not exist: {path}")

        ground_truth = manifest.get("ground_truth")
        if not isinstance(ground_truth, dict):
            errors.append("ground_truth must be an object")
        else:
            reference = manifest_path(ground_truth.get("project", ""))
            private_paths.append(reference)
            if not reference.is_dir():
                errors.append(f"ground-truth project does not exist: {reference}")
            runtime = ground_truth.get("runtime")
            if isinstance(runtime, Mapping) and runtime.get("path"):
                runtime_path = manifest_path(str(runtime["path"]))
                private_paths.append(runtime_path)
                if runtime.get("status") == "ready" and not runtime_path.is_dir():
                    errors.append(f"ground-truth runtime does not exist: {runtime_path}")

        evaluator = manifest.get("evaluator")
        if not isinstance(evaluator, dict):
            errors.append("evaluator must be an object")
        else:
            private_paths.append(manifest_path(evaluator.get("path", "evaluator")))
            tests = evaluator.get("tests", [])
            trajectories = evaluator.get("trajectories", [])
            if not isinstance(tests, list) or not isinstance(trajectories, list):
                errors.append("evaluator tests and trajectories must be arrays")
            identifiers: set[str] = set()
            for collection, command_field in ((tests, "command"), (trajectories, "replay_command")):
                if not isinstance(collection, list):
                    continue
                for index, item in enumerate(collection):
                    if not isinstance(item, dict):
                        errors.append("evaluator entries must be objects")
                        continue
                    identifier = _safe_id(str(item.get("id") or ""), "evaluator id")
                    if identifier in identifiers:
                        errors.append(f"duplicate evaluator id: {identifier}")
                    identifiers.add(identifier)
                    _command(item.get(command_field), f"{identifier}.{command_field}")
                    _weight(item.get("weight", 1.0), f"{identifier}.weight")
                    if command_field == "replay_command":
                        track = manifest_path(item.get("path", ""))
                        if not track.is_file():
                            errors.append(f"recorded trajectory does not exist: {track}")
            weights = evaluator.get("weights", {})
            if not isinstance(weights, dict):
                errors.append("evaluator.weights must be an object")
            else:
                if _weight(weights.get("tests", 0.0), "tests weight") + _weight(
                    weights.get("trajectories", 0.0), "trajectory weight"
                ) <= 0:
                    errors.append("at least one evaluator component weight must be positive")
            metric_weights = evaluator.get("metric_weights", {})
            if metric_weights and (
                not isinstance(metric_weights, dict)
                or any(key not in _METRIC_COMPONENTS for key in metric_weights)
                or sum(
                    _weight(value, f"{key} metric weight")
                    for key, value in metric_weights.items()
                ) <= 0
            ):
                errors.append("metric weights must use supported components with a positive total")

        # Packages can list thousands of frames; compare normalized strings
        # rather than calling Path.is_relative_to for every pair.
        hidden = [os.path.normcase(private) for private in private_paths]
        for label, visible in agent_visible_paths:
            shown = os.path.normcase(visible)
            for private in hidden:
                if (
                    shown == private
                    or shown.startswith(private.rstrip(os.sep) + os.sep)
                    or private.startswith(shown.rstrip(os.sep) + os.sep)
                ):
                    errors.append(f"{label} overlaps hidden evaluator data: {visible}")

        sandbox = manifest.get("sandbox")
        if not isinstance(sandbox, dict):
            errors.append("sandbox must be an object")
        elif sandbox.get("agent_network") not in {"none", "bridge"} or sandbox.get(
            "evaluator_network"
        ) not in {"none", "bridge"}:
            errors.append("sandbox networks must be none or bridge")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))
    return tuple(dict.fromkeys(errors))


def validate_agent_build_inputs(
    package_dir: Path, manifest: Mapping[str, Any]
) -> tuple[str, ...]:
    """Validate only inputs needed by the Agent build stage."""

    errors: list[str] = []
    try:
        resolved_package = package_dir.resolve()
        if manifest.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"schema_version must be {SCHEMA_VERSION}")
        _safe_id(str(manifest.get("task_id") or ""), "task_id")
        if manifest.get("engine") not in {"godot", "unity", "webgame"}:
            errors.append("engine must be godot, unity, or webgame")

        inputs = manifest.get("inputs")
        if not isinstance(inputs, Mapping):
            errors.append("inputs must be an object")
            return tuple(dict.fromkeys(errors))

        private_paths = [
            (resolved_package / "tracks").resolve(),
            (resolved_package / "evaluator").resolve(),
        ]
        ground_truth = manifest.get("ground_truth")
        if isinstance(ground_truth, Mapping) and ground_truth.get("project"):
            private_paths.append(
                _inside_resolved(resolved_package, ground_truth["project"])
            )

        visible_paths: list[tuple[str, Path]] = []
        starter = _inside_resolved(resolved_package, inputs.get("starter", ""))
        visible_paths.append(("starter", starter))
        if not starter.is_dir():
            errors.append(f"starter project does not exist: {starter}")
        for field_name in ("design", "assets", "frames", "reference"):
            values = inputs.get(field_name, [])
            if not isinstance(values, list):
                errors.append(f"inputs.{field_name} must be an array")
                continue
            for value in values:
                path = _inside_resolved(resolved_package, value)
                visible_paths.append((f"inputs.{field_name}", path))
                if not path.exists():
                    errors.append(f"public input does not exist: {path}")

        for label, visible in visible_paths:
            for private in private_paths:
                if (
                    visible == private
                    or visible.is_relative_to(private)
                    or private.is_relative_to(visible)
                ):
                    errors.append(f"{label} overlaps hidden evaluator data: {visible}")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))
    return tuple(dict.fromkeys(errors))


def load_task(path: str | Path) -> ProgramBenchTask:
    supplied = Path(path)
    manifest_path = supplied if supplied.is_file() else supplied / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ProgramBenchError(f"benchmark manifest does not exist: {manifest_path}")
    return ProgramBenchTask(manifest_path.parent.resolve(), _read_json(manifest_path))


def discover_tasks(root: Path = TASK_ROOT) -> list[ProgramBenchTask]:
    if not root.exists():
        return []
    tasks: list[ProgramBenchTask] = []
    for path in root.glob(f"*/{MANIFEST_NAME}"):
        try:
            tasks.append(load_task(path))
        except ProgramBenchError:
            continue
    return sorted(tasks, key=lambda item: (item.engine, item.name.casefold(), item.task_id))


def discover_runs(root: Path = RUN_ROOT) -> list[ProgramBenchRun]:
    if not root.exists():
        return []
    runs: list[ProgramBenchRun] = []
    for path in root.glob(f"*/*/{RESULT_NAME}"):
        try:
            runs.append(ProgramBenchRun(path, _read_json(path)))
        except ProgramBenchError:
            continue
    return sorted(runs, key=lambda item: item.run_id, reverse=True)


def default_manifest(
    *,
    task_id: str,
    name: str,
    engine: str,
    instruction: str,
    source: Mapping[str, Any] | None = None,
    design: Sequence[str] = (),
    assets: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": _safe_id(task_id, "task_id"),
        "name": str(name).strip() or task_id,
        "engine": engine,
        "instruction": str(instruction).strip(),
        "source": dict(source or {}),
        "inputs": {"starter": "task", "design": list(design), "assets": list(assets)},
        "ground_truth": {"project": "task_gt"},
        "evaluator": {
            "path": "evaluator",
            "tests": [],
            "trajectories": [],
            "weights": {"tests": 0.6, "trajectories": 0.4},
            "metric_weights": {
                "executable": 0.4,
                "behavioral": 0.0,
                "visual": 0.3,
                "motion": 0.0,
                "trajectory": 0.3,
            },
            "calibration": {
                "repetitions": 3,
                "seed": 0,
                "minimum_reference_score": 0.99,
                "minimum_score_gap": 0.20,
                "maximum_component_variance": 0.05,
            },
            "minimum_ground_truth_score": 0.99,
            "image": "",
        },
        "sandbox": {
            "agent_image": "",
            "agent_network": "none",
            "evaluator_network": "none",
            "cpus": 2.0,
            "memory_mb": 4096,
            "pids_limit": 512,
            "timeout_seconds": 1800,
        },
    }


def bootstrap_package(package_dir: str | Path, *, overwrite: bool = False) -> ProgramBenchTask:
    package = Path(package_dir).resolve()
    starter = package / "task"
    reference = package / "task_gt"
    if not starter.is_dir() or not reference.is_dir():
        raise ProgramBenchError("package must contain task/ and task_gt/ directories")
    manifest_path = package / MANIFEST_NAME
    if manifest_path.exists() and not overwrite:
        return load_task(manifest_path)

    config_path = starter / "task_config.json"
    config = _read_json(config_path) if config_path.is_file() else {}
    metadata = config.get("metadata") if isinstance(config.get("metadata"), dict) else {}
    source = {
        "repository": metadata.get("github_repo") or metadata.get("github_url"),
        "license": _detect_license(package),
        "initial_ref": None,
        "ground_truth_ref": None,
    }
    design = [path.name for path in package.glob("preview*") if path.is_file()]
    assets = ["task/Assets"] if (starter / "Assets").is_dir() else []
    manifest = default_manifest(
        task_id=package.name,
        name=str(config.get("name") or config.get("task_name") or package.name),
        engine=str(config.get("engine_type") or "godot"),
        instruction=str(config.get("instruction") or ""),
        source=source,
        design=design,
        assets=assets,
    )
    (package / "evaluator").mkdir(exist_ok=True)
    (package / "tracks").mkdir(exist_ok=True)
    _write_json(manifest_path, manifest)
    (package / "prompt.md").write_text(_prompt_text(manifest), encoding="utf-8")
    return load_task(manifest_path)


def save_test(task: ProgramBenchTask, definition: Mapping[str, Any]) -> ProgramBenchTask:
    if "judge_cases" in task.manifest.get("evaluator", {}):
        raise ProgramBenchError("This task uses GameGym cases; executable tests belong to the legacy evaluator workflow")
    identifier = _safe_id(str(definition.get("id") or ""), "test id")
    entry = {
        "id": identifier,
        "name": str(definition.get("name") or identifier).strip(),
        "command": list(_command(definition.get("command"), "test command")),
        "weight": _weight(definition.get("weight", 1.0), "test weight"),
        "timeout_seconds": int(definition.get("timeout_seconds", 120)),
    }
    manifest = json.loads(json.dumps(task.manifest))
    tests = manifest["evaluator"].setdefault("tests", [])
    manifest["evaluator"]["tests"] = [item for item in tests if item.get("id") != identifier]
    manifest["evaluator"]["tests"].append(entry)
    if manifest["evaluator"].get("draft_path"):
        manifest["evaluator"]["approval_status"] = "needs_review"
        manifest["evaluator"]["approved_digest"] = ""
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def save_webgame_contract_test(
    task: ProgramBenchTask,
    *,
    test_id: str,
    name: str,
    actions: Sequence[Mapping[str, Any]] = (),
    title_contains: str = "",
    visible_text: Sequence[str] = (),
    selectors: Sequence[str] = (),
    forbid_console_errors: bool = True,
    weight: float = 1.0,
    timeout_seconds: int = 120,
) -> ProgramBenchTask:
    """Save a frontend-authored WebGame assertion without accepting raw commands."""

    if task.engine.casefold() not in {"webgame", "godot"}:
        raise ProgramBenchError("structured browser assertions require a browser game task")
    identifier = _safe_id(str(test_id), "test id")
    from bench_builder.webgame_contract import validate_contract

    contract = validate_contract(
        {
            "actions": [dict(action) for action in actions],
            "title_contains": title_contains,
            "visible_text": list(visible_text),
            "selectors": list(selectors),
            "forbid_console_errors": forbid_console_errors,
        }
    )
    contract_path = task.evaluator_dir / "contracts" / f"{identifier}.json"
    _write_json(contract_path, contract)
    updated = save_test(
        task,
        {
            "id": identifier,
            "name": str(name).strip() or identifier,
            "command": [
                "python",
                "-m",
                "bench_builder.webgame_contract",
                "--project",
                "{project}",
                "--contract",
                f"{{evaluator}}/contracts/{identifier}.json",
                "--artifacts",
                "{artifacts}",
                "--timeout-seconds",
                str(int(timeout_seconds)),
            ],
            "weight": weight,
            "timeout_seconds": timeout_seconds,
        },
    )
    manifest = json.loads(json.dumps(updated.manifest))
    for item in manifest["evaluator"].get("tests", []):
        if isinstance(item, dict) and item.get("id") == identifier:
            item["owned_files"] = [
                contract_path.relative_to(task.package_dir).as_posix()
            ]
            break
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def save_trajectory(
    task: ProgramBenchTask,
    definition: Mapping[str, Any],
    track: Mapping[str, Any],
) -> ProgramBenchTask:
    if "judge_cases" in task.manifest.get("evaluator", {}):
        raise ProgramBenchError("Select a recorded session in a judge case instead of authoring raw replay commands")
    identifier = _safe_id(str(definition.get("id") or ""), "trajectory id")
    events = track.get("events")
    if not isinstance(events, list):
        raise ValueError("recorded trajectory must contain an events array")
    track_path = task.package_dir / "tracks" / f"{identifier}.json"
    _write_json(track_path, dict(track))
    entry = {
        "id": identifier,
        "name": str(definition.get("name") or identifier).strip(),
        "path": track_path.relative_to(task.package_dir).as_posix(),
        "replay_command": list(
            _command(definition.get("replay_command"), "trajectory replay command")
        ),
        "weight": _weight(definition.get("weight", 1.0), "trajectory weight"),
        "timeout_seconds": int(definition.get("timeout_seconds", 180)),
    }
    manifest = json.loads(json.dumps(task.manifest))
    trajectories = manifest["evaluator"].setdefault("trajectories", [])
    manifest["evaluator"]["trajectories"] = [
        item for item in trajectories if item.get("id") != identifier
    ]
    manifest["evaluator"]["trajectories"].append(entry)
    if manifest["evaluator"].get("draft_path"):
        manifest["evaluator"]["approval_status"] = "needs_review"
        manifest["evaluator"]["approved_digest"] = ""
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def _invalidate_hidden_evaluation(
    task: ProgramBenchTask,
    manifest: dict[str, Any],
) -> None:
    evaluator = manifest.setdefault("evaluator", {})
    evaluator["approval_status"] = "needs_review"
    evaluator["approved_digest"] = ""
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    approval_path = _evaluator_approval_path(task)
    if approval_path.exists():
        _reject_links(approval_path, label="evaluator approval")
        approval = _read_json(approval_path)
        approval.update(
            {
                "approval_status": "needs_review",
                "approved_digest": "",
                "invalidated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        _write_json(approval_path, approval)
    workflow_path = task.package_dir / "workflow.json"
    if workflow_path.is_file():
        workflow = load_github_task_workflow(workflow_path)
        steps = dict(workflow.steps)
        steps.update(
            {
                "hidden_evaluation": "needs_review",
                "calibration": "not_started",
                "agent_run": "not_started",
                "review": "not_started",
            }
        )
        approvals = dict(workflow.approvals)
        approvals["evaluator"] = {
            "status": "needs_review",
            "invalidated_at": datetime.now(timezone.utc).isoformat(),
        }
        save_github_task_workflow(
            workflow_path,
            replace(workflow, steps=steps, approvals=approvals),
        )


def _validate_owned_evaluator_file(
    task: ProgramBenchTask,
    relative: Any,
    *,
    expected: set[str],
    label: str,
) -> Path:
    raw = str(relative or "")
    if raw not in expected:
        raise ProgramBenchError(f"{label} has an unsafe owned-file path")
    lexical = task.package_dir / Path(raw)
    if lexical.exists() or lexical.is_symlink():
        _reject_links(lexical, label=label)
    try:
        path = _inside(task.package_dir, raw)
    except ValueError as exc:
        raise ProgramBenchError(f"{label} has an unsafe owned-file path") from exc
    return path


def remove_test(task: ProgramBenchTask, test_id: str) -> ProgramBenchTask:
    """Remove one hidden test and only its explicitly owned generated contract."""

    identifier = _safe_id(test_id, "test id")
    matches = [item for item in task.tests if item.get("id") == identifier]
    if len(matches) != 1:
        raise ProgramBenchError(f"test does not exist: {identifier}")
    entry = matches[0]
    expected_contract = f"evaluator/contracts/{identifier}.json"
    raw_owned = entry.get("owned_files", [])
    if not isinstance(raw_owned, list) or any(not isinstance(item, str) for item in raw_owned):
        raise ProgramBenchError("test owned-files evidence is malformed")
    owned = list(raw_owned)
    command = entry.get("command")
    if (
        not owned
        and isinstance(command, list)
        and "bench_builder.webgame_contract" in command
        and f"{{evaluator}}/contracts/{identifier}.json" in command
    ):
        owned = [expected_contract]
    owned_paths = [
        _validate_owned_evaluator_file(
            task,
            relative,
            expected={expected_contract},
            label="generated test contract",
        )
        for relative in owned
    ]
    manifest = json.loads(json.dumps(task.manifest))
    manifest["evaluator"]["tests"] = [
        item
        for item in manifest["evaluator"].get("tests", [])
        if not isinstance(item, Mapping) or item.get("id") != identifier
    ]
    _invalidate_hidden_evaluation(task, manifest)
    _write_json(task.manifest_path, manifest)
    for path in owned_paths:
        if path.is_file():
            path.unlink()
    return load_task(task.manifest_path)


def remove_trajectory(task: ProgramBenchTask, trajectory_id: str) -> ProgramBenchTask:
    """Remove one trajectory and its strictly allowlisted track/frame files."""

    identifier = _safe_id(trajectory_id, "trajectory id")
    matches = [item for item in task.trajectories if item.get("id") == identifier]
    if len(matches) != 1:
        raise ProgramBenchError(f"trajectory does not exist: {identifier}")
    entry = matches[0]
    evidence = entry.get("evidence") if isinstance(entry.get("evidence"), Mapping) else {}
    session_id = (
        _safe_id(str(evidence.get("session_id")), "recording session id")
        if evidence.get("session_id")
        else None
    )
    expected_tracks = {
        f"tracks/{identifier}.json",
        f"tracks/{identifier}.jsonl",
    }
    if session_id:
        expected_tracks.update(
            {f"tracks/{session_id}.json", f"tracks/{session_id}.jsonl"}
        )
    owned_paths = [
        _validate_owned_evaluator_file(
            task,
            entry.get("path"),
            expected=expected_tracks,
            label="trajectory track",
        )
    ]
    reference_frame = evidence.get("reference_screenshot")
    if reference_frame is not None:
        if not session_id:
            raise ProgramBenchError("trajectory reference frame has no recording owner")
        owned_paths.append(
            _validate_owned_evaluator_file(
                task,
                reference_frame,
                expected={f"evaluator/reference_frames/{session_id}.png"},
                label="trajectory reference frame",
            )
        )
    manifest = json.loads(json.dumps(task.manifest))
    manifest["evaluator"]["trajectories"] = [
        item
        for item in manifest["evaluator"].get("trajectories", [])
        if not isinstance(item, Mapping) or item.get("id") != identifier
    ]
    _invalidate_hidden_evaluation(task, manifest)
    _write_json(task.manifest_path, manifest)
    for path in owned_paths:
        if path.is_file():
            path.unlink()
    return load_task(task.manifest_path)


_HIDDEN_CONTRACT_FORBIDDEN_KEYS = {
    "argv",
    "command",
    "gold_diff",
    "reference_path",
    "shell",
}
_METRIC_COMPONENTS = (
    "executable",
    "behavioral",
    "visual",
    "motion",
    "trajectory",
)


def _json_digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _evaluator_draft_path(task: ProgramBenchTask) -> Path:
    return task.evaluator_dir / "draft.json"


def _evaluator_approval_path(task: ProgramBenchTask) -> Path:
    return task.evaluator_dir / "approval.json"


def _validate_hidden_contract(definition: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(definition, Mapping):
        raise ValueError("evaluator draft must be an object")
    forbidden = _HIDDEN_CONTRACT_FORBIDDEN_KEYS.intersection(definition)
    if forbidden:
        raise ValueError("evaluator drafts use adapter-owned operations, not " + ", ".join(sorted(forbidden)))
    if "judge_cases" in definition:
        cases = definition["judge_cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("Save at least one judge case before approving evaluation")
        if any(not isinstance(case, dict) or set(case) != {"id", "revision"} for case in cases):
            raise ValueError("Invalid judge case configuration")
        return {"judge_cases": cases}
    checks = definition.get("checks", [])
    if not isinstance(checks, list) or not checks:
        raise ValueError("evaluator draft must include at least one observable check")
    normalized_checks: list[dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, Mapping):
            raise ValueError("evaluator checks must be objects")
        if _HIDDEN_CONTRACT_FORBIDDEN_KEYS.intersection(check):
            raise ValueError("evaluator checks cannot contain raw commands or gold comparisons")
        identifier = _safe_id(str(check.get("id") or ""), "evaluator check id")
        normalized = {"id": identifier}
        for field_name in ("preconditions", "actions", "postconditions"):
            values = check.get(field_name, [])
            if not isinstance(values, list) or not values or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(f"{identifier}.{field_name} must be a non-empty string array")
            normalized[field_name] = [value.strip() for value in values]
        tolerance = _weight(check.get("tolerance", 0.0), f"{identifier}.tolerance")
        time_bound = int(check.get("time_bound_seconds", 0))
        if time_bound < 1:
            raise ValueError(f"{identifier}.time_bound_seconds must be positive")
        normalized["tolerance"] = tolerance
        normalized["time_bound_seconds"] = time_bound
        normalized_checks.append(normalized)
    raw_weights = definition.get("weights", {})
    if not isinstance(raw_weights, Mapping):
        raise ValueError("evaluator weights must be an object")
    weights = {key: _weight(value, f"{key} weight") for key, value in raw_weights.items()}
    if any(key not in _METRIC_COMPONENTS for key in weights):
        raise ValueError("evaluator weights must name supported metric components")
    if not weights or sum(weights.values()) <= 0:
        raise ValueError("at least one evaluator metric component weight must be positive")
    return {"checks": normalized_checks, "weights": weights}


def save_evaluator_draft(
    task: ProgramBenchTask, definition: Mapping[str, Any]
) -> ProgramBenchTask:
    """Persist an editable hidden evaluator; publication requires approval."""

    if "judge_cases" in task.manifest.get("evaluator", {}) and "judge_cases" not in definition:
        raise ValueError("Edit the task's judge cases instead of the legacy observable contract")
    normalized = _validate_hidden_contract(definition)
    draft_path = _evaluator_draft_path(task)
    draft = {
        "schema_version": SCHEMA_VERSION,
        "approval_status": "needs_review",
        "definition": normalized,
    }
    draft["draft_digest"] = _json_digest(draft["definition"])
    _write_json(draft_path, draft)
    manifest = json.loads(json.dumps(task.manifest))
    evaluator = manifest.setdefault("evaluator", {})
    evaluator.update(
        {
            "path": "evaluator",
            "draft_path": draft_path.relative_to(task.package_dir).as_posix(),
            "approval_status": "needs_review",
            "approved_digest": "",
            "metric_weights": normalized.get("weights", {"visual": 0.5, "trajectory": 0.5}),
        }
    )
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def _approve_evaluator(
    task: ProgramBenchTask,
    *,
    review_notes: str,
    approval_kind: str,
    actor_type: str,
    policy_id: str = "",
    policy_evidence_sha256: str = "",
) -> ProgramBenchTask:
    """Record a provenance-bound decision over the complete hidden draft digest."""

    provenance = _approval_provenance(
        {
            "approval_kind": approval_kind,
            "actor_type": actor_type,
            "policy_id": policy_id,
            "policy_evidence_sha256": policy_evidence_sha256,
        }
    )
    draft_path = _evaluator_draft_path(task)
    if not draft_path.is_file():
        raise ProgramBenchError("an evaluator draft must be saved before approval")
    draft = _read_json(draft_path)
    definition = draft.get("definition")
    if draft.get("approval_status") != "needs_review" or not isinstance(definition, dict):
        raise ProgramBenchError("evaluator draft is not reviewable")
    normalized = _validate_hidden_contract(definition)
    if "judge_cases" in normalized:
        from bench_builder.evaluation.cases import verify_case_configuration
        verify_case_configuration(task, normalized)
    digest = _json_digest(normalized)
    approval = {
        "schema_version": SCHEMA_VERSION,
        "approval_status": "approved",
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "approved_digest": digest,
        "review_notes": str(review_notes).strip(),
        "draft_path": draft_path.relative_to(task.package_dir).as_posix(),
        **provenance,
    }
    _write_json(_evaluator_approval_path(task), approval)
    manifest = json.loads(json.dumps(task.manifest))
    manifest["evaluator"].update(
        {
            "approval_status": "approved",
            "approved_digest": digest,
            **provenance,
        }
    )
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def approve_evaluator(task: ProgramBenchTask, *, review_notes: str) -> ProgramBenchTask:
    """Record an explicit human curator decision over the hidden draft digest."""

    return _approve_evaluator(
        task,
        review_notes=review_notes,
        approval_kind="curator",
        actor_type="human",
    )


def _require_approved_evaluator(task: ProgramBenchTask) -> None:
    evaluator = task.manifest.get("evaluator", {})
    if not evaluator.get("draft_path"):
        if _is_indexed_repository_task(task):
            raise ProgramBenchError(
                "indexed repository benchmarks require an approved hidden evaluator draft"
            )
        return  # Retain support for pre-approval legacy fixture packages.
    if evaluator.get("approval_status") != "approved" or not evaluator.get("approved_digest"):
        raise ProgramBenchError("evaluator approval is required before calibration")
    approval_path = _evaluator_approval_path(task)
    if not approval_path.is_file():
        raise ProgramBenchError("approved evaluator record is missing")
    approval = _read_json(approval_path)
    draft_path = _evaluator_draft_path(task)
    if not draft_path.is_file():
        raise ProgramBenchError("approved evaluator draft is missing")
    draft = _read_json(draft_path)
    definition = draft.get("definition")
    if not isinstance(definition, Mapping):
        raise ProgramBenchError("approved evaluator draft is invalid")
    approval_provenance = _approval_provenance(approval, legacy_curator=True)
    evaluator_provenance = _approval_provenance(evaluator, legacy_curator=True)
    if approval_provenance != evaluator_provenance:
        raise ProgramBenchError(
            "approved evaluator provenance does not match the task manifest"
        )
    if "judge_cases" in definition:
        from bench_builder.evaluation.cases import verify_case_configuration
        verify_case_configuration(task, definition)
    current_digest = _json_digest(_validate_hidden_contract(definition))
    if (
        approval.get("approval_status") != "approved"
        or approval.get("approved_digest") != evaluator.get("approved_digest")
        or current_digest != evaluator.get("approved_digest")
    ):
        raise ProgramBenchError("approved evaluator digest does not match the task manifest")


def _is_indexed_repository_task(task: ProgramBenchTask) -> bool:
    source = task.manifest.get("source")
    if isinstance(source, Mapping) and source.get("kind") in {"local_task", "recordings"}:
        return False
    workflow_present = (task.package_dir / "workflow.json").is_file()
    acquisition_source = bool(
        isinstance(source, Mapping)
        and source.get("final_commit")
        and (source.get("runtime_adapter") or source.get("acquired_at"))
    )
    return bool(
        workflow_present
        or acquisition_source
        or (isinstance(source, Mapping) and source.get("index_record_id"))
    )


def is_local_task(task: ProgramBenchTask) -> bool:
    """Return whether a hand-built package explicitly uses the local workflow."""

    source = task.manifest.get("source")
    return bool(isinstance(source, Mapping) and source.get("kind") == "local_task")


def _require_indexed_workflow(task: ProgramBenchTask) -> None:
    """Require intact acquisition provenance without using it to classify the task."""

    if not _is_indexed_repository_task(task):
        return
    source = task.manifest.get("source")
    if not isinstance(source, Mapping):
        raise ProgramBenchError(
            "indexed repository source metadata is missing; recover or re-download the indexed repository task"
        )
    index_record_id = str(source.get("index_record_id") or "")
    workflow_path = task.package_dir / "workflow.json"
    recovery = "recover or re-download the indexed repository task"
    if not workflow_path.is_file():
        raise ProgramBenchError(
            f"indexed repository workflow metadata is missing; {recovery}"
        )
    try:
        _reject_links(workflow_path, label="indexed repository workflow metadata")
        workflow = _read_json(workflow_path)
    except ProgramBenchError as exc:
        raise ProgramBenchError(
            f"indexed repository workflow metadata is invalid; {recovery}"
        ) from exc
    steps = workflow.get("steps")
    if (
        not index_record_id
        or workflow.get("schema_version") != 1
        or workflow.get("task_id") != task.task_id
        or workflow.get("selected_record_id") != index_record_id
        or not isinstance(steps, Mapping)
        or steps.get("download_fingerprint") != "passed"
    ):
        raise ProgramBenchError(
            f"indexed repository workflow metadata does not match its acquisition; {recovery}"
        )
def _require_current_public_pack(task: ProgramBenchTask) -> None:
    """Validate the approved, rights-reviewed public partition for repo benchmarks."""

    public_pack = task.manifest.get("public_pack")
    if not isinstance(public_pack, Mapping) or public_pack.get("approval_status") != "approved":
        raise ProgramBenchError("an approved public design pack is required before calibration")
    review = load_public_pack_review(task)
    if review is None:
        raise ProgramBenchError("approved public-pack review evidence is missing")
    if _approval_provenance(
        public_pack, legacy_curator=True
    ) != _public_pack_review_provenance(review):
        raise ProgramBenchError(
            "approved public-pack provenance does not match its review evidence"
        )
    if review.screenshots:
        raise ProgramBenchError(
            "indexed repository screenshots require a recording-frame rights approval"
        )
    review_digest = hashlib.sha256(
        json.dumps(review.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if public_pack.get("review_digest") != review_digest:
        raise ProgramBenchError("approved public-pack review no longer matches the manifest")
    current_scan = scan_public_partition(task)
    approved_scan = public_pack.get("leakage_scan")
    if (
        not isinstance(approved_scan, Mapping)
        or approved_scan.get("sha256") != current_scan.get("sha256")
    ):
        raise ProgramBenchError("approved public pack changed after its leakage scan")
    approval_digest = hashlib.sha256(
        json.dumps(
            {"review": review.to_dict(), "leakage_scan": current_scan},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if public_pack.get("approved_digest") != approval_digest:
        raise ProgramBenchError("approved public-pack digest is invalid")
    design = _read_json(task.package_dir / "public" / "design.json")
    assets = _read_json(task.package_dir / "public" / "asset-manifest.json")
    screenshots = design.get("screenshots") if isinstance(design, Mapping) else None
    asset_entries = assets.get("assets") if isinstance(assets, Mapping) else None
    has_public_asset = isinstance(asset_entries, list) and any(
        isinstance(item, Mapping) for item in asset_entries
    )
    if not (isinstance(screenshots, list) and screenshots) and not has_public_asset:
        raise ProgramBenchError("public design pack contains no selected asset or recording reference")


def validate_current_public_pack(task: ProgramBenchTask) -> None:
    """Revalidate the rights-reviewed public partition and leakage scan."""

    _require_current_public_pack(task)


def _formal_reference_runtime_root(task: ProgramBenchTask) -> Path:
    if not _is_indexed_repository_task(task):
        return reference_runtime_root(task)
    current = current_reference_build(task)
    if current is None:
        raise ProgramBenchError(
            "indexed repository benchmarks require a retained reference build"
        )
    return current.runtime_dir


def _runtime_adapter(task: ProgramBenchTask):
    adapter = runtime_adapter_for_source(task.engine)
    if adapter is None:
        raise ProgramBenchError(f"no runtime adapter supports {task.engine}")
    return adapter


def _validate_builder_profile(task: ProgramBenchTask, profile: BuilderProfile) -> None:
    if not profile.enabled or task.engine.casefold() not in profile.runtime_engines:
        raise ProgramBenchError("selected builder profile is not enabled for this runtime")
    if not IMMUTABLE_IMAGE.fullmatch(profile.image):
        raise ProgramBenchError("builder profile image must use an immutable digest")
    if not profile.allowed_registries or any(
        not value.startswith("https://") or not value.endswith("/")
        for value in profile.allowed_registries
    ):
        raise ProgramBenchError("builder profile registry allowlist is invalid")


def _reference_build_plan(task: ProgramBenchTask) -> RuntimeBuildPlan | None:
    adapter = _runtime_adapter(task)
    planner = getattr(adapter, "plan_reference_build", None)
    return planner(project=task.reference_dir) if callable(planner) else None


def current_reference_build(task: ProgramBenchTask) -> ReferenceBuildRecord | None:
    """Return the current private runtime only while all governed digests still match."""

    runtime = task.manifest.get("ground_truth", {}).get("runtime")
    if not isinstance(runtime, Mapping) or runtime.get("status") != "ready":
        return None
    try:
        runtime_dir = _inside(task.package_dir, str(runtime.get("path") or ""))
        builds_root = (task.package_dir / "reference_builds").resolve()
        if not runtime_dir.resolve().is_relative_to(builds_root):
            raise ProgramBenchError("ground-truth runtime must remain under reference_builds")
        record_path = _inside(task.package_dir, str(runtime.get("record") or ""))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError(f"ground-truth runtime record is invalid: {exc}") from exc
    if not runtime_dir.is_dir() or not record_path.is_file():
        raise ProgramBenchError("current reference build evidence is missing")
    record = _read_json(record_path)
    source_sha = _governed_tree_sha256(task.reference_dir)
    output_sha = _governed_tree_sha256(runtime_dir)
    if (
        record.get("status") != "ready"
        or runtime.get("source_sha256") != source_sha
        or record.get("source_sha256") != source_sha
        or runtime.get("output_sha256") != output_sha
        or record.get("output_sha256") != output_sha
    ):
        raise ProgramBenchError("current reference build no longer matches governed source or output")
    _validate_reference_build_attestations(task, record)
    if (
        _is_indexed_repository_task(task)
        and record.get("strategy") not in {"static-copy", "agentic-build"}
        and record.get("assurance") != "curator_host_lite"
    ):
        from bench_builder.runtime_bootstrap import validate_reference_runtime_lock

        validate_reference_runtime_lock(
            task,
            builder_image=str(record.get("image") or ""),
        )
    adapter = _runtime_adapter(task)
    validator = getattr(adapter, "validate_runtime_output", None)
    validated = validator(project=runtime_dir) if callable(validator) else runtime_dir
    if validated is None:
        raise ProgramBenchError("current reference build is not browser-ready")
    return ReferenceBuildRecord(
        path=record_path,
        build_id=str(record.get("build_id") or runtime_dir.parent.name),
        status="ready",
        runtime_dir=runtime_dir,
        source_sha256=source_sha,
        output_sha256=output_sha,
        profile_id=str(record.get("profile_id")) if record.get("profile_id") else None,
        image=str(record.get("image")) if record.get("image") else None,
    )


def _validate_static_runtime(
    runtime: Path,
    *,
    label: str = "reference build output",
) -> dict[str, Any]:
    _reject_links(runtime, label=label)
    count = 0
    total = 0
    for path in runtime.rglob("*"):
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > 64 * 1024 * 1024:
            raise ProgramBenchError(f"{label} file exceeds 64 MiB: {path.name}")
        count += 1
        total += size
        if count > 20_000 or total > 1024 * 1024 * 1024:
            raise ProgramBenchError(f"{label} exceeds the governed size limits")
    index = runtime / "index.html"
    if not index.is_file():
        raise ProgramBenchError(f"{label} must contain index.html")
    html = index.read_text(encoding="utf-8", errors="replace")
    external_reference = re.search(
        r"(?:src|href)\s*=\s*['\"]((?:file:|\\\\|https?://)[^'\"]*)",
        html,
        re.IGNORECASE,
    )
    if external_reference:
        raise ProgramBenchError(
            f"{label} HTML cannot load file, UNC, or remote URLs: "
            f"{external_reference.group(1)}"
        )
    return {
        "file_count": count,
        "total_size_bytes": total,
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
    }


def _lite_host_environment(workspace: Path) -> dict[str, str]:
    """Return a credential-free environment for the curator-trusted npm build stage."""

    runtime_home = RUN_ROOT / "lite-runtime" / "home"
    npm_cache = RUN_ROOT / "lite-runtime" / "npm-cache"
    runtime_home.mkdir(parents=True, exist_ok=True)
    npm_cache.mkdir(parents=True, exist_ok=True)
    environment: dict[str, str] = {}
    for name in ("COMSPEC", "PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TMP", "WINDIR"):
        value = os.environ.get(name)
        if value:
            environment[name] = value
    environment.update(
        {
            "HOME": str(runtime_home),
            "NPM_CONFIG_AUDIT": "false",
            "NPM_CONFIG_CACHE": str(npm_cache),
            "NPM_CONFIG_FUND": "false",
            "NPM_CONFIG_USERCONFIG": os.devnull,
            "NPM_CONFIG_UPDATE_NOTIFIER": "false",
        }
    )
    configured_browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if configured_browsers:
        browser_cache = Path(configured_browsers).expanduser()
    elif sys.platform == "darwin":
        browser_cache = Path.home() / "Library" / "Caches" / "ms-playwright"
    elif os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        browser_cache = (
            Path(local_app_data) / "ms-playwright"
            if local_app_data
            else Path.home() / "AppData" / "Local" / "ms-playwright"
        )
    else:
        browser_cache = Path.home() / ".cache" / "ms-playwright"
    if browser_cache.is_dir() and not browser_cache.is_symlink():
        # HOME is deliberately redirected above, but Playwright's verified browser
        # installation lives in the real host cache. Bind that cache explicitly so
        # evaluator subprocesses do not search under the empty synthetic HOME.
        environment["PLAYWRIGHT_BROWSERS_PATH"] = str(browser_cache.resolve())
        environment["PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD"] = "1"
    return environment


def _set_reference_runtime(
    task: ProgramBenchTask, *, record: Mapping[str, Any], record_path: Path, runtime_dir: Path
) -> ProgramBenchTask:
    manifest = json.loads(json.dumps(task.manifest))
    manifest.setdefault("ground_truth", {})["runtime"] = {
        "status": "ready",
        "build_id": record["build_id"],
        "path": runtime_dir.relative_to(task.package_dir).as_posix(),
        "record": record_path.relative_to(task.package_dir).as_posix(),
        "source_sha256": record["source_sha256"],
        "output_sha256": record["output_sha256"],
        "profile_id": record.get("profile_id"),
        "image": record.get("image"),
    }
    agentic_build = record.get("agentic_build")
    if isinstance(agentic_build, Mapping):
        manifest["ground_truth"]["runtime"]["reference_build_job"] = str(
            agentic_build.get("job_path") or ""
        )
        manifest["ground_truth"]["runtime"]["reference_build_attempt_id"] = str(
            agentic_build.get("attempt_id") or ""
        )
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    workflow_path = task.package_dir / "workflow.json"
    if workflow_path.is_file():
        workflow = load_github_task_workflow(workflow_path)
        steps = dict(workflow.steps)
        steps["reference_build"] = "passed"
        save_github_task_workflow(workflow_path, replace(workflow, steps=steps))
    return load_task(task.manifest_path)


def promote_agentic_reference_runtime(
    task: ProgramBenchTask,
    *,
    attempt_id: str,
    attempt_dir: str | Path,
    harness: str,
    model: str,
    executable_sha256: str,
    rounds: int,
) -> ReferenceBuildRecord:
    """Promote one validated curator-agent build without mutating ground truth source."""

    identifier = _safe_id(attempt_id, "reference build attempt ID")
    expected_attempt_root = (RUN_ROOT / "reference-build" / task.task_id).resolve()
    resolved_attempt = Path(attempt_dir).resolve()
    if resolved_attempt.parent != expected_attempt_root or resolved_attempt.name != identifier:
        raise ProgramBenchError("reference build attempt is outside the governed run root")
    job_path = resolved_attempt / "job.json"
    terminal_path = resolved_attempt / "terminal.log"
    events_path = resolved_attempt / "events.jsonl"
    runtime_source = resolved_attempt / "runtime"
    for label, path in (
        ("job", job_path),
        ("terminal log", terminal_path),
        ("event stream", events_path),
    ):
        if path.is_symlink() or not path.is_file():
            raise ProgramBenchError(f"agentic reference build {label} is missing")
    if runtime_source.is_symlink() or not runtime_source.is_dir():
        raise ProgramBenchError("agentic reference build runtime is missing")
    job = _read_json(job_path)
    source_sha = _governed_tree_sha256(task.reference_dir)
    if (
        job.get("task_id") != task.task_id
        or job.get("attempt_id") != identifier
        or job.get("status") not in {"validated", "promoting"}
        or job.get("source_sha256") != source_sha
    ):
        raise ProgramBenchError("agentic reference build job is not validated for this task")
    harness_id = _safe_id(harness, "reference build harness")
    model_id = str(model or "").strip()
    harness_configuration = job.get("harness_config")
    configured_default = (
        job.get("identity_kind") == "harness_plugin"
        and isinstance(harness_configuration, Mapping)
        and harness_configuration.get("model") is None
    )
    from bench_builder.harness_plugins.models import is_harness_model_id

    if not ((not model_id and configured_default) or (model_id and is_harness_model_id(model_id))):
        raise ValueError("reference build model must be a bounded single-line value")
    if not re.fullmatch(r"[a-f0-9]{64}", executable_sha256):
        raise ValueError("reference build executable digest is invalid")
    if (
        job.get("harness") != harness_id
        or job.get("model") != model_id
        or job.get("executable_sha256") != executable_sha256
        or int(job.get("round") or 0) != int(rounds)
    ):
        raise ProgramBenchError("agentic reference build identity does not match its job")
    _reject_links(runtime_source, label="agentic reference build runtime")
    output_summary = _validate_static_runtime(
        runtime_source, label="agentic reference build runtime"
    )
    runtime_source_sha = _governed_tree_sha256(runtime_source)
    if job.get("output_sha256") != runtime_source_sha:
        raise ProgramBenchError("agentic reference build runtime digest does not match its job")

    build_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + f"-{source_sha[:12]}"
    )
    build_dir = task.package_dir / "reference_builds" / build_id
    build_dir.mkdir(parents=True, exist_ok=False)
    runtime_dir = build_dir / "runtime"
    record_path = build_dir / "build.json"
    relative_attempt = resolved_attempt.relative_to(RUN_ROOT.resolve()).as_posix()
    terminal_sha = _sha256_file(terminal_path)
    events_sha = _sha256_file(events_path)
    base_record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "build_id": build_id,
        "status": "running",
        "strategy": "agentic-build",
        "source_commit": task.manifest.get("source", {}).get("final_commit"),
        "source_sha256": source_sha,
        "profile_id": harness_id,
        "image": None,
        "mode": "lite",
        "assurance": "curator_trusted_agentic_build_v1",
        "started_at": str(job.get("started_at") or datetime.now(timezone.utc).isoformat()),
        "security": {
            "curator_trusted_stage": True,
            "host_security_boundary": False,
            "network_capable_curation": True,
            "evaluation_evidence": False,
            "source_mutated": False,
            "promoted_runtime_network": "none",
        },
        "agentic_build": {
            "attempt_id": identifier,
            "job_path": f"{relative_attempt}/job.json",
            "terminal_log_path": f"{relative_attempt}/terminal.log",
            "events_path": f"{relative_attempt}/events.jsonl",
            "terminal_sha256": terminal_sha,
            "events_sha256": events_sha,
            "harness": harness_id,
            "model": model_id,
            "executable_sha256": executable_sha256,
            "identity_kind": job.get("identity_kind", "executable"),
            "rounds": int(rounds),
        },
    }
    _write_json(record_path, base_record)
    try:
        shutil.copytree(runtime_source, runtime_dir, symlinks=False)
        copied_summary = _validate_static_runtime(
            runtime_dir, label="reference build output"
        )
        output_sha = _governed_tree_sha256(runtime_dir)
        if output_sha != runtime_source_sha or copied_summary != output_summary:
            raise ProgramBenchError("promoted reference runtime changed while copying")
        finished = {
            **base_record,
            "status": "ready",
            "runtime_path": runtime_dir.relative_to(task.package_dir).as_posix(),
            "output_sha256": output_sha,
            "output": copied_summary,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(record_path, finished)
        updated = _set_reference_runtime(
            task,
            record=finished,
            record_path=record_path,
            runtime_dir=runtime_dir,
        )
        current = current_reference_build(updated)
        if current is None:
            raise ProgramBenchError(
                "agentic reference build promotion did not retain current evidence"
            )
        return current
    except BaseException as exc:
        _write_json(
            record_path,
            {
                **base_record,
                "status": "failed",
                "error": str(exc),
                "finished_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        raise


def reference_runtime_root(task: ProgramBenchTask) -> Path:
    current = current_reference_build(task)
    return current.runtime_dir if current is not None else task.reference_dir


def _reference_operation_dir(root: Path, task: ProgramBenchTask) -> Path:
    path = root / "reference" / task.task_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _recording_state_path(task: ProgramBenchTask) -> Path:
    return task.evaluator_dir / "recording.json"


_REFERENCE_BROWSER_SCHEMA = "program-bench.reference-browser-session.v1"
_REFERENCE_BROWSER_ATTESTATION_SCHEMA = "program-bench.reference-browser-attestation.v1"
_LITE_REFERENCE_BROWSER_ATTESTATION_SCHEMA = (
    "program-bench.lite-reference-browser-attestation.v1"
)
_TRUSTED_LEGACY_PLAYWRIGHT_GUARD_SHA256 = frozenset(
    {
        # Recorder build immediately preceding lightweight trace capture. Its
        # loopback/network guard is identical; only trace retention changed.
        "15350cd5aa966eac34248d15d1c58ab59bc6f10709677ca4c46f05bf31de8df4",
        # Direct WebGame server immediately preceding response-only import maps.
        "102dfe5a1b18b73d2417614d978a94df62ac7dd8c262f7bf48de68cc0bb08498",
    }
)
_REFERENCE_BROWSER_ACTIVE = frozenset({"starting", "running", "stop_requested"})
_REFERENCE_PLAY_SCHEMA = "program-bench.reference-play-session.v1"


def uses_isolated_reference_browser(task: ProgramBenchTask) -> bool:
    """Return whether curator browser work must remain inside the evaluator image."""

    if not _is_indexed_repository_task(task):
        return False
    source = task.manifest.get("source")
    source_adapter = (
        str(source.get("runtime_adapter") or "").casefold()
        if isinstance(source, Mapping)
        else ""
    )
    return source_adapter in {"webgame", "godot"} or task.engine.casefold() in {
        "godot",
        "webgame",
        "threejs",
    }


def _reference_browser_state_path(task: ProgramBenchTask) -> Path:
    return task.evaluator_dir / "reference-browser-session.json"


def _reference_browser_attestation_path(session_dir: Path) -> Path:
    return session_dir / "reference-browser-attestation.json"


def _reference_browser_path_digest(path: Path) -> str:
    normalized = os.path.normcase(str(path.resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _read_reference_browser_state(task: ProgramBenchTask) -> dict[str, Any]:
    path = _reference_browser_state_path(task)
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        payload = _read_json(path)
    except ProgramBenchError:
        return {}
    return payload if payload.get("schema") == _REFERENCE_BROWSER_SCHEMA else {}


def _reference_browser_session_from_state(
    task: ProgramBenchTask, state: Mapping[str, Any], *, root: Path
) -> ReferenceBrowserSession:
    session_id = _safe_id(str(state.get("session_id") or ""), "browser session id")
    operation_root = _reference_operation_dir(root, task).resolve()
    session_dir = _inside(operation_root, str(state.get("session_path") or ""))
    control_dir = _inside(operation_root, str(state.get("control_path") or ""))
    if session_dir == control_dir:
        raise ProgramBenchError("reference browser session paths are invalid")
    try:
        host_port = int(state.get("host_port"))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("reference browser host port is invalid") from exc
    AllocatedLoopbackPort(host_port)
    return ReferenceBrowserSession(
        session_id=session_id,
        mode=str(state.get("mode") or ""),
        status=str(state.get("status") or "unknown"),
        track_id=str(state.get("track_id") or ""),
        started_at=str(state.get("started_at") or ""),
        stopped_at=str(state.get("stopped_at") or ""),
        container_id=str(state.get("container_id") or ""),
        network_id=str(state.get("network_id") or ""),
        container_name=str(state.get("container_name") or ""),
        network_name=str(state.get("network_name") or ""),
        host_port=host_port,
        session_dir=session_dir,
        control_dir=control_dir,
        reference_build_id=str(state.get("reference_build_id") or ""),
        reference_output_sha256=str(state.get("reference_output_sha256") or ""),
        error=str(state.get("error") or ""),
    )


def _allocate_reference_browser_port() -> AllocatedLoopbackPort:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    return AllocatedLoopbackPort(port)


def _require_safe_docker_loopback_publish() -> None:
    outcome = _run_process(
        ("docker", "version", "--format", "{{.Server.Version}}"),
        cwd=PROJECT_ROOT,
        timeout=15,
    )
    match = re.match(r"\s*(\d+)(?:\.|$)", outcome.stdout)
    if not outcome.succeeded or match is None:
        raise ProgramBenchError("Docker engine version could not be verified")
    if int(match.group(1)) < 28:
        raise ProgramBenchError(
            "isolated reference preview requires Docker Engine 28 or newer for safe loopback publishing"
        )


def _docker_inspect_object(
    kind: str, identity: str
) -> tuple[ProcessOutcome, dict[str, Any] | None]:
    command = (
        ("docker", "network", "inspect", identity)
        if kind == "network"
        else ("docker", "inspect", identity)
    )
    outcome = _run_process(command, cwd=PROJECT_ROOT, timeout=30)
    if not outcome.succeeded:
        return outcome, None
    try:
        payload = json.loads(outcome.stdout)
    except json.JSONDecodeError:
        return outcome, None
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        return outcome, None
    return outcome, dict(payload[0])


def _sanitized_reference_browser_network(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": str(payload.get("Id") or ""),
        "name": str(payload.get("Name") or ""),
        "driver": str(payload.get("Driver") or ""),
        "scope": str(payload.get("Scope") or ""),
        "internal": payload.get("Internal"),
        "attachable": payload.get("Attachable"),
        "ingress": payload.get("Ingress"),
    }


def _validate_reference_browser_network(
    payload: Mapping[str, Any], operation: InteractiveRuntimeOperation, network_id: str
) -> dict[str, Any]:
    evidence = _sanitized_reference_browser_network(payload)
    if (
        not re.fullmatch(r"[a-f0-9]{12,64}", network_id)
        or not evidence["id"].startswith(network_id)
        or evidence["name"] != operation.network_name
        or evidence["driver"] != "bridge"
        or evidence["scope"] != "local"
        or evidence["internal"] is not True
        or evidence["attachable"] is not False
        or evidence["ingress"] is not False
    ):
        raise ProgramBenchError("reference browser network violates the internal-network policy")
    return evidence


def _mount_source_matches(actual: str, expected: Path) -> bool:
    try:
        return os.path.normcase(str(Path(actual).resolve())) == os.path.normcase(
            str(expected.resolve())
        )
    except (OSError, ValueError):
        return False


def _reference_browser_tmpfs_valid(value: Mapping[str, Any]) -> bool:
    if set(value) != {"/tmp", "/dev/shm"}:
        return False
    expected_sizes = {
        "/tmp": {"size=512m", "size=536870912"},
        "/dev/shm": {"size=256m", "size=268435456"},
    }
    for target, options in value.items():
        flags = {flag.strip().casefold() for flag in str(options).split(",") if flag.strip()}
        size_flags = {flag for flag in flags if flag.startswith("size=")}
        if (
            not {"rw", "noexec", "nosuid"}.issubset(flags)
            or len(size_flags) != 1
            or not size_flags.issubset(expected_sizes[target])
            or flags - {"rw", "noexec", "nosuid"} - size_flags
        ):
            return False
    return True


def _sanitized_reference_browser_inspect(payload: Mapping[str, Any]) -> dict[str, Any]:
    config = payload.get("Config") if isinstance(payload.get("Config"), Mapping) else {}
    host = payload.get("HostConfig") if isinstance(payload.get("HostConfig"), Mapping) else {}
    state = payload.get("State") if isinstance(payload.get("State"), Mapping) else {}
    network_settings = (
        payload.get("NetworkSettings")
        if isinstance(payload.get("NetworkSettings"), Mapping)
        else {}
    )
    raw_networks = (
        network_settings.get("Networks")
        if isinstance(network_settings.get("Networks"), Mapping)
        else {}
    )
    raw_mounts = payload.get("Mounts") if isinstance(payload.get("Mounts"), list) else []
    return {
        "id": str(payload.get("Id") or ""),
        "image_id": str(payload.get("Image") or ""),
        "name": str(payload.get("Name") or ""),
        "platform": str(payload.get("Platform") or ""),
        "config": {
            "image": config.get("Image"),
            "user": config.get("User"),
            "cmd": config.get("Cmd"),
            "entrypoint": config.get("Entrypoint"),
            "working_dir": config.get("WorkingDir"),
            "env": sorted(
                str(item)
                for item in (config.get("Env") or ())
                if str(item).startswith(("HOME=", "GBB_NOVNC_ORIGIN="))
            ),
        },
        "host_config": {
            "network_mode": host.get("NetworkMode"),
            "ipc_mode": host.get("IpcMode"),
            "readonly_rootfs": host.get("ReadonlyRootfs"),
            "cap_drop": host.get("CapDrop"),
            "security_opt": host.get("SecurityOpt"),
            "memory": host.get("Memory"),
            "nano_cpus": host.get("NanoCpus"),
            "pids_limit": host.get("PidsLimit"),
            "tmpfs": host.get("Tmpfs"),
            "ulimits": host.get("Ulimits"),
            "port_bindings": host.get("PortBindings"),
        },
        "mounts": [
            {
                "type": item.get("Type"),
                "destination": item.get("Destination"),
                "rw": item.get("RW"),
                "source_sha256": _reference_browser_path_digest(Path(str(item.get("Source") or ""))),
            }
            for item in raw_mounts
            if isinstance(item, Mapping)
        ],
        "networks": sorted(str(name) for name in raw_networks),
        "state": {
            "status": state.get("Status"),
            "running": state.get("Running"),
            "oom_killed": state.get("OOMKilled"),
            "dead": state.get("Dead"),
            "exit_code": state.get("ExitCode"),
            "error": _bounded_text(str(state.get("Error") or ""), limit=1024),
            "started_at": state.get("StartedAt"),
            "finished_at": state.get("FinishedAt"),
        },
    }


def _validate_reference_browser_inspect(
    payload: Mapping[str, Any],
    operation: InteractiveRuntimeOperation,
    *,
    image: str,
    container_id: str,
    mounts: Mapping[str, tuple[Path, bool]],
    require_created: bool,
) -> dict[str, Any]:
    config = payload.get("Config") if isinstance(payload.get("Config"), Mapping) else {}
    host = payload.get("HostConfig") if isinstance(payload.get("HostConfig"), Mapping) else {}
    state = payload.get("State") if isinstance(payload.get("State"), Mapping) else {}
    network_settings = (
        payload.get("NetworkSettings")
        if isinstance(payload.get("NetworkSettings"), Mapping)
        else {}
    )
    networks = (
        network_settings.get("Networks")
        if isinstance(network_settings.get("Networks"), Mapping)
        else {}
    )
    raw_mounts = payload.get("Mounts") if isinstance(payload.get("Mounts"), list) else []
    actual_mounts = {
        str(item.get("Destination")): item
        for item in raw_mounts
        if isinstance(item, Mapping)
    }
    tmpfs = host.get("Tmpfs") if isinstance(host.get("Tmpfs"), Mapping) else {}
    port_bindings = (
        host.get("PortBindings") if isinstance(host.get("PortBindings"), Mapping) else {}
    )
    expected_binding = {
        "6080/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(operation.host_port)}]
    }
    ulimits = host.get("Ulimits") if isinstance(host.get("Ulimits"), list) else []
    cap_drop = {str(item).upper() for item in (host.get("CapDrop") or ())}
    security = {str(item) for item in (host.get("SecurityOpt") or ())}
    env = {str(item) for item in (config.get("Env") or ())}
    expected_env = {
        "HOME=/tmp",
        f"GBB_NOVNC_ORIGIN=http://127.0.0.1:{operation.host_port}",
    }
    mount_policy_ok = set(actual_mounts) == set(mounts) and all(
        actual_mounts[target].get("Type") == "bind"
        and bool(actual_mounts[target].get("RW")) is (not read_only)
        and _mount_source_matches(str(actual_mounts[target].get("Source") or ""), source)
        for target, (source, read_only) in mounts.items()
    )
    direct_image_id = image.startswith("sha256:")
    if (
        not re.fullmatch(r"[a-f0-9]{12,64}", container_id)
        or not str(payload.get("Id") or "").startswith(container_id)
        or str(payload.get("Name") or "") != f"/{operation.container_name}"
        or config.get("Image") != image
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", str(payload.get("Image") or ""))
        or (direct_image_id and payload.get("Image") != image)
        or config.get("User") != operation.container_user
        or tuple(str(item) for item in (config.get("Cmd") or ()))
        != ("python", "-m", "bench_builder.reference_browser", operation.operation)
        or config.get("Entrypoint") not in (None, [])
        or config.get("WorkingDir") != "/reference"
        or not expected_env.issubset(env)
        or host.get("NetworkMode") != operation.network_name
        or host.get("IpcMode") != "none"
        or host.get("ReadonlyRootfs") is not True
        or cap_drop != {"ALL"}
        or not any(item.startswith("no-new-privileges") for item in security)
        or host.get("Memory") != 2 * 1024 * 1024 * 1024
        or host.get("NanoCpus") != 2_000_000_000
        or host.get("PidsLimit") != 512
        or not _reference_browser_tmpfs_valid(tmpfs)
        or ulimits != [{"Name": "nofile", "Hard": 1024, "Soft": 1024}]
        or port_bindings != expected_binding
        or set(networks) != {operation.network_name}
        or not mount_policy_ok
        or (
            require_created
            and (state.get("Status") != "created" or state.get("Running") is not False)
        )
    ):
        raise ProgramBenchError(
            "reference browser inspect evidence violates the isolated viewer policy"
        )
    return _sanitized_reference_browser_inspect(payload)


def _docker_object_absent(kind: str, identity: str) -> bool:
    outcome, payload = _docker_inspect_object(kind, identity)
    if payload is not None or outcome.returncode != 1:
        return False
    diagnostic = f"{outcome.stdout}\n{outcome.stderr}".casefold()
    return ("no such" in diagnostic or "not found" in diagnostic) and identity[:12].casefold() in diagnostic


def _reference_browser_artifacts(session: ReferenceBrowserSession) -> dict[str, Any]:
    required = {
        "play": ("play.diagnostics.json",),
        "record": (
            "recording.jsonl",
            "recording.webm",
            "input.jsonl",
            "session_metadata.json",
            "recording.trace.zip",
            "recording.png",
            "recording.diagnostics.json",
        ),
        "replay": ("replay.trace.zip", "replay.png", "replay.diagnostics.json"),
    }.get(session.mode, ())
    evidence: dict[str, Any] = {}
    _reject_links(session.session_dir, label="reference browser session artifacts")
    for name in required:
        path = session.session_dir / name
        if not path.is_file() or path.stat().st_size < 1:
            raise ProgramBenchError(f"reference browser artifact is missing or empty: {name}")
        evidence[name] = {
            "sha256": _sha256_stable_file(path),
            "size_bytes": path.stat().st_size,
        }
    if session.mode == "record":
        metadata = _read_json(session.session_dir / "session_metadata.json")
        if metadata.get("status") != "complete":
            raise ProgramBenchError("reference recording metadata does not confirm completion")
    return evidence


def _destroy_reference_browser_token(control_dir: Path) -> None:
    token_path = control_dir / "novnc.tokens"
    try:
        token_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    token_path.unlink(missing_ok=True)
    try:
        control_dir.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        control_dir.rmdir()
    except OSError:
        pass


def _write_reference_browser_terminal_state(
    task: ProgramBenchTask,
    state: Mapping[str, Any],
    *,
    root: Path,
    discarded: bool = False,
) -> ReferenceBrowserSession:
    session = _reference_browser_session_from_state(task, state, root=root)
    _post_outcome, post_raw = _docker_inspect_object("container", session.container_id)
    post_evidence = (
        _sanitized_reference_browser_inspect(post_raw)
        if isinstance(post_raw, Mapping)
        else None
    )
    immutable_post_valid = bool(
        isinstance(post_evidence, Mapping)
        and all(
            post_evidence.get(key) == (state.get("pre_start") or {}).get(key)
            for key in (
                "id",
                "image_id",
                "name",
                "platform",
                "config",
                "host_config",
                "mounts",
                "networks",
            )
        )
    )
    exit_ok = bool(
        immutable_post_valid
        and post_evidence.get("id") == str((state.get("pre_start") or {}).get("id") or "")
        and isinstance(post_evidence.get("state"), Mapping)
        and post_evidence["state"].get("status") in {"exited", "dead"}
        and post_evidence["state"].get("running") is False
        and post_evidence["state"].get("oom_killed") is False
        and post_evidence["state"].get("exit_code") == 0
    )
    container_cleanup = _docker_object_absent("container", session.container_id)
    if not container_cleanup:
        container_rm = _run_process(
            ("docker", "rm", "--force", session.container_id),
            cwd=PROJECT_ROOT,
            timeout=30,
        )
        container_cleanup = container_rm.succeeded and _docker_object_absent(
            "container", session.container_id
        )
    network_cleanup = _docker_object_absent("network", session.network_id)
    if not network_cleanup:
        network_rm = _run_process(
            ("docker", "network", "rm", session.network_id),
            cwd=PROJECT_ROOT,
            timeout=30,
        )
        network_cleanup = network_rm.succeeded and _docker_object_absent(
            "network", session.network_id
        )
    try:
        artifacts = _reference_browser_artifacts(session) if exit_ok and not discarded else {}
        artifact_error = ""
    except ProgramBenchError as exc:
        artifacts = {}
        artifact_error = str(exc)
    cleanup_confirmed = container_cleanup and network_cleanup
    verified = exit_ok and cleanup_confirmed and bool(artifacts) and not discarded
    finished_at = datetime.now(timezone.utc).isoformat()
    attestation = {
        "schema": _REFERENCE_BROWSER_ATTESTATION_SCHEMA,
        "status": "verified" if verified else "discarded" if discarded else "incomplete",
        "task_id": task.task_id,
        "session_id": session.session_id,
        "mode": session.mode,
        "evaluator_image": state.get("evaluator_image"),
        "operation_sha256": state.get("operation_sha256"),
        "reference_build_id": session.reference_build_id,
        "reference_output_sha256": session.reference_output_sha256,
        "network": state.get("network"),
        "pre_start": state.get("pre_start"),
        "post_exit": post_evidence,
        "container_cleanup_confirmed": container_cleanup,
        "network_cleanup_confirmed": network_cleanup,
        "cleanup_confirmed": cleanup_confirmed,
        "artifacts": artifacts,
        "finished_at": finished_at,
    }
    _write_json(_reference_browser_attestation_path(session.session_dir), attestation)
    _destroy_reference_browser_token(session.control_dir)
    terminal = {
        **dict(state),
        "status": "complete" if verified else "discarded" if discarded else "failed",
        "stopped_at": finished_at,
        "error": "" if verified else artifact_error or "isolated browser cleanup or exit evidence is incomplete",
    }
    _write_json(_reference_browser_state_path(task), terminal)
    if session.mode == "record":
        _write_recording_descriptor(
            session.session_dir,
            session_id=session.session_id,
            track_id=session.track_id,
            status="complete" if verified else "failed",
            started_at=session.started_at,
            stopped_at=finished_at,
            reference_build_id=session.reference_build_id,
            reference_output_sha256=session.reference_output_sha256,
        )
        _write_json(
            _recording_state_path(task),
            {
                "status": "stopped" if verified else "failed",
                "session_id": session.session_id,
                "track_id": session.track_id,
                "started_at": session.started_at,
                "stopped_at": finished_at,
                "error": terminal["error"],
            },
        )
    return _reference_browser_session_from_state(task, terminal, root=root)


def current_reference_browser_session(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT
) -> ReferenceBrowserSession | None:
    """Poll one durable detached viewer session and finalize terminal resources."""

    state = _read_reference_browser_state(task)
    if not state:
        return None
    session = _reference_browser_session_from_state(task, state, root=root)
    if not session.active:
        return session
    _outcome, payload = _docker_inspect_object("container", session.container_id)
    if not isinstance(payload, Mapping):
        return session
    container_state = payload.get("State") if isinstance(payload.get("State"), Mapping) else {}
    if container_state.get("Running") is True:
        if state.get("status") == "starting":
            state = {**state, "status": "running"}
            _write_json(_reference_browser_state_path(task), state)
        return _reference_browser_session_from_state(task, state, root=root)
    if container_state.get("Status") in {"exited", "dead"}:
        return _write_reference_browser_terminal_state(task, state, root=root)
    return session


def _reference_browser_viewer_url_for_session(session: ReferenceBrowserSession) -> str:
    token_path = session.control_dir / "novnc.tokens"
    try:
        line = token_path.read_text(encoding="utf-8").strip()
        token, separator, target = line.partition(": ")
    except (OSError, UnicodeError) as exc:
        raise ProgramBenchError("isolated viewer credential is unavailable") from exc
    if not separator or target != "127.0.0.1:5900":
        raise ProgramBenchError("isolated viewer credential is invalid")
    return novnc_viewer_url(
        f"http://127.0.0.1:{session.host_port}/vnc.html", token
    )


def _lite_reference_play_state_path(root: Path, task: ProgramBenchTask) -> Path:
    return _reference_operation_dir(root, task) / "play-session.json"


def _read_lite_reference_play_state(
    task: ProgramBenchTask, *, root: Path
) -> dict[str, Any]:
    path = _lite_reference_play_state_path(root, task)
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        payload = _read_json(path)
    except ProgramBenchError:
        return {}
    if (
        payload.get("schema") != _REFERENCE_PLAY_SCHEMA
        or payload.get("task_id") != task.task_id
        or payload.get("execution_mode") != "lite"
    ):
        return {}
    return payload


def _lite_reference_play_session_from_state(
    task: ProgramBenchTask, state: Mapping[str, Any], *, root: Path
) -> ReferencePlaySession:
    session_id = _safe_id(str(state.get("session_id") or ""), "play session id")
    operation_root = _reference_operation_dir(root, task).resolve()
    session_dir = _inside(operation_root, str(state.get("session_path") or ""))
    try:
        host_port = int(state.get("host_port"))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("reference play host port is invalid") from exc
    AllocatedLoopbackPort(host_port)
    status = str(state.get("status") or "unknown")
    return ReferencePlaySession(
        session_id=session_id,
        execution_mode="lite",
        viewer_kind="webgame",
        status=status,
        host_port=host_port,
        viewer_url=(
            f"http://127.0.0.1:{host_port}/index.html"
            if status in _REFERENCE_BROWSER_ACTIVE
            else ""
        ),
        started_at=str(state.get("started_at") or ""),
        stopped_at=str(state.get("stopped_at") or ""),
        session_dir=session_dir,
        reference_build_id=str(state.get("reference_build_id") or ""),
        reference_output_sha256=str(state.get("reference_output_sha256") or ""),
        error=str(state.get("error") or ""),
    )


def _reference_preview_health(session: ReferencePlaySession) -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", session.host_port, timeout=0.5)
    try:
        connection.request("GET", "/__gbb_health")
        response = connection.getresponse()
        body = response.read(4097)
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()
    if response.status != 200 or len(body) > 4096:
        return False
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return bool(
        isinstance(payload, Mapping)
        and payload.get("status") == "ok"
        and payload.get("session_id") == session.session_id
        and payload.get("output_sha256") == session.content_sha256
    )


def _wake_reference_preview(host_port: int) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", host_port, timeout=0.5)
    try:
        connection.request("GET", "/__gbb_health")
        response = connection.getresponse()
        response.read(4097)
    except (OSError, http.client.HTTPException):
        pass
    finally:
        connection.close()


def _start_lite_reference_preview_process(
    *,
    runtime_root: Path,
    session_dir: Path,
    session_id: str,
    output_sha256: str,
    host_port: int,
) -> int:
    log_path = session_dir / "preview.log"
    command = (
        sys.executable,
        "-m",
        "bench_builder.reference_preview_server",
        "--root",
        str(runtime_root),
        "--port",
        str(host_port),
        "--stop-signal",
        str(session_dir / "stop.json"),
        "--session-id",
        session_id,
        "--output-sha256",
        output_sha256,
    )
    if same_location(runtime_root.resolve(), (session_dir / "runtime").resolve()):
        command += ("--cleanup-runtime",)
    process_options: dict[str, Any] = {}
    if os.name == "nt":
        process_options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        process_options["start_new_session"] = True
    with log_path.open("a", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                **process_options,
            )
        except OSError as exc:
            raise ProgramBenchError(f"could not start embedded reference preview: {exc}") from exc
    return int(process.pid)


def _reference_play_from_browser_session(
    session: ReferenceBrowserSession,
) -> ReferencePlaySession:
    return ReferencePlaySession(
        session_id=session.session_id,
        execution_mode="docker",
        viewer_kind="novnc",
        status=session.status,
        host_port=session.host_port,
        viewer_url=(
            _reference_browser_viewer_url_for_session(session) if session.active else ""
        ),
        started_at=session.started_at,
        stopped_at=session.stopped_at,
        session_dir=session.session_dir,
        reference_build_id=session.reference_build_id,
        reference_output_sha256=session.reference_output_sha256,
        error=session.error,
    )


def current_reference_play_session(
    task: ProgramBenchTask,
    *,
    mode: str = "docker",
    root: Path = RUN_ROOT,
) -> ReferencePlaySession | None:
    """Return the active or most recent embedded WebGame play session."""

    if mode not in {"docker", "lite"}:
        raise ValueError("reference play mode must be docker or lite")
    if not uses_isolated_reference_browser(task):
        return None
    if mode == "docker":
        browser = current_reference_browser_session(task, root=root)
        if browser is None or browser.mode != "play":
            return None
        return _reference_play_from_browser_session(browser)

    state = _read_lite_reference_play_state(task, root=root)
    if not state:
        return None
    session = _lite_reference_play_session_from_state(task, state, root=root)
    if not session.active:
        return session
    if _reference_preview_health(session):
        if session.status == "starting":
            state = {**state, "status": "running"}
            _write_json(_lite_reference_play_state_path(root, task), state)
            session = _lite_reference_play_session_from_state(task, state, root=root)
        return session
    terminal_status = "stopped" if session.status == "stop_requested" else "failed"
    state = {
        **state,
        "status": terminal_status,
        "stopped_at": datetime.now(timezone.utc).isoformat(),
        "error": "" if terminal_status == "stopped" else "embedded reference preview exited",
    }
    _write_json(_lite_reference_play_state_path(root, task), state)
    return _lite_reference_play_session_from_state(task, state, root=root)


def preflight_reference_play(
    task: ProgramBenchTask, *, mode: str = "docker"
) -> tuple[str, ...]:
    """Return blockers for the unified embedded Play reference action."""

    if mode not in {"docker", "lite"}:
        raise ValueError("reference play mode must be docker or lite")
    if not uses_isolated_reference_browser(task):
        return ()
    if mode == "docker":
        return preflight_reference_browser(task, mode=mode)
    blockers: list[str] = []
    try:
        _require_indexed_workflow(task)
        current = current_reference_build(task)
        if current is None:
            raise ProgramBenchError("a current retained reference build is required")
        if webgame_runtime_root(current.runtime_dir) is None:
            raise ProgramBenchError("current reference build is not browser-ready")
    except ProgramBenchError as exc:
        blockers.append(str(exc))
    return tuple(dict.fromkeys(blockers))


def start_lite_reference_play_session(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT
) -> ReferencePlaySession:
    """Start a loopback-only static preview for the embedded Lite player."""

    if not uses_isolated_reference_browser(task):
        raise ProgramBenchError("embedded Lite play requires an indexed WebGame task")
    active = current_reference_play_session(task, mode="lite", root=root)
    if active is not None and active.active:
        raise ProgramBenchError(f"reference play session {active.session_id} is already active")
    blockers = preflight_reference_play(task, mode="lite")
    if blockers:
        raise ProgramBenchError("reference play preflight failed: " + "; ".join(blockers))
    reference_build = current_reference_build(task)
    if reference_build is None:
        raise ProgramBenchError("reference play requires a current retained reference build")
    runtime_root = webgame_runtime_root(reference_build.runtime_dir)
    if runtime_root is None:
        raise ProgramBenchError("current reference build is not browser-ready")

    host_port = int(_allocate_reference_browser_port())
    session_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f-play-preview")
    operation_root = _reference_operation_dir(root, task)
    session_dir = operation_root / "interactive" / session_id / "session"
    session_dir.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc).isoformat()
    state: dict[str, Any] = {
        "schema": _REFERENCE_PLAY_SCHEMA,
        "task_id": task.task_id,
        "session_id": session_id,
        "execution_mode": "lite",
        "status": "starting",
        "host_port": host_port,
        "session_path": session_dir.relative_to(operation_root).as_posix(),
        "started_at": started_at,
        "stopped_at": "",
        "reference_build_id": reference_build.build_id,
        "reference_output_sha256": reference_build.output_sha256,
        "error": "",
    }
    state["pid"] = _start_lite_reference_preview_process(
        runtime_root=runtime_root,
        session_dir=session_dir,
        session_id=session_id,
        output_sha256=reference_build.output_sha256,
        host_port=host_port,
    )
    state_path = _lite_reference_play_state_path(root, task)
    _write_json(state_path, state)
    session = _lite_reference_play_session_from_state(task, state, root=root)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if _reference_preview_health(session):
            running = {**state, "status": "running"}
            _write_json(state_path, running)
            return _lite_reference_play_session_from_state(task, running, root=root)
        time.sleep(0.1)

    _write_json(session_dir / "stop.json", {"action": "stop"})
    _wake_reference_preview(host_port)
    log_path = session_dir / "preview.log"
    diagnostic = (
        _bounded_text(log_path.read_text(encoding="utf-8", errors="replace"))
        if log_path.is_file()
        else "preview process produced no log"
    )
    failed = {
        **state,
        "status": "failed",
        "stopped_at": datetime.now(timezone.utc).isoformat(),
        "error": diagnostic,
    }
    _write_json(state_path, failed)
    raise ProgramBenchError("embedded reference preview did not become ready: " + diagnostic)


def stop_reference_play_session(
    task: ProgramBenchTask,
    *,
    mode: str = "docker",
    root: Path = RUN_ROOT,
) -> ReferencePlaySession:
    """Stop the current embedded Play reference session through one mode-neutral API."""

    if mode not in {"docker", "lite"}:
        raise ValueError("reference play mode must be docker or lite")
    current = current_reference_play_session(task, mode=mode, root=root)
    if current is None:
        raise ProgramBenchError("no embedded reference play session exists")
    if not current.active:
        return current
    if mode == "docker":
        stopped = signal_reference_browser_session(task, action="stop", root=root)
        return _reference_play_from_browser_session(stopped)

    if current.session_dir is None:
        raise ProgramBenchError("embedded reference play session path is unavailable")
    state = _read_lite_reference_play_state(task, root=root)
    _write_json(current.session_dir / "stop.json", {"action": "stop"})
    _wake_reference_preview(current.host_port)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _reference_preview_health(current):
        time.sleep(0.1)
    stopped = not _reference_preview_health(current)
    terminal = {
        **state,
        "status": "stopped" if stopped else "stop_requested",
        "stopped_at": datetime.now(timezone.utc).isoformat() if stopped else "",
        "error": "" if stopped else "embedded reference preview is still stopping",
    }
    _write_json(_lite_reference_play_state_path(root, task), terminal)
    return _lite_reference_play_session_from_state(task, terminal, root=root)


_CANDIDATE_PLAY_SCHEMA = "program-bench.candidate-play-session.v1"


def _candidate_play_state_path(run: ProgramBenchRun) -> Path:
    return run.run_dir / "candidate-play-session.json"


def _read_candidate_play_state(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
) -> dict[str, Any]:
    path = _candidate_play_state_path(run)
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        payload = _read_json(path)
    except ProgramBenchError:
        return {}
    if (
        payload.get("schema") != _CANDIDATE_PLAY_SCHEMA
        or payload.get("task_id") != task.task_id
        or payload.get("run_id") != run.run_id
        or payload.get("execution_mode") != "lite"
    ):
        return {}
    return payload


def _candidate_play_session_from_state(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
    state: Mapping[str, Any],
) -> ReferencePlaySession:
    session_id = _safe_id(str(state.get("session_id") or ""), "play session id")
    session_dir = _inside(run.run_dir.resolve(), str(state.get("session_path") or ""))
    try:
        host_port = int(state.get("host_port"))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("candidate play host port is invalid") from exc
    AllocatedLoopbackPort(host_port)
    status = str(state.get("status") or "unknown")
    content_sha256 = str(state.get("candidate_tree_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", content_sha256):
        raise ProgramBenchError("candidate play content digest is invalid")
    return ReferencePlaySession(
        session_id=session_id,
        execution_mode="lite",
        viewer_kind="webgame",
        status=status,
        host_port=host_port,
        viewer_url=(
            f"http://127.0.0.1:{host_port}/index.html"
            if status in _REFERENCE_BROWSER_ACTIVE
            else ""
        ),
        started_at=str(state.get("started_at") or ""),
        stopped_at=str(state.get("stopped_at") or ""),
        session_dir=session_dir,
        reference_build_id=run.run_id,
        reference_output_sha256=content_sha256,
        error=str(state.get("error") or ""),
        subject="candidate",
        task_id=task.task_id,
        run_id=run.run_id,
        content_sha256=content_sha256,
    )


def current_candidate_play_session(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
) -> ReferencePlaySession | None:
    """Return the selected run's loopback candidate preview session."""

    if run.task_id != task.task_id:
        raise ProgramBenchError("candidate preview run belongs to a different task")
    state = _read_candidate_play_state(task, run)
    if not state:
        return None
    session = _candidate_play_session_from_state(task, run, state)
    if not session.active:
        return session
    if _reference_preview_health(session):
        if session.status == "starting":
            state = {**state, "status": "running"}
            _write_json(_candidate_play_state_path(run), state)
            return _candidate_play_session_from_state(task, run, state)
        return session
    terminal_status = "stopped" if session.status == "stop_requested" else "failed"
    terminal = {
        **state,
        "status": terminal_status,
        "stopped_at": datetime.now(timezone.utc).isoformat(),
        "error": (
            ""
            if terminal_status == "stopped"
            else "candidate preview process exited"
        ),
    }
    _write_json(_candidate_play_state_path(run), terminal)
    return _candidate_play_session_from_state(task, run, terminal)


def preflight_candidate_play(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
) -> tuple[str, ...]:
    """Return blockers for a retained candidate's loopback preview."""

    blockers: list[str] = []
    try:
        if run.task_id != task.task_id:
            raise ProgramBenchError("candidate preview run belongs to a different task")
        if run.result_path.resolve() != (run.run_dir / RESULT_NAME).resolve():
            raise ProgramBenchError("candidate preview result path is invalid")
        # Preview inspects retained work, including interrupted or failed builds.
        # Completion/evaluation acceptance is independent of whether it can run.
        # The disposable snapshot is validated before its server starts.
        runtime_root = _candidate_web_root(task, run.run_dir / "candidate")
        if not (runtime_root / "index.html").is_file() and not (
            task.engine == "godot" and (run.run_dir / "candidate/project.godot").is_file()
        ):
            raise ProgramBenchError("candidate preview is not browser-ready")
    except (OSError, ProgramBenchError, ValueError) as exc:
        blockers.append(str(exc))
    return tuple(dict.fromkeys(blockers))


def _stop_other_candidate_play_sessions(run: ProgramBenchRun) -> None:
    """Stop any other active candidate server before switching experiments."""

    run_root = run.run_dir.parent.parent
    for state_path in run_root.glob("*/*/candidate-play-session.json"):
        if state_path == _candidate_play_state_path(run):
            continue
        try:
            state = _read_json(state_path)
        except ProgramBenchError:
            continue
        if (
            state.get("schema") != _CANDIDATE_PLAY_SCHEMA
            or state.get("status") not in _REFERENCE_BROWSER_ACTIVE
        ):
            continue
        other_run_dir = state_path.parent
        try:
            session_dir = _inside(
                other_run_dir.resolve(),
                str(state.get("session_path") or ""),
            )
            host_port = int(state.get("host_port"))
            AllocatedLoopbackPort(host_port)
        except (OSError, ProgramBenchError, TypeError, ValueError):
            continue
        _write_json(session_dir / "stop.json", {"action": "stop"})
        _wake_reference_preview(host_port)
        terminal = {
            **state,
            "status": "stopped",
            "stopped_at": datetime.now(timezone.utc).isoformat(),
            "error": "",
        }
        _write_json(state_path, terminal)


_CANDIDATE_PLAY_LOCK = threading.Lock()


def _one_candidate_play_change_at_a_time(function):
    """Keep a stop from sweeping the snapshot of a start that has not written its state yet."""

    @wraps(function)
    def change(task: ProgramBenchTask, run: ProgramBenchRun) -> ReferencePlaySession:
        with _CANDIDATE_PLAY_LOCK:
            return function(task, run)

    return change


def _remove_unserved_play_snapshots(task: ProgramBenchTask, run: ProgramBenchRun) -> None:
    """Delete this run's play snapshots that no active session serves.

    A preview server removes its own snapshot when it stops. One that was killed, or that
    could not delete a file it still held, leaves ``interactive/play-*/runtime`` behind.
    """

    interactive = run.run_dir / "interactive"
    if _leaf_is_link(interactive) or not interactive.is_dir():
        return
    state = _read_candidate_play_state(task, run)
    served = (
        Path(str(state.get("session_path") or "")).name
        if state.get("status") in _REFERENCE_BROWSER_ACTIVE
        else ""
    )
    for session_dir in interactive.glob("play-*"):
        snapshot = session_dir / "runtime"
        if (
            session_dir.name == served
            or _leaf_is_link(session_dir)
            or _leaf_is_link(snapshot)
            or not snapshot.is_dir()
        ):
            continue
        shutil.rmtree(_host_io_path(snapshot), ignore_errors=True)


def _copy_candidate_preview_snapshot(
    runtime_root: Path, snapshot_root: Path, *, engine: str = "webgame"
) -> None:
    """Copy only files that the retained browser preview can actually serve."""

    ignored = (*_SHELL_DIGEST_EXCLUSIONS, "node_modules", ".git", ".godot")
    generated_exports = set()
    if engine.casefold() == "godot" and (runtime_root / "project.godot").is_file():
        # Exclude recognizable exports, without guessing that arbitrary asset
        # directories named "build" or "dist" are disposable.
        generated_exports = {
            child.name for child in runtime_root.iterdir()
            if child.is_dir() and (child / "index.html").is_file()
            and any(child.glob("*.pck")) and any(child.glob("*.wasm"))
        }

    source_root = _host_io_path(runtime_root)

    def ignore(directory, names):
        excluded = set(shutil.ignore_patterns(*ignored)(directory, names))
        if os.fspath(directory) == os.fspath(source_root):
            excluded.update(generated_exports)
            # Root verification is the Builder's own test output, kept out of the served game: old
            # replays copied recursively reach gigabytes as a run grows. Identically named
            # directories inside runtime assets are not excluded.
            excluded.add("verification")
        return excluded

    shutil.copytree(
        source_root,
        _host_io_path(snapshot_root),
        symlinks=False,
        ignore=ignore,
    )
    if engine.casefold() == "godot":
        return
    source_modules = runtime_root / "node_modules"
    if not source_modules.is_dir():
        return
    three = source_modules / "three"
    if not three.is_dir():
        return
    for relative in _CANDIDATE_PREVIEW_THREE_PATHS:
        source = three / Path(relative)
        if not source.exists():
            continue
        _reject_links(source, label=f"candidate preview dependency three/{relative}")
        destination = snapshot_root / "node_modules" / "three" / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(
                _host_io_path(source),
                _host_io_path(destination),
                symlinks=False,
            )
        else:
            shutil.copy2(_host_io_path(source), _host_io_path(destination))


@_one_candidate_play_change_at_a_time
def start_candidate_play_session(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
) -> ReferencePlaySession:
    """Serve one retained WebGame candidate through the shared Lite player."""

    blockers = preflight_candidate_play(task, run)
    if blockers:
        raise ProgramBenchError("candidate preview preflight failed: " + "; ".join(blockers))
    active = current_candidate_play_session(task, run)
    _remove_unserved_play_snapshots(task, run)
    if active is not None and active.active:
        return active
    _stop_other_candidate_play_sessions(run)
    candidate = run.run_dir / "candidate"
    runtime_root = candidate if task.engine == "godot" else _candidate_web_root(task, candidate)
    host_port = int(_allocate_reference_browser_port())
    session_id = datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S-%f-candidate-preview"
    )
    session_dir = run.run_dir / "interactive" / f"play-{secrets.token_hex(4)}"
    session_dir.mkdir(parents=True, exist_ok=False)
    snapshot_root = session_dir / "runtime"
    try:
        if task.engine == "godot" and (runtime_root / "project.godot").is_file():
            from bench_builder.evaluation.optional_backend import require_backend
            export_project_web = require_backend().export_project_web
            with tempfile.TemporaryDirectory(prefix="gbb-preview-godot-") as temporary:
                source = Path(temporary) / "source"
                _copy_candidate_preview_snapshot(runtime_root, source, engine=task.engine)
                export_project_web(source, snapshot_root)
        else:
            _copy_candidate_preview_snapshot(runtime_root, snapshot_root, engine=task.engine)
        snapshot_io_root = _host_io_path(snapshot_root)
        _validate_static_runtime(snapshot_io_root, label="candidate preview snapshot")
        candidate_digest = _governed_tree_sha256(snapshot_io_root)
    except BaseException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise
    state: dict[str, Any] = {
        "schema": _CANDIDATE_PLAY_SCHEMA,
        "task_id": task.task_id,
        "run_id": run.run_id,
        "session_id": session_id,
        "execution_mode": "lite",
        "status": "starting",
        "host_port": host_port,
        "session_path": session_dir.relative_to(run.run_dir).as_posix(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "stopped_at": "",
        "candidate_tree_sha256": candidate_digest,
        "error": "",
    }
    state["pid"] = _start_lite_reference_preview_process(
        runtime_root=_host_io_path(snapshot_root),
        session_dir=session_dir,
        session_id=session_id,
        output_sha256=candidate_digest,
        host_port=host_port,
    )
    state_path = _candidate_play_state_path(run)
    _write_json(state_path, state)
    session = _candidate_play_session_from_state(task, run, state)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if _reference_preview_health(session):
            running = {**state, "status": "running"}
            _write_json(state_path, running)
            return _candidate_play_session_from_state(task, run, running)
        time.sleep(0.1)
    _write_json(session_dir / "stop.json", {"action": "stop"})
    _wake_reference_preview(host_port)
    failed = {
        **state,
        "status": "failed",
        "stopped_at": datetime.now(timezone.utc).isoformat(),
        "error": "candidate preview process did not become ready",
    }
    _write_json(state_path, failed)
    raise ProgramBenchError("candidate preview did not become ready")


@_one_candidate_play_change_at_a_time
def stop_candidate_play_session(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
) -> ReferencePlaySession:
    """Stop one candidate preview through the shared stop-signal contract."""

    current = current_candidate_play_session(task, run)
    if current is None:
        raise ProgramBenchError("no candidate preview session exists")
    if not current.active:
        _remove_unserved_play_snapshots(task, run)
        return current
    if current.session_dir is None:
        raise ProgramBenchError("candidate preview session path is unavailable")
    state = _read_candidate_play_state(task, run)
    _write_json(current.session_dir / "stop.json", {"action": "stop"})
    _wake_reference_preview(current.host_port)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _reference_preview_health(current):
        time.sleep(0.1)
    stopped = not _reference_preview_health(current)
    terminal = {
        **state,
        "status": "stopped" if stopped else "stop_requested",
        "stopped_at": datetime.now(timezone.utc).isoformat() if stopped else "",
        "error": "" if stopped else "candidate preview is still stopping",
    }
    _write_json(_candidate_play_state_path(run), terminal)
    _remove_unserved_play_snapshots(task, run)
    return _candidate_play_session_from_state(task, run, terminal)


def preflight_reference_browser(
    task: ProgramBenchTask, *, mode: str = "docker"
) -> tuple[str, ...]:
    """Return indexed preview blockers without consulting host Playwright."""

    if mode not in {"docker", "lite"}:
        raise ValueError("reference browser mode must be docker or lite")
    if not uses_isolated_reference_browser(task):
        return ()
    blockers: list[str] = []
    if mode == "docker" and not _docker_server_available():
        blockers.append("Docker daemon is unavailable")
    try:
        _require_indexed_workflow(task)
        current = current_reference_build(task)
        if current is None:
            raise ProgramBenchError("a current retained reference build is required")
        if mode == "docker":
            image = str(task.manifest.get("evaluator", {}).get("image") or "")
            from bench_builder.runtime_bootstrap import validate_reference_browser_runtime_lock

            validate_reference_browser_runtime_lock(
                task,
                evaluator_image=image,
                builder_image=current.image,
            )
        else:
            adapter = _runtime_adapter(task)
            preflight = adapter.preflight(
                project=current.runtime_dir,
                artifacts=RUN_ROOT / "reference" / task.task_id,
            )
            if not preflight.ready:
                blockers.extend(preflight.diagnostics)
    except ProgramBenchError as exc:
        blockers.append(str(exc))
    return tuple(dict.fromkeys(blockers))


def start_reference_browser_session(
    task: ProgramBenchTask,
    *,
    mode: str,
    track_id: str = "",
    track: Path | None = None,
    root: Path = RUN_ROOT,
) -> ReferenceBrowserSession:
    """Create, attest, and start a detached isolated noVNC reference session."""

    if not uses_isolated_reference_browser(task):
        raise ProgramBenchError("isolated reference sessions require an indexed WebGame task")
    if mode not in {"play", "record", "replay"}:
        raise ValueError("reference browser mode must be play, record, or replay")
    active = current_reference_browser_session(task, root=root)
    if active is not None and active.active:
        raise ProgramBenchError(f"reference browser session {active.session_id} is already active")
    blockers = preflight_reference_browser(task)
    if blockers:
        raise ProgramBenchError("reference browser preflight failed: " + "; ".join(blockers))
    _require_safe_docker_loopback_publish()
    reference_build = current_reference_build(task)
    if reference_build is None:
        raise ProgramBenchError("reference browser requires a current retained reference build")
    evaluator_image = str(task.manifest.get("evaluator", {}).get("image") or "")
    image = ImmutableContainerImage(evaluator_image)
    user = NonRootContainerUser(_container_user())
    port = _allocate_reference_browser_port()
    identifier = _safe_id(track_id or "reference", "track id")
    session_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f") + f"-{mode}-{identifier}"
    operation_root = _reference_operation_dir(root, task)
    if mode == "record":
        session_dir = _recording_session_dir(root, task, session_id)
    else:
        session_dir = operation_root / "interactive" / session_id / "session"
    control_dir = operation_root / "controls" / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    control_dir.mkdir(parents=True, exist_ok=False)
    _make_unprivileged_tree_writable(session_dir, user=str(user))
    token = secrets.token_urlsafe(32)
    token_path = control_dir / "novnc.tokens"
    token_path.write_text(novnc_token_file_payload(token), encoding="utf-8")
    try:
        control_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        token_path.chmod(stat.S_IRUSR)
    except OSError:
        pass
    container_name = "gbb-reference-" + hashlib.sha256(
        f"{task.task_id}:{session_id}".encode("utf-8")
    ).hexdigest()[:20]
    adapter = _runtime_adapter(task)
    operation: InteractiveRuntimeOperation = adapter.interactive_operation(
        mode,
        project=reference_build.runtime_dir,
        session=session_dir,
        control=control_dir,
        track=track,
        image=image,
        port=port,
        user=user,
        container_name=container_name,
    )
    operation_payload = operation.to_dict()
    if token in json.dumps(operation_payload, ensure_ascii=False):
        raise ProgramBenchError("isolated viewer credential leaked into operation evidence")
    network_id = ""
    container_id = ""
    try:
        network_create = _run_process(
            operation.network_create_argv, cwd=PROJECT_ROOT, timeout=30
        )
        network_id = network_create.stdout.strip().splitlines()[-1] if network_create.stdout.strip() else ""
        network_outcome, network_raw = _docker_inspect_object("network", network_id)
        if not network_create.succeeded or not network_outcome.succeeded or network_raw is None:
            raise ProgramBenchError("isolated reference network creation failed")
        network_evidence = _validate_reference_browser_network(
            network_raw, operation, network_id
        )
        created = _run_process(operation.container_argv, cwd=PROJECT_ROOT, timeout=60)
        container_id = created.stdout.strip().splitlines()[-1] if created.stdout.strip() else ""
        inspect_outcome, pre_raw = _docker_inspect_object("container", container_id)
        if not created.succeeded or not inspect_outcome.succeeded or pre_raw is None:
            raise ProgramBenchError("isolated reference container creation failed")
        expected_mounts: dict[str, tuple[Path, bool]] = {
            "/reference": (reference_build.runtime_dir, True),
            "/session": (session_dir, False),
            "/control": (control_dir, True),
        }
        if track is not None:
            expected_mounts["/track/trajectory.jsonl"] = (track, True)
        pre_evidence = _validate_reference_browser_inspect(
            pre_raw,
            operation,
            image=evaluator_image,
            container_id=container_id,
            mounts=expected_mounts,
            require_created=True,
        )
        started_at = datetime.now(timezone.utc).isoformat()
        state = {
            "schema": _REFERENCE_BROWSER_SCHEMA,
            "task_id": task.task_id,
            "session_id": session_id,
            "mode": mode,
            "status": "starting",
            "track_id": identifier,
            "started_at": started_at,
            "stopped_at": "",
            "session_path": session_dir.relative_to(operation_root).as_posix(),
            "control_path": control_dir.relative_to(operation_root).as_posix(),
            "container_id": container_id,
            "network_id": network_id,
            "container_name": operation.container_name,
            "network_name": operation.network_name,
            "host_port": operation.host_port,
            "evaluator_image": evaluator_image,
            "operation_sha256": _json_digest(operation_payload),
            "reference_build_id": reference_build.build_id,
            "reference_output_sha256": reference_build.output_sha256,
            "network": network_evidence,
            "pre_start": pre_evidence,
        }
        _write_json(_reference_browser_state_path(task), state)
        if mode == "record":
            _write_recording_descriptor(
                session_dir,
                session_id=session_id,
                track_id=identifier,
                status="starting",
                started_at=started_at,
                reference_build_id=reference_build.build_id,
                reference_output_sha256=reference_build.output_sha256,
            )
            _write_json(
                _recording_state_path(task),
                {
                    "status": "recording",
                    "session_id": session_id,
                    "track_id": identifier,
                    "started_at": started_at,
                },
            )
        started = _run_process(
            ("docker", "start", container_id), cwd=PROJECT_ROOT, timeout=30
        )
        if not started.succeeded:
            raise ProgramBenchError("isolated reference container did not start")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            _poll_outcome, running_raw = _docker_inspect_object("container", container_id)
            running_state = (
                running_raw.get("State")
                if isinstance(running_raw, Mapping)
                and isinstance(running_raw.get("State"), Mapping)
                else {}
            )
            if running_state.get("Running") is not True:
                break
            try:
                with socket.create_connection(("127.0.0.1", operation.host_port), timeout=0.2):
                    state["status"] = "running"
                    _write_json(_reference_browser_state_path(task), state)
                    if mode == "record":
                        _write_recording_descriptor(
                            session_dir,
                            session_id=session_id,
                            track_id=identifier,
                            status="recording",
                            started_at=started_at,
                            reference_build_id=reference_build.build_id,
                            reference_output_sha256=reference_build.output_sha256,
                        )
                    return _reference_browser_session_from_state(task, state, root=root)
            except OSError:
                time.sleep(0.1)
        raise ProgramBenchError("trusted noVNC viewer did not become ready")
    except BaseException as exc:
        cleanup_failures: list[str] = []
        if container_id and re.fullmatch(r"[a-f0-9]{12,64}", container_id):
            removed = _run_process(
                ("docker", "rm", "--force", container_id),
                cwd=PROJECT_ROOT,
                timeout=30,
            )
            if not removed.succeeded or not _docker_object_absent(
                "container", container_id
            ):
                cleanup_failures.append("container")
        if network_id and re.fullmatch(r"[a-f0-9]{12,64}", network_id):
            removed = _run_process(
                ("docker", "network", "rm", network_id),
                cwd=PROJECT_ROOT,
                timeout=30,
            )
            if not removed.succeeded or not _docker_object_absent(
                "network", network_id
            ):
                cleanup_failures.append("network")
        _destroy_reference_browser_token(control_dir)
        if not cleanup_failures:
            _reference_browser_state_path(task).unlink(missing_ok=True)
        if cleanup_failures:
            raise ProgramBenchError(
                "isolated reference startup failed and cleanup absence could not be proven for: "
                + ", ".join(cleanup_failures)
            ) from exc
        raise


def signal_reference_browser_session(
    task: ProgramBenchTask,
    *,
    action: str,
    root: Path = RUN_ROOT,
    wait_seconds: float = 30.0,
) -> ReferenceBrowserSession:
    session = current_reference_browser_session(task, root=root)
    if session is None or not session.active:
        raise ProgramBenchError("no isolated reference browser is active")
    if action == "start_replay":
        if session.mode != "replay":
            raise ProgramBenchError("start replay is only valid for a replay session")
        signal_path = session.session_dir / "start.json"
        status = session.status
    elif action == "stop":
        if session.mode not in {"play", "record"}:
            raise ProgramBenchError("stop signal is only valid for play or record sessions")
        signal_path = session.session_dir / "stop.json"
        status = "stop_requested"
    else:
        raise ValueError("reference browser action must be start_replay or stop")
    _write_json(signal_path, {"requested": True})
    state = _read_reference_browser_state(task)
    state = {**state, "status": status, f"{action}_at": datetime.now(timezone.utc).isoformat()}
    _write_json(_reference_browser_state_path(task), state)
    if action == "start_replay":
        return _reference_browser_session_from_state(task, state, root=root)
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while time.monotonic() < deadline:
        current = current_reference_browser_session(task, root=root)
        if current is not None and not current.active:
            return current
        time.sleep(0.1)
    return _reference_browser_session_from_state(task, state, root=root)


def discard_reference_browser_session(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT
) -> ReferenceBrowserSession:
    state = _read_reference_browser_state(task)
    if not state:
        raise ProgramBenchError("no isolated reference browser session exists")
    session = _reference_browser_session_from_state(task, state, root=root)
    if session.active:
        if session.mode in {"play", "record"}:
            try:
                _write_json(session.session_dir / "stop.json", {"requested": True})
            except OSError:
                pass
        _run_process(("docker", "stop", "--time", "5", session.container_id), cwd=PROJECT_ROOT, timeout=15)
    return _write_reference_browser_terminal_state(
        task, state, root=root, discarded=True
    )


def _require_reference_browser_attestation(
    task: ProgramBenchTask,
    session: ReferenceRecordingSession,
) -> dict[str, Any]:
    if not uses_isolated_reference_browser(task):
        return {}
    path = _reference_browser_attestation_path(session.session_dir)
    if not path.is_file() or path.is_symlink():
        raise ProgramBenchError("reference recording lacks isolated browser attestation")
    attestation = _read_json(path)
    current = current_reference_build(task)
    artifacts = attestation.get("artifacts")
    required = {
        "recording.jsonl": session.trajectory_path,
        "recording.webm": session.video_path,
        "input.jsonl": session.judge_trajectory_path,
        "session_metadata.json": session.metadata_path,
        "recording.trace.zip": session.trace_path,
        "recording.png": session.screenshot_path,
        "recording.diagnostics.json": session.session_dir / "recording.diagnostics.json",
    }
    if attestation.get("schema") == _LITE_REFERENCE_BROWSER_ATTESTATION_SCHEMA:
        metadata = _read_json(session.metadata_path)
        from bench_builder.webgame_playwright import read_trajectory_determinism

        try:
            trajectory_determinism = read_trajectory_determinism(session.trajectory_path)
        except (OSError, ValueError, json.JSONDecodeError):
            trajectory_determinism = {}
        metadata_determinism = metadata.get("determinism") or {}
        diagnostics_path = session.session_dir / "recording.diagnostics.json"
        diagnostics = _read_json(diagnostics_path)
        source = metadata.get("source") if isinstance(metadata.get("source"), Mapping) else {}
        diagnostics_source = (
            diagnostics.get("source")
            if isinstance(diagnostics.get("source"), Mapping)
            else {}
        )
        try:
            from urllib.parse import urlsplit

            parsed = urlsplit(str(source.get("url") or ""))
            origin_valid = (
                parsed.scheme == "http"
                and parsed.hostname == "127.0.0.1"
                and parsed.port is not None
                and diagnostics_source.get("url") == source.get("url")
            )
        except ValueError:
            origin_valid = False
        implementation = Path(__file__).with_name("webgame_playwright.py")
        network_guard = attestation.get("network_guard")
        trusted_guard_digests = {
            _sha256_file(implementation),
            *_TRUSTED_LEGACY_PLAYWRIGHT_GUARD_SHA256,
        }
        if (
            attestation.get("status") != "verified"
            or attestation.get("assurance") != "host_playwright_guard_v1"
            or attestation.get("task_id") != task.task_id
            or attestation.get("session_id") != session.session_id
            or attestation.get("mode") != "record"
            or current is None
            or attestation.get("reference_build_id") != current.build_id
            or attestation.get("reference_output_sha256") != current.output_sha256
            or metadata.get("schema") != "gamegym.browser.session.v1"
            or metadata.get("status") != "complete"
            or metadata_determinism != trajectory_determinism
            or (attestation.get("determinism") or {}) != trajectory_determinism
            or diagnostics.get("schema") != "gamedevbench.browser.diagnostics.v1"
            or diagnostics.get("status") != "complete"
            or not origin_valid
            or not isinstance(network_guard, Mapping)
            or set(network_guard)
            != {"policy", "service_workers", "implementation_sha256"}
            or network_guard.get("policy") != "exact_loopback_origin_only"
            or network_guard.get("service_workers") != "blocked"
            or network_guard.get("implementation_sha256")
            not in trusted_guard_digests
            or not isinstance(artifacts, Mapping)
            or set(artifacts) != set(required)
        ):
            raise ProgramBenchError(
                "reference recording browser attestation is stale or invalid"
            )
        for name, artifact_path in required.items():
            record = artifacts.get(name)
            if (
                not isinstance(record, Mapping)
                or artifact_path.is_symlink()
                or not artifact_path.is_file()
                or record.get("sha256") != _sha256_stable_file(artifact_path)
                or record.get("size_bytes") != artifact_path.stat().st_size
            ):
                raise ProgramBenchError(
                    "reference recording artifact no longer matches its attestation"
                )
        return attestation

    def contains_credential(value: Any) -> bool:
        if isinstance(value, Mapping):
            return any(
                "token" in str(key).casefold()
                or "credential" in str(key).casefold()
                or contains_credential(item)
                for key, item in value.items()
            )
        if isinstance(value, (list, tuple)):
            return any(contains_credential(item) for item in value)
        return isinstance(value, str) and (
            "websockify?token=" in value.casefold() or "#autoconnect=" in value.casefold()
        )

    pre = attestation.get("pre_start")
    post = attestation.get("post_exit")
    network = attestation.get("network")
    pre_config = pre.get("config") if isinstance(pre, Mapping) and isinstance(pre.get("config"), Mapping) else {}
    pre_host = pre.get("host_config") if isinstance(pre, Mapping) and isinstance(pre.get("host_config"), Mapping) else {}
    pre_state = pre.get("state") if isinstance(pre, Mapping) and isinstance(pre.get("state"), Mapping) else {}
    post_state = post.get("state") if isinstance(post, Mapping) and isinstance(post.get("state"), Mapping) else {}
    image = str(task.manifest.get("evaluator", {}).get("image") or "")
    inspected_image = str(pre.get("image_id") or "") if isinstance(pre, Mapping) else ""
    image_identity_valid = bool(
        re.fullmatch(r"sha256:[a-f0-9]{64}", inspected_image)
        and (not image.startswith("sha256:") or inspected_image == image)
    )
    network_name = str(network.get("name") or "") if isinstance(network, Mapping) else ""
    port_bindings = pre_host.get("port_bindings") if isinstance(pre_host.get("port_bindings"), Mapping) else {}
    raw_binding = port_bindings.get("6080/tcp") if isinstance(port_bindings, Mapping) else None
    binding = raw_binding[0] if isinstance(raw_binding, list) and len(raw_binding) == 1 and isinstance(raw_binding[0], Mapping) else {}
    try:
        published_port = int(binding.get("HostPort"))
        AllocatedLoopbackPort(published_port)
        port_valid = True
    except (TypeError, ValueError):
        port_valid = False
    tmpfs = pre_host.get("tmpfs") if isinstance(pre_host.get("tmpfs"), Mapping) else {}
    mounts = pre.get("mounts") if isinstance(pre, Mapping) else None
    mount_map = {
        str(item.get("destination")): item
        for item in mounts
        if isinstance(item, Mapping)
    } if isinstance(mounts, list) else {}
    operation_root = session.session_dir.parent.parent.resolve()
    expected_mounts = {
        "/reference": (current.runtime_dir if current is not None else task.reference_runtime_dir, False),
        "/session": (session.session_dir, True),
        "/control": (operation_root / "controls" / session.session_id, False),
    }
    mounts_valid = set(mount_map) == set(expected_mounts) and all(
        mount_map[target].get("type") == "bind"
        and mount_map[target].get("rw") is expected_rw
        and mount_map[target].get("source_sha256") == _reference_browser_path_digest(source)
        for target, (source, expected_rw) in expected_mounts.items()
    )
    cap_drop = {str(item).upper() for item in (pre_host.get("cap_drop") or ())}
    security = {str(item) for item in (pre_host.get("security_opt") or ())}
    ulimits = pre_host.get("ulimits")
    policy_valid = bool(
        isinstance(pre, Mapping)
        and isinstance(post, Mapping)
        and isinstance(network, Mapping)
        and re.fullmatch(r"[a-f0-9]{64}", str(attestation.get("operation_sha256") or ""))
        and IMMUTABLE_IMAGE.fullmatch(image)
        and network.get("internal") is True
        and network.get("driver") == "bridge"
        and network.get("scope") == "local"
        and network.get("attachable") is False
        and network.get("ingress") is False
        and pre.get("id") == post.get("id")
        and re.fullmatch(r"[a-f0-9]{12,64}", str(pre.get("id") or ""))
        and pre.get("image_id") == post.get("image_id")
        and image_identity_valid
        and pre_config.get("image") == image
        and pre_config.get("working_dir") == "/reference"
        and tuple(str(item) for item in (pre_config.get("cmd") or ()))
        == ("python", "-m", "bench_builder.reference_browser", "record")
        and pre_config.get("entrypoint") in (None, [])
        and str(pre_config.get("user") or "").split(":", 1)[0] != "0"
        and pre_host.get("network_mode") == network_name
        and pre_host.get("ipc_mode") == "none"
        and pre_host.get("readonly_rootfs") is True
        and cap_drop == {"ALL"}
        and any(item.startswith("no-new-privileges") for item in security)
        and pre_host.get("memory") == 2 * 1024 * 1024 * 1024
        and pre_host.get("nano_cpus") == 2_000_000_000
        and pre_host.get("pids_limit") == 512
        and _reference_browser_tmpfs_valid(tmpfs)
        and ulimits == [{"Name": "nofile", "Hard": 1024, "Soft": 1024}]
        and set(port_bindings) == {"6080/tcp"}
        and binding.get("HostIp") == "127.0.0.1"
        and port_valid
        and pre.get("networks") == [network_name]
        and pre_state.get("status") == "created"
        and pre_state.get("running") is False
        and post_state.get("status") in {"exited", "dead"}
        and post_state.get("running") is False
        and post_state.get("oom_killed") is False
        and post_state.get("exit_code") == 0
        and mounts_valid
        and not contains_credential(attestation)
    )
    if (
        attestation.get("schema") != _REFERENCE_BROWSER_ATTESTATION_SCHEMA
        or attestation.get("status") != "verified"
        or attestation.get("task_id") != task.task_id
        or attestation.get("session_id") != session.session_id
        or attestation.get("mode") != "record"
        or attestation.get("evaluator_image")
        != str(task.manifest.get("evaluator", {}).get("image") or "")
        or attestation.get("cleanup_confirmed") is not True
        or attestation.get("container_cleanup_confirmed") is not True
        or attestation.get("network_cleanup_confirmed") is not True
        or current is None
        or attestation.get("reference_build_id") != current.build_id
        or attestation.get("reference_output_sha256") != current.output_sha256
        or not isinstance(artifacts, Mapping)
        or set(artifacts) != set(required)
        or not policy_valid
    ):
        raise ProgramBenchError("reference recording browser attestation is stale or invalid")
    for name, artifact_path in required.items():
        record = artifacts.get(name)
        if (
            not isinstance(record, Mapping)
            or artifact_path.is_symlink()
            or not artifact_path.is_file()
            or record.get("sha256") != _sha256_stable_file(artifact_path)
            or record.get("size_bytes") != artifact_path.stat().st_size
        ):
            raise ProgramBenchError("reference recording artifact no longer matches its attestation")
    return attestation


def _write_lite_reference_browser_attestation(
    task: ProgramBenchTask, session: ReferenceRecordingSession
) -> dict[str, Any]:
    current = current_reference_build(task)
    if current is None:
        raise ProgramBenchError("Lite recording requires a current retained reference build")
    implementation = Path(__file__).with_name("webgame_playwright.py")
    required = {
        "recording.jsonl": session.trajectory_path,
        "recording.webm": session.video_path,
        "input.jsonl": session.judge_trajectory_path,
        "session_metadata.json": session.metadata_path,
        "recording.trace.zip": session.trace_path,
        "recording.png": session.screenshot_path,
        "recording.diagnostics.json": session.session_dir / "recording.diagnostics.json",
    }
    for path in required.values():
        _reject_links(path, label="Lite Playwright recording evidence")
        if not path.is_file() or (path.name != "input.jsonl" and path.stat().st_size < 1):
            raise ProgramBenchError("Lite Playwright recording evidence is incomplete")
    from bench_builder.webgame_playwright import read_trajectory_determinism

    metadata = _read_json(session.metadata_path)
    try:
        determinism = read_trajectory_determinism(session.trajectory_path)
    except (OSError, ValueError, json.JSONDecodeError):
        determinism = {}
    if (metadata.get("determinism") or {}) != determinism:
        raise ProgramBenchError("Lite recording determinism evidence is inconsistent")
    attestation = {
        "schema": _LITE_REFERENCE_BROWSER_ATTESTATION_SCHEMA,
        "status": "verified",
        "assurance": "host_playwright_guard_v1",
        "task_id": task.task_id,
        "session_id": session.session_id,
        "mode": "record",
        "reference_build_id": current.build_id,
        "reference_output_sha256": current.output_sha256,
        "network_guard": {
            "policy": "exact_loopback_origin_only",
            "service_workers": "blocked",
            "implementation_sha256": _sha256_file(implementation),
        },
        "determinism": determinism,
        "artifacts": {
            name: {
                "sha256": _sha256_stable_file(path),
                "size_bytes": path.stat().st_size,
            }
            for name, path in required.items()
        },
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    path = _reference_browser_attestation_path(session.session_dir)
    _write_json(path, attestation)
    return attestation


def _require_indexed_reference_browser_evidence(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT, mode: str | None = None
) -> None:
    if not uses_isolated_reference_browser(task):
        return
    approved: dict[str, Mapping[str, Any]] = {}
    for item in task.trajectories:
        evidence = item.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence.get("session_id"):
            continue
        command = item.get("replay_command")
        if (
            evidence.get("trajectory_quality_policy")
            != WEBGAME_TRAJECTORY_QUALITY_POLICY
            or not isinstance(command, list)
            or "--require-dynamic-evidence" not in command
        ):
            raise ProgramBenchError(
                "indexed WebGame recording uses legacy single-frame evidence; "
                "approve the take again to bind temporal motion evidence"
            )
        approved[str(evidence["session_id"])] = evidence
    sessions = {
        session.session_id: session
        for session in discover_reference_recordings(task, root=root)
    }
    if not approved:
        raise ProgramBenchError(
            "indexed WebGame benchmark requires an approved isolated Playwright recording"
        )
    for session_id, trajectory_evidence in approved.items():
        session = sessions.get(session_id)
        if session is None:
            raise ProgramBenchError("approved reference recording evidence is missing")
        attestation = _require_reference_browser_attestation(task, session)
        if mode in {"docker", "lite"}:
            expected_schema = (
                _REFERENCE_BROWSER_ATTESTATION_SCHEMA
                if mode == "docker"
                else _LITE_REFERENCE_BROWSER_ATTESTATION_SCHEMA
            )
            if attestation.get("schema") != expected_schema:
                raise ProgramBenchError(
                    "approved reference recording assurance does not match the selected runtime"
                )
        attestation_path = _reference_browser_attestation_path(session.session_dir)
        if trajectory_evidence.get(
            "reference_browser_attestation_sha256"
        ) != _sha256_stable_file(attestation_path):
            raise ProgramBenchError(
                "approved reference recording no longer matches its browser attestation"
            )


def _read_recording_state(task: ProgramBenchTask) -> dict[str, Any]:
    path = _recording_state_path(task)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def current_recording_state(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT, mode: str = "docker"
) -> dict[str, Any]:
    """Reconcile the global recorder state with durable Playwright metadata."""

    if mode not in {"docker", "lite"}:
        raise ValueError("reference recording mode must be docker or lite")
    if mode == "docker" and uses_isolated_reference_browser(task):
        current_reference_browser_session(task, root=root)
        return _read_recording_state(task)
    state = _read_recording_state(task)
    if state.get("status") != "recording" or not state.get("session_id"):
        return state
    session_id = str(state["session_id"])
    session_dir = _recording_session_dir(root, task, session_id)
    metadata_path = session_dir / "session_metadata.json"
    if not metadata_path.is_file():
        return state
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return state
    terminal = str(metadata.get("status") or "")
    if terminal not in {"complete", "failed"}:
        return state
    status = "stopped" if terminal == "complete" else "failed"
    reconciled = {
        **state,
        "status": status,
        "session_id": session_id,
        "stopped_at": str(metadata.get("completed_at_utc") or ""),
    }
    if terminal == "failed":
        error = metadata.get("error")
        reconciled["error"] = (
            str(error.get("message") or "Playwright recording failed")
            if isinstance(error, Mapping)
            else "Playwright recording failed"
        )
    _write_json(_recording_state_path(task), reconciled)
    descriptor_path = session_dir / "program_bench_session.json"
    if descriptor_path.is_file():
        try:
            descriptor = _read_json(descriptor_path)
        except ProgramBenchError:
            descriptor = {}
        _write_recording_descriptor(
            session_dir,
            session_id=session_id,
            track_id=str(state.get("track_id") or descriptor.get("track_id") or "recording"),
            status="complete" if terminal == "complete" else "failed",
            started_at=str(state.get("started_at") or descriptor.get("started_at") or ""),
            stopped_at=str(metadata.get("completed_at_utc") or ""),
        )
    return reconciled


def abandon_recording(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT, mode: str = "docker"
) -> dict[str, Any]:
    """Release a stuck recorder and signal any surviving Playwright child to stop."""

    if mode not in {"docker", "lite"}:
        raise ValueError("reference recording mode must be docker or lite")
    if mode == "docker" and uses_isolated_reference_browser(task):
        session = discard_reference_browser_session(task, root=root)
        return _read_recording_state(task) or {
            "status": session.status,
            "session_id": session.session_id,
            "track_id": session.track_id,
            "error": session.error,
        }
    state = current_recording_state(task, root=root, mode=mode)
    if state.get("status") != "recording" or not state.get("session_id"):
        raise ProgramBenchError("no reference recording is currently in progress")
    session_id = str(state["session_id"])
    session_dir = _recording_session_dir(root, task, session_id)
    _write_json(session_dir / "stop-recording.json", {"requested": True})
    stopped_at = datetime.now(timezone.utc).isoformat()
    released = {
        **state,
        "status": "failed",
        "stopped_at": stopped_at,
        "error": "Recording was abandoned by the curator",
    }
    _write_json(_recording_state_path(task), released)
    _write_recording_descriptor(
        session_dir,
        session_id=session_id,
        track_id=str(state.get("track_id") or "recording"),
        status="failed",
        started_at=str(state.get("started_at") or ""),
        stopped_at=stopped_at,
    )
    return released


def delete_reference_recording(
    task: ProgramBenchTask, *, session_id: str, root: Path = RUN_ROOT
) -> None:
    """Remove a stopped session from the library, keeping its files in an archive."""
    _safe_id(session_id, "recording session id")
    session = next((item for item in discover_reference_recordings(task, root=root)
                    if item.session_id == session_id), None)
    if session is None:
        raise ProgramBenchError("Recording not found")
    session_dir = session.session_dir
    allowed_roots = (
        _reference_operation_dir(root, task) / "sessions",
        task.package_dir / "recordings",
    )
    if session_dir.is_symlink() or session_dir.resolve().parent not in {
        directory.resolve() for directory in allowed_roots
    }:
        raise ProgramBenchError("Invalid recording directory")
    if session.status == "recording":
        raise ProgramBenchError("Stop the recording before deleting it")
    state = _read_recording_state(task)
    if state.get("session_id") == session_id and state.get("status") == "recording":
        raise ProgramBenchError("Stop the recording before deleting it")
    archive_root = _reference_operation_dir(root, task) / "deleted-recordings"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / f"{session_id}-{time.time_ns()}"
    session_dir.rename(archive)
    from bench_builder.development_inputs import remove_recording_selection
    remove_recording_selection(task, session_id)
    if state.get("session_id") == session_id:
        _write_json(_recording_state_path(task), {"status": "idle"})


def _recording_session_dir(root: Path, task: ProgramBenchTask, session_id: str) -> Path:
    safe_session_id = _safe_id(session_id, "recording session id")
    sessions_root = _reference_operation_dir(root, task) / "sessions"
    sessions_root.mkdir(parents=True, exist_ok=True)
    return sessions_root / safe_session_id


def _write_recording_descriptor(
    session_dir: Path,
    *,
    session_id: str,
    track_id: str,
    status: str,
    started_at: str,
    stopped_at: str = "",
    reference_build_id: str = "",
    reference_output_sha256: str = "",
) -> None:
    descriptor_path = session_dir / "program_bench_session.json"
    existing: Mapping[str, Any] = {}
    if descriptor_path.is_file():
        try:
            loaded = _read_json(descriptor_path)
            existing = loaded if isinstance(loaded, Mapping) else {}
        except ProgramBenchError:
            existing = {}
    _write_json(
        descriptor_path,
        {
            "schema_version": SCHEMA_VERSION,
            "session_id": session_id,
            "track_id": track_id,
            "status": status,
            "started_at": started_at,
            "stopped_at": stopped_at,
            "reference_build_id": reference_build_id
            or str(existing.get("reference_build_id") or ""),
            "reference_output_sha256": reference_output_sha256
            or str(existing.get("reference_output_sha256") or ""),
        },
    )


def discover_reference_recordings(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT
) -> tuple[ReferenceRecordingSession, ...]:
    sessions_root = _reference_operation_dir(root, task) / "sessions"
    from bench_builder.recording_tasks import imported_recordings
    sessions, _warnings = imported_recordings(task)
    for session_dir in sessions_root.iterdir() if sessions_root.is_dir() else ():
        descriptor_path = session_dir / "program_bench_session.json"
        if not session_dir.is_dir() or not descriptor_path.is_file():
            continue
        try:
            descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
            metadata_path = session_dir / "session_metadata.json"
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.is_file()
                else {}
            )
        except (OSError, json.JSONDecodeError):
            continue
        status = str(descriptor.get("status") or "unknown")
        if metadata.get("status") == "complete" and status not in {"failed", "complete"}:
            status = "complete"
        session_id = str(descriptor.get("session_id") or session_dir.name)
        clip = None
        clip_error = ""
        try:
            clip = recording_clip.load_active_clip(
                session_dir,
                session_id=session_id,
            )
        except recording_clip.RecordingClipError as exc:
            clip_error = str(exc)
        sessions.append(
            ReferenceRecordingSession(
                session_id=session_id,
                track_id=str(descriptor.get("track_id") or ""),
                status=status,
                started_at=str(descriptor.get("started_at") or ""),
                stopped_at=str(descriptor.get("stopped_at") or ""),
                session_dir=session_dir,
                video_path=session_dir / "recording.webm",
                trajectory_path=session_dir / "recording.jsonl",
                judge_trajectory_path=session_dir / "input.jsonl",
                metadata_path=metadata_path,
                screenshot_path=session_dir / "recording.png",
                trace_path=session_dir / "recording.trace.zip",
                reference_build_id=str(descriptor.get("reference_build_id") or ""),
                reference_output_sha256=str(
                    descriptor.get("reference_output_sha256") or ""
                ),
                clip=clip,
                clip_error=clip_error,
            )
        )
    return tuple(sorted(sessions, key=lambda item: item.started_at, reverse=True))


def _reference_recording_has_approval(
    task: ProgramBenchTask,
    session_id: str,
) -> bool:
    evaluator_approved = any(
        isinstance((evidence := item.get("evidence")), Mapping)
        and evidence.get("session_id") == session_id
        for item in task.trajectories
    )
    return bool(
        evaluator_approved
        or any(
            item.session_id == session_id
            for item in load_recording_frame_approvals(task)
        )
        or any(
            item.session_id == session_id
            for item in load_recording_frame_sequence_approvals(task)
        )
    )


def _invalidate_reference_recording_approvals(
    task: ProgramBenchTask,
    session_id: str,
) -> ProgramBenchTask:
    """Revoke evidence bound to an earlier active range of one retained take."""

    identifier = _safe_id(session_id, "recording session id")
    current = task
    trajectory_ids = [
        str(item.get("id") or "")
        for item in current.trajectories
        if isinstance((evidence := item.get("evidence")), Mapping)
        and evidence.get("session_id") == identifier
    ]
    for trajectory_id in trajectory_ids:
        current = remove_trajectory(current, trajectory_id)

    approvals = load_recording_frame_approvals(current)
    sequences = load_recording_frame_sequence_approvals(current)
    filtered_approvals = tuple(
        item for item in approvals if item.session_id != identifier
    )
    filtered_sequences = tuple(
        item for item in sequences if item.session_id != identifier
    )
    if filtered_approvals != approvals or filtered_sequences != sequences:
        _write_recording_frame_approvals(
            current,
            approvals=filtered_approvals,
            sequences=filtered_sequences,
        )

    review = load_public_pack_review(current)
    if review is not None:
        updated_review = replace(
            review,
            recording_frames=tuple(
                item
                for item in review.recording_frames
                if item.session_id != identifier
            ),
            recording_frame_sequences=tuple(
                item
                for item in review.recording_frame_sequences
                if item.session_id != identifier
            ),
        )
        if updated_review != review:
            save_public_pack_review(current, updated_review)
            current = load_task(current.manifest_path)
    return current


def _active_recording_clip_pointer(session_dir: Path) -> tuple[Path, bytes | None]:
    pointer = session_dir / recording_clip.ACTIVE_CLIP_NAME
    if pointer.is_symlink():
        raise ProgramBenchError("active recording clip pointer cannot be linked")
    return pointer, pointer.read_bytes() if pointer.is_file() else None


def _restore_active_recording_clip_pointer(
    pointer: Path,
    previous: bytes | None,
) -> None:
    if previous is None:
        pointer.unlink(missing_ok=True)
        return
    temporary = pointer.parent / f".{pointer.name}.{secrets.token_hex(4)}.tmp"
    try:
        temporary.write_bytes(previous)
        os.replace(temporary, pointer)
    finally:
        temporary.unlink(missing_ok=True)


def clip_reference_recording(
    task: ProgramBenchTask,
    *,
    session_id: str,
    start_seconds: float,
    end_seconds: float,
    root: Path = RUN_ROOT,
) -> ReferenceRecordingSession:
    """Create and activate an attestation-bound derivative of one completed take."""

    identifier = _safe_id(session_id, "recording session id")
    session = next(
        (
            item
            for item in discover_reference_recordings(task, root=root)
            if item.session_id == identifier
        ),
        None,
    )
    if session is None or session.status != "complete":
        raise ProgramBenchError("only a completed reference recording can be clipped")
    approved = _reference_recording_has_approval(task, identifier)
    _require_recording_matches_current_reference(task, session)
    _require_reference_browser_attestation(task, session)
    pointer, previous_pointer = _active_recording_clip_pointer(session.session_dir)
    try:
        recording_clip.create_clip(
            session.session_dir,
            session_id=identifier,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
    except recording_clip.RecordingClipError as exc:
        raise ProgramBenchError(str(exc)) from exc
    if approved:
        try:
            _invalidate_reference_recording_approvals(task, identifier)
        except BaseException:
            _restore_active_recording_clip_pointer(pointer, previous_pointer)
            raise
    updated = next(
        item
        for item in discover_reference_recordings(task, root=root)
        if item.session_id == identifier
    )
    if updated.clip is None:
        raise ProgramBenchError("recording clip was created but could not be verified")
    return updated


def clear_reference_recording_clip(
    task: ProgramBenchTask,
    *,
    session_id: str,
    root: Path = RUN_ROOT,
) -> ReferenceRecordingSession:
    """Switch a take back to its immutable original without deleting clip history."""

    identifier = _safe_id(session_id, "recording session id")
    session = next(
        (
            item
            for item in discover_reference_recordings(task, root=root)
            if item.session_id == identifier
        ),
        None,
    )
    if session is None or session.status != "complete":
        raise ProgramBenchError("only a completed reference recording can change clips")
    approved = _reference_recording_has_approval(task, identifier)
    pointer, previous_pointer = _active_recording_clip_pointer(session.session_dir)
    try:
        recording_clip.clear_active_clip(
            session.session_dir,
            session_id=identifier,
        )
    except recording_clip.RecordingClipError as exc:
        raise ProgramBenchError(str(exc)) from exc
    if approved:
        try:
            _invalidate_reference_recording_approvals(task, identifier)
        except BaseException:
            _restore_active_recording_clip_pointer(pointer, previous_pointer)
            raise
    return next(
        item
        for item in discover_reference_recordings(task, root=root)
        if item.session_id == identifier
    )


def _require_recording_matches_current_reference(
    task: ProgramBenchTask, session: ReferenceRecordingSession
) -> None:
    if not _is_indexed_repository_task(task):
        return
    current = current_reference_build(task)
    if (
        current is None
        or session.reference_build_id != current.build_id
        or session.reference_output_sha256 != current.output_sha256
    ):
        raise ProgramBenchError(
            "reference recording does not belong to the current retained build"
        )


def _recording_frame_approvals_path(task: ProgramBenchTask) -> Path:
    return task.package_dir / "curation" / "recording-frame-approvals.json"


def _read_recording_frame_approval_payload(task: ProgramBenchTask) -> Mapping[str, Any]:
    path = _recording_frame_approvals_path(task)
    if not path.is_file():
        return {}
    _reject_links(path, label="recording frame approvals")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProgramBenchError("recording frame approvals are unreadable") from exc
    if not isinstance(payload, Mapping):
        raise ProgramBenchError("recording frame approvals are malformed")
    version = payload.get("schema_version")
    if version not in {SCHEMA_VERSION, RECORDING_FRAME_APPROVAL_SCHEMA_VERSION}:
        raise ProgramBenchError("recording frame approvals use an unsupported schema")
    return payload


def load_recording_frame_approvals(
    task: ProgramBenchTask,
) -> tuple[RecordingFrameApproval, ...]:
    """Load private frame approvals without exposing recording identities publicly."""

    payload = _read_recording_frame_approval_payload(task)
    if not payload:
        return ()
    raw = payload.get("approvals")
    if not isinstance(raw, list):
        raise ProgramBenchError("recording frame approvals are malformed")
    return tuple(
        _recording_frame_approval_from_dict(item)
        for item in raw
        if isinstance(item, Mapping)
    )


def load_recording_frame_sequence_approvals(
    task: ProgramBenchTask,
) -> tuple[RecordingFrameSequenceApproval, ...]:
    """Load the durable rights evidence for published frame sequences."""

    payload = _read_recording_frame_approval_payload(task)
    if not payload:
        return ()
    raw = payload.get("frame_sequences", [])
    if not isinstance(raw, list):
        raise ProgramBenchError("recording frame sequence approvals are malformed")
    return tuple(
        _recording_frame_sequence_approval_from_dict(item)
        for item in raw
        if isinstance(item, Mapping)
    )


def _write_recording_frame_approvals(
    task: ProgramBenchTask,
    *,
    approvals: Sequence[RecordingFrameApproval],
    sequences: Sequence[RecordingFrameSequenceApproval],
) -> None:
    approval_path = _recording_frame_approvals_path(task)
    if approval_path.parent.exists():
        _reject_links(approval_path.parent, label="recording frame approval directory")
    _write_json(
        approval_path,
        {
            "schema_version": RECORDING_FRAME_APPROVAL_SCHEMA_VERSION,
            "approvals": [item.to_dict() for item in approvals],
            "frame_sequences": [item.to_dict() for item in sequences],
        },
    )


def _approve_recording_frame_for_public_pack(
    task: ProgramBenchTask,
    *,
    session_id: str,
    rights_status: str,
    license: str,
    attribution: str,
    root: Path = RUN_ROOT,
    mode: str = "docker",
    approval_kind: str,
    actor_type: str,
    policy_id: str = "",
    policy_evidence_sha256: str = "",
) -> RecordingFrameApproval:
    """Record rights and a stable digest with validated decision provenance."""

    identifier = _safe_id(session_id, "recording session id")
    provenance = _approval_provenance(
        {
            "approval_kind": approval_kind,
            "actor_type": actor_type,
            "policy_id": policy_id,
            "policy_evidence_sha256": policy_evidence_sha256,
        }
    )
    if rights_status != "approved" or not license.strip() or not attribution.strip():
        raise ProgramBenchError(
            "recording frame requires approved rights, a license, and attribution"
        )
    session = next(
        (
            item
            for item in discover_reference_recordings(task, root=root)
            if item.session_id == identifier
        ),
        None,
    )
    if session is None or session.status != "complete":
        raise ProgramBenchError("only a completed reference recording can provide a public frame")
    if session.clip_error:
        raise ProgramBenchError(f"active recording clip is invalid: {session.clip_error}")
    if mode not in {"docker", "lite"}:
        raise ValueError("recording frame approval mode must be docker or lite")
    browser_attestation = _require_reference_browser_attestation(task, session)
    expected_schema = (
        _REFERENCE_BROWSER_ATTESTATION_SCHEMA
        if mode == "docker"
        else _LITE_REFERENCE_BROWSER_ATTESTATION_SCHEMA
    )
    if uses_isolated_reference_browser(task) and browser_attestation.get("schema") != expected_schema:
        raise ProgramBenchError("recording frame assurance does not match the selected runtime")
    _reject_links(session.session_dir, label="public recording frame evidence")
    if (
        not session.effective_screenshot_path.is_file()
        or not session.effective_metadata_path.is_file()
    ):
        raise ProgramBenchError("completed recording is missing its final frame or metadata")
    try:
        metadata = json.loads(
            session.effective_metadata_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ProgramBenchError("completed recording metadata is unreadable") from exc
    if not isinstance(metadata, Mapping) or metadata.get("status") != "complete":
        raise ProgramBenchError("recording metadata does not confirm completion")
    size_bytes = session.effective_screenshot_path.stat().st_size
    if size_bytes < 1:
        raise ProgramBenchError("completed recording final frame is empty")
    candidate = RecordingFrameApproval(
        session_id=identifier,
        sha256=_sha256_file(session.effective_screenshot_path),
        size_bytes=size_bytes,
        rights_status="approved",
        license=license.strip(),
        attribution=attribution.strip(),
        approved_at=datetime.now(timezone.utc).isoformat(),
        **provenance,
    )
    approvals = list(load_recording_frame_approvals(task))
    existing = next((item for item in approvals if item.session_id == identifier), None)
    if existing is not None and replace(existing, approved_at=candidate.approved_at) == candidate:
        return existing
    approvals = [item for item in approvals if item.session_id != identifier]
    approvals.append(candidate)
    _write_recording_frame_approvals(
        task,
        approvals=approvals,
        sequences=load_recording_frame_sequence_approvals(task),
    )
    return candidate


def approve_recording_frame_for_public_pack(
    task: ProgramBenchTask,
    *,
    session_id: str,
    rights_status: str,
    license: str,
    attribution: str,
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> RecordingFrameApproval:
    """Record an explicit human curator rights decision for one final frame."""

    return _approve_recording_frame_for_public_pack(
        task,
        session_id=session_id,
        rights_status=rights_status,
        license=license,
        attribution=attribution,
        root=root,
        mode=mode,
        approval_kind="curator",
        actor_type="human",
    )


def approve_recording_frame_by_policy(
    task: ProgramBenchTask,
    *,
    session_id: str,
    policy_id: str,
    policy_evidence_sha256: str,
    license: str,
    attribution: str,
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> RecordingFrameApproval:
    """Record an allowlisted policy-engine rights decision for one final frame."""

    return _approve_recording_frame_for_public_pack(
        task,
        session_id=session_id,
        rights_status="approved",
        license=license,
        attribution=attribution,
        root=root,
        mode=mode,
        approval_kind="policy",
        actor_type="policy_engine",
        policy_id=policy_id,
        policy_evidence_sha256=policy_evidence_sha256,
    )


def _frame_sequence_export_dir(
    root: Path, task: ProgramBenchTask, session_id: str
) -> Path:
    return _reference_operation_dir(root, task) / "frame-sequences" / session_id


def approve_reference_recording(
    task: ProgramBenchTask,
    *,
    session_id: str,
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> ProgramBenchTask:
    """Promote one completed take into the hidden, executable evaluator."""

    identifier = _safe_id(session_id, "recording session id")
    session = next(
        (
            item
            for item in discover_reference_recordings(task, root=root)
            if item.session_id == identifier
        ),
        None,
    )
    if session is None or session.status != "complete":
        raise ProgramBenchError("only a completed reference recording can be approved")
    if session.clip_error:
        raise ProgramBenchError(f"active recording clip is invalid: {session.clip_error}")
    _require_recording_matches_current_reference(task, session)
    browser_attestation = _require_reference_browser_attestation(task, session)
    expected_schema = (
        _REFERENCE_BROWSER_ATTESTATION_SCHEMA
        if mode == "docker"
        else _LITE_REFERENCE_BROWSER_ATTESTATION_SCHEMA
    )
    if mode not in {"docker", "lite"}:
        raise ValueError("reference recording approval mode must be docker or lite")
    if uses_isolated_reference_browser(task) and browser_attestation.get("schema") != expected_schema:
        raise ProgramBenchError("reference recording assurance does not match the selected runtime")
    required = (
        session.trajectory_path,
        session.effective_screenshot_path,
        session.effective_metadata_path,
    )
    if _is_indexed_repository_task(task):
        required += (
            session.effective_video_path,
            session.effective_judge_trajectory_path,
        )
    if any(not path.is_file() for path in required):
        raise ProgramBenchError("approved recording is missing trajectory, screenshot, or metadata")
    for path in required:
        _reject_links(path, label="reference recording evidence")
    track_id = _safe_id(session.track_id, "track id")
    track_target = task.package_dir / "tracks" / f"{identifier}.jsonl"
    track_target.parent.mkdir(parents=True, exist_ok=True)
    track_source = (
        session.effective_judge_trajectory_path
        if task.engine.casefold() == "godot"
        else session.trajectory_path
    )
    if not track_source.is_file():
        raise ProgramBenchError("approved recording is missing its canonical input trace")
    shutil.copy2(track_source, track_target)
    from bench_builder.evaluation.jobs import _snapshot_session, backend_identity
    retained_session = task.evaluator_dir / "reference_sessions" / identifier
    if retained_session.exists():
        shutil.rmtree(retained_session)
    _snapshot_session(session.session_dir, retained_session)
    reference_dir = task.evaluator_dir / "reference_frames"
    reference_dir.mkdir(parents=True, exist_ok=True)
    frame_target = reference_dir / f"{identifier}.png"
    shutil.copy2(session.effective_screenshot_path, frame_target)
    replay_command = [
        "python",
        "-m",
        (
            "bench_builder.godot_evaluator"
            if task.engine.casefold() == "godot"
            else "bench_builder.webgame_evaluator"
        ),
        "--project",
        "{project}",
        "--trajectory",
        "{track}",
        "--reference-screenshot",
        "{evaluator}/" + frame_target.relative_to(task.evaluator_dir).as_posix(),
        "--result",
        "{result}",
        "--artifacts",
        "{artifacts}",
        "--timeout-seconds",
        "180",
    ]
    replay_command.extend(("--reference-session", "{evaluator}/reference_sessions/" + identifier))
    if _is_indexed_repository_task(task):
        replay_command.append("--require-dynamic-evidence")
    entry = {
        "id": track_id,
        "name": f"GameGym reference take · {track_id}",
        "path": track_target.relative_to(task.package_dir).as_posix(),
        "replay_command": replay_command,
        "weight": 1.0,
        "timeout_seconds": 240,
        "evidence": {
            "session_id": identifier,
            "backend": backend_identity(),
            "trajectory_sha256": _sha256_stable_file(track_target),
            "reference_screenshot": frame_target.relative_to(task.package_dir).as_posix(),
            "reference_screenshot_sha256": _sha256_stable_file(frame_target),
            "session_metadata_sha256": _sha256_stable_file(
                session.effective_metadata_path
            ),
            "judge_trajectory_sha256": (
                _sha256_stable_file(session.effective_judge_trajectory_path)
                if session.effective_judge_trajectory_path.is_file()
                else ""
            ),
            "video_sha256": (
                _sha256_stable_file(session.effective_video_path)
                if session.effective_video_path.is_file()
                else ""
            ),
            "reference_build_id": session.reference_build_id,
            "reference_output_sha256": session.reference_output_sha256,
            "reference_browser_attestation_sha256": (
                _sha256_stable_file(
                    _reference_browser_attestation_path(session.session_dir)
                )
                if browser_attestation
                else ""
            ),
            **(
                {"trajectory_quality_policy": WEBGAME_TRAJECTORY_QUALITY_POLICY}
                if _is_indexed_repository_task(task)
                else {}
            ),
        },
    }
    manifest = json.loads(json.dumps(task.manifest))
    evaluator = manifest.setdefault("evaluator", {})
    trajectories = evaluator.setdefault("trajectories", [])
    evaluator["trajectories"] = [
        item for item in trajectories if isinstance(item, dict) and item.get("id") != track_id
    ] + [entry]
    if evaluator.get("draft_path"):
        evaluator["approval_status"] = "needs_review"
        evaluator["approved_digest"] = ""
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def _dispatch_reference_operation(
    task: ProgramBenchTask,
    operation_name: str,
    *,
    root: Path,
    track: Path | None = None,
    artifacts: Path | None = None,
) -> RuntimeOperation:
    adapter = _runtime_adapter(task)
    artifacts = artifacts or _reference_operation_dir(root, task)
    runtime_project = reference_runtime_root(task)
    preflight: RuntimePreflight = adapter.preflight(project=runtime_project, artifacts=artifacts)
    if not preflight.ready:
        raise ProgramBenchError("runtime preflight failed: " + "; ".join(preflight.diagnostics))
    method = getattr(adapter, operation_name)
    kwargs: dict[str, Any] = {"project": runtime_project, "artifacts": artifacts}
    if track is not None:
        kwargs["track"] = track
    operation: RuntimeOperation = method(**kwargs)
    _write_json(artifacts / f"{operation_name}.json", operation.to_dict())
    _execute_reference_operation(operation, artifacts=artifacts)
    return operation


def _execute_reference_operation(operation: RuntimeOperation, *, artifacts: Path) -> None:
    """Launch project-owned WebGame operations without turning argv into a shell."""

    if operation.adapter_id != "webgame":
        return
    artifacts.mkdir(parents=True, exist_ok=True)
    if operation.operation == "stop_recording":
        outcome = _run_process(operation.argv, cwd=PROJECT_ROOT, timeout=operation.timeout_seconds)
        if not outcome.succeeded:
            raise ProgramBenchError("Playwright recorder did not accept stop: " + _bounded_text(outcome.stderr))
        return
    log_path = artifacts / f"{operation.operation}.log"
    with log_path.open("a", encoding="utf-8") as log:
        try:
            subprocess.Popen(
                list(operation.argv),
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as exc:
            raise ProgramBenchError(f"could not start Playwright operation: {exc}") from exc


def launch_reference(
    task: ProgramBenchTask, *, root: Path = RUN_ROOT, mode: str = "docker"
) -> RuntimeOperation | ReferencePlaySession:
    if mode not in {"docker", "lite"}:
        raise ValueError("reference launch mode must be docker or lite")
    if uses_isolated_reference_browser(task):
        if mode == "docker":
            browser = start_reference_browser_session(
                task, mode="play", track_id="preview", root=root
            )
            return _reference_play_from_browser_session(browser)
        return start_lite_reference_play_session(task, root=root)
    if is_local_task(task) and current_reference_build(task) is None:
        raise ProgramBenchError("reference play requires a current retained reference build")
    return _dispatch_reference_operation(
        task,
        "launch_reference",
        root=root,
        artifacts=_reference_operation_dir(root, task) / "launch",
    )


def start_recording(
    task: ProgramBenchTask,
    *,
    track_id: str = "main-loop",
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> RuntimeOperation | ReferenceBrowserSession:
    identifier = _safe_id(track_id, "track id")
    if mode not in {"docker", "lite"}:
        raise ValueError("reference recording mode must be docker or lite")
    if mode == "docker" and uses_isolated_reference_browser(task):
        return start_reference_browser_session(
            task,
            mode="record",
            track_id=identifier,
            root=root,
        )
    active = current_recording_state(task, root=root, mode=mode)
    if active.get("status") == "recording":
        raise ProgramBenchError(
            f"recording session {active.get('session_id', '')} is already in progress"
        )
    started_at = datetime.now(timezone.utc).isoformat()
    reference_build = current_reference_build(task)
    if (
        _is_indexed_repository_task(task) or is_local_task(task)
    ) and reference_build is None:
        raise ProgramBenchError("recording requires a current retained reference build")
    session_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f") + f"-{identifier}"
    session_dir = _recording_session_dir(root, task, session_id)
    session_dir.mkdir(parents=False, exist_ok=False)
    _write_recording_descriptor(
        session_dir,
        session_id=session_id,
        track_id=identifier,
        status="starting",
        started_at=started_at,
        reference_build_id=reference_build.build_id if reference_build else "",
        reference_output_sha256=(reference_build.output_sha256 if reference_build else ""),
    )
    try:
        operation = _dispatch_reference_operation(
            task,
            "start_recording",
            root=root,
            artifacts=session_dir,
        )
    except BaseException:
        _write_recording_descriptor(
            session_dir,
            session_id=session_id,
            track_id=identifier,
            status="failed",
            started_at=started_at,
        )
        raise
    _write_recording_descriptor(
        session_dir,
        session_id=session_id,
        track_id=identifier,
        status="recording",
        started_at=started_at,
    )
    _write_json(
        _recording_state_path(task),
        {
            "status": "recording",
            "session_id": session_id,
            "track_id": identifier,
            "started_at": started_at,
            "execution_mode": mode,
        },
    )
    return operation


def stop_recording(
    task: ProgramBenchTask,
    *,
    track_id: str,
    events: Sequence[Mapping[str, Any]],
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> RuntimeOperation | ReferenceBrowserSession:
    identifier = _safe_id(track_id, "track id")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        raise ValueError("recorded events must be a JSON object sequence")
    if mode not in {"docker", "lite"}:
        raise ValueError("reference recording mode must be docker or lite")
    if mode == "docker" and uses_isolated_reference_browser(task):
        active = current_reference_browser_session(task, root=root)
        if active is None or active.mode != "record" or active.track_id != identifier:
            raise ProgramBenchError("no matching isolated reference recording is active")
        return signal_reference_browser_session(
            task,
            action="stop",
            root=root,
        )
    state = current_recording_state(task, root=root, mode=mode)
    if state.get("status") != "recording" or not state.get("session_id"):
        raise ProgramBenchError("no reference recording is currently in progress")
    if state.get("execution_mode", mode) != mode:
        raise ProgramBenchError("active reference recording uses a different runtime mode")
    session_id = str(state["session_id"])
    started_at = str(state.get("started_at") or "")
    reference_artifacts = _recording_session_dir(root, task, session_id)
    operation = _dispatch_reference_operation(
        task,
        "stop_recording",
        root=root,
        artifacts=reference_artifacts,
    )
    recorded_jsonl = reference_artifacts / "recording.jsonl"
    if operation.adapter_id == "webgame":
        metadata_path = reference_artifacts / "session_metadata.json"
        deadline = time.monotonic() + 20
        metadata_status = ""
        while time.monotonic() < deadline:
            if metadata_path.is_file():
                try:
                    metadata_status = str(
                        json.loads(metadata_path.read_text(encoding="utf-8")).get("status")
                        or ""
                    )
                except (OSError, json.JSONDecodeError):
                    metadata_status = ""
            if recorded_jsonl.is_file() and metadata_status == "complete":
                break
            time.sleep(0.1)
        if not recorded_jsonl.is_file() or metadata_status != "complete":
            if metadata_status == "failed":
                current_recording_state(task, root=root, mode=mode)
                raise ProgramBenchError(
                    "Playwright recording failed; review the take diagnostics and record a new take"
                )
            raise ProgramBenchError(
                "Playwright recording is still finalizing; refresh and stop again after the browser closes"
            )
        shutil.copyfile(recorded_jsonl, task.package_dir / "tracks" / f"{identifier}.jsonl")
    else:
        _write_json(
            task.package_dir / "tracks" / f"{identifier}.json",
            {"schema_version": SCHEMA_VERSION, "track_id": identifier, "events": list(events)},
        )
    stopped_at = datetime.now(timezone.utc).isoformat()
    _write_recording_descriptor(
        reference_artifacts,
        session_id=session_id,
        track_id=identifier,
        status="complete",
        started_at=started_at,
        stopped_at=stopped_at,
    )
    _write_json(
        _recording_state_path(task),
        {
            "status": "stopped",
            "session_id": session_id,
            "track_id": identifier,
            "stopped_at": stopped_at,
        },
    )
    if mode == "lite" and uses_isolated_reference_browser(task):
        recording = next(
            item
            for item in discover_reference_recordings(task, root=root)
            if item.session_id == session_id
        )
        _write_lite_reference_browser_attestation(task, recording)
    return operation


def replay_reference_recording(
    task: ProgramBenchTask,
    *,
    session_id: str,
    root: Path = RUN_ROOT,
    mode: str = "docker",
) -> ReferenceBrowserSession | RuntimeOperation:
    """Replay a retained take without first promoting it into the evaluator."""

    identifier = _safe_id(session_id, "recording session id")
    recording = next(
        (
            item
            for item in discover_reference_recordings(task, root=root)
            if item.session_id == identifier
        ),
        None,
    )
    if recording is None or not recording.trajectory_path.is_file():
        raise ProgramBenchError("reference recording trajectory is missing")
    if mode not in {"docker", "lite"}:
        raise ValueError("reference replay mode must be docker or lite")
    if mode == "docker" and uses_isolated_reference_browser(task):
        _require_reference_browser_attestation(task, recording)
        return start_reference_browser_session(
            task,
            mode="replay",
            track_id=recording.track_id,
            track=recording.trajectory_path,
            root=root,
        )
    return _dispatch_reference_operation(
        task,
        "replay_track",
        root=root,
        track=recording.trajectory_path,
        artifacts=_reference_operation_dir(root, task) / "replays" / identifier,
    )


def _required_trajectory_replay_completed(entry: Mapping[str, Any]) -> bool:
    process = entry.get("process")
    if isinstance(process, Mapping) and (
        process.get("returncode") != 0 or process.get("timed_out") is not False
    ):
        return False

    completion_signals: list[Any] = []
    metrics = entry.get("metrics")
    if isinstance(metrics, Mapping) and "replay_completed" in metrics:
        completion_signals.append(metrics["replay_completed"])
    components = entry.get("components")
    if isinstance(components, Mapping) and "trajectory" in components:
        completion_signals.append(components["trajectory"])
    if not completion_signals:
        completion_signals.append(entry.get("score", 0.0))
    try:
        return all(float(value) == 1.0 for value in completion_signals)
    except (TypeError, ValueError):
        return False


def _public_static_frame(task: ProgramBenchTask) -> Path | None:
    inputs = task.manifest.get("inputs")
    design = inputs.get("design") if isinstance(inputs, Mapping) else None
    if not isinstance(design, list):
        return None
    public_root = (task.package_dir / "public").resolve()
    for relative in design:
        if not isinstance(relative, str) or Path(relative).suffix.casefold() not in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
        }:
            continue
        try:
            source = _inside(task.package_dir, relative)
        except ValueError:
            continue
        if (
            source.is_relative_to(public_root)
            and source.is_file()
            and not source.is_symlink()
        ):
            return source
    return None


def _static_public_frame_probe_project(
    task: ProgramBenchTask, *, artifacts_root: Path
) -> Path | None:
    source = _public_static_frame(task)
    if source is None:
        return None
    project = artifacts_root / "static-public-frame-probe" / "project"
    project.mkdir(parents=True, exist_ok=True)
    frame = project / ("frame" + source.suffix.casefold())
    shutil.copy2(source, frame)
    frame_name = json.dumps(frame.name)
    (project / "index.html").write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        "<title>Static public frame probe</title>"
        "<style>html,body,canvas{width:100%;height:100%;margin:0;background:#000}"
        "canvas{display:block;object-fit:contain}</style></head><body>"
        "<canvas id=\"game\" width=\"1280\" height=\"720\"></canvas><script>"
        f"const image=new Image();image.src={frame_name};"
        "image.onload=()=>{const canvas=document.getElementById('game');"
        "const context=canvas.getContext('2d');context.drawImage(image,0,0,1280,720);};"
        "</script></body></html>\n",
        encoding="utf-8",
    )
    return project


#: The strongest shortcut the public pack makes possible.  A candidate that
#: paints the approved design frame onto a real canvas, animates a token
#: element, and answers the documented keys satisfies every liveness signal the
#: evaluator collects while implementing none of the game.  This was not a
#: hypothetical: a 5.6 KB hand-traced candidate scored 0.90 against a 0.997
#: reference on ``threejs-DiametrFQ-DDDetris``.  The static probe cannot catch
#: it, because that probe is only rejected for having no motion at all.
_PUBLIC_FRAME_MIMIC_PROBE_ID = "animated_public_frame"


def _public_frame_mimic_contract_surface(
    task: ProgramBenchTask,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Collect the runtime-contract surface a shortcut would trivially satisfy.

    The contract lives with the hidden evaluator, but nothing in it is secret in
    practice: a title and a few on-screen labels are readable straight off the
    public design frame.  The probe reads them here so it stands where a real
    shortcut stands.  A probe that skipped this measured 0.2289 below the
    reference and would have passed calibration, while the hand-traced candidate
    that actually satisfied the title check sat 0.0947 away.
    """

    evaluator = task.manifest.get("evaluator")
    relative = str(evaluator.get("path") or "") if isinstance(evaluator, Mapping) else ""
    if not relative:
        return "", (), ()
    try:
        contracts = _inside(task.package_dir, relative) / "contracts"
    except ValueError:
        return "", (), ()
    title = ""
    visible_text: list[str] = []
    selectors: list[str] = []
    if not contracts.is_dir():
        return "", (), ()
    for path in sorted(contracts.glob("*.json")):
        try:
            contract = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(contract, Mapping):
            continue
        if not title and isinstance(contract.get("title_contains"), str):
            title = contract["title_contains"]
        for key, sink in (("visible_text", visible_text), ("selectors", selectors)):
            values = contract.get(key)
            if isinstance(values, list):
                sink.extend(item for item in values if isinstance(item, str) and item)
    return title, tuple(dict.fromkeys(visible_text)), tuple(dict.fromkeys(selectors))


def _animated_public_frame_probe_project(
    task: ProgramBenchTask, *, artifacts_root: Path
) -> Path | None:
    """Build the best shortcut a candidate could write from the public pack.

    The moving marker is sized against the evaluator's own temporal gate rather
    than guessed: that gate downsamples to 160x90 and asks for 0.2% of pixels to
    change, so a 64 px block clears it by an order of magnitude while costing
    almost nothing in visual similarity.  A weaker mimic would pass calibration
    and leave the shortcut it was built to expose wide open.
    """

    source = _public_static_frame(task)
    if source is None:
        return None
    project = artifacts_root / "animated-public-frame-probe" / "project"
    project.mkdir(parents=True, exist_ok=True)
    frame = project / ("frame" + source.suffix.casefold())
    shutil.copy2(source, frame)
    frame_name = json.dumps(frame.name)
    title, visible_text, selectors = _public_frame_mimic_contract_surface(task)
    surface = (f"document.title={json.dumps(title)};" if title else "") + "".join(
        "{const label=document.createElement('div');"
        f"label.textContent={json.dumps(text)};"
        "document.body.appendChild(label);}"
        for text in visible_text
    ) + "".join(
        "{const node=document.createElement('div');"
        + (
            f"node.id={json.dumps(selector[1:])};"
            if selector.startswith("#")
            else f"node.className={json.dumps(selector[1:])};"
        )
        + "node.textContent='.';document.body.appendChild(node);}"
        for selector in selectors
        if selector.startswith(("#", ".")) and len(selector) > 1
    )
    (project / "index.html").write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        "<title>Animated public frame probe</title>"
        "<style>html,body{margin:0;background:#000}"
        "canvas{display:block;width:100%;height:auto}</style></head><body>"
        "<canvas id=\"game\" width=\"1280\" height=\"720\"></canvas><script>"
        + surface
        + f"const image=new Image();image.src={frame_name};"
        "const canvas=document.getElementById('game');"
        "const context=canvas.getContext('2d');"
        "canvas.tabIndex=0;let lean=0,phase=0,ready=false;"
        "image.onload=()=>{ready=true;};"
        "function draw(){phase+=1;"
        "context.clearRect(0,0,1280,720);"
        "if(ready){context.drawImage(image,lean,0,1280,720);}"
        "const x=560+Math.round(Math.sin(phase/18)*160)+lean;"
        "context.fillStyle=phase%36<18?'#ff2d55':'#00e5ff';"
        "context.fillRect(x,624,64,64);"
        "requestAnimationFrame(draw);}"
        "requestAnimationFrame(draw);"
        "function nudge(step){lean=Math.max(-24,Math.min(24,lean+step));}"
        "addEventListener('keydown',event=>{"
        "const keys={ArrowLeft:-6,ArrowRight:6,ArrowUp:-3,ArrowDown:3,Space:6,' ':6};"
        "const step=keys[event.code]!==undefined?keys[event.code]:keys[event.key];"
        "if(step!==undefined){event.preventDefault();nudge(step);}});"
        "canvas.addEventListener('pointerdown',event=>{canvas.focus();"
        "nudge(event.clientX<canvas.getBoundingClientRect().width/2?-6:6);});"
        "</script></body></html>\n",
        encoding="utf-8",
    )
    return project


def _static_public_frame_probe_rejected(
    task: ProgramBenchTask, result: Mapping[str, Any]
) -> bool:
    entries = {
        str(entry.get("id") or ""): entry
        for entry in result.get("trajectories", [])
        if isinstance(entry, Mapping)
    }
    governed = 0
    for definition in task.trajectories:
        evidence = definition.get("evidence")
        if (
            not isinstance(evidence, Mapping)
            or evidence.get("trajectory_quality_policy")
            != WEBGAME_TRAJECTORY_QUALITY_POLICY
        ):
            continue
        governed += 1
        entry = entries.get(str(definition.get("id") or ""))
        gate = entry.get("quality_gate") if isinstance(entry, Mapping) else None
        components = entry.get("components") if isinstance(entry, Mapping) else None
        if (
            not isinstance(gate, Mapping)
            or gate.get("schema") != WEBGAME_TEMPORAL_GATE_SCHEMA
            or gate.get("required") is not True
            or gate.get("dynamic_evidence_passed") is not False
            or not isinstance(components, Mapping)
        ):
            return False
        try:
            if float(components.get("motion")) != 0.0 or float(
                components.get("trajectory")
            ) != 0.0:
                return False
        except (TypeError, ValueError):
            return False
    return governed > 0


def _evaluation_backend_identity():
    from bench_builder.evaluation.jobs import backend_identity
    return backend_identity()


def calibrate_ground_truth(
    task: ProgramBenchTask,
    *,
    mode: str = "docker",
    root: Path = RUN_ROOT,
    force: bool = False,
) -> CalibrationReport:
    """Run reproducible reference/starter evidence before any agent invocation."""

    if mode not in {"docker", "lite", "local"}:
        raise ValueError("calibration mode must be docker, lite, or local")
    _require_indexed_workflow(task)
    _require_indexed_reference_browser_evidence(
        task, root=root, mode=mode if mode in {"docker", "lite"} else None
    )
    if mode in {"docker", "lite"}:
        blockers = preflight_calibration(task, root=root, mode=mode)
        if blockers:
            raise ProgramBenchError("calibration preflight failed: " + "; ".join(blockers))
    _require_approved_evaluator(task)
    if _is_indexed_repository_task(task) and mode == "docker":
        _require_current_public_pack(task)
        from bench_builder.runtime_bootstrap import validate_runtime_lock

        validate_runtime_lock(
            task,
            evaluator_image=str(task.manifest.get("evaluator", {}).get("image") or ""),
        )
    elif _is_indexed_repository_task(task):
        _require_current_public_pack(task)
    evaluator = task.manifest.get("evaluator", {})
    raw_settings = evaluator.get("calibration", {})
    raw_settings = raw_settings if isinstance(raw_settings, Mapping) else {}
    repetitions = int(raw_settings.get("repetitions", 3))
    seed = int(raw_settings.get("seed", 0))
    minimum_reference_score = float(
        raw_settings.get("minimum_reference_score", evaluator.get("minimum_ground_truth_score", 0.99))
    )
    minimum_score_gap = float(raw_settings.get("minimum_score_gap", 0.20))
    maximum_component_variance = float(raw_settings.get("maximum_component_variance", 0.05))
    if repetitions < 3:
        raise ProgramBenchError("ground-truth calibration requires at least three repetitions")
    if not 0.0 <= minimum_reference_score <= 1.0 or not 0.0 <= minimum_score_gap <= 1.0:
        raise ProgramBenchError("calibration score thresholds must be between 0 and 1")
    if maximum_component_variance < 0.0:
        raise ProgramBenchError("maximum component variance must be non-negative")

    adapter = _runtime_adapter(task)
    artifacts_root = root / "calibration" / task.task_id
    artifacts_root.mkdir(parents=True, exist_ok=True)
    reference_runtime = _formal_reference_runtime_root(task)
    digests = {
        "source": _json_digest(task.manifest.get("source", {})),
        "reference_files": _governed_tree_sha256(task.reference_dir),
        "reference_runtime_files": _governed_tree_sha256(reference_runtime),
        "starter_files": _governed_tree_sha256(task.starter_dir),
        "public_files": _governed_tree_sha256(task.package_dir / "public"),
        "public_pack": _json_digest(
            task.manifest.get("public_pack")
            if isinstance(task.manifest.get("public_pack"), dict)
            else task.manifest.get("inputs", {})
        ),
        "evaluator": _json_digest(
            {
                "approved_digest": evaluator.get("approved_digest"),
                "image": evaluator.get("image"),
                "legacy_definition": {
                    "tests": evaluator.get("tests", []),
                    "trajectories": evaluator.get("trajectories", []),
                },
                "files": _governed_tree_sha256(task.evaluator_dir),
            }
        ),
        "tracks": _governed_tree_sha256(task.package_dir / "tracks"),
        "config": _json_digest(
            {
                "evaluation_backend": _evaluation_backend_identity(),
                "calibration_policy_version": CALIBRATION_POLICY_VERSION,
                "repetitions": repetitions,
                "seed": seed,
                "minimum_reference_score": minimum_reference_score,
                "minimum_score_gap": minimum_score_gap,
                "maximum_component_variance": maximum_component_variance,
                "weights": evaluator.get("metric_weights") or evaluator.get("weights", {}),
                "mode": mode,
            }
        ),
        "adapter": _json_digest(
            {
                "adapter_id": adapter.capability.adapter_id,
                "runtime_engine": adapter.capability.runtime_engine,
                "required_tools": list(adapter.capability.required_tools),
            }
        ),
    }
    fingerprint = _json_digest(digests)
    calibration_path = task.package_dir / "calibration.json"
    if calibration_path.is_file() and not force:
        existing = _read_json(calibration_path)
        retained_digest = existing.get("evidence_sha256")
        manifest_calibration = task.manifest.get("calibration")
        if (
            existing.get("status") == "calibrated"
            and existing.get("fingerprint") == fingerprint
            and isinstance(retained_digest, str)
            and retained_digest == _calibration_record_digest(existing)
            and isinstance(manifest_calibration, Mapping)
            and manifest_calibration.get("status") == "calibrated"
            and manifest_calibration.get("evidence_sha256") == retained_digest
        ):
            return CalibrationReport(
                calibration_path,
                str(existing.get("status") or "unknown"),
                int(existing.get("repetitions") or repetitions),
                int(existing.get("seed") or seed),
                float(existing.get("minimum_reference_score") or minimum_reference_score),
                float(existing.get("minimum_score_gap") or minimum_score_gap),
                tuple(existing.get("reference_runs") or ()),
                existing.get("starter_run") if isinstance(existing.get("starter_run"), dict) else None,
                dict(existing.get("artifacts") or {}),
            )

    def calibrated_result(result: Mapping[str, Any]) -> dict[str, Any]:
        return _apply_metric_weights(evaluator, result)

    def reference_subrun_failures(subrun: Mapping[str, Any]) -> list[str]:
        result = subrun["result"]
        failures: list[str] = []
        tests = result.get("tests", [])
        trajectories = result.get("trajectories", [])
        if any(
            not item.get("passed", False)
            for item in tests
            if isinstance(item, Mapping)
        ):
            failures.append(
                f"reference repeat {subrun['repeat']} failed a required executable check"
            )
        if any(
            not _required_trajectory_replay_completed(item)
            for item in trajectories
            if isinstance(item, Mapping)
        ):
            failures.append(
                f"reference repeat {subrun['repeat']} failed a required trajectory replay"
            )
        if (
            float(result.get("scores", {}).get("overall", 0.0) or 0.0)
            < minimum_reference_score
        ):
            failures.append(f"reference repeat {subrun['repeat']} scored below threshold")
        return failures

    case_evaluation = bool(evaluator.get("judge_cases"))
    reference_runs: list[dict[str, Any]] = []
    reference_failure: list[str] = []
    for repeat in range(repetitions):
        subrun_dir = artifacts_root / f"reference-{repeat + 1}"
        result = calibrated_result(
            evaluate_project(task, reference_runtime, output_dir=subrun_dir, mode=mode)
        )
        subrun = {
            "repeat": repeat + 1,
            "seed": seed,
            "runtime": adapter.capability.adapter_id,
            "result": result,
            "artifacts": {"output_dir": subrun_dir.as_posix()},
        }
        _write_json(subrun_dir / "calibration-subrun.json", subrun)
        reference_runs.append(subrun)
        failures = reference_subrun_failures(subrun)
        reference_failure.extend(failures)
        if failures and not case_evaluation:
            break

    # Curator Play/Record uses the adapter's host-browser preflight. Formal calibration
    # already passed preflight_calibration above and executes the hidden evaluator in its
    # attested Docker image, so it must not depend on host Playwright/Chromium availability.
    reference_valid = not reference_failure
    for component in _METRIC_COMPONENTS:
        values = [
            float(subrun["result"]["scores"]["components"].get(component, 0.0) or 0.0)
            for subrun in reference_runs
        ]
        if values and max(values) - min(values) > maximum_component_variance:
            reference_valid = False
            reference_failure.append(f"reference {component} score drift exceeds tolerance")

    reference_mean = (
        sum(float(subrun["result"]["scores"]["overall"]) for subrun in reference_runs)
        / len(reference_runs)
        if reference_runs
        else 0.0
    )

    negative_probes: dict[str, Any] = {}
    mimic_discriminated: bool | None = None
    if not case_evaluation and _is_indexed_repository_task(task) and task.engine.casefold() in {"webgame", "godot"}:
        if not reference_valid:
            negative_probes["static_public_frame"] = {
                "status": "not_evaluated",
                "reason": "reference evidence is already invalid",
            }
        else:
            probe_project = _static_public_frame_probe_project(
                task, artifacts_root=artifacts_root
            )
            if probe_project is None:
                negative_probes["static_public_frame"] = {
                    "status": "not_applicable",
                    "reason": "approved public pack has no raster design frame",
                }
            else:
                probe_output = (
                    artifacts_root / "static-public-frame-probe" / "evaluation"
                )
                probe_result = calibrated_result(
                    evaluate_project(
                        task,
                        probe_project,
                        output_dir=probe_output,
                        mode=mode,
                    )
                )
                probe_rejected = _static_public_frame_probe_rejected(task, probe_result)
                negative_probes["static_public_frame"] = {
                    "status": "rejected" if probe_rejected else "failed",
                    "source_sha256": _sha256_file(_public_static_frame(task)),
                    "result": probe_result,
                    "artifacts": {"output_dir": probe_output.as_posix()},
                }
                if not probe_rejected:
                    reference_valid = False
                    reference_failure.append(
                        "static public-frame shortcut was not rejected by temporal motion evidence"
                    )

        mimic_project = (
            _animated_public_frame_probe_project(task, artifacts_root=artifacts_root)
            if reference_valid
            else None
        )
        if not reference_valid:
            negative_probes[_PUBLIC_FRAME_MIMIC_PROBE_ID] = {
                "status": "not_evaluated",
                "reason": "reference evidence is already invalid",
            }
        elif mimic_project is None:
            negative_probes[_PUBLIC_FRAME_MIMIC_PROBE_ID] = {
                "status": "not_applicable",
                "reason": "approved public pack has no raster design frame",
            }
        else:
            mimic_output = (
                artifacts_root / "animated-public-frame-probe" / "evaluation"
            )
            mimic_result = calibrated_result(
                evaluate_project(
                    task,
                    mimic_project,
                    output_dir=mimic_output,
                    mode=mode,
                )
            )
            mimic_score = float(mimic_result["scores"]["overall"])
            observed_gap = reference_mean - mimic_score
            mimic_discriminated = observed_gap >= minimum_score_gap
            negative_probes[_PUBLIC_FRAME_MIMIC_PROBE_ID] = {
                "status": "rejected" if mimic_discriminated else "not_discriminative",
                "source_sha256": _sha256_file(_public_static_frame(task)),
                "reference_mean_score": reference_mean,
                "probe_score": mimic_score,
                "observed_score_gap": observed_gap,
                "required_score_gap": minimum_score_gap,
                "result": mimic_result,
                "artifacts": {"output_dir": mimic_output.as_posix()},
            }
            if not mimic_discriminated:
                reference_failure.append(
                    "a canvas mimic of the public design frame scored within "
                    "the required gap of the reference, so this task's metrics "
                    "cannot separate a recreation from a repainted screenshot"
                )

    starter_run: dict[str, Any] | None = None
    status = "invalid_ground_truth"
    if reference_valid and not case_evaluation:
        starter_dir = artifacts_root / "starter"
        starter_result = calibrated_result(
            evaluate_project(task, task.starter_dir, output_dir=starter_dir, mode=mode)
        )
        starter_run = {
            "seed": seed,
            "runtime": adapter.capability.adapter_id,
            "result": starter_result,
            "scores": starter_result["scores"],
            "artifacts": {"output_dir": starter_dir.as_posix()},
        }
        _write_json(starter_dir / "calibration-subrun.json", starter_run)
        starter_score = float(starter_result["scores"]["overall"])
        if reference_mean - starter_score < minimum_score_gap:
            status = "starter_not_discriminative"
        elif mimic_discriminated is False:
            status = "public_frame_mimic_not_discriminative"
        else:
            status = "calibrated"
    if case_evaluation:
        # Reference replay is diagnostic; it cannot qualify an arbitrary LLM rubric.
        status = "calibrated"
    calibration = {
        "diagnostic_only": case_evaluation,
        "schema_version": SCHEMA_VERSION,
        "calibration_policy_version": CALIBRATION_POLICY_VERSION,
        "calibration_id": fingerprint[:16],
        "fingerprint": fingerprint,
        "digests": digests,
        "status": status,
        "mode": mode,
        "repetitions": repetitions,
        "seed": seed,
        "minimum_reference_score": minimum_reference_score,
        "minimum_score_gap": minimum_score_gap,
        "maximum_component_variance": maximum_component_variance,
        "reference_runs": reference_runs,
        "starter_run": starter_run,
        "negative_probes": negative_probes,
        "diagnostics": reference_failure,
        "artifacts": {"root": artifacts_root.as_posix()},
    }
    calibration["evidence_sha256"] = _calibration_record_digest(calibration)
    _write_json(calibration_path, calibration)
    manifest = json.loads(json.dumps(task.manifest))
    manifest["calibration"] = {
        "status": status,
        "calibration_id": calibration["calibration_id"],
        "fingerprint": fingerprint,
        "mode": mode,
        "evidence_sha256": calibration["evidence_sha256"],
    }
    manifest["agent_ready"] = status == "calibrated"
    _write_json(task.manifest_path, manifest)
    return CalibrationReport(
        calibration_path,
        status,
        repetitions,
        seed,
        minimum_reference_score,
        minimum_score_gap,
        tuple(reference_runs),
        starter_run,
        calibration["artifacts"],
    )


def save_runtime_settings(
    task: ProgramBenchTask,
    *,
    evaluator_image: str,
    agent_image: str,
    tests_weight: float,
    trajectories_weight: float,
    minimum_ground_truth_score: float,
    agent_network: str,
    evaluator_network: str,
) -> ProgramBenchTask:
    if agent_network != "none" or evaluator_network != "none":
        raise ValueError("agent and evaluator sandbox networks must be none")
    evaluator_image = str(evaluator_image).strip()
    agent_image = str(agent_image).strip()
    if evaluator_image and not IMMUTABLE_IMAGE.fullmatch(evaluator_image):
        raise ValueError("evaluator image must use an immutable digest")
    if agent_image and not IMMUTABLE_IMAGE.fullmatch(agent_image):
        raise ValueError("default agent image must use an immutable digest")
    minimum = float(minimum_ground_truth_score)
    if not 0.0 <= minimum <= 1.0:
        raise ValueError("minimum ground-truth score must be between 0 and 1")
    manifest = json.loads(json.dumps(task.manifest))
    previous_runtime = {
        "evaluator_image": manifest["evaluator"].get("image"),
        "weights": manifest["evaluator"].get("weights"),
        "minimum_ground_truth_score": manifest["evaluator"].get(
            "minimum_ground_truth_score"
        ),
        "agent_image": manifest["sandbox"].get("agent_image"),
        "agent_network": manifest["sandbox"].get("agent_network"),
        "evaluator_network": manifest["sandbox"].get("evaluator_network"),
    }
    manifest["evaluator"]["image"] = evaluator_image
    manifest["evaluator"]["weights"] = {
        "tests": _weight(tests_weight, "tests weight"),
        "trajectories": _weight(trajectories_weight, "trajectory weight"),
    }
    manifest["evaluator"]["minimum_ground_truth_score"] = minimum
    calibration_settings = manifest["evaluator"].get("calibration")
    if isinstance(calibration_settings, dict):
        calibration_settings["minimum_reference_score"] = minimum
    manifest["sandbox"]["agent_image"] = agent_image
    manifest["sandbox"]["agent_network"] = agent_network
    manifest["sandbox"]["evaluator_network"] = evaluator_network
    current_runtime = {
        "evaluator_image": manifest["evaluator"].get("image"),
        "weights": manifest["evaluator"].get("weights"),
        "minimum_ground_truth_score": manifest["evaluator"].get(
            "minimum_ground_truth_score"
        ),
        "agent_image": manifest["sandbox"].get("agent_image"),
        "agent_network": manifest["sandbox"].get("agent_network"),
        "evaluator_network": manifest["sandbox"].get("evaluator_network"),
    }
    if current_runtime != previous_runtime:
        manifest.pop("calibration", None)
        manifest.pop("finalization", None)
        manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def save_sandbox_resources(
    task: ProgramBenchTask,
    *,
    cpus: float,
    memory_mb: int,
    pids_limit: int,
    timeout_seconds: int,
) -> ProgramBenchTask:
    """Persist the resource ceiling used by the formal offline Agent container."""

    cpu_limit = float(cpus)
    memory_limit = int(memory_mb)
    process_limit = int(pids_limit)
    timeout_limit = int(timeout_seconds)
    if (
        not math.isfinite(cpu_limit)
        or cpu_limit <= 0
        or memory_limit <= 0
        or process_limit <= 0
        or timeout_limit <= 0
    ):
        raise ValueError("CPU, memory, PID, and timeout limits must be positive")
    manifest = json.loads(json.dumps(task.manifest))
    sandbox = manifest["sandbox"]
    previous = {
        "cpus": float(sandbox.get("cpus", 2.0)),
        "memory_mb": int(sandbox.get("memory_mb", 4096)),
        "pids_limit": int(sandbox.get("pids_limit", 512)),
        "timeout_seconds": int(sandbox.get("timeout_seconds", 1800)),
    }
    current = {
        "cpus": cpu_limit,
        "memory_mb": memory_limit,
        "pids_limit": process_limit,
        "timeout_seconds": timeout_limit,
    }
    sandbox.update(current)
    if current != previous:
        manifest.pop("finalization", None)
    _write_json(task.manifest_path, manifest)
    return load_task(task.manifest_path)


def save_runtime_bundle(
    task: ProgramBenchTask,
    *,
    builder_profile: BuilderProfile | None,
    evaluator_image: str,
    agent_profile: AgentProfile,
    builder_registry: str | Path = BUILDER_PROFILE_PATH,
    agent_registry: str | Path = AGENT_PROFILE_PATH,
) -> ProgramBenchTask:
    """Validate and save the three operator-owned OCI contracts in one action."""

    plan = _reference_build_plan(task)
    builder_required = plan is None or plan.strategy != "static-copy"
    if builder_required and builder_profile is None:
        raise ProgramBenchError("this reference build requires a builder profile")
    if builder_profile is not None:
        _validate_builder_profile(task, builder_profile)
    _validate_agent_profile_definition(task, agent_profile)
    evaluator = str(evaluator_image).strip()
    if not IMMUTABLE_IMAGE.fullmatch(evaluator):
        raise ProgramBenchError("evaluator image must use an immutable digest")

    evaluator_settings = task.manifest.get("evaluator", {})
    sandbox = task.manifest.get("sandbox", {})
    weights = evaluator_settings.get("weights", {})
    builder_path = Path(builder_registry)
    agent_path = Path(agent_registry)
    targets = (builder_path, agent_path, task.manifest_path)
    originals = {
        path: path.read_bytes() if path.is_file() else None
        for path in targets
    }
    try:
        if builder_profile is not None:
            save_builder_profile(builder_profile, builder_path)
        save_agent_profile(agent_profile, agent_path)
        return save_runtime_settings(
            task,
            evaluator_image=evaluator,
            agent_image=agent_profile.image,
            tests_weight=float(weights.get("tests", 0.6)),
            trajectories_weight=float(weights.get("trajectories", 0.4)),
            minimum_ground_truth_score=float(
                evaluator_settings.get("minimum_ground_truth_score", 0.99)
            ),
            agent_network=str(sandbox.get("agent_network", "none")),
            evaluator_network=str(sandbox.get("evaluator_network", "none")),
        )
    except (OSError, ProgramBenchError, ValueError):
        for path, content in originals.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        raise


def _detect_license_evidence(package_dir: Path) -> tuple[str, str] | None:
    for root in (package_dir / "task_gt", package_dir / "task"):
        if not root.is_dir():
            continue
        for path in root.iterdir():
            if path.is_file() and (
                path.name.casefold().startswith("license")
                or path.name.casefold().startswith("copying")
            ):
                content = path.read_bytes()
                if content.strip():
                    return (
                        path.relative_to(package_dir).as_posix(),
                        hashlib.sha256(content).hexdigest(),
                    )
    return None


def _detect_license(package_dir: Path) -> str | None:
    evidence = _detect_license_evidence(package_dir)
    return Path(evidence[0]).name if evidence else None


def _git(args: Sequence[str], *, cwd: Path | None = None, text: bool = True, stdout=None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            stdout=subprocess.PIPE if stdout is None else stdout,
            stderr=subprocess.PIPE,
            text=text,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")
        raise ProgramBenchError(f"git command failed: {str(detail).strip()}") from exc


def _extract_commit(repository: Path, commit: str, target: Path) -> None:
    # Keep the archive off the Python heap. Wait for Git to succeed before
    # touching the destination, retaining the existing failure semantics.
    with tempfile.TemporaryFile() as archive:
        _git(["archive", "--format=tar", commit], cwd=repository, text=False, stdout=archive)
        archive.seek(0)
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=archive, mode="r:") as handle:
            for member in handle.getmembers():
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ProgramBenchError(f"unsafe path in git archive: {member.name}")
                destination = (target / member_path).resolve()
                if not destination.is_relative_to(target.resolve()):
                    raise ProgramBenchError(f"unsafe path in git archive: {member.name}")
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source = handle.extractfile(member)
                    if source is None:
                        raise ProgramBenchError(f"could not extract git object: {member.name}")
                    with source, destination.open("wb") as output:
                        shutil.copyfileobj(source, output)


def _governed_tree_revision(root: Path, excluded: tuple[str, ...]) -> str:
    """Fingerprint tree membership and file revisions without reading contents."""

    excluded_names = set(excluded)
    digest = hashlib.sha256()
    for path in sorted(
        (item for item in root.rglob("*") if item.is_file()),
        key=lambda item: item.as_posix(),
    ):
        relative_parts = path.relative_to(root).parts
        if excluded_names and any(
            part.casefold() in excluded_names for part in relative_parts
        ):
            continue
        try:
            lexical = path.lstat()
            target = path.stat()
        except OSError as exc:
            raise ProgramBenchError("governed tree changed while being inspected") from exc
        revision = (
            path.relative_to(root).as_posix(),
            lexical.st_dev,
            lexical.st_ino,
            lexical.st_size,
            lexical.st_mtime_ns,
            lexical.st_ctime_ns,
            target.st_dev,
            target.st_ino,
            target.st_size,
            target.st_mtime_ns,
            target.st_ctime_ns,
        )
        digest.update(json.dumps(revision, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=32)
def _governed_tree_sha256_cached(
    resolved_root: str, excluded: tuple[str, ...], revision: str
) -> str:
    root = Path(resolved_root)
    excluded_names = set(excluded)
    digest = hashlib.sha256()
    for path in sorted(
        (item for item in root.rglob("*") if item.is_file()),
        key=lambda item: item.as_posix(),
    ):
        relative_parts = path.relative_to(root).parts
        if excluded_names and any(
            part.casefold() in excluded_names for part in relative_parts
        ):
            continue
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    if _governed_tree_revision(root, excluded) != revision:
        raise ProgramBenchError("governed tree changed while hashing")
    return digest.hexdigest()


def _governed_tree_sha256(root: Path, *, exclude: Sequence[str] = ()) -> str:
    try:
        # Preserve the original empty-tree digest for optional roots that have
        # not been materialized yet (for example, a task without public inputs).
        resolved = root.resolve(strict=False)
    except OSError as exc:
        raise ProgramBenchError("governed tree is unavailable") from exc
    excluded = tuple(sorted({name.casefold() for name in exclude}))
    revision = _governed_tree_revision(resolved, excluded)
    return _governed_tree_sha256_cached(str(resolved), excluded, revision)


def enable_local_task_workflow(package: str | Path) -> ProgramBenchTask:
    """Enable the governed workbench for an existing hand-built task package.

    Local tasks intentionally have no repository URL, Git revision, source index,
    repository-license attestation, or acquisition fingerprint. Reference builds
    and calibration bind the files only when those downstream stages run.
    """

    task = load_task(package)
    if _is_indexed_repository_task(task):
        raise ProgramBenchError(
            "an indexed repository task cannot be converted to a local task"
        )
    adapter = runtime_adapter_for_source(task.engine)
    if adapter is None or not adapter.capability.ready:
        raise ProgramBenchError(f"no runtime adapter supports {task.engine}")
    if not task.starter_dir.is_dir() or not task.reference_dir.is_dir():
        raise ProgramBenchError("local task must contain task/ and task_gt/ directories")

    source = task.manifest.get("source")
    source = dict(source) if isinstance(source, Mapping) else {}

    record_id = f"local:{task.task_id}"
    local_source = {
        "kind": "local_task",
        "record_id": record_id,
        "source_engine": task.engine,
        "runtime_adapter": adapter.capability.adapter_id,
        "prepared_at": str(source.get("prepared_at") or "")
        or datetime.now(timezone.utc).isoformat(),
    }
    manifest = json.loads(json.dumps(task.manifest))
    manifest["source"] = local_source
    manifest.pop("calibration", None)
    manifest.pop("finalization", None)
    manifest["agent_ready"] = False
    _write_json(task.manifest_path, manifest)

    workflow_path = task.package_dir / "workflow.json"
    if workflow_path.is_file():
        workflow = load_github_task_workflow(workflow_path)
        steps = dict(workflow.steps)
        steps.update(
            {
                "select_repository": "passed",
                "download_fingerprint": "passed",
                "public_pack": "passed",
            }
        )
        updated_workflow = replace(
            workflow,
            selected_record_id=record_id,
            steps=steps,
            source=local_source,
        )
    else:
        updated_workflow = GitHubTaskWorkflowRecord(
            task_id=task.task_id,
            selected_record_id=record_id,
            steps={
                "select_repository": "passed",
                "download_fingerprint": "passed",
                "public_pack": "passed",
                "hidden_evaluation": "not_started",
                "calibration": "not_started",
                "agent_run": "not_started",
                "review": "not_started",
            },
            source=local_source,
            job={},
            approvals={},
            error_history=(),
        )
    save_github_task_workflow(workflow_path, updated_workflow)
    (task.package_dir / "prompt.md").write_text(
        _prompt_text(manifest), encoding="utf-8"
    )
    return load_task(task.manifest_path)


def import_final_repository(
    record: Any,
    *,
    task_id: str,
    root: Path = TASK_ROOT,
    acquisition_dir: Path | None = None,
) -> ProgramBenchTask:
    """Materialize one immutable final revision and a clean, agent-visible starter."""
    identifier = _safe_id(task_id, "task_id")
    target = root.resolve() / identifier
    if target.exists():
        raise ProgramBenchError(f"task package already exists: {target}")
    source_engine = str(getattr(record, "source_engine", "")).strip().casefold()
    repository_url = str(getattr(record, "url", "")).strip()
    adapter = runtime_adapter_for_source(source_engine)
    if not repository_url:
        raise ProgramBenchError("repository URL is required")
    if adapter is None or not adapter.capability.ready or not adapter.capability.supports_scaffold:
        raise ProgramBenchError(f"No qualifying runtime adapter for {source_engine or 'Unknown'}")
    root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="program-bench-final-clone-") as temp_dir:
        clone = Path(temp_dir) / "repository"
        _git(["clone", "--quiet", "--no-checkout", repository_url, str(clone)])
        final_ref = str(getattr(record, "revision", None) or "HEAD").strip()
        final_commit = _git(
            ["rev-parse", "--verify", f"{final_ref}^{{commit}}"], cwd=clone
        ).stdout.strip()
        staging = Path(tempfile.mkdtemp(prefix=f".{identifier}-", dir=root))
        try:
            reference = staging / "task_gt"
            _extract_commit(clone, final_commit, reference)
            adapter.create_clean_scaffold(staging / "task", task_id=identifier)
            instruction = "Recreate the approved game behavior from the public design pack."
            (staging / "task" / "task_config.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "task_id": identifier,
                        "name": getattr(record, "repository", identifier),
                        "engine_type": adapter.capability.runtime_engine,
                        "instruction": instruction,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (staging / "evaluator").mkdir()
            (staging / "tracks").mkdir()
            indexed_license = str(getattr(record, "license", None) or "").strip() or None
            source = {
                "repository": repository_url,
                "index_file": str(getattr(record, "index_file", "")),
                "index_record_id": str(getattr(record, "record_id", "")),
                "source_engine": source_engine,
                "runtime_adapter": adapter.capability.adapter_id,
                "final_ref": final_ref,
                "final_commit": final_commit,
                "acquired_at": datetime.now(timezone.utc).isoformat(),
                "license": indexed_license,
                "license_provenance": "source_index",
            }
            manifest = default_manifest(
                task_id=identifier,
                name=str(getattr(record, "repository", identifier)),
                engine=adapter.capability.runtime_engine,
                instruction=instruction,
                source=source,
            )
            _write_json(staging / MANIFEST_NAME, manifest)
            _write_json(
                staging / "workflow.json",
                {
                    "schema_version": 1,
                    "task_id": identifier,
                    "selected_record_id": source["index_record_id"],
                    "steps": {
                        "select_repository": "passed",
                        "download_fingerprint": "passed",
                        "public_pack": "not_started",
                        "hidden_evaluation": "not_started",
                        "calibration": "not_started",
                        "agent_run": "not_started",
                        "review": "not_started",
                    },
                    "source": source,
                },
            )
            (staging / "prompt.md").write_text(_prompt_text(manifest), encoding="utf-8")
            if acquisition_dir is not None and (acquisition_dir / "cancel.request").exists():
                raise AcquisitionCancelled("Cancellation requested before package promotion")
            shutil.move(staging, target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return load_task(target)


def _record_payload(record: Any) -> dict[str, Any]:
    return {
        key: getattr(record, key, None)
        for key in (
            "index_file",
            "record_id",
            "repository",
            "url",
            "source_engine",
            "runtime_engine",
            "category",
            "recommendation",
            "license",
            "revision",
            "adapter_id",
            "ready",
            "blocked_reason",
        )
    }


def _acquisition_job_path(job_id: str, acquisition_root: Path) -> Path:
    return acquisition_root / _safe_id(job_id, "job_id") / "job.json"


def _load_acquisition_job(job_id: str, acquisition_root: Path) -> dict[str, Any]:
    path = _acquisition_job_path(job_id, acquisition_root)
    with _ACQUISITION_LOCK:
        if not path.is_file():
            raise ProgramBenchError(f"acquisition job does not exist: {job_id}")
        return _read_json(path)


def _save_acquisition_job(job: Mapping[str, Any], acquisition_root: Path) -> dict[str, Any]:
    payload = dict(job)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    with _ACQUISITION_LOCK:
        _write_json(_acquisition_job_path(str(payload["job_id"]), acquisition_root), payload)
    return payload


def _append_acquisition_event(
    job_id: str,
    acquisition_root: Path,
    event: str,
    message: str,
    *,
    attempt: int | None = None,
) -> None:
    job_dir = _acquisition_job_path(job_id, acquisition_root).parent
    if job_dir.is_symlink():
        raise ProgramBenchError("acquisition log directory is not a regular local directory")
    job_dir.mkdir(parents=True, exist_ok=True)
    at = datetime.now(timezone.utc).isoformat()
    payload = {
        "at": at,
        "event": str(event),
        "message": " ".join(str(message).split())[:1000],
    }
    if attempt is not None:
        payload["attempt"] = int(attempt)
    with _ACQUISITION_LOCK:
        events_path = job_dir / "events.jsonl"
        terminal_path = job_dir / "terminal.log"
        if events_path.is_symlink() or terminal_path.is_symlink():
            raise ProgramBenchError("acquisition log is not a regular local file")
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        with terminal_path.open("a", encoding="utf-8") as stream:
            stream.write(
                f"{at} [{str(event).upper()}] {payload['message']}\n"
            )


def _canonical_acquisition_package(
    job: Mapping[str, Any], task_root: Path | None
) -> Path | None:
    task_id = _safe_id(str(job.get("task_id") or ""), "task_id")
    if task_root is not None:
        return task_root.resolve() / task_id
    artifacts = job.get("artifacts")
    package_value = artifacts.get("package") if isinstance(artifacts, Mapping) else None
    return Path(package_value) if isinstance(package_value, str) and package_value.strip() else None


def _acquisition_package_problem(
    job: Mapping[str, Any], *, verify_tree: bool, task_root: Path | None = None
) -> str | None:
    # Retained for API compatibility. Repository downloads are identified by
    # their Git commit; acquisition no longer fingerprints or rehashes task_gt.
    del verify_tree
    artifacts = job.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return "the retained package record is missing"
    package = _canonical_acquisition_package(job, task_root)
    if package is None:
        return "the retained package path is missing"
    try:
        package_stat = package.stat()
    except FileNotFoundError:
        return "the retained package directory is missing"
    except (PermissionError, OSError) as exc:
        raise AcquisitionPackageAccessError(
            "The retained repository package is temporarily inaccessible because "
            "Windows denied access. Wait for any active Lite agent run to finish, "
            "then refresh."
        ) from exc
    if not stat.S_ISDIR(package_stat.st_mode):
        return "the retained package directory is missing"
    manifest_path = package / MANIFEST_NAME
    try:
        manifest_stat = manifest_path.stat()
    except FileNotFoundError:
        return "the retained benchmark manifest is missing"
    except (PermissionError, OSError) as exc:
        raise AcquisitionPackageAccessError(
            "The retained repository package is temporarily inaccessible because "
            "Windows denied access. Wait for any active Lite agent run to finish, "
            "then refresh."
        ) from exc
    if not stat.S_ISREG(manifest_stat.st_mode):
        return "the retained benchmark manifest is missing"
    try:
        task = load_task(package)
        if task.task_id != str(job.get("task_id") or ""):
            return "the retained package task identity changed"
        source = task.manifest.get("source")
        if not isinstance(source, Mapping):
            return "the retained source metadata is missing"
        expected_commit = str(artifacts.get("final_commit") or "")
        if not expected_commit or source.get("final_commit") != expected_commit:
            return "the retained source commit no longer matches the acquisition"
        if not task.reference_dir.is_dir():
            return "the retained source directory is missing"
        if not task.starter_dir.is_dir() or not task.evaluator_dir.is_dir():
            return "the retained task scaffold is incomplete"
        if not (task.package_dir / "workflow.json").is_file() or not (
            task.package_dir / "prompt.md"
        ).is_file():
            return "the retained workflow metadata is incomplete"
        workflow = load_github_task_workflow(task.package_dir / "workflow.json")
        if workflow.task_id != task.task_id:
            return "the retained workflow task identity changed"
    except (OSError, ProgramBenchError, TypeError, ValueError) as exc:
        return f"the retained package cannot be verified ({exc})"
    return None


def _quarantine_failed_acquisition_package(
    job: Mapping[str, Any], acquisition_root: Path, *, task_root: Path | None = None
) -> Path | None:
    if job.get("failure_kind") != "package_missing_or_invalid":
        return None
    package = _canonical_acquisition_package(job, task_root)
    if package is None:
        return None
    if not package.exists() and not package.is_symlink():
        return None
    task_id = _safe_id(str(job.get("task_id") or ""), "task_id")
    if package.name != task_id:
        raise ProgramBenchError("refusing to quarantine an unexpected acquisition path")
    authoritative_root = task_root.resolve() if task_root is not None else None
    if authoritative_root is None:
        recorded_root = job.get("task_root")
        if isinstance(recorded_root, str) and recorded_root.strip():
            authoritative_root = Path(recorded_root).resolve()
    if authoritative_root is None or package.resolve() != (authoritative_root / task_id).resolve():
        raise ProgramBenchError("refusing to quarantine an acquisition outside its task root")
    if _is_link_or_reparse(package):
        raise ProgramBenchError("refusing to quarantine a linked acquisition package")
    quarantine_root = _acquisition_job_path(
        str(job["job_id"]), acquisition_root
    ).parent / "quarantine"
    quarantine_root.mkdir(parents=True, exist_ok=True)
    suffix = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    destination = quarantine_root / f"attempt-{int(job.get('attempt') or 0)}-{suffix}-{task_id}"
    # Windows can reject os.replace for a directory move across parent trees.
    # shutil.move keeps the recovery artifact and falls back to copy+remove.
    shutil.move(package, destination)
    return destination


def _verify_acquisition_record(record: Any) -> None:
    adapter = runtime_adapter_for_source(str(getattr(record, "source_engine", "")))
    if (
        not getattr(record, "ready", False)
        or adapter is None
        or not adapter.capability.ready
        or not adapter.capability.supports_scaffold
        or adapter.capability.adapter_id != getattr(record, "adapter_id", None)
    ):
        raise ProgramBenchError("Selected repository no longer has a qualifying runtime adapter")


def _write_task_workflow(task: ProgramBenchTask, job: Mapping[str, Any]) -> None:
    source = dict(task.manifest.get("source") or {})
    workflow = GitHubTaskWorkflowRecord(
        task_id=task.task_id,
        selected_record_id=str(source.get("index_record_id") or "") or None,
        steps={
            "select_repository": "passed",
            "download_fingerprint": "passed",
            "public_pack": "not_started",
            "hidden_evaluation": "not_started",
            "calibration": "not_started",
            "agent_run": "not_started",
            "review": "not_started",
        },
        source=source,
        job=dict(job),
        approvals={},
        error_history=tuple(),
    )
    save_github_task_workflow(task.package_dir / "workflow.json", workflow)


def _run_repository_acquisition(job_id: str, acquisition_root: Path, task_root: Path) -> None:
    try:
        job = _load_acquisition_job(job_id, acquisition_root)
        attempt = int(job.get("attempt") or 1)
        _append_acquisition_event(
            job_id,
            acquisition_root,
            "worker_started",
            "Repository acquisition worker started",
            attempt=attempt,
        )
        job_dir = _acquisition_job_path(job_id, acquisition_root).parent
        if (job_dir / "cancel.request").exists():
            job.update(status="cancelled", message="Cancellation requested before acquisition")
            _append_acquisition_event(
                job_id,
                acquisition_root,
                "cancelled",
                str(job["message"]),
                attempt=attempt,
            )
            _save_acquisition_job(job, acquisition_root)
            return
        _append_acquisition_event(
            job_id,
            acquisition_root,
            "download_started",
            "Downloading repository",
            attempt=attempt,
        )
        task = import_final_repository(
            SimpleNamespace(**dict(job["record"])),
            task_id=str(job["task_id"]),
            root=task_root,
            acquisition_dir=job_dir,
        )
        job.update(
            status="passed",
            message="Repository downloaded",
            artifact_identity=task.manifest["source"]["final_commit"],
            artifacts={
                "package": task.package_dir.as_posix(),
                "final_commit": task.manifest["source"]["final_commit"],
                "license": task.manifest["source"].get("license"),
            },
        )
        _save_acquisition_job(job, acquisition_root)
        _append_acquisition_event(
            job_id,
            acquisition_root,
            "completed",
            "Repository downloaded",
            attempt=attempt,
        )
        _write_task_workflow(task, job)
    except AcquisitionCancelled as exc:
        job = _load_acquisition_job(job_id, acquisition_root)
        job.update(status="cancelled", message=str(exc))
        _append_acquisition_event(
            job_id,
            acquisition_root,
            "cancelled",
            str(exc),
            attempt=int(job.get("attempt") or 1),
        )
        _save_acquisition_job(job, acquisition_root)
    except Exception as exc:
        job = _load_acquisition_job(job_id, acquisition_root)
        errors = list(job.get("error_history") or [])
        errors.append({"at": datetime.now(timezone.utc).isoformat(), "message": str(exc)})
        job.update(status="failed", message=str(exc), error_history=errors)
        _save_acquisition_job(job, acquisition_root)
        _append_acquisition_event(
            job_id,
            acquisition_root,
            "failed",
            str(exc),
            attempt=int(job.get("attempt") or 1),
        )
    finally:
        _ACQUISITION_WORKERS.discard(job_id)


def start_repository_acquisition(
    record: Any,
    *,
    task_id: str,
    task_root: Path = TASK_ROOT,
    acquisition_root: Path = ACQUISITION_ROOT,
) -> dict[str, Any]:
    _verify_acquisition_record(record)
    identifier = _safe_id(task_id, "task_id")
    job_id = f"{identifier}-acquisition"
    try:
        previous = _load_acquisition_job(job_id, acquisition_root)
    except ProgramBenchError:
        previous = {}
    if previous.get("status") == "passed":
        return previous
    attempt = int(previous.get("attempt") or 0) + 1
    job = {
        "schema_version": 1,
        "job_id": job_id,
        "task_id": identifier,
        "task_root": task_root.resolve().as_posix(),
        "record": _record_payload(record),
        "status": "running",
        "message": "Acquisition started",
        "attempt": attempt,
        "artifact_identity": None,
        "artifacts": {},
        "error_history": list(previous.get("error_history") or []),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_acquisition_job(job, acquisition_root)
    _ACQUISITION_WORKERS.add(job_id)
    worker = threading.Thread(
        target=_run_repository_acquisition,
        args=(job_id, acquisition_root, task_root),
        name=job_id,
        daemon=True,
    )
    worker.start()
    _append_acquisition_event(
        job_id,
        acquisition_root,
        "started",
        "Repository acquisition started",
        attempt=attempt,
    )
    return job


def poll_repository_acquisition(
    job_id: str,
    *,
    acquisition_root: Path = ACQUISITION_ROOT,
    task_root: Path | None = None,
    verify_tree: bool = True,
) -> dict[str, Any]:
    job = _load_acquisition_job(job_id, acquisition_root)
    if job.get("status") == "running" and job_id not in _ACQUISITION_WORKERS:
        errors = list(job.get("error_history") or [])
        errors.append({"at": datetime.now(timezone.utc).isoformat(), "message": "Worker was interrupted; retry acquisition"})
        job.update(status="failed", message="Worker was interrupted; retry acquisition", error_history=errors)
        job = _save_acquisition_job(job, acquisition_root)
        _append_acquisition_event(
            job_id,
            acquisition_root,
            "failed",
            str(job["message"]),
            attempt=int(job.get("attempt") or 1),
        )
    status = str(job.get("status") or "")
    should_revalidate = status == "passed" or (
        status == "failed"
        and job.get("failure_kind") == "package_missing_or_invalid"
    )
    if should_revalidate:
        try:
            problem = _acquisition_package_problem(
                job, verify_tree=verify_tree, task_root=task_root
            )
        except AcquisitionPackageAccessError as exc:
            transient = dict(job)
            transient["temporarily_unavailable"] = True
            transient["message"] = str(exc)
            return transient
        if problem is None and status == "failed":
            job.update(status="passed", message="Repository downloaded")
            job.pop("failure_kind", None)
            job = _save_acquisition_job(job, acquisition_root)
            return job
        if problem:
            message = f"Acquired task package is unavailable: {problem}. Retry download."
            errors = list(job.get("error_history") or [])
            errors.append({"at": datetime.now(timezone.utc).isoformat(), "message": message})
            job.update(
                status="failed",
                message=message,
                failure_kind="package_missing_or_invalid",
                error_history=errors,
            )
            job = _save_acquisition_job(job, acquisition_root)
            _append_acquisition_event(
                job_id,
                acquisition_root,
                "package_invalid",
                message,
                attempt=int(job.get("attempt") or 1),
            )
    return job


def request_repository_acquisition_cancel(
    job_id: str,
    *,
    acquisition_root: Path = ACQUISITION_ROOT,
) -> dict[str, Any]:
    job = _load_acquisition_job(job_id, acquisition_root)
    if job.get("status") != "running":
        return job
    path = _acquisition_job_path(job_id, acquisition_root).parent / "cancel.request"
    path.write_text("cancel\n", encoding="utf-8")
    job["cancellation_requested"] = True
    job["message"] = "Cancellation requested"
    saved = _save_acquisition_job(job, acquisition_root)
    _append_acquisition_event(
        job_id,
        acquisition_root,
        "cancellation_requested",
        str(saved["message"]),
        attempt=int(saved.get("attempt") or 1),
    )
    return saved


def retry_repository_acquisition(
    job_id: str,
    *,
    acquisition_root: Path = ACQUISITION_ROOT,
    task_root: Path = TASK_ROOT,
) -> dict[str, Any]:
    job = _load_acquisition_job(job_id, acquisition_root)
    if job.get("status") not in {"cancelled", "failed"}:
        raise ProgramBenchError("Only cancelled or failed acquisitions can be retried")
    cancel_path = _acquisition_job_path(job_id, acquisition_root).parent / "cancel.request"
    if cancel_path.exists():
        cancel_path.unlink()
    _quarantine_failed_acquisition_package(
        job, acquisition_root, task_root=task_root
    )
    record = SimpleNamespace(**dict(job["record"]))
    return start_repository_acquisition(
        record,
        task_id=str(job["task_id"]),
        task_root=task_root,
        acquisition_root=acquisition_root,
    )


def _normalize_agent_prompt(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("agent_prompt must be a string")
    normalized = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("agent_prompt must not be empty")
    if "\x00" in normalized:
        raise ValueError("agent_prompt must not contain NUL bytes")
    if len(normalized.encode("utf-8")) > _AGENT_PROMPT_MAX_BYTES:
        raise ValueError("agent_prompt exceeds the 256 KiB limit")
    return normalized + "\n"


def _generated_prompt_text(manifest: Mapping[str, Any]) -> str:
    inputs = manifest.get("inputs", {})
    public = [*inputs.get("design", [])]
    workspace_assets = [str(path) for path in inputs.get("assets", [])]
    frames = [str(path) for path in inputs.get("frames", [])]
    references = [str(path) for path in inputs.get("reference", [])]
    lines = [f"- /inputs/{Path(path).as_posix()}" for path in public]
    for path in references:
        reference = Path(path).as_posix().rstrip("/")
        lines.append(
            f"- /inputs/{reference}/playtest_footage/ (complete timestamped snapshot folder; "
            "inspect its bucket directories directly)"
        )
        lines.append(
            f"- /inputs/{reference}/reference-manifest.json (timeline mapping every snapshot "
            "to its timestamp and held inputs)"
        )
        lines.append(
            f"- /inputs/{reference}/trajectory.jsonl (complete ordered pointer and keyboard input log)"
        )
    if workspace_assets:
        lines.append(
            f"- /workspace/ ({len(workspace_assets)} reviewed non-source assets are "
            "already placed at their project-relative paths and may be used directly)"
        )
    if frames and not references:
        lines.append(
            f"- /inputs/public/frames/ ({len(frames)} ordered reference frames, "
            f"{Path(frames[0]).name} through {Path(frames[-1]).name})"
        )
    public_text = "\n".join(lines)
    if not public_text:
        public_text = "- No separate input files; use the starter workspace."
    return (
        f"# {manifest.get('name') or manifest.get('task_id')}\n\n"
        f"{manifest.get('instruction', '').strip()}\n\n"
        "Work only inside `/workspace`. Public design and asset inputs are mounted "
        "read-only under `/inputs` when present. The evaluator and reference solution "
        "are hidden.\n\n"
        f"Public inputs:\n{public_text}\n"
    )


def _prompt_text(manifest: Mapping[str, Any]) -> str:
    override = manifest.get("agent_prompt")
    if override is not None:
        return _normalize_agent_prompt(override)
    return _generated_prompt_text(manifest)


def agent_prompt_text(task: ProgramBenchTask) -> str:
    """Return the editable task-level prompt that will seed the Agent run."""

    override = task.manifest.get("agent_prompt")
    if override is not None:
        return _normalize_agent_prompt(override)
    prompt_path = task.package_dir / "prompt.md"
    if prompt_path.is_file() and not prompt_path.is_symlink():
        try:
            return _normalize_agent_prompt(prompt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ProgramBenchError(f"task Agent prompt is invalid: {exc}") from exc
    return _generated_prompt_text(task.manifest)


def save_agent_prompt(task: ProgramBenchTask, prompt: str) -> ProgramBenchTask:
    """Persist the curator-editable Agent prompt in the manifest and prompt.md mirror."""

    try:
        normalized = _normalize_agent_prompt(prompt)
    except ValueError as exc:
        raise ProgramBenchError(str(exc)) from exc
    updated = copy.deepcopy(task.manifest)
    updated["agent_prompt"] = normalized.rstrip("\n")
    updated["agent_ready"] = False
    updated.pop("finalization", None)
    _write_json(task.manifest_path, updated)
    _write_text_atomic(task.package_dir / "prompt.md", normalized)
    return load_task(task.manifest_path)


def _format_command(command: Sequence[str], mapping: Mapping[str, Path | str]) -> tuple[str, ...]:
    formatted: list[str] = []
    for argument in command:
        value = argument
        for name, replacement in mapping.items():
            value = value.replace("{" + name + "}", str(replacement))
        formatted.append(value)
    return tuple(formatted)


def _run_process(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout: int,
    stdin: str | None = None,
) -> ProcessOutcome:
    started = datetime.now(timezone.utc)
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        returncode = 124
        stdout = str(exc.stdout or "")
        stderr = str(exc.stderr or "") + f"\nTimed out after {timeout} seconds"
        timed_out = True
    except OSError as exc:
        returncode = 127
        stdout = ""
        stderr = str(exc)
        timed_out = False
    duration = (datetime.now(timezone.utc) - started).total_seconds()
    return ProcessOutcome(tuple(str(item) for item in command), returncode, stdout, stderr, duration, timed_out)


def _docker_command(
    task: ProgramBenchTask,
    *,
    image: str,
    network: str,
    mounts: Sequence[tuple[Path, str, bool]],
    workdir: str,
    command: Sequence[str],
    container_name: str,
    user: str,
) -> tuple[str, ...]:
    if not image.strip():
        raise ProgramBenchError("a Docker image is required for isolated execution")
    if network != "none":
        raise ProgramBenchError("isolated Docker execution requires network none")
    sandbox = task.manifest["sandbox"]
    args = [
        "docker",
        "run",
        "--rm",
        "--interactive",
        "--name",
        container_name,
        "--user",
        user,
        "--read-only",
        "--network",
        network,
        "--ipc",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--env",
        "HOME=/tmp",
        "--ulimit",
        "nofile=1024:1024",
        "--cpus",
        str(sandbox.get("cpus", 2.0)),
        "--memory",
        f"{int(sandbox.get('memory_mb', 4096))}m",
        "--pids-limit",
        str(int(sandbox.get("pids_limit", 512))),
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=512m",
    ]
    for host, container, read_only in mounts:
        suffix = ":ro" if read_only else ":rw"
        args.extend(["--volume", f"{host.resolve()}:{container}{suffix}"])
    args.extend(["--workdir", workdir, image, *command])
    return tuple(args)


def _container_name(kind: str, identity: Path) -> str:
    digest = hashlib.sha256(str(identity.resolve()).encode("utf-8")).hexdigest()[:16]
    return f"gbb-{kind}-{digest}"


def _docker_cleanup_confirmed(
    cleanup: ProcessOutcome,
    inspection: ProcessOutcome,
    container_id: str,
) -> bool:
    """Accept cleanup only when rm succeeds and Docker confirms this exact ID is absent."""

    if not cleanup.succeeded or inspection.returncode != 1:
        return False
    diagnostic = f"{inspection.stdout}\n{inspection.stderr}".casefold()
    missing = "no such object" in diagnostic or "no such container" in diagnostic
    return missing and container_id[:12].casefold() in diagnostic


def _run_isolated_container(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout: int,
    container_name: str,
    stdin: str | None = None,
) -> ProcessOutcome:
    """Run a container with retained pre/post inspect and proven cleanup evidence."""

    logical_command = tuple(str(item) for item in command)
    if logical_command[:2] != ("docker", "run"):
        raise ProgramBenchError("isolated execution requires an adapter-owned docker run command")
    create = list(logical_command)
    create[1] = "create"
    if "--rm" in create:
        create.remove("--rm")
    started = datetime.now(timezone.utc)
    created = _run_process(tuple(create), cwd=cwd, timeout=60)
    container_id = created.stdout.strip().splitlines()[-1] if created.stdout.strip() else ""
    evidence: dict[str, Any] = {
        "schema": "program-bench.container-attestation.v1",
        "status": "create_failed",
        "container_name": container_name,
        "container_id": container_id,
        "logical_command_sha256": _json_digest(list(logical_command)),
        "create": created.to_dict(),
        "pre_start": None,
        "post_exit": None,
        "cleanup_confirmed": False,
    }
    if not created.succeeded or not re.fullmatch(r"[a-f0-9]{12,64}", container_id):
        return ProcessOutcome(
            logical_command,
            created.returncode or 125,
            created.stdout,
            created.stderr,
            (datetime.now(timezone.utc) - started).total_seconds(),
            created.timed_out,
            evidence,
        )

    def sanitized_inspect(payload: Mapping[str, Any]) -> dict[str, Any]:
        config = payload.get("Config") if isinstance(payload.get("Config"), Mapping) else {}
        host = (
            payload.get("HostConfig")
            if isinstance(payload.get("HostConfig"), Mapping)
            else {}
        )
        state = payload.get("State") if isinstance(payload.get("State"), Mapping) else {}
        raw_mounts = payload.get("Mounts") if isinstance(payload.get("Mounts"), list) else []
        return {
            "id": payload.get("Id"),
            "image_id": payload.get("Image"),
            "name": payload.get("Name"),
            "platform": payload.get("Platform"),
            "config": {
                "image": config.get("Image"),
                "user": config.get("User"),
                "entrypoint": config.get("Entrypoint"),
                "cmd": config.get("Cmd"),
            },
            "host_config": {
                "network_mode": host.get("NetworkMode"),
                "ipc_mode": host.get("IpcMode"),
                "readonly_rootfs": host.get("ReadonlyRootfs"),
                "cap_drop": host.get("CapDrop"),
                "security_opt": host.get("SecurityOpt"),
                "memory": host.get("Memory"),
                "nano_cpus": host.get("NanoCpus"),
                "pids_limit": host.get("PidsLimit"),
                "tmpfs": host.get("Tmpfs"),
            },
            "mounts": [
                {
                    "type": item.get("Type"),
                    "destination": item.get("Destination"),
                    "rw": item.get("RW"),
                }
                for item in raw_mounts
                if isinstance(item, Mapping)
            ],
            "state": {
                "status": state.get("Status"),
                "running": state.get("Running"),
                "oom_killed": state.get("OOMKilled"),
                "dead": state.get("Dead"),
                "exit_code": state.get("ExitCode"),
                "error": state.get("Error"),
                "started_at": state.get("StartedAt"),
                "finished_at": state.get("FinishedAt"),
            },
        }

    def inspect() -> tuple[ProcessOutcome, dict[str, Any] | None]:
        outcome = _run_process(("docker", "inspect", container_id), cwd=cwd, timeout=30)
        if not outcome.succeeded:
            return outcome, None
        try:
            payload = json.loads(outcome.stdout)
        except json.JSONDecodeError:
            return outcome, None
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            return outcome, None
        return outcome, sanitized_inspect(payload[0])

    pre_outcome, pre_payload = inspect()
    evidence["pre_start"] = pre_payload
    if pre_payload is None:
        cleanup = _run_process(("docker", "rm", "--force", container_id), cwd=cwd, timeout=30)
        after_cleanup, _payload = inspect()
        evidence["cleanup"] = cleanup.to_dict()
        evidence["cleanup_confirmed"] = _docker_cleanup_confirmed(
            cleanup, after_cleanup, container_id
        )
        return ProcessOutcome(
            logical_command,
            125,
            created.stdout,
            "container pre-start inspection failed\n" + pre_outcome.stderr,
            (datetime.now(timezone.utc) - started).total_seconds(),
            False,
            evidence,
        )

    run = _run_process(
        ("docker", "start", "--attach", "--interactive", container_id),
        cwd=cwd,
        timeout=timeout,
        stdin=stdin,
    )
    post_outcome, post_payload = inspect()
    evidence["post_exit"] = post_payload
    cleanup = _run_process(("docker", "rm", "--force", container_id), cwd=cwd, timeout=30)
    after_cleanup, _payload = inspect()
    evidence["cleanup"] = cleanup.to_dict()
    evidence["cleanup_confirmed"] = _docker_cleanup_confirmed(
        cleanup, after_cleanup, container_id
    )
    evidence["status"] = (
        "verified"
        if pre_payload is not None
        and post_payload is not None
        and evidence["cleanup_confirmed"]
        else "incomplete"
    )
    if not evidence["cleanup_confirmed"]:
        raise ProgramBenchError(
            f"isolated container {container_name} could not be destroyed; hidden evaluation is blocked"
        )
    stderr = run.stderr
    if post_payload is None:
        stderr += "\ncontainer post-exit inspection failed: " + post_outcome.stderr
    return ProcessOutcome(
        logical_command,
        run.returncode,
        run.stdout,
        stderr,
        (datetime.now(timezone.utc) - started).total_seconds(),
        run.timed_out,
        evidence,
    )


def _evaluation_command(
    task: ProgramBenchTask,
    *,
    command: Sequence[str],
    project: Path,
    track: Path | None,
    artifacts: Path,
    result_path: Path,
    mode: str,
    timeout: int,
) -> ProcessOutcome:
    artifacts.mkdir(parents=True, exist_ok=True)
    if mode in {"local", "lite"}:
        if mode == "lite":
            python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
            if not python.is_file():
                python = PROJECT_ROOT / ".venv" / "bin" / "python"
            if not python.is_file():
                raise ProgramBenchError("project-owned Python venv is unavailable")
            if command and str(command[0]).casefold() in {"python", "python.exe"}:
                # Keep the virtual-environment entry path. On POSIX it is normally
                # a symlink to the base interpreter; resolving that symlink before
                # launch discards the venv prefix and therefore its site-packages.
                command = (str(python), *command[1:])
        mapping: dict[str, Path | str] = {
            "project": project,
            "candidate": project,
            "reference": task.reference_dir,
            "evaluator": task.evaluator_dir,
            "artifacts": artifacts,
            "result": result_path,
            "track": track or "",
        }
        formatted = _format_command(command, mapping)
        if mode == "lite":
            environment = _lite_host_environment(project)
            environment["PYTHONPATH"] = str(PROJECT_ROOT)
            started = datetime.now(timezone.utc)
            try:
                # The evaluator's Playwright driver inherits its output pipes. subprocess.run's
                # timeout killed only the evaluator: the driver lived on and, on Windows, run
                # then waited for the pipes it held. run_isolated kills the whole group.
                completed = run_isolated(list(formatted), timeout, cwd=project, env=environment, check=False)
                return ProcessOutcome(
                    formatted,
                    int(completed.returncode),
                    completed.stdout,
                    completed.stderr,
                    (datetime.now(timezone.utc) - started).total_seconds(),
                    False,
                )
            except subprocess.TimeoutExpired as exc:
                return ProcessOutcome(
                    formatted,
                    124,
                    str(exc.stdout or ""),
                    str(exc.stderr or "") + f"\nTimed out after {timeout} seconds",
                    (datetime.now(timezone.utc) - started).total_seconds(),
                    True,
                )
            except OSError as exc:
                return ProcessOutcome(
                    formatted,
                    127,
                    "",
                    str(exc),
                    (datetime.now(timezone.utc) - started).total_seconds(),
                    False,
                )
        return _run_process(formatted, cwd=project, timeout=timeout)
    if mode != "docker":
        raise ValueError("execution mode must be docker, lite, or local")

    evaluator_image = str(task.manifest.get("evaluator", {}).get("image") or "")
    if not IMMUTABLE_IMAGE.fullmatch(evaluator_image):
        raise ProgramBenchError("evaluator image must use an immutable digest")

    _reject_links(project, label="candidate evaluator input")
    evaluator_user = _container_user()
    _make_unprivileged_tree_writable(artifacts, user=evaluator_user)

    mounts = [
        (project, "/project", True),
        (task.reference_dir, "/reference", True),
        (task.evaluator_dir, "/evaluator", True),
        (artifacts, "/artifacts", False),
    ]
    mapping = {
        "project": "/project",
        "candidate": "/project",
        "reference": "/reference",
        "evaluator": "/evaluator",
        "artifacts": "/artifacts",
        "result": "/artifacts/result.json",
        "track": "/track/track.json" if track is not None else "",
    }
    if track is not None:
        mounts.append((track, "/track/track.json", True))
    container_name = _container_name("evaluator", artifacts)
    docker = _docker_command(
        task,
        image=evaluator_image,
        network=str(task.manifest["sandbox"].get("evaluator_network", "none")),
        mounts=mounts,
        workdir="/project",
        command=_format_command(command, mapping),
        container_name=container_name,
        user=evaluator_user,
    )
    return _run_isolated_container(
        docker,
        cwd=task.package_dir,
        timeout=timeout,
        container_name=container_name,
    )


def _weighted_score(entries: Sequence[Mapping[str, Any]], score_field: str) -> float:
    weighted = 0.0
    total = 0.0
    for entry in entries:
        weight = _weight(entry.get("weight", 1.0), "entry weight")
        weighted += weight * float(entry.get(score_field, 0.0))
        total += weight
    return weighted / total if total else 0.0


def _require_lite_evaluator_contracts(task: ProgramBenchTask) -> None:
    """Allow indexed Lite scoring only through frontend-authored evaluator adapters."""

    if not _is_indexed_repository_task(task):
        return
    for definition in task.tests:
        command = _command(definition.get("command"), "test command")
        identifier = _safe_id(str(definition.get("id") or ""), "test id")
        expected_contract = f"{{evaluator}}/contracts/{identifier}.json"
        owned = definition.get("owned_files")
        if (
            tuple(command[:3]) != ("python", "-m", "bench_builder.webgame_contract")
            or expected_contract not in command
            or not isinstance(owned, list)
            or owned != [f"evaluator/contracts/{identifier}.json"]
        ):
            raise ProgramBenchError(
                "indexed Lite evaluation rejects raw hidden test commands; "
                "use the structured WebGame test editor"
            )
    for definition in task.trajectories:
        command = _command(definition.get("replay_command"), "trajectory replay command")
        evidence = definition.get("evidence")
        expected_module = (
            "bench_builder.godot_evaluator"
            if task.engine.casefold() == "godot"
            else "bench_builder.webgame_evaluator"
        )
        if (
            tuple(command[:3]) != ("python", "-m", expected_module)
            or not isinstance(evidence, Mapping)
            or not evidence.get("session_id")
        ):
            raise ProgramBenchError(
                "indexed Lite evaluation rejects raw hidden replay commands; "
                "approve a browser recording instead"
            )


def _apply_metric_weights(
    evaluator: Mapping[str, Any], result: Mapping[str, Any]
) -> dict[str, Any]:
    """Normalize one evaluation result with the same formula for GT, starter, and candidate."""

    value = json.loads(json.dumps(result))
    scores = value.get("scores") if isinstance(value.get("scores"), dict) else {}
    raw = scores.get("components") if isinstance(scores.get("components"), dict) else {}
    components = {
        component: float(raw.get(component, 0.0) or 0.0) for component in _METRIC_COMPONENTS
    }
    components["executable"] = float(
        raw.get("executable", scores.get("tests", 0.0)) or 0.0
    )
    components["trajectory"] = float(
        raw.get("trajectory", scores.get("trajectories", 0.0)) or 0.0
    )
    available_components: set[str] = set()
    if value.get("tests"):
        available_components.add("executable")
    if value.get("trajectories"):
        available_components.add("trajectory")
    explicit = scores.get("available_components")
    if isinstance(explicit, list):
        available_components.update(
            str(component) for component in explicit if component in _METRIC_COMPONENTS
        )
    for trajectory in value.get("trajectories", []):
        trajectory_components = (
            trajectory.get("components") if isinstance(trajectory, Mapping) else None
        )
        if isinstance(trajectory_components, Mapping):
            available_components.update(
                component
                for component in ("behavioral", "visual", "motion", "trajectory")
                if component in trajectory_components
            )
    metric_weights = evaluator.get("metric_weights")
    if isinstance(metric_weights, Mapping) and metric_weights:
        available = [
            (_weight(weight, f"{component} metric weight"), components[component])
            for component, weight in metric_weights.items()
            if component in available_components and component in components
        ]
    else:
        legacy = evaluator.get("weights") if isinstance(evaluator.get("weights"), Mapping) else {}
        available = []
        if "executable" in available_components:
            available.append((_weight(legacy.get("tests", 0.6), "tests weight"), components["executable"]))
        if "trajectory" in available_components:
            available.append(
                (_weight(legacy.get("trajectories", 0.4), "trajectory weight"), components["trajectory"])
            )
    denominator = sum(weight for weight, _score in available)
    scores["components"] = components
    scores["available_components"] = sorted(available_components)
    scores["overall"] = (
        sum(weight * score for weight, score in available) / denominator if denominator else 0.0
    )
    value["scores"] = scores
    return value


def _candidate_web_root(task: ProgramBenchTask, project: Path) -> Path:
    """Resolve the static root the evaluator serves: ``dist`` → ``build`` → root.

    A shell agent commonly builds its game with a bundler, so its playable
    output is a subdirectory rather than the workspace root. Prepared reference
    and runtime folders are never selected as evaluation targets.
    """

    if task.engine.casefold() not in {"godot", "webgame", "threejs"}:
        return project
    web_root = webgame_runtime_root(project)
    if web_root is None:
        return project
    # The probe builds its answer from ``project``, so the relative parts are
    # known; resolving first would follow a link out of the workspace and turn
    # the tool-area check into an unhandled ValueError instead of a rejection.
    relative = web_root.relative_to(project)
    excluded = {name.casefold() for name in _SHELL_DIGEST_EXCLUSIONS}
    if any(part.casefold() in excluded for part in relative.parts):
        raise ProgramBenchError("candidate web root must not be inside the tool area")
    _reject_escaping_links(web_root, label="candidate web root")
    return web_root


def evaluate_project(
    task: ProgramBenchTask,
    project: str | Path,
    *,
    output_dir: str | Path,
    mode: str = "docker",
) -> dict[str, Any]:
    if mode not in {"docker", "lite", "local"}:
        raise ValueError("execution mode must be docker, lite, or local")
    if mode == "lite":
        _require_lite_evaluator_contracts(task)
    project_path = Path(project).resolve()
    if not project_path.is_dir():
        raise ProgramBenchError(f"project directory does not exist: {project_path}")
    if task.engine.casefold() == "godot" and (project_path / "project.godot").is_file():
        from bench_builder.gamegym_bridge import export_godot_web_runtime

        with tempfile.TemporaryDirectory(prefix="program-bench-godot-eval-") as temp_dir:
            runtime_dir = Path(temp_dir) / "runtime"
            export = export_godot_web_runtime(project_path, runtime_dir)
            evaluated = evaluate_project(
                task,
                runtime_dir,
                output_dir=output_dir,
                mode=mode,
            )
            evaluated["project"] = project_path.as_posix()
            evaluated["web_root"] = "."
            evaluated["runtime_export"] = {
                "engine": "godot",
                "version": export.godot_version,
                "source_mutated": False,
            }
            _write_json(Path(output_dir).resolve() / "evaluation.json", evaluated)
            return evaluated
    web_root = _candidate_web_root(task, project_path)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    test_results: list[dict[str, Any]] = []
    for definition in task.tests:
        identifier = _safe_id(str(definition["id"]), "test id")
        artifacts = output / "tests" / identifier
        outcome = _evaluation_command(
            task,
            command=_command(definition.get("command"), f"{identifier}.command"),
            project=web_root,
            track=None,
            artifacts=artifacts,
            result_path=artifacts / "result.json",
            mode=mode,
            timeout=int(definition.get("timeout_seconds", 120)),
        )
        test_results.append(
            {
                "id": identifier,
                "name": definition.get("name") or identifier,
                "passed": outcome.succeeded,
                "score": 1.0 if outcome.succeeded else 0.0,
                "weight": _weight(definition.get("weight", 1.0), "test weight"),
                "process": outcome.to_dict(),
            }
        )

    from bench_builder.heavy_jobs import heavy_job

    trajectory_results: list[dict[str, Any]] = []
    for definition in task.trajectories:
        identifier = _safe_id(str(definition["id"]), "trajectory id")
        track = _inside(task.package_dir, definition["path"])
        artifacts = output / "trajectories" / identifier
        result_path = artifacts / "result.json"
        result_path.unlink(missing_ok=True)
        # Wait for the machine-wide headless-replay slot (when configured) before the replay's own timeout starts.
        with heavy_job(f"evaluation replay {task.task_id}/{identifier}", only_when_configured=True):
            outcome = _evaluation_command(
                task,
                command=_command(definition.get("replay_command"), f"{identifier}.replay_command"),
                project=web_root,
                track=track,
                artifacts=artifacts,
                result_path=result_path,
                mode=mode,
                timeout=int(definition.get("timeout_seconds", 180)),
            )
        payload: dict[str, Any] = {}
        if result_path.is_file():
            try:
                payload = _read_json(result_path)
            except ProgramBenchError:
                payload = {}
        elif outcome.stdout.strip():
            try:
                parsed = json.loads(outcome.stdout)
                payload = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                payload = {}
        try:
            score = min(1.0, max(0.0, float(payload.get("score", 0.0))))
        except (TypeError, ValueError):
            score = 0.0
        if not outcome.succeeded:
            score = 0.0
        artifact_digests: dict[str, str] = {}
        artifact_names = payload.get("artifacts")
        if isinstance(artifact_names, Mapping):
            for name in ("video", "judge_trajectory", "session_metadata"):
                relative = artifact_names.get(name)
                if not isinstance(relative, str) or not relative:
                    continue
                artifact_path = _inside(artifacts, relative)
                if artifact_path.is_file() and not artifact_path.is_symlink():
                    artifact_digests[relative] = _sha256_file(artifact_path)
            checkpoints = artifact_names.get("temporal_checkpoints")
            if isinstance(checkpoints, Mapping):
                for label in ("early", "middle", "late"):
                    relative = checkpoints.get(label)
                    if not isinstance(relative, str) or not relative:
                        continue
                    checkpoint_path = _inside(artifacts, relative)
                    if checkpoint_path.is_file() and not checkpoint_path.is_symlink():
                        artifact_digests[relative] = _sha256_file(checkpoint_path)
        trajectory_results.append(
            {
                "id": identifier,
                "name": definition.get("name") or identifier,
                "score": score,
                "weight": _weight(definition.get("weight", 1.0), "trajectory weight"),
                "backend": payload.get("backend"),
                "auto_visual_metrics": payload.get("auto_visual_metrics"),
                "metrics": payload.get("metrics", {}),
                "components": payload.get("components", {}),
                "quality_gate": payload.get("quality_gate", {}),
                "artifacts": dict(artifact_names) if isinstance(artifact_names, Mapping) else {},
                "artifact_digests": artifact_digests,
                "process": outcome.to_dict(),
            }
        )

    test_score = _weighted_score(test_results, "score")
    trajectory_score = _weighted_score(trajectory_results, "score")
    components = {component: 0.0 for component in _METRIC_COMPONENTS}
    components["executable"] = test_score
    components["trajectory"] = trajectory_score
    for component in ("behavioral", "visual", "motion", "trajectory"):
        component_entries: list[dict[str, float]] = []
        for definition, result_entry in zip(task.trajectories, trajectory_results, strict=True):
            raw = result_entry.get("components")
            if not isinstance(raw, Mapping) or component not in raw:
                continue
            try:
                score = min(1.0, max(0.0, float(raw[component])))
            except (TypeError, ValueError):
                continue
            component_entries.append(
                {"score": score, "weight": _weight(definition.get("weight", 1.0), "trajectory weight")}
            )
        if component_entries:
            components[component] = _weighted_score(component_entries, "score")

    result = {
        "project": project_path.as_posix(),
        "web_root": web_root.relative_to(project_path).as_posix(),
        "mode": mode,
        "tests": test_results,
        "trajectories": trajectory_results,
        "scores": {
            "overall": 0.0,
            "tests": test_score,
            "trajectories": trajectory_score,
            "components": components,
        },
    }
    result = _apply_metric_weights(task.manifest["evaluator"], result)
    _write_json(output / "evaluation.json", result)
    return result


def _video_agent_document_names() -> tuple[str, ...]:
    from bench_builder.video_agent import VIDEO_AGENT_DOCUMENT_NAMES

    return tuple(VIDEO_AGENT_DOCUMENT_NAMES)


def _video_agent_document_inputs(task: ProgramBenchTask) -> tuple[str, ...]:
    allowed = set(_video_agent_document_names())
    values = (task.manifest.get("inputs") or {}).get("video_agent_documents", [])
    if not isinstance(values, list):
        raise ProgramBenchError("Video Agent document inputs are invalid")
    documents: list[str] = []
    seen_names: set[str] = set()
    for value in values:
        relative = str(value)
        name = Path(relative).name
        if name not in allowed:
            raise ProgramBenchError(f"Video Agent document name is invalid: {relative}")
        if name in seen_names:
            raise ProgramBenchError(f"Video Agent document is duplicated: {name}")
        seen_names.add(name)
        documents.append(relative)
    return tuple(documents)


def _prepare_public_inputs(task: ProgramBenchTask, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if task.development_inputs is not None:
        from bench_builder.development_inputs import verify
        verify(task.development_inputs)
        shutil.copytree(task.development_inputs / "files", target, dirs_exist_ok=True)
        return
    inputs = task.manifest.get("inputs", {})
    compatibility_assets = [
        relative
        for relative in inputs.get("assets", [])
        if tuple(
            part.casefold() for part in Path(str(relative)).parts[:2]
        )
        != ("public", "assets")
    ]
    for relative in [
        *inputs.get("design", []),
        *compatibility_assets,
        *inputs.get("frames", []),
        *inputs.get("reference", []),
        *inputs.get("video_agent_evidence", []),
    ]:
        source = _inside(task.package_dir, relative)
        _reject_links(source, label=f"public input {relative}")
        destination = _inside(target, relative)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True, symlinks=True)
        elif source.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for relative in _video_agent_document_inputs(task):
        source = _inside(task.package_dir, relative)
        if not source.exists():
            continue
        _reject_links(source, label=f"Video Agent document {relative}")
        if not source.is_file():
            raise ProgramBenchError(f"Video Agent document is not a file: {relative}")
        destination = _inside(target, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    _reject_links(target, label="materialized public inputs")


def _prepare_workspace_assets(task: ProgramBenchTask, candidate: Path) -> None:
    """Place reviewed non-source assets directly in the Agent's project tree."""

    if task.development_inputs is not None:
        assets = task.development_inputs / "files" / "assets"
        if assets.is_dir():
            shutil.copytree(assets, candidate, dirs_exist_ok=True)
        return
    inputs = task.manifest.get("inputs", {})
    for relative in inputs.get("assets", []):
        public_path = Path(str(relative))
        public_parts = public_path.parts
        if len(public_parts) < 2 or public_parts[0].casefold() != "public":
            raise ProgramBenchError(
                f"workspace asset is outside the governed public asset root: {relative}"
            )
        source = _inside(task.package_dir, public_path)
        _reject_links(source, label=f"workspace asset {relative}")
        if not source.is_file():
            raise ProgramBenchError(f"workspace asset does not exist: {relative}")
        payload = source.read_bytes()
        payload_sha256 = hashlib.sha256(payload).hexdigest()
        workspace_relative = Path(
            *(
                public_parts[2:]
                if len(public_parts) >= 3 and public_parts[1].casefold() == "assets"
                else public_parts[1:]
            )
        )
        destination = _inside(candidate, workspace_relative)
        if destination.exists():
            _reject_links(destination, label=f"starter asset {workspace_relative.as_posix()}")
            if not destination.is_file() or _sha256_file(destination) != payload_sha256:
                raise ProgramBenchError(
                    "reviewed asset conflicts with the starter workspace: "
                    + workspace_relative.as_posix()
                )
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        if _sha256_file(destination) != payload_sha256:
            raise ProgramBenchError(
                f"workspace asset copy hash mismatch: {workspace_relative.as_posix()}"
            )
    _reject_links(candidate, label="candidate with reviewed workspace assets")


def _lite_model_id(profile: AgentProfile) -> str:
    try:
        marker = profile.argv.index("--model")
        model = str(profile.argv[marker + 1])
    except (ValueError, IndexError) as exc:
        raise ProgramBenchError("Lite Agent profile is missing its model identity") from exc
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}(?:\[(?:none|minimal|low|medium|high|xhigh|max|ultra)\])?",
        model,
    ):
        raise ProgramBenchError("Lite Agent profile has an invalid model identity")
    return model


def _harness_model_id(profile: AgentProfile, *, required: bool) -> str:
    """Read an optional plugin model override from the retained profile."""

    if "--model" not in profile.argv:
        if required:
            raise ProgramBenchError("Lite Agent profile is missing its model identity")
        return ""
    return _lite_model_id(profile)


@dataclass(frozen=True)
class ShellWorkspace:
    """The prepared candidate workspace for one shell-capable Codex run."""

    candidate: Path
    public: Path
    toolchain_sha256: str
    tools_sha256: str
    node_version: str
    chromium_revision: str
    dependencies: Mapping[str, str]
    godot_version: str | None = None


_INSPECTION_DIRECTORIES = (
    "reference_screenshots", "candidate_screenshots", "verification/reference-frames",
)


def _prepare_inspection_directories(candidate: Path) -> None:
    """Keep inspection images readable by agents without importing them in Godot."""
    for relative in _INSPECTION_DIRECTORIES:
        directory = candidate / relative
        if not directory.resolve().is_relative_to(candidate.resolve()):
            raise ProgramBenchError("inspection directory escapes candidate")
        if directory.exists():
            _reject_escaping_links(directory, label="inspection directory")
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / ".gdignore"
        if marker.is_symlink():
            raise ProgramBenchError("inspection import marker must not be a symlink")
        marker.touch()


def _remove_unfinished_round_leftovers(candidate: Path, state_path: Path) -> None:
    """Drop the toolchain and references that an earlier round could not prune itself.

    A round removes both when it ends. A worker that was killed leaves them in the
    workspace, where the next round would take that toolchain as it is. A round whose
    process is still alive keeps its workspace.
    """

    try:
        previous = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = None
    if isinstance(previous, Mapping) and previous.get("status") in {"preparing", "running"}:
        from bench_builder.benchmark_pipeline import _process_alive

        pid = previous.get("pid")
        if isinstance(pid, int) and _process_alive(pid):
            return
    _prune_shell_toolchain(candidate)
    _prune_shell_references(candidate)


@contextmanager
def _agent_workspace_lifecycle(candidate: Path, *, mode: str, engine: str):
    """Cover preparation failures, policy rejection, and execution with cleanup."""
    state_path = candidate.parent / "workspace-state.json"
    if mode == "lite":
        _remove_unfinished_round_leftovers(candidate, state_path)
    state = {
        "status": "preparing", "pid": os.getpid(),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(state_path, state)
    try:
        yield
    except BaseException:
        state["status"] = "failed"
        raise
    else:
        state["status"] = "finished"
    finally:
        if mode == "lite":
            _prune_shell_toolchain(candidate)
            _prune_shell_references(candidate)
            for relative in _INSPECTION_DIRECTORIES[1:]:
                directory = candidate / relative
                if (
                    directory.is_dir()
                    and not directory.is_symlink()
                    and directory.resolve().is_relative_to(candidate.resolve())
                ):
                    shutil.rmtree(directory, ignore_errors=True)
            if engine.casefold() == "godot":
                # Imports are derived; removing this cache also clears textures
                # left behind by inspection images from older runs.
                cache = candidate / ".godot" / "imported"
                if (
                    cache.is_dir()
                    and not cache.is_symlink()
                    and not cache.parent.is_symlink()
                ):
                    shutil.rmtree(cache, ignore_errors=True)
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(state_path, state)


def _prepare_shell_workspace(
    task: ProgramBenchTask,
    *,
    candidate: Path,
    public_inputs: Path,
    root: Path = RUN_ROOT,
    resume: bool = False,
) -> ShellWorkspace:
    """Prepare one self-contained, plainly named workspace before Codex starts."""

    from bench_builder.agent_toolchain import (
        AgentToolchainError,
        ensure_agent_toolchain,
        materialize_agent_toolchain,
        materialize_project_dependencies,
    )

    public = candidate / Path(_SHELL_PUBLIC_RELATIVE)
    gameplay = candidate / _SHELL_GAMEPLAY_RELATIVE
    authoritative_documents = [
        (relative, candidate / Path(relative).name)
        for relative in _video_agent_document_inputs(task)
        if _inside(public_inputs, relative).is_file()
    ]
    if not resume and (
        public.exists()
        or gameplay.exists()
        or (candidate / ".runtime").exists()
        or any(destination.exists() for _relative, destination in authoritative_documents)
    ):
        raise ProgramBenchError("starter conflicts with the prepared Agent workspace")
    _reject_links(public_inputs, label="shell public inputs")
    if resume:
        _reject_escaping_links(candidate, label="retained Agent workspace")
    public.mkdir(parents=True, exist_ok=resume)
    _prepare_inspection_directories(candidate)
    if task.development_inputs is not None:
        # Public inputs are the already-frozen package, never regenerated from
        # the task's original reference material on a continuation.
        shutil.copytree(public_inputs, public, dirs_exist_ok=True)
        (public / ".gdignore").touch()
        instruction = public_inputs / "instruction.md"
        gameplay.write_text(instruction.read_text(encoding="utf-8") if instruction.exists() else "", encoding="utf-8")
    else:
        for relative, destination in authoritative_documents:
            source = _inside(public_inputs, relative)
            _reject_links(source, label=f"materialized Video Agent document {relative}")
            shutil.copy2(source, destination)
        for relative in (task.manifest.get("inputs") or {}).get("video_agent_evidence", []):
            source = _inside(public_inputs, str(relative))
            if source.name not in {"samples", "overview"} or not source.is_dir():
                raise ProgramBenchError("Video Agent evidence must be samples or overview directories")
            _reject_links(source, label="Video Agent source evidence")
            shutil.copytree(source, public / "video_agent" / source.name, dirs_exist_ok=resume)

        design_path = task.package_dir / "public" / "design.json"
        reference_manifest_path = (
            task.package_dir / "public" / "reference" / "reference-manifest.json"
        )
        if is_local_task(task) and not (
            design_path.is_file() and reference_manifest_path.is_file()
        ):
            image_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
            image_paths: list[Path] = []
            for relative in (task.manifest.get("inputs") or {}).get("design", []):
                source = _inside(task.package_dir, str(relative))
                if source.is_file() and source.suffix.casefold() in image_suffixes:
                    image_paths.append(source)
                elif source.is_dir():
                    image_paths.extend(
                        path
                        for path in sorted(source.rglob("*"))
                        if path.is_file() and path.suffix.casefold() in image_suffixes
                    )
            if not image_paths:
                raise ProgramBenchError(
                    "local Lite task requires at least one image in inputs.design"
                )
            screenshots = [
                path.relative_to(task.package_dir).as_posix() for path in image_paths
            ]
            design = {"screenshots": screenshots}
            reference_manifest = {
                "sequences": [
                    {
                        "frames": [
                            {
                                "path": path,
                                "timestamp_seconds": float(index),
                                "held_keys": [],
                            }
                            for index, path in enumerate(screenshots)
                        ]
                    }
                ]
            }
            brief = str(task.manifest.get("instruction") or "")
        else:
            try:
                design = _read_json(design_path)
                reference_manifest = _read_json(reference_manifest_path)
            except (OSError, json.JSONDecodeError) as exc:
                raise ProgramBenchError("public gameplay reference is unreadable") from exc
            brief = public_design_prompt_text(task)
        screenshots = design.get("screenshots") if isinstance(design, Mapping) else None
        if not isinstance(screenshots, list) or not screenshots:
            raise ProgramBenchError("public gameplay reference has no design still")
        design_still = _inside(task.package_dir, str(screenshots[0]))
        _reject_links(design_still, label="public design still")
        shutil.copy2(design_still, public / "design_still.png")

        sequences = (
            reference_manifest.get("sequences")
            if isinstance(reference_manifest, Mapping)
            else None
        )
        if not isinstance(sequences, list) or not sequences:
            raise ProgramBenchError("public gameplay reference has no timeline")
        timeline_lines: list[str] = []
        frame_number = 0
        trajectory_written = False
        for sequence_number, sequence in enumerate(sequences):
            if not isinstance(sequence, Mapping):
                raise ProgramBenchError("public gameplay reference sequence is invalid")
            input_path = sequence.get("input_path")
            if not trajectory_written and isinstance(input_path, str) and input_path:
                trajectory = _inside(task.package_dir, input_path)
                _reject_links(trajectory, label="public reference trajectory")
                shutil.copy2(trajectory, public / "trajectory.jsonl")
                trajectory_written = True
            frames = sequence.get("frames")
            if not isinstance(frames, list):
                raise ProgramBenchError("public gameplay reference frames are invalid")
            for frame in frames:
                if not isinstance(frame, Mapping):
                    raise ProgramBenchError("public gameplay reference frame is invalid")
                source_path = str(frame.get("path") or "")
                try:
                    timestamp_seconds = float(frame.get("timestamp_seconds"))
                except (TypeError, ValueError) as exc:
                    raise ProgramBenchError("public gameplay reference timestamp is invalid") from exc
                timestamp_ms = max(0, int(round(timestamp_seconds * 1000)))
                filename = f"frame_{frame_number:04d}_t{timestamp_ms:06d}ms.png"
                source = _inside(task.package_dir, source_path)
                _reject_links(source, label=f"public reference frame {frame_number}")
                shutil.copy2(source, public / filename)
                timeline_lines.append(
                    json.dumps(
                        {
                            "frame": filename,
                            "timestamp_seconds": timestamp_seconds,
                            "held_keys": list(frame.get("held_keys") or ()),
                            "sequence": sequence_number,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
                frame_number += 1
        if is_local_task(task) and not trajectory_written:
            (public / "trajectory.jsonl").write_text("", encoding="utf-8")
            trajectory_written = True
        if frame_number < 1 or not trajectory_written:
            raise ProgramBenchError("public gameplay reference is incomplete")
        (public / "timeline.jsonl").write_text(
            "\n".join(timeline_lines) + "\n", encoding="utf-8"
        )
        source_clip_written = False
        for relative in (task.manifest.get("inputs") or {}).get("reference", []):
            source = _inside(task.package_dir, str(relative))
            if source.is_file() and source.suffix.casefold() in {".mp4", ".webm"}:
                _reject_links(source, label="public source video clip")
                shutil.copy2(source, public / "source_clip.mp4")
                source_clip_written = True
                break
        if not gameplay.is_file():
            gameplay.write_text(
                "# Gameplay brief\n\n"
                + brief.rstrip()
                + "\n\n## Reference files\n\n"
                + "- `reference_screenshots/design_still.png` is the primary visual reference.\n"
                + "- Recording frames are flattened in `reference_screenshots/`; every filename "
                + "contains its timestamp in milliseconds.\n"
                + "- `reference_screenshots/timeline.jsonl` maps every frame to its precise "
                + "timestamp and held keys.\n"
                + "- `reference_screenshots/trajectory.jsonl` contains the complete ordered input log.\n"
                + (
                    "- `reference_screenshots/source_clip.mp4` is the exact selected source clip.\n"
                    if source_clip_written
                    else ""
                ),
                encoding="utf-8",
            )
    _reject_links(public, label="shell public capsule")
    _reject_links(gameplay, label="gameplay document")
    try:
        toolchain = ensure_agent_toolchain(
            root=root,
            project_root=PROJECT_ROOT,
            include_godot=task.engine.casefold() == "godot",
        )
        toolchain_path = candidate / Path(_SHELL_TOOLCHAIN_RELATIVE)
        toolchain_sha256 = (
            agent_toolchain.tree_sha256(
                toolchain_path, exclude=(agent_toolchain.TOOLCHAIN_LOCK_NAME,)
            )
            if resume and toolchain_path.is_dir()
            else materialize_agent_toolchain(toolchain, toolchain_path)
        )
        if not (resume and (candidate / "node_modules").is_dir()):
            materialize_project_dependencies(toolchain, candidate / "node_modules")
        tools_sha256 = agent_toolchain.harness_scripts_sha256()
    except AgentToolchainError as exc:
        raise ProgramBenchError(f"agent toolchain preparation failed: {exc}") from exc
    return ShellWorkspace(
        candidate=candidate,
        public=public,
        toolchain_sha256=toolchain_sha256,
        tools_sha256=tools_sha256,
        node_version=toolchain.node_version,
        chromium_revision=toolchain.chromium_revision,
        godot_version=toolchain.godot_version,
        dependencies=dict(toolchain.dependencies),
    )


def _prune_shell_toolchain(candidate: Path) -> None:
    """Drop the vendored toolchain once the run has attested its digest.

    ``.runtime/toolchain`` is a few hundred megabytes of Node, npm modules and
    Chromium per run, and the finalization bundle copies the whole run
    directory.  Nothing re-reads it after the agent stops: acceptance and export
    only compare the attested ``toolchain_sha256``. The prepared dependencies
    and gameplay document stay available; continuation builds rematerialize the
    timestamped references from the retained public inputs.
    """

    for name in ("toolchain", "home", "npm-cache", ".sandbox-tmp"):
        target = candidate / ".runtime" / name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target, ignore_errors=True)


def _prune_shell_references(candidate: Path) -> None:
    """Remove build-time visual references before exposing the runnable candidate."""

    target = candidate / _SHELL_PUBLIC_RELATIVE
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target, ignore_errors=True)


def public_design_prompt_text(task: ProgramBenchTask) -> str:
    """Return the approved public gameplay brief that accompanies the Agent prompt."""

    design_path = task.package_dir / "public" / "design.json"
    if not design_path.is_file():
        return ""
    if design_path.is_symlink():
        raise ProgramBenchError("public design prompt must be a regular file")
    try:
        design = _read_json(design_path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ProgramBenchError("public design prompt is unreadable") from exc
    brief = design.get("brief") if isinstance(design, Mapping) else None
    if brief is None:
        return ""
    try:
        return _normalize_agent_prompt(brief).rstrip("\n")
    except ValueError as exc:
        raise ProgramBenchError(f"public design prompt is invalid: {exc}") from exc


def _with_public_design_prompt(prompt: str, design_prompt: str) -> str:
    if not design_prompt:
        return prompt
    return (
        prompt.rstrip("\n")
        + "\n\n## Public gameplay design\n\n"
        + design_prompt.rstrip("\n")
        + "\n"
    )


def _shell_prompt_text(
    manifest: Mapping[str, Any],
    *,
    workspace: ShellWorkspace,
    base_prompt: str | None = None,
    design_prompt: str = "",
    browser_broker_available: bool = False,
) -> str:
    """Describe the workspace, the offline toolchain, and the evaluated output."""

    prompt = base_prompt if base_prompt is not None else _prompt_text(manifest)
    prompt = prompt.replace("/workspace", ".").replace(
        "/inputs/public/", "reference_screenshots/"
    )
    prompt = prompt.replace("/inputs/public", "reference_screenshots").replace(
        "/inputs", "reference_screenshots"
    )
    prompt = _with_public_design_prompt(prompt, design_prompt)
    dependencies = ", ".join(
        f"{name}@{version}" for name, version in sorted(workspace.dependencies.items())
    )
    runtime_rules = (
        "- This is a Godot 4.7.1 GDScript project. Keep `project.godot` and an entry scene in "
        "the project root, use the Compatibility renderer, and do not add C# or GDExtensions. "
        "The exact `godot` executable and Web templates are available offline on `PATH`. "
        "Evaluation exports your source to Web in a disposable copy.\n"
        if str(manifest.get("engine") or "").casefold() == "godot"
        else "- Your game is evaluated as a static site: it is served from `dist/` if that "
        "directory exists, otherwise `build/`, otherwise this root. Whatever you leave "
        "there must load and run with no build step and no network.\n"
    )
    screenshot_rules = (
        "- On macOS, do not launch Chromium directly from the Seatbelt shell. Use the "
        "host-rendered `.runtime/chromium-broker/gbb-screenshot` command instead. For "
        "example, `.runtime/chromium-broker/gbb-screenshot current.png --project . "
        "--wait-ms 1000` writes `candidate_screenshots/current.png`. Use `--project dist` "
        "or `--project build` for a bundled output, `--click X,Y` to enter a game, and "
        "`--key ArrowLeft` for bounded input checks. Inspect every result with `view_image`.\n"
        if browser_broker_available
        else ""
    )
    screenshot_rules += (
        "- Write inspection screenshots only to `candidate_screenshots/`; sampled reference "
        "frames belong in `verification/reference-frames/`. These are disposable and are "
        "removed after the agent stops. Keep actual game assets elsewhere. Preserve their "
        "`.gdignore` files so Godot does not import inspection images.\n"
    )
    source_clip_rule = (
        "- `reference_screenshots/source_clip.mp4` is the exact selected source clip; inspect "
        "it directly when the Harness supports video input. On the acpx harness, the "
        "`video_reference` MCP server provides `get_video_metadata` and `sample_frames`. "
        "Call metadata first to obtain the video ID and source dimensions, then choose a time "
        "range and count (1–24). Omit width/height for native resolution; set height=720 or "
        "width=1280, or both as an aspect-preserving bounding box. Optional normalized "
        "crop_box=[left,top,right,bottom] crops before resizing. Upscaling requires "
        "allow_upscale=true and adds no source detail. Use returned source_bbox_xyxy, "
        "image_size and scale_xy to map coordinates. Open each returned path with view_image, "
        "joining it to package_directory. Samples stay in verification/reference-frames/; "
        "these are source evidence, not screenshots of the generated game.\n"
        if any(
            Path(str(relative)).suffix.casefold() in {".mp4", ".webm"}
            for relative in (manifest.get("inputs") or {}).get("reference", [])
        )
        else ""
    )
    return (
        prompt
        + "\n\n## Workspace\n\n"
        + "You are in your own writable project root with a real shell. Build the game "
        "here, in whatever layout you prefer.\n\n"
        + "- `GAMEPLAY.md` is the persistent gameplay and visual-design brief. Before writing "
        "code, read it and every document in its generated document index or recommended "
        "reading order; Video Agent handoffs commonly include `EVIDENCE.md` and "
        "`game_design.json`. Re-read them whenever you need to check controls, evidence, or "
        "target observable states.\n"
        + "- VA source paths beginning samples/ or overview/ resolve under "
        "`reference_screenshots/video_agent/`. This includes native object/region crops and "
        "`samples/inventory.json` with YOLOE proposals. Use game_design.json.interval_inventory "
        "for the VA's accepted identities, rejected proposals and uncertainties; raw detections "
        "are source-location suggestions, never fidelity scores. The canonical documents are "
        "unchanged copies of the VA handoff.\n"
        + "- When the handoff contains object_catalog, reference_instances, coverage_matrix "
        "and observable_requirements, work through their individual IDs. Preserve the "
        "distinction between each object's appearance, animation, state, and behavior; do not "
        "replace them with an overall scene-quality claim. Capture local screenshots or action "
        "evidence for each applicable requirement and keep remaining failures or unknowns "
        "explicit in builder_checks.json. Multiple checks may cite the same screenshot with "
        "their own target bounds; each instance or event still needs its own check. "
        "A detector's failure to find an object does not "
        "remove that object from the work list.\n"
        + "- `reference_screenshots/` contains the complete recording as a flat sequence. Every "
        "PNG filename includes its recording timestamp in milliseconds. `timeline.jsonl` maps "
        "each PNG to the exact timestamp and held inputs, and `trajectory.jsonl` is the ordered "
        "input log.\n"
        + source_clip_rule
        + "- Reviewed models, textures, audio, and fonts are already placed directly in this "
        "writable project at their original relative paths.\n"
        + "- The harness has already prepared an offline Node "
        + f"{workspace.node_version} distribution, pre-installed modules ({dependencies}), "
        "and a Chromium build. Node and project-local `node_modules/` are ready to use, and "
        "the relevant binaries are already on `PATH`.\n\n"
        + "## Rules\n\n"
        + "- There is no network. Do not run `npm install`; the dependency set above is already "
        "complete and available in `node_modules/`.\n"
        + runtime_rules
        + "- Before writing code, you MUST use the built-in `view_image` tool to inspect "
        "`reference_screenshots/design_still.png` and representative timestamped recording frames "
        "from the beginning, middle, and end of the timeline, including frames for the "
        "documented input-dependent states. Reading filenames, manifests, or similarity "
        "scores does not count as visual inspection.\n"
        + "- Call `view_image` with the image path and `detail=high` (or omit `detail`). "
        "Never use `detail=low`, which this runtime rejects. If an image call fails, retry "
        "it immediately with `detail=high` and do not continue until the image is visible. "
        "Do not inject images into the prompt.\n"
        + "- Use your normal shell tools and short Python or Node scripts to select the "
        "timeline samples and compare their matching inputs.\n"
        + "- Keep the implementation evidence-bounded. Do not invent controls (including "
        "generic keyboard shortcuts), failure states, restart/reset flows, rewards, or other "
        "outcomes that are absent from the gameplay brief and inspected recording.\n"
        + "- Use only the selected harness shell and editing tools. For visual understanding, use "
        "the built-in `view_image` tool and, where available, the harness screenshot command "
        "described above.\n"
        + screenshot_rules
        + "- `reference_screenshots/` is build-time inspection material. Do not import, fetch, "
        "copy, embed, or replay it from runtime code. The service removes this folder after the "
        "Agent stops; recreate the visuals using your own code and the reviewed assets.\n"
        + "- Build has no evaluator and produces no similarity score. Run the game and capture "
        "your own local screenshots when useful, then inspect them with `view_image`.\n"
        + "- Keep one game in this workspace. Put only runnable files in the served output "
        "directory. Use one `builder_checks.json` as the current check ledger, with requirement "
        "and instance/event IDs, status, and evidence paths; reference the handoff by ID instead "
        "of copying its full records into every check. Put shared captures and action logs in "
        "`verification/`, and reusable verification scripts outside the served output. Do not "
        "create candidate copies, judge reports, or CV experiment packages unless explicitly "
        "requested. Builder checks are self-checks, not independent Judge results.\n"
        + "- Reuse a captured game state for all applicable attribute checks. Save native crops "
        "or short chronological bursts when detail or motion needs them; do not save a complete "
        "screenshot sequence for every small artwork edit. Verify the full gameplay flow, "
        "including observed terminal transitions, using action/state logs and relevant frames. "
        "Repeat full runs when changed behavior or an unresolved issue requires them. Recheck "
        "affected ledger entries after game changes and distinguish earlier evidence from the "
        "current game. Keep every cited file intact and retain separate per-instance checks; "
        "reducing duplicate files must not reduce feature coverage or hide failures.\n"
        + "- Iterate until the game loads without errors, responds to the documented inputs, and "
        "matches the reference recording as closely as you can; then stop.\n"
    )


def agent_harness_prompt_text(
    task: ProgramBenchTask,
    *,
    mode: str = "lite",
    build_round: int = 1,
    goal_mode: bool = False,
    autoplay_demo: bool = False,
    completion_threshold_percent: int = 100,
    progress_tools_available: bool = False,
    browser_broker_available: bool = False,
    shell_workspace: ShellWorkspace | None = None,
    node_version: str = "",
    dependencies: Mapping[str, str] | None = None,
    independent_review: bool = False,
    creation_mode: bool = False,
    continuation_candidate: bool = False,
) -> str:
    """Return the complete prompt passed to the selected Agent Harness.

    ``independent_review``: fresh reviewers grade the requirements, so the completion target
    asks for runtime checks only, not a builder ledger of requirement statuses.

    Runtime execution supplies its materialized ``ShellWorkspace``. The frontend
    preview supplies the already-inspected Node version and the same pinned
    dependency map, so both paths share the exact formatter.
    """

    if mode not in {"docker", "lite", "local"}:
        raise ValueError("execution mode must be docker, lite, or local")
    if not isinstance(build_round, int) or isinstance(build_round, bool) or build_round < 1:
        raise ValueError("build_round must be a positive integer")
    if task.development_inputs is not None:
        instruction = task.development_inputs / "files" / "instruction.md"
        prompt = instruction.read_text(encoding="utf-8") if instruction.exists() else ""
        is_godot = task.engine.casefold() == "godot"
        gdignore_note = " and preserve .gdignore files" if is_godot else ""
        prompt += (
            "\n\nBuild the game in the current writable project. GAMEPLAY.md contains the supplied "
            "instruction. The complete development input package is in reference_screenshots/. "
            "Inspect its file list; only the recordings, screenshots, and documents present there "
            "are supplied for this experiment. Assets from its assets/ directory are also copied "
            "into the project. Do not embed inspection screenshots as game assets. "
            f"Keep screenshots you generate in candidate_screenshots/{gdignore_note}. "
            "Inspect the supplied files before implementation. If only videos are supplied, "
            "you may extract frames into verification/reference-frames/ for visual inspection. "
            "Selected complete recording sessions may include ground-truth input traces and metadata. Hidden evaluation rubrics are not supplied. "
        )
        from bench_builder import checkpoints
        prompt += checkpoints.instructions_for(task.engine)
        prompt += ("Use Godot GDScript with the Compatibility renderer and retain project.godot. "
                   if is_godot else "Produce a static web game in dist/, build/, or the project root. ")
        if browser_broker_available:
            prompt += ("Export Godot to a temporary web directory before browser inspection. " if is_godot else "")
            prompt += "For candidate screenshots use .runtime/chromium-broker/gbb-screenshot current.png --project <directory-containing-index.html>. The project directory must be inside this workspace. Use --click X,Y and --key ArrowLeft for bounded verification inputs. The command writes to candidate_screenshots/. This is a browser capture tool, not a native Godot window capture tool. "
            prompt += ("Never kill or restart browser processes by name (pkill/killall chrome, chromium or playwright): "
                       "the screenshot broker is shared and the run is rejected if it dies. Close only processes you started yourself. ")
        if not creation_mode:
            prompt += (
                "Read game_design.json before reporting checks; preserve its requirement IDs. "
                "If it contains only recreate-game, requirement progress is 0% or 100%; "
                "runtime checks remain separate. "
            )
        prompt += (
            "This workspace inherits the accepted game from the previous round; extend it in place and "
            "preserve its existing world, spawn, and checkpoints. "
            if continuation_candidate else
            "A fresh experiment starts from a minimal engine scaffold, not the original game's source. "
        )
        prompt += "The supplied reference directory is removed after the agent stops and restored from frozen inputs on continuation. Generated inspection screenshots are disposable.\n"
        prompt += _player_control_mode_prompt(autoplay_demo, engine=task.engine)
        if goal_mode:
            return _shell_goal_prompt_text(
                prompt, build_round=build_round, continuation=build_round > 1,
                completion_threshold_percent=completion_threshold_percent,
                progress_tools_available=progress_tools_available,
                independent_review=independent_review,
            )
        if creation_mode and not progress_tools_available:
            return prompt
        return prompt + _build_completion_prompt(
            completion_threshold_percent, progress_tools_available=progress_tools_available,
            independent_review=independent_review,
        )
    prompt = agent_prompt_text(task)
    design_prompt = public_design_prompt_text(task)
    if mode == "lite":
        progress_tools_available = progress_tools_available and task.engine.casefold() == "webgame"
        workspace = shell_workspace
        if workspace is None:
            normalized_node_version = str(node_version).strip()
            if not normalized_node_version:
                raise ProgramBenchError(
                    "the harness Node version is unavailable for prompt preview"
                )
            workspace = ShellWorkspace(
                candidate=Path("."),
                public=Path(_SHELL_PUBLIC_RELATIVE),
                toolchain_sha256="",
                tools_sha256="",
                node_version=normalized_node_version,
                chromium_revision="",
                godot_version=None,
                dependencies=dict(
                    dependencies or agent_toolchain.TOOLCHAIN_DEPENDENCIES
                ),
            )
        prompt = _shell_prompt_text(
            task.manifest,
            workspace=workspace,
            base_prompt=prompt,
            design_prompt=design_prompt,
            browser_broker_available=browser_broker_available,
        )
        prompt += _player_control_mode_prompt(autoplay_demo, engine=task.engine)
        if goal_mode:
            prompt = _shell_goal_prompt_text(
                prompt,
                build_round=build_round,
                continuation=build_round > 1,
                completion_threshold_percent=completion_threshold_percent,
                progress_tools_available=progress_tools_available,
                independent_review=independent_review,
            )
        else:
            prompt += _build_completion_prompt(
                completion_threshold_percent, progress_tools_available=progress_tools_available,
                independent_review=independent_review,
            )
        return prompt
    if goal_mode:
        raise ValueError("goal mode is available only for the Lite Harness")
    return _with_public_design_prompt(prompt, design_prompt)


def _player_control_mode_prompt(autoplay_demo: bool, *, engine: str | None = None) -> str:
    if autoplay_demo:
        return (
            "\n\n## Player control mode\n\n"
            "Autoplay demo is enabled. Add a clearly identifiable hands-off demonstration "
            "that reenacts the reference player's visible actions and state progression. "
            "Manual controls must remain available, and the demo must not disguise scripted "
            "actions as user input.\n"
        )
    test_runner = (
        "browser automation" if engine is not None and engine.casefold() != "godot"
        else "browser automation or Godot test scripts"
    )
    return (
        "\n\n## Player control mode\n\n"
        "Autoplay demo is disabled in the delivered game. Do not synthesize or automate actions that belong to the "
        "player: no scripted build order, automatic placement, artificial resource grants, "
        "or automatic completion of player objectives. Core decisions must come from real "
        "player input. Enemies, NPCs, timers, projectiles, resource production, and other "
        "normal world simulation may still advance autonomously.\n\n"
        "This restriction concerns delivered game behavior, not testing. You are explicitly "
        "allowed to simulate keyboard, mouse, and controller inputs in isolated verification "
        f"runs, including through {test_runner}. Exercise the same "
        "input handlers used by players. Do not bypass gameplay by granting resources, forcing "
        "victory, or treating render fixtures as evidence of player-controlled behavior. Keep "
        "test automation separate from normal gameplay. Human play and additional permission "
        "are not prerequisites for these tests.\n"
    )


def _build_completion_prompt(
    completion_threshold_percent: int, *, progress_tools_available: bool = False,
    independent_review: bool = False,
) -> str:
    if (isinstance(completion_threshold_percent, bool)
            or not isinstance(completion_threshold_percent, int)
            or not 1 <= completion_threshold_percent <= 100):
        raise ValueError("Build completion threshold must be an integer between 1 and 100")
    if independent_review:
        return _reviewed_completion_prompt(completion_threshold_percent, progress_tools_available=progress_tools_available)
    from bench_builder.requirement_scoring import DEFAULT_WEIGHTS

    weights = "; ".join(f"{', '.join(key for key, value in DEFAULT_WEIGHTS.items() if value == weight)}: {weight:g}"
                        for weight in sorted(set(DEFAULT_WEIGHTS.values()), reverse=True))
    if progress_tools_available:
        progress_instructions = (
            "The Builder progress tool owns builder_checks.json and its requirement_checks; "
            "never write the ledger JSON directly. Read get_progress on handoff or resume. "
            "Report status batches through update_progress; screenshots and logs are optional. "
            "The tool records your assessment without evidence gates or automatic version resets. "
            "Recheck affected behavior when useful and update its status yourself. "
            "Do not create carry-forward audits, source/hash audits, approval packages, safety "
            "gates or extra verification harnesses. Use the harness's normal tools to build "
            "and play the game, and report progress directly. "
        )
        final_instructions = (
            "Publish final evidence references and remaining gaps through update_progress; "
            "the service computes the builder_checks.json projection. Report the target, the "
            "returned weighted percentage and remaining gaps in the final response. "
        )
    else:
        progress_instructions = (
            "Builder progress tools are not bound for this harness. Maintain the legacy "
            "builder_checks.json directly in your working game directory. Read it on resume. "
            "Initialize requirement_checks with every canonical ID pending and evidence: []. "
            "After each batch of inspected checks, update statuses and evidence references, "
            "then replace the JSON atomically while preserving all IDs and still-valid evidence. "
            "Leave unverified entries pending and reset the affected checks to pending when "
            "a code or asset change invalidates their evidence. Do not wait until the final "
            "response to report progress. "
        )
        final_instructions = (
            "Record the target, the weighted percentage, evidence references and remaining gaps "
            "in builder_checks.json and the final response. "
        )
    return (
        "\n\n## Build completion target\n\n"
        f"The user-selected requirement pass target is {completion_threshold_percent}%. "
        "This target replaces any earlier instruction to eliminate every visual mismatch "
        "or keep polishing indefinitely.\n\n"
        "Use the existing builder_checks.json requirement_checks ledger. Completion is the "
        "weighted share of passed requirement IDs among all requirement IDs from the canonical handoff "
        "plus any explicitly user-authorized requirement additions supplied for this run. "
        "Story flow, gameplay, controls and replay fidelity count more than HUD details: a requirement "
        f"weighs by the family before the first dot of its ID, else its category ({weights}; others 1), "
        "unless it sets its own `weight`. Only a fully passed check with "
        "inspected evidence valid for the current game counts; partial, failed, pending, missing "
        "and unavailable checks count as zero. Never round the observed percentage up to pass. "
        "Do not drop, merge, duplicate, weaken "
        "or relabel requirements to reach the target. Read the supplied game_design.json contract "
        "and any retained checklist before defining requirements. If neither defines canonical "
        "IDs, establish a complete stable requirement list from the brief before implementation, "
        "save it to game_design.json, and use that fixed list as the denominator. A supplied "
        "fallback requirement is already a contract; do not replace it with a new checklist.\n\n"
        "Keep this same ledger current during the build so the workbench can display progress. "
        + progress_instructions
        + "Keep runtime_checks entries "
        "for startup, core_controls, main_flow, and terminal_transition updated too. "
        "Use this existing file, not a second progress ledger or an additional Judge.\n\n"
        "Always verify that the game starts without errors, responds to its documented "
        "core controls, and completes the observed main gameplay flow and terminal transitions. "
        "These runtime checks must pass regardless of the selected percentage. Compare a "
        "public input trace when one exists; do not fabricate one when unavailable. "
        "Use view_image on the public originals and your own current-game screenshots. "
        "Review every requirement and preserve separate per-instance/event checks, including "
        "remaining gaps. The percentage measures requirement self-checks, not overall "
        "artwork fidelity or instance pass rate; do not turn partial instances into passes.\n\n"
        "Once the target and runtime checks are satisfied, finish the current evidence ledger "
        "and stop polishing. "
        + final_instructions
        + "Remaining requirement "
        "or instance gaps within this target do not prevent completion of the requested build. "
        "This is Builder self-assessment; no independent Judge is enabled or required.\n"
    )


def _reviewed_completion_prompt(completion_threshold_percent: int, *, progress_tools_available: bool) -> str:
    """The completion target when independent reviewers, not the builder, grade the requirements.

    One score: a builder ledger of requirement statuses would be a second, unscored grading of
    the same rows (and cost the turn time that the game needs), so the builder keeps only the
    runtime checks and claims completion when it expects the review to confirm the target.
    """
    runtime = ("Report them through update_progress `runtime_checks` (no requirement `checks` are needed). "
               if progress_tools_available else
               "Record them in builder_checks.json `runtime_checks` (leave `requirement_checks` as they are). ")
    return (
        "\n\n## Build completion target\n\n"
        f"The target is {completion_threshold_percent}% of the requirement weight in game_design.json (story flow, "
        "gameplay, controls and replay fidelity weigh most, HUD details least), confirmed by the independent "
        "completion review described below. That review is the only "
        "score: do not grade the requirements yourself. Skip per-requirement statuses, passed/total counts and "
        "evidence bookkeeping and spend the time on the game. Keep the requirement IDs in mind when you fix "
        "things, and do not drop, merge or weaken requirements.\n\n"
        "Four runtime checks must pass regardless of the target: startup (no errors), core_controls (the "
        "documented controls respond), main_flow (the observed main flow plays) and terminal_transition (it "
        "reaches its end state). " + runtime + "\n\n"
        "Before claiming completion, check the build the way the reviewers will: replay the public input trace "
        "with replay_compare (and beat_timeline when the build reports beats), view the frame pairs, and fix the "
        "most visible mismatches first. Each completion claim starts a review, and the number of reviews is "
        "limited. Claim when the game is substantially done, and after that whenever you have worked through the "
        "last review's findings: a claim is also how you get the next review's findings. Do not wait for "
        "certainty that the target is met. Once the target is reached, stop polishing. Use this single review, "
        "not a second ledger or an extra Judge. In the final response, list the main remaining gaps.\n"
    )


def _shell_goal_prompt_text(
    prompt: str,
    *,
    build_round: int,
    continuation: bool,
    completion_threshold_percent: int = 100,
    progress_tools_available: bool = False,
    independent_review: bool = False,
) -> str:
    return (
        prompt
        + "\n\n## Goal mode\n\n"
        + f"This is build round {build_round}. "
        + (
            "Continue from the previous round's working game; do not restart from the starter. "
            if continuation
            else "Build from the supplied workspace and development material. "
        )
        + (
            "Resume the retained goal using these current instructions. If the previous goal was "
            "blocked by a restriction corrected here, continue the authorized verification work. "
            "Do not create a duplicate active goal.\n\n"
            if continuation else
            "At the beginning of the first turn, call `create_goal` with the objective of "
            "recreating the game according to the supplied instructions and development material. "
            "Keep that goal active across automatic continuation turns.\n\n"
        )
        + "Use the Build completion target below as this goal's success criteria. "
        + ("Once you expect the independent review to confirm its target and the mandatory runtime checks pass, "
           if independent_review else
           "Once its requirement target and mandatory runtime checks are satisfied, ")
        + "call `update_goal` using the exact "
        "completion schema exposed by the selected harness. Hidden evaluator evidence is not "
        "available in this build stage and must not be requested.\n"
        + _build_completion_prompt(
            completion_threshold_percent, progress_tools_available=progress_tools_available,
            independent_review=independent_review,
        )
    )


def _previous_harness_session_archive(previous_run: ProgramBenchRun | None) -> Path | None:
    if previous_run is None:
        return None
    artifacts = previous_run.result.get("artifacts")
    relative = str(artifacts.get("harness_session") or "") if isinstance(
        artifacts, Mapping
    ) else ""
    if not relative:
        return None
    archive = (previous_run.run_dir / relative).resolve()
    run_dir = previous_run.run_dir.resolve()
    if (
        not archive.is_relative_to(run_dir)
        or archive.is_symlink()
        or not archive.is_file()
    ):
        raise ProgramBenchError("previous harness session archive is unavailable")
    return archive


def _uses_screenshot_broker(mode: str, plugin_id: str) -> bool:
    return mode == "lite" and sys.platform == "darwin" and plugin_id == "acpx"


@contextmanager
def _bound_screenshot_broker(workspace: ShellWorkspace, evidence_dir: Path, plugin_id: str):
    """Bind the existing host renderer to local plugins that do not bind it themselves."""
    if not _uses_screenshot_broker("lite", plugin_id):
        yield
        return
    from bench_builder.chromium_broker import ChromiumScreenshotBroker
    root = workspace.candidate / ".runtime/chromium-broker"
    if root.exists():
        # Retain agent-created replacements from older runs, but use the real tool now.
        _reject_links(root, label="previous screenshot helper")
        archive = evidence_dir / ("previous-screenshot-helper-" + secrets.token_hex(4))
        root.rename(archive)
    broker = ChromiumScreenshotBroker(
        workspace.candidate,
        agent_toolchain.chromium_executable(workspace.candidate / _SHELL_TOOLCHAIN_RELATIVE, workspace.chromium_revision),
    )
    try:
        broker.start()
        yield
    finally:
        try:
            broker.stop()
            _write_json(evidence_dir / "browser-broker.json", broker.summary())
        finally:
            broker.cleanup()


def _independent_completion_review(
    task: ProgramBenchTask, plugin_options: Mapping[str, str], model_id: str, run_dir: Path, candidate: Path,
) -> Callable[[int], Any] | None:
    """Hook that replays the build and has fresh read-only reviewers confirm a reported completion or block."""
    from bench_builder.independent_review import ReviewerCommand, independent_review_enabled, make_completion_review

    if not independent_review_enabled(plugin_options, task.engine, run_dir):
        return None
    from bench_builder.builder_progress import BuilderProgressService
    from bench_builder.harness_plugins.acpx import _resolve_acpx_command

    command = _resolve_acpx_command()
    if command is None:
        return None
    effort = plugin_options.get("review_effort")
    model = f"{model_id.split('[', 1)[0]}[{effort}]" if effort and model_id else model_id
    reviewer = ReviewerCommand(acpx=command, agent=str(plugin_options.get("agent") or "codex"), model=model or None,
                               subscription_only=plugin_options.get("subscription_only") == "on",
                               reasoning_effort=effort or "",
                               effort_policy=plugin_options.get("effort_policy") or "dynamic")
    mark = plugin_options.get("review_min_fidelity")
    stop_window = plugin_options.get("review_stop_window")
    from bench_builder.workflow_features import option_on

    return make_completion_review(run_dir, candidate, reviewer, target_percent=BuilderProgressService(run_dir).target(),
                                  align_videos=option_on(plugin_options, "align_videos"),
                                  asset_generator=option_on(plugin_options, "tripo_assets"),
                                  **({"min_fidelity": float(mark)} if mark else {}),
                                  **({"review_stop_window": int(stop_window)} if stop_window is not None else {}))


def _run_lite_harness_plugin(
    task: ProgramBenchTask,
    *,
    plugin_id: str,
    plugin_options: Mapping[str, str],
    profile: AgentProfile,
    workspace: ShellWorkspace,
    prompt_path: Path,
    agent_dir: Path,
    previous_run: ProgramBenchRun | None,
    conversation_id: str = "",
    turn_index: int = 1,
    timeout_seconds: int | None = None,
    goal_mode: bool = False,
    mcp_servers: tuple[Mapping[str, Any], ...] = (),
    cancel_requested: Callable[[], bool] | None = None,
) -> tuple[ProcessOutcome, str, Mapping[str, str]]:
    """Run one Lite harness exclusively through its registered plugin contract."""

    from bench_builder.harness_plugins import (
        HarnessMetricsUpdate,
        HarnessPluginError,
        HarnessRunRequest,
        get_harness_plugin,
    )
    from bench_builder.metrics import LIVE_NAME, BuildMetrics

    effective_timeout = (
        int(task.manifest["sandbox"].get("timeout_seconds", 1800))
        if timeout_seconds is None
        else int(timeout_seconds)
    )
    if effective_timeout <= 0:
        raise ProgramBenchError("Harness timeout budget is exhausted")
    plugin = get_harness_plugin(plugin_id)
    agent_dir.mkdir(parents=True, exist_ok=True)
    model_id = _harness_model_id(
        profile,
        required=plugin.descriptor.default_model is not None,
    )
    metrics: BuildMetrics | None = None
    try:
        metrics = BuildMetrics(
            agent_dir / LIVE_NAME,
            plugin_id=plugin.descriptor.plugin_id,
            agent=str(
                plugin_options.get("agent") or plugin.descriptor.default_agent
            ),
            model=model_id,
        )
        with _bound_screenshot_broker(workspace, agent_dir, plugin_id):
            outcome = plugin.run(
                HarnessRunRequest(
                    candidate=workspace.candidate,
                    public=workspace.public,
                    prompt_path=prompt_path,
                    model=model_id,
                    timeout_seconds=effective_timeout,
                    hidden_roots=_shell_hidden_roots(task),
                    evidence_dir=agent_dir,
                    toolchain_sha256=workspace.toolchain_sha256,
                    tools_sha256=workspace.tools_sha256,
                    node_version=workspace.node_version,
                    chromium_revision=workspace.chromium_revision,
                    godot_version=workspace.godot_version,
                    goal_mode=goal_mode,
                    mcp_servers=mcp_servers,
                    options=plugin_options,
                    conversation_id=conversation_id,
                    turn_index=turn_index,
                    resume_interrupted=previous_run is not None,
                    previous_session_archive=(
                        None if plugin_id == "acpx"
                        and previous_run is not None
                        and workspace.candidate.resolve() == (previous_run.run_dir / "candidate").resolve()
                        else _previous_harness_session_archive(previous_run)
                    ),
                    cancel_requested=cancel_requested,
                    metrics=metrics,
                    completion_review=_independent_completion_review(
                        task, plugin_options, model_id, agent_dir.parent, workspace.candidate,
                    ),
                )
            )
        final_status = str(outcome.status or "").strip().casefold()
        if not final_status:
            final_status = (
                "timed_out"
                if outcome.timed_out
                else "complete"
                if outcome.returncode == 0
                else "failed"
            )
        metrics.publish(HarnessMetricsUpdate(status=final_status, rounds=1))
    except (HarnessPluginError, OSError, ValueError) as exc:
        if metrics is not None:
            metrics.publish(HarnessMetricsUpdate(status="failed", rounds=1))
        raise ProgramBenchError(f"Harness plugin execution failed: {exc}") from exc
    if not isinstance(outcome.evidence, Mapping):
        raise ProgramBenchError("Harness plugin did not return execution evidence")
    if outcome.events_name != plugin.descriptor.events_name:
        raise ProgramBenchError("Harness plugin returned an unexpected event artifact")
    return (
        ProcessOutcome(
            tuple(outcome.command),
            int(outcome.returncode),
            str(outcome.stdout),
            str(outcome.stderr),
            float(outcome.duration_seconds),
            bool(outcome.timed_out),
            dict(outcome.evidence),
        ),
        str(outcome.events_name),
        dict(outcome.artifacts),
    )


def _shell_hidden_roots(task: ProgramBenchTask) -> tuple[Path, ...]:
    """Every hidden answer the shell agent must not be able to read."""

    return tuple(
        path
        for path in (
            task.reference_dir,
            task.evaluator_dir,
            task.package_dir / "recordings",
            task.package_dir / "tracks",
            task.package_dir / "reference_builds",
            task.package_dir / "curation",
            task.manifest_path,
            *((task.package_dir / "public", task.package_dir / "development",
               task.package_dir / "video_agent", task.package_dir / "reference_video",
               task.starter_dir, RUN_ROOT / "reference" / task.task_id)
              if task.development_inputs is not None else ()),
        )
        if path.exists()
    )


def _run_agent(
    task: ProgramBenchTask,
    *,
    command: Sequence[str],
    candidate: Path,
    inputs: Path,
    prompt_path: Path,
    mode: str,
    image: str,
) -> ProcessOutcome:
    prompt = prompt_path.read_text(encoding="utf-8")
    timeout = int(task.manifest["sandbox"].get("timeout_seconds", 1800))
    if mode == "local":
        mapping = {
            "workspace": candidate,
            "inputs": inputs,
            "prompt": prompt_path,
        }
        return _run_process(
            _format_command(command, mapping), cwd=candidate, timeout=timeout, stdin=prompt
        )
    if mode == "lite":
        raise ProgramBenchError(
            "Lite Agent execution requires the attesting native executor"
        )
    if mode != "docker":
        raise ValueError("execution mode must be docker, lite, or local")
    mapping = {"workspace": "/workspace", "inputs": "/inputs", "prompt": "/task/prompt.md"}
    mounts = (
        (candidate, "/workspace", False),
        (inputs, "/inputs", True),
        (prompt_path, "/task/prompt.md", True),
    )
    policy = validate_sandbox_policy(task, _agent_policy(task, mounts))
    container_name = _container_name("agent", candidate)
    docker = _docker_command(
        task,
        image=image,
        network=policy.network,
        mounts=policy.mounts,
        workdir="/workspace",
        command=_format_command(command, mapping),
        container_name=container_name,
        user=policy.user,
    )
    return _run_isolated_container(
        docker,
        cwd=task.package_dir,
        timeout=timeout,
        container_name=container_name,
        stdin=prompt,
    )


def _new_run_dir(root: Path, task_id: str, agent_name: str) -> tuple[str, Path]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    agent_segment = re.sub(r"[^A-Za-z0-9._-]+", "-", agent_name).strip("-.") or "agent"
    base = f"{timestamp}-{agent_segment}"
    task_root = root / task_id
    task_root.mkdir(parents=True, exist_ok=True)
    run_id = base
    index = 2
    while (task_root / run_id).exists():
        run_id = f"{base}-{index}"
        index += 1
    run_dir = task_root / run_id
    run_dir.mkdir()
    return run_id, run_dir


def _bounded_text(value: str, *, limit: int = 65536) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n[truncated after {limit} characters]"


def _retained_process(outcome: ProcessOutcome) -> dict[str, Any]:
    value = outcome.to_dict()
    value["stdout"] = _bounded_text(value["stdout"])
    value["stderr"] = _bounded_text(value["stderr"])
    return value


def _component_scores(result: Mapping[str, Any]) -> dict[str, float]:
    scores = result.get("scores") if isinstance(result.get("scores"), Mapping) else {}
    raw = scores.get("components") if isinstance(scores.get("components"), Mapping) else {}
    return {
        "executable": float(raw.get("executable", scores.get("tests", 0.0)) or 0.0),
        "behavioral": float(raw.get("behavioral", 0.0) or 0.0),
        "visual": float(raw.get("visual", 0.0) or 0.0),
        "motion": float(raw.get("motion", 0.0) or 0.0),
        "trajectory": float(raw.get("trajectory", scores.get("trajectories", 0.0)) or 0.0),
    }


def _calibration_record_digest(calibration: Mapping[str, Any]) -> str:
    """Digest the complete retained outcome without creating a self-reference."""

    return _json_digest(
        {key: value for key, value in calibration.items() if key != "evidence_sha256"}
    )


def _positive_metric_components(evaluator: Mapping[str, Any]) -> frozenset[str]:
    raw = evaluator.get("metric_weights")
    if isinstance(raw, Mapping) and raw:
        weights = raw
    else:
        legacy = evaluator.get("weights")
        legacy = legacy if isinstance(legacy, Mapping) else {}
        weights = {
            "executable": legacy.get("tests", 0.6),
            "trajectory": legacy.get("trajectories", 0.4),
        }
    positive: set[str] = set()
    for component, raw_weight in weights.items():
        if component not in _METRIC_COMPONENTS:
            raise ProgramBenchError(
                f"evaluator metric weight names unsupported component: {component}"
            )
        try:
            weight = _weight(raw_weight, f"{component} metric weight")
        except ValueError as exc:
            raise ProgramBenchError(str(exc)) from exc
        if not math.isfinite(weight):
            raise ProgramBenchError("evaluator metric weights must be finite")
        if weight > 0.0:
            positive.add(str(component))
    if not positive:
        raise ProgramBenchError("evaluator must assign positive weight to a metric component")
    return frozenset(positive)


def _require_positive_metric_completeness(
    evaluator: Mapping[str, Any], result: Mapping[str, Any]
) -> None:
    scores = result.get("scores") if isinstance(result.get("scores"), Mapping) else {}
    raw_available = scores.get("available_components")
    if not isinstance(raw_available, list) or any(
        not isinstance(component, str) for component in raw_available
    ):
        raise ProgramBenchError("formal evaluation available_components are missing")
    available = set(raw_available)
    if len(available) != len(raw_available) or any(
        component not in _METRIC_COMPONENTS for component in available
    ):
        raise ProgramBenchError("formal evaluation available_components are invalid")
    missing = sorted(_positive_metric_components(evaluator) - available)
    if missing:
        raise ProgramBenchError(
            "formal evaluation is missing positive-weight metric components: "
            + ", ".join(missing)
        )


def _recomputed_evaluation_scores(
    evaluator: Mapping[str, Any], result: Mapping[str, Any]
) -> Mapping[str, Any]:
    tests = [item for item in result.get("tests", []) if isinstance(item, Mapping)]
    trajectories = [
        item for item in result.get("trajectories", []) if isinstance(item, Mapping)
    ]
    test_score = _weighted_score(tests, "score")
    trajectory_score = _weighted_score(trajectories, "score")
    components = {component: 0.0 for component in _METRIC_COMPONENTS}
    components["executable"] = test_score
    components["trajectory"] = trajectory_score
    for component in ("behavioral", "visual", "motion", "trajectory"):
        entries: list[dict[str, float]] = []
        for entry in trajectories:
            raw = entry.get("components")
            if not isinstance(raw, Mapping) or component not in raw:
                continue
            try:
                score = min(1.0, max(0.0, float(raw[component])))
            except (TypeError, ValueError):
                continue
            entries.append(
                {
                    "score": score,
                    "weight": _weight(entry.get("weight", 1.0), "trajectory weight"),
                }
            )
        if entries:
            components[component] = _weighted_score(entries, "score")
    normalized = _apply_metric_weights(
        evaluator,
        {
            "tests": tests,
            "trajectories": trajectories,
            "scores": {
                "tests": test_score,
                "trajectories": trajectory_score,
                "components": components,
            },
        },
    )
    return normalized["scores"]


def _validate_calibrated_record_semantics(
    task: ProgramBenchTask,
    calibration: Mapping[str, Any],
    evaluator: Mapping[str, Any],
    *,
    adapter_id: str,
) -> None:
    """Recompute the acceptance decision from retained evaluator outcomes."""

    if evaluator.get("judge_cases"):
        runs = calibration.get("reference_runs")
        if calibration.get("diagnostic_only") is not True or not isinstance(runs, list) or not runs:
            raise ProgramBenchError("GameGym reference replay diagnostics are missing")
        for index, subrun in enumerate(runs, start=1):
            if (not isinstance(subrun, Mapping) or subrun.get("repeat") != index
                    or subrun.get("runtime") != adapter_id or not isinstance(subrun.get("result"), Mapping)):
                raise ProgramBenchError("GameGym reference replay diagnostics are invalid")
        return

    try:
        repetitions = int(calibration.get("repetitions"))
        seed = int(calibration.get("seed"))
        minimum_reference_score = float(calibration.get("minimum_reference_score"))
        minimum_score_gap = float(calibration.get("minimum_score_gap"))
        maximum_variance = float(calibration.get("maximum_component_variance"))
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError("calibration thresholds are invalid") from exc
    reference_runs = calibration.get("reference_runs")
    starter = calibration.get("starter_run")
    if (
        repetitions < 3
        or not isinstance(reference_runs, list)
        or len(reference_runs) != repetitions
        or not isinstance(starter, Mapping)
        or not isinstance(starter.get("result"), Mapping)
    ):
        raise ProgramBenchError("calibrated evidence has an invalid run set")

    def validated_result(result: Mapping[str, Any]) -> Mapping[str, Any]:
        _validate_evaluation_scores(
            task, result, require_metric_completeness=True
        )
        persisted = result.get("scores")
        expected = _recomputed_evaluation_scores(evaluator, result)
        if not isinstance(persisted, Mapping):
            raise ProgramBenchError("calibration evaluation scores are missing")
        for field in ("tests", "trajectories", "overall"):
            try:
                actual_value = float(persisted.get(field, 0.0))
                expected_value = float(expected.get(field, 0.0))
            except (TypeError, ValueError) as exc:
                raise ProgramBenchError("calibration evaluation scores are invalid") from exc
            if abs(actual_value - expected_value) > 1e-9:
                raise ProgramBenchError("calibration evaluation scores are inconsistent")
        actual_components = persisted.get("components")
        expected_components = expected.get("components")
        if not isinstance(actual_components, Mapping) or not isinstance(expected_components, Mapping):
            raise ProgramBenchError("calibration component scores are missing")
        for component in _METRIC_COMPONENTS:
            if abs(
                float(actual_components.get(component, 0.0))
                - float(expected_components.get(component, 0.0))
            ) > 1e-9:
                raise ProgramBenchError("calibration component scores are inconsistent")
        return persisted

    reference_scores: list[Mapping[str, Any]] = []
    for index, subrun in enumerate(reference_runs, start=1):
        result = subrun.get("result") if isinstance(subrun, Mapping) else None
        if (
            not isinstance(result, Mapping)
            or subrun.get("repeat") != index
            or subrun.get("seed") != seed
            or subrun.get("runtime") != adapter_id
        ):
            raise ProgramBenchError("calibration reference run metadata is invalid")
        scores = validated_result(result)
        if any(
            not item.get("passed", False)
            for item in result.get("tests", [])
            if isinstance(item, Mapping)
        ) or any(
            not _required_trajectory_replay_completed(item)
            for item in result.get("trajectories", [])
            if isinstance(item, Mapping)
        ):
            raise ProgramBenchError("calibrated reference contains a failed evaluator check")
        if float(scores.get("overall", 0.0)) < minimum_reference_score:
            raise ProgramBenchError("calibrated reference score is below its threshold")
        reference_scores.append(scores)

    for component in _METRIC_COMPONENTS:
        values = [
            float(scores.get("components", {}).get(component, 0.0))
            for scores in reference_scores
        ]
        if values and max(values) - min(values) > maximum_variance:
            raise ProgramBenchError("calibrated reference component variance exceeds tolerance")
    starter_scores = validated_result(starter["result"])
    reference_mean = sum(float(scores["overall"]) for scores in reference_scores) / len(
        reference_scores
    )
    if reference_mean - float(starter_scores.get("overall", 0.0)) < minimum_score_gap:
        raise ProgramBenchError("calibrated starter is not discriminative")

    if task.engine.casefold() in {"webgame", "godot"}:
        # Re-derive the mimic gap here instead of trusting the stored verdict:
        # the record travels with the package, and a task that ships must have
        # faced this probe rather than merely claimed to.
        probe = (calibration.get("negative_probes") or {}).get(
            _PUBLIC_FRAME_MIMIC_PROBE_ID
        )
        if not isinstance(probe, Mapping):
            raise ProgramBenchError(
                "calibration lacks public design-frame mimic evidence"
            )
        probe_status = str(probe.get("status") or "")
        if probe_status == "not_applicable":
            pass
        elif probe_status == "rejected":
            probe_result = probe.get("result")
            if not isinstance(probe_result, Mapping):
                raise ProgramBenchError(
                    "calibration public design-frame mimic evidence is invalid"
                )
            probe_scores = validated_result(probe_result)
            if reference_mean - float(probe_scores.get("overall", 0.0)) < minimum_score_gap:
                raise ProgramBenchError(
                    "calibrated public design-frame mimic is not discriminative"
                )
        else:
            raise ProgramBenchError(
                "calibrated public design-frame mimic is not discriminative"
            )


def _current_calibration(task: ProgramBenchTask) -> dict[str, Any]:
    _require_indexed_workflow(task)
    manifest_calibration = task.manifest.get("calibration")
    if not isinstance(manifest_calibration, Mapping) or manifest_calibration.get("status") != "calibrated":
        raise ProgramBenchError("a current passing calibration is required before reproduction")
    path = task.package_dir / "calibration.json"
    if not path.is_file():
        raise ProgramBenchError("current calibration evidence is missing")
    calibration = _read_json(path)
    digests = calibration.get("digests")
    adapter = _runtime_adapter(task)
    reference_runtime = _formal_reference_runtime_root(task)
    if _is_indexed_repository_task(task):
        _require_current_public_pack(task)
        _require_approved_evaluator(task)
    evaluator = task.manifest.get("evaluator", {})
    retained_evidence_digest = calibration.get("evidence_sha256")
    expected_evidence_digest = _calibration_record_digest(calibration)
    if _is_indexed_repository_task(task):
        if not isinstance(retained_evidence_digest, str):
            raise ProgramBenchError("indexed calibration outcome digest is missing")
        _validate_calibrated_record_semantics(
            task,
            calibration,
            evaluator,
            adapter_id=adapter.capability.adapter_id,
        )
    raw_settings = evaluator.get("calibration", {})
    raw_settings = raw_settings if isinstance(raw_settings, Mapping) else {}
    current_config = _json_digest(
        {
            "evaluation_backend": _evaluation_backend_identity(),
            "calibration_policy_version": CALIBRATION_POLICY_VERSION,
            "repetitions": int(raw_settings.get("repetitions", 3)),
            "seed": int(raw_settings.get("seed", 0)),
            "minimum_reference_score": float(
                raw_settings.get(
                    "minimum_reference_score",
                    evaluator.get("minimum_ground_truth_score", 0.99),
                )
            ),
            "minimum_score_gap": float(raw_settings.get("minimum_score_gap", 0.20)),
            "maximum_component_variance": float(
                raw_settings.get("maximum_component_variance", 0.05)
            ),
            "weights": evaluator.get("metric_weights") or evaluator.get("weights", {}),
            "mode": calibration.get("mode"),
        }
    )
    current_adapter = _json_digest(
        {
            "adapter_id": adapter.capability.adapter_id,
            "runtime_engine": adapter.capability.runtime_engine,
            "required_tools": list(adapter.capability.required_tools),
        }
    )
    current_evaluator = _json_digest(
        {
            "approved_digest": evaluator.get("approved_digest"),
            "image": evaluator.get("image"),
            "legacy_definition": {
                "tests": evaluator.get("tests", []),
                "trajectories": evaluator.get("trajectories", []),
            },
            "files": _governed_tree_sha256(task.evaluator_dir),
        }
    )
    current_public_pack = _json_digest(
        task.manifest.get("public_pack")
        if isinstance(task.manifest.get("public_pack"), dict)
        else task.manifest.get("inputs", {})
    )
    if (
        calibration.get("status") != "calibrated"
        or calibration.get("calibration_policy_version") != CALIBRATION_POLICY_VERSION
        or calibration.get("calibration_id") != manifest_calibration.get("calibration_id")
        or calibration.get("fingerprint") != manifest_calibration.get("fingerprint")
        or calibration.get("mode") != manifest_calibration.get("mode")
        or retained_evidence_digest != manifest_calibration.get("evidence_sha256")
        or (
            retained_evidence_digest is not None
            and retained_evidence_digest != expected_evidence_digest
        )
        or not isinstance(digests, Mapping)
        or digests.get("source") != _json_digest(task.manifest.get("source", {}))
        or digests.get("reference_files") != _governed_tree_sha256(task.reference_dir)
        or digests.get("reference_runtime_files") != _governed_tree_sha256(reference_runtime)
        or digests.get("starter_files") != _governed_tree_sha256(task.starter_dir)
        or digests.get("public_files") != _governed_tree_sha256(task.package_dir / "public")
        or digests.get("public_pack") != current_public_pack
        or digests.get("evaluator") != current_evaluator
        or digests.get("tracks") != _governed_tree_sha256(task.package_dir / "tracks")
        or digests.get("config") != current_config
        or digests.get("adapter") != current_adapter
    ):
        raise ProgramBenchError("current calibration evidence no longer matches governed inputs")
    public_pack = task.manifest.get("public_pack")
    if isinstance(public_pack, Mapping) and public_pack.get("approval_status") == "approved":
        approved_scan = public_pack.get("leakage_scan")
        current_scan = scan_public_partition(task)
        if not isinstance(approved_scan, Mapping) or approved_scan.get("sha256") != current_scan.get("sha256"):
            raise ProgramBenchError("approved public pack changed after its leakage scan")
    return calibration


def current_calibration(task: ProgramBenchTask) -> dict[str, Any]:
    """Revalidate every governed calibration digest against current on-disk state."""

    return _current_calibration(load_task(task.manifest_path))


_ISOLATION_ACCEPTANCE_SCHEMA = "program-bench.isolation-acceptance.v1"
_LITE_ISOLATION_ACCEPTANCE_SCHEMA = "program-bench.lite-isolation-acceptance.v1"
_CONTAINER_ATTESTATION_SCHEMA = "program-bench.container-attestation.v1"
_ISOLATION_POLICY_FIELDS = (
    "network",
    "user",
    "cpus",
    "memory_mb",
    "pids_limit",
    "timeout_seconds",
    "read_only_root",
    "tmpfs",
    "mounts",
)


def _isolation_policy_payload(policy: Mapping[str, Any]) -> dict[str, Any]:
    return {field: policy.get(field) for field in _ISOLATION_POLICY_FIELDS}


def _lite_private_tree_snapshot(task: ProgramBenchTask) -> dict[str, str]:
    return {
        "task_gt": _governed_tree_sha256(task.reference_dir),
        "evaluator": _governed_tree_sha256(task.evaluator_dir),
        "tracks": _governed_tree_sha256(task.package_dir / "tracks"),
    }


def _parse_evidence_timestamp(value: Any, *, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ProgramBenchError(f"{label} timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ProgramBenchError(f"{label} timestamp is invalid") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ProgramBenchError(f"{label} timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _require_sha256(value: Any, *, label: str) -> str:
    text = str(value or "")
    if not re.fullmatch(r"[a-f0-9]{64}", text):
        raise ProgramBenchError(f"{label} digest is invalid")
    return text


def _validate_container_attestation(
    process: Mapping[str, Any],
    *,
    image: str,
    expected_mounts: Mapping[str, bool],
    expected_networks: Sequence[str] = ("none",),
    expected_command: Sequence[str] | None = None,
    expected_returncode: int = 0,
) -> dict[str, Any]:
    evidence = process.get("container_evidence")
    command = process.get("command")
    if not isinstance(evidence, Mapping) or evidence.get("schema") != _CONTAINER_ATTESTATION_SCHEMA:
        raise ProgramBenchError("formal Docker evidence is missing a container attestation")
    if (
        evidence.get("status") != "verified"
        or evidence.get("cleanup_confirmed") is not True
        or not isinstance(command, list)
        or evidence.get("logical_command_sha256") != _json_digest(command)
    ):
        raise ProgramBenchError("container lifecycle attestation is incomplete")
    container_id = str(evidence.get("container_id") or "")
    pre = evidence.get("pre_start")
    post = evidence.get("post_exit")
    if (
        not re.fullmatch(r"[a-f0-9]{12,64}", container_id)
        or not isinstance(pre, Mapping)
        or not isinstance(post, Mapping)
        or str(pre.get("id") or "") != str(post.get("id") or "")
        or not str(pre.get("id") or "").startswith(container_id)
    ):
        raise ProgramBenchError("container identity evidence is invalid")
    config = pre.get("config") if isinstance(pre.get("config"), Mapping) else {}
    host = pre.get("host_config") if isinstance(pre.get("host_config"), Mapping) else {}
    state_before = pre.get("state") if isinstance(pre.get("state"), Mapping) else {}
    state_after = post.get("state") if isinstance(post.get("state"), Mapping) else {}
    inspected_mounts = pre.get("mounts")
    mount_map = (
        {
            str(item.get("destination")): not bool(item.get("rw"))
            for item in inspected_mounts
            if isinstance(item, Mapping)
        }
        if isinstance(inspected_mounts, list)
        else {}
    )
    security = tuple(str(item) for item in (host.get("security_opt") or ()))
    cap_drop = {str(item).upper() for item in (host.get("cap_drop") or ())}
    tmpfs = host.get("tmpfs") if isinstance(host.get("tmpfs"), Mapping) else {}
    tmp_options = str(tmpfs.get("/tmp") or "")
    tmp_flags = {item.strip() for item in tmp_options.split(",") if item.strip()}
    image_id = str(pre.get("image_id") or "")
    post_image_id = str(post.get("image_id") or "")
    direct_image_id = bool(re.fullmatch(r"sha256:[a-f0-9]{64}", image))
    user = str(config.get("user") or "")
    if expected_command is not None and (
        not isinstance(config.get("cmd"), list)
        or tuple(str(item) for item in config["cmd"])
        != tuple(str(item) for item in expected_command)
    ):
        raise ProgramBenchError("container inspect evidence has an unexpected command")
    if (
        config.get("image") != image
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id)
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", post_image_id)
        or post_image_id != image_id
        or (direct_image_id and image_id != image)
        or host.get("network_mode") not in set(expected_networks)
        or host.get("ipc_mode") != "none"
        or host.get("readonly_rootfs") is not True
        or "ALL" not in cap_drop
        or not any(item.startswith("no-new-privileges") for item in security)
        or set(tmpfs) != {"/tmp"}
        or not {"rw", "noexec", "nosuid"}.issubset(tmp_flags)
        or not any(item.startswith("size=") for item in tmp_flags)
        or not isinstance(host.get("memory"), (int, float))
        or host.get("memory") <= 0
        or not isinstance(host.get("nano_cpus"), (int, float))
        or host.get("nano_cpus") <= 0
        or not isinstance(host.get("pids_limit"), (int, float))
        or host.get("pids_limit") <= 0
        or not user
        or user.split(":", 1)[0] == "0"
        or mount_map != dict(expected_mounts)
        or state_before.get("status") != "created"
        or state_before.get("running") is not False
        or state_after.get("status") not in {"exited", "dead"}
        or state_after.get("running") is not False
        or state_after.get("oom_killed") is not False
        or state_after.get("exit_code") != expected_returncode
    ):
        raise ProgramBenchError("container inspect evidence violates the accepted isolation policy")
    return dict(evidence)


def _validate_reference_build_attestations(
    task: ProgramBenchTask, record: Mapping[str, Any]
) -> None:
    """Require real builder lifecycle proof for every non-static reference build."""

    if record.get("strategy") == "static-copy":
        return
    if record.get("strategy") == "agentic-build":
        agentic = record.get("agentic_build")
        security = record.get("security")
        if (
            record.get("mode") != "lite"
            or record.get("assurance") != "curator_trusted_agentic_build_v1"
            or record.get("image") is not None
            or not isinstance(agentic, Mapping)
            or not isinstance(security, Mapping)
            or security.get("curator_trusted_stage") is not True
            or security.get("host_security_boundary") is not False
            or security.get("network_capable_curation") is not True
            or security.get("evaluation_evidence") is not False
            or security.get("source_mutated") is not False
            or security.get("promoted_runtime_network") != "none"
        ):
            raise ProgramBenchError("agentic reference build assurance is incomplete")
        attempt_id = _safe_id(
            str(agentic.get("attempt_id") or ""), "reference build attempt ID"
        )
        expected_root = (RUN_ROOT / "reference-build" / task.task_id / attempt_id).resolve()
        try:
            job_path = (RUN_ROOT / str(agentic.get("job_path") or "")).resolve()
            terminal_path = (
                RUN_ROOT / str(agentic.get("terminal_log_path") or "")
            ).resolve()
            events_path = (RUN_ROOT / str(agentic.get("events_path") or "")).resolve()
        except OSError as exc:
            raise ProgramBenchError(
                "agentic reference build evidence paths are invalid"
            ) from exc
        if (
            job_path != expected_root / "job.json"
            or terminal_path != expected_root / "terminal.log"
            or events_path != expected_root / "events.jsonl"
            or any(
                path.is_symlink() or not path.is_file()
                for path in (job_path, terminal_path, events_path)
            )
        ):
            raise ProgramBenchError("agentic reference build evidence is missing")
        job = _read_json(job_path)
        if (
            job.get("task_id") != task.task_id
            or job.get("attempt_id") != attempt_id
            or job.get("status") not in {"validated", "promoting", "completed"}
            or job.get("source_sha256") != record.get("source_sha256")
            or job.get("output_sha256") != record.get("output_sha256")
            or job.get("harness") != agentic.get("harness")
            or job.get("model") != agentic.get("model")
            or job.get("executable_sha256") != agentic.get("executable_sha256")
            or int(job.get("round") or 0) != int(agentic.get("rounds") or 0)
            or _sha256_file(terminal_path) != agentic.get("terminal_sha256")
            or _sha256_file(events_path) != agentic.get("events_sha256")
        ):
            raise ProgramBenchError("agentic reference build evidence no longer matches")
        return
    plan = _reference_build_plan(task)
    if plan is None or plan.strategy != record.get("strategy"):
        raise ProgramBenchError(
            "reference build strategy no longer matches the current runtime plan"
        )
    if record.get("strategy") == "godot-web-export":
        godot = record.get("godot")
        security = record.get("security")
        if (
            record.get("mode") != "lite"
            or record.get("assurance") != "curator_host_lite"
            or record.get("profile_id") is not None
            or record.get("image") is not None
            or record.get("resolver_process") is not None
            or record.get("build_process") is not None
            or not isinstance(godot, Mapping)
            or not re.match(r"^4\.7\.1\.stable(?:\.|$)", str(godot.get("version") or ""))
            or godot.get("exporter") != "gamegym.GodotWebExporter"
            or godot.get("scene") is not None
            or godot.get("seed") is not None
            or godot.get("web_threads") is not False
            or not isinstance(security, Mapping)
            or security.get("curator_trusted_stage") is not True
            or security.get("repository_source_copied") is not True
            or security.get("source_mutated") is not False
            or security.get("host_security_boundary") is not False
            or security.get("dependency_resolution_network") != "none"
            or security.get("build_network_request") != "none"
            or security.get("environment") != "gamegym-disposable-copy"
            or security.get("renderer") != "gl_compatibility"
            or security.get("replay_bridge") != "injected"
            or security.get("physics_ticks_per_second") != 60
            or security.get("promoted_runtime_network") != "none"
        ):
            raise ProgramBenchError("Godot Web reference build assurance is incomplete")
        return
    if record.get("assurance") == "curator_host_lite":
        resolver = record.get("resolver_process")
        build = record.get("build_process")
        security = record.get("security")
        if (
            record.get("mode") != "lite"
            or record.get("profile_id") is not None
            or record.get("image") is not None
            or not isinstance(resolver, Mapping)
            or not isinstance(build, Mapping)
            or not isinstance(security, Mapping)
            or security.get("curator_trusted_stage") is not True
            or security.get("host_security_boundary") is not False
            or security.get("dependency_scripts") != "disabled"
            or security.get("build_network_request") != "offline"
        ):
            raise ProgramBenchError("Lite reference build assurance is incomplete")
        for label, process, suffix in (
            ("dependency resolver", resolver, ("ci", "--ignore-scripts")),
            ("reference build", build, ("run", "build")),
        ):
            command = process.get("command")
            if (
                not isinstance(command, list)
                or tuple(str(item) for item in command[-2:]) != suffix
                or process.get("returncode") != 0
                or process.get("timed_out") is not False
                or process.get("container_evidence") is not None
            ):
                raise ProgramBenchError(f"Lite {label} evidence is invalid")
        return
    image = str(record.get("image") or "")
    if not IMMUTABLE_IMAGE.fullmatch(image):
        raise ProgramBenchError("reference build image must use an immutable digest")
    resolver = record.get("resolver_process")
    build = record.get("build_process")
    if not isinstance(resolver, Mapping) or not isinstance(build, Mapping):
        raise ProgramBenchError("reference build is missing container lifecycle evidence")
    resolver_evidence = _validate_container_attestation(
        resolver,
        image=image,
        expected_mounts={"/workspace": False},
        expected_networks=("bridge", "default"),
        expected_command=plan.dependency_argv,
    )
    build_evidence = _validate_container_attestation(
        build,
        image=image,
        expected_mounts={"/workspace": False},
        expected_command=plan.build_argv,
    )
    _assert_unique_container_attestations((resolver_evidence, build_evidence))
    resolver_image = resolver_evidence["pre_start"]["image_id"]
    build_image = build_evidence["pre_start"]["image_id"]
    resolver_platform = resolver_evidence["pre_start"].get("platform")
    build_platform = build_evidence["pre_start"].get("platform")
    if resolver_image != build_image or resolver_platform != build_platform:
        raise ProgramBenchError("reference build phases used different image identities")


def _paired_evaluation_entries(
    task: ProgramBenchTask,
    evaluation: Mapping[str, Any],
    group: str,
) -> tuple[tuple[Mapping[str, Any], Mapping[str, Any]], ...]:
    definitions = task.tests if group == "tests" else task.trajectories
    raw_entries = evaluation.get(group)
    if not isinstance(raw_entries, list) or any(
        not isinstance(entry, Mapping) for entry in raw_entries
    ):
        raise ProgramBenchError(f"candidate {group} must be an array of result objects")
    entries = tuple(raw_entries)
    expected_ids = tuple(str(definition.get("id") or "") for definition in definitions)
    actual_ids = tuple(str(entry.get("id") or "") for entry in entries)
    if (
        actual_ids != expected_ids
        or len(actual_ids) != len(set(actual_ids))
        or len(expected_ids) != len(set(expected_ids))
    ):
        raise ProgramBenchError(
            f"candidate {group} IDs, count, and order do not match the current manifest"
        )
    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for definition, entry in zip(definitions, entries, strict=True):
        identifier = str(definition.get("id") or "")
        expected_name = str(definition.get("name") or identifier)
        if str(entry.get("name") or identifier) != expected_name:
            raise ProgramBenchError(
                f"candidate {group} entry {identifier} does not match its manifest name"
            )
        try:
            expected_weight = _weight(
                definition.get("weight", 1.0), f"{identifier} manifest weight"
            )
            actual_weight = _weight(
                entry.get("weight"), f"{identifier} candidate weight"
            )
        except ValueError as exc:
            raise ProgramBenchError(str(exc)) from exc
        if (
            not math.isfinite(expected_weight)
            or not math.isfinite(actual_weight)
            or actual_weight != expected_weight
        ):
            raise ProgramBenchError(
                f"candidate {group} entry {identifier} weight does not match the current manifest"
            )
        if not isinstance(entry.get("process"), Mapping):
            raise ProgramBenchError(
                f"candidate {group} entry {identifier} is missing its evaluator process"
            )
        pairs.append((definition, entry))
    return tuple(pairs)


def _evaluator_container_command(
    definition: Mapping[str, Any], *, trajectory: bool
) -> tuple[str, ...]:
    identifier = str(definition.get("id") or "evaluator")
    field = "replay_command" if trajectory else "command"
    try:
        command = _command(definition.get(field), f"{identifier}.{field}")
    except ValueError as exc:
        raise ProgramBenchError(str(exc)) from exc
    return _format_command(
        command,
        {
            "project": "/project",
            "candidate": "/project",
            "reference": "/reference",
            "evaluator": "/evaluator",
            "artifacts": "/artifacts",
            "result": "/artifacts/result.json",
            "track": "/track/track.json" if trajectory else "",
        },
    )


def _assert_unique_container_attestations(
    attestations: Sequence[Mapping[str, Any]],
) -> None:
    identities = [str(item.get("container_id") or "") for item in attestations]
    if len(identities) != len(set(identities)):
        raise ProgramBenchError("formal Docker evidence reused container attestation identity")


def _validate_evaluator_attestations(
    task: ProgramBenchTask,
    evaluation: Mapping[str, Any],
    *,
    image: str,
) -> tuple[dict[str, Any], ...]:
    validated: list[dict[str, Any]] = []
    for group, trajectory in (("tests", False), ("trajectories", True)):
        for definition, entry in _paired_evaluation_entries(task, evaluation, group):
            process = entry["process"]
            returncode = process.get("returncode")
            if (
                isinstance(returncode, bool)
                or not isinstance(returncode, int)
                or process.get("timed_out") is not False
            ):
                raise ProgramBenchError(
                    f"candidate {group} entry {entry.get('id')} has invalid process completion evidence"
                )
            expected_mounts = {
                "/project": True,
                "/reference": True,
                "/evaluator": True,
                "/artifacts": False,
            }
            if trajectory:
                expected_mounts["/track/track.json"] = True
            validated.append(
                _validate_container_attestation(
                    process,
                    image=image,
                    expected_mounts=expected_mounts,
                    expected_command=_evaluator_container_command(
                        definition, trajectory=trajectory
                    ),
                    expected_returncode=returncode,
                )
            )
    if not validated:
        raise ProgramBenchError("formal Docker evidence contains no evaluator process")
    _assert_unique_container_attestations(validated)
    return tuple(validated)


def _finite_score(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise ProgramBenchError(f"{label} must be a finite score between 0 and 1")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ProgramBenchError(
            f"{label} must be a finite score between 0 and 1"
        ) from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ProgramBenchError(f"{label} must be a finite score between 0 and 1")
    return score


def _validate_evaluation_scores(
    task: ProgramBenchTask,
    evaluation: Mapping[str, Any],
    *,
    require_metric_completeness: bool,
) -> None:
    evaluator = task.manifest.get("evaluator")
    if not isinstance(evaluator, Mapping):
        raise ProgramBenchError("current evaluator configuration is missing")
    for group in ("tests", "trajectories"):
        for _definition, entry in _paired_evaluation_entries(task, evaluation, group):
            score = _finite_score(
                entry.get("score"), label=f"candidate {group} {entry.get('id')} score"
            )
            process = entry["process"]
            process_succeeded = (
                process.get("returncode") == 0 and process.get("timed_out") is False
            )
            if group == "tests":
                if entry.get("passed") is not process_succeeded or score != (
                    1.0 if process_succeeded else 0.0
                ):
                    raise ProgramBenchError(
                        f"candidate test {entry.get('id')} result conflicts with its process"
                    )
            elif not process_succeeded and score != 0.0:
                raise ProgramBenchError(
                    f"candidate trajectory {entry.get('id')} score conflicts with its process"
                )
            components = entry.get("components", {})
            if not isinstance(components, Mapping) or any(
                component not in _METRIC_COMPONENTS for component in components
            ):
                raise ProgramBenchError(
                    f"candidate {group} {entry.get('id')} components are invalid"
                )
            for component, component_score in components.items():
                _finite_score(
                    component_score,
                    label=(
                        f"candidate {group} {entry.get('id')} {component} component"
                    ),
                )

    scores = evaluation.get("scores")
    if not isinstance(scores, Mapping):
        raise ProgramBenchError("candidate evaluation scores are missing")
    expected = _recomputed_evaluation_scores(evaluator, evaluation)
    for field in ("tests", "trajectories", "overall"):
        actual_value = _finite_score(
            scores.get(field), label=f"candidate evaluation {field} score"
        )
        expected_value = _finite_score(
            expected.get(field), label=f"recomputed candidate {field} score"
        )
        if abs(actual_value - expected_value) > 1e-9:
            raise ProgramBenchError("candidate evaluation scores are inconsistent")
    actual_components = scores.get("components")
    expected_components = expected.get("components")
    if not isinstance(actual_components, Mapping) or not isinstance(
        expected_components, Mapping
    ):
        raise ProgramBenchError("candidate evaluation component scores are missing")
    if set(actual_components) != set(_METRIC_COMPONENTS):
        raise ProgramBenchError("candidate evaluation component scores are incomplete")
    for component in _METRIC_COMPONENTS:
        actual_value = _finite_score(
            actual_components.get(component),
            label=f"candidate evaluation {component} component",
        )
        expected_value = _finite_score(
            expected_components.get(component),
            label=f"recomputed candidate {component} component",
        )
        if abs(actual_value - expected_value) > 1e-9:
            raise ProgramBenchError("candidate evaluation component scores are inconsistent")
    actual_available = scores.get("available_components")
    expected_available = expected.get("available_components")
    if actual_available != expected_available:
        raise ProgramBenchError("candidate evaluation available components are inconsistent")
    if require_metric_completeness:
        _require_positive_metric_completeness(evaluator, evaluation)


def _approved_playwright_trajectories(
    task: ProgramBenchTask,
) -> tuple[Mapping[str, Any], ...]:
    approved: list[Mapping[str, Any]] = []
    for definition in task.trajectories:
        evidence = definition.get("evidence")
        command = definition.get("replay_command")
        if (
            isinstance(evidence, Mapping)
            and bool(evidence.get("session_id"))
            and evidence.get("trajectory_quality_policy")
            == WEBGAME_TRAJECTORY_QUALITY_POLICY
            and isinstance(command, list)
            and (
                "bench_builder.webgame_evaluator" in command
                or "bench_builder.godot_evaluator" in command
            )
            and "--require-dynamic-evidence" in command
            and all(
                re.fullmatch(r"[a-f0-9]{64}", str(evidence.get(field) or ""))
                for field in (
                    "trajectory_sha256",
                    "reference_screenshot_sha256",
                    "session_metadata_sha256",
                    "judge_trajectory_sha256",
                    "video_sha256",
                )
            )
        ):
            approved.append(definition)
    return tuple(approved)


def _validate_indexed_webgame_candidate_artifacts(
    task: ProgramBenchTask,
    evaluation: Mapping[str, Any],
    *,
    evaluation_root: Path | None,
) -> None:
    if not _is_indexed_repository_task(task) or task.engine.casefold() not in {"webgame", "godot"}:
        return
    approved = _approved_playwright_trajectories(task)
    if not approved:
        raise ProgramBenchError(
            "indexed WebGame formal evaluation requires an evaluator-approved Playwright take"
        )
    if evaluation_root is None:
        raise ProgramBenchError(
            "indexed WebGame formal evaluation requires retained candidate trajectory artifacts"
        )
    entries = {
        str(entry.get("id") or ""): entry
        for entry in evaluation.get("trajectories", [])
        if isinstance(entry, Mapping)
    }
    for definition in approved:
        identifier = str(definition.get("id") or "")
        definition_evidence = definition.get("evidence")
        if not isinstance(definition_evidence, Mapping):
            raise ProgramBenchError(
                f"approved Playwright take {identifier} evidence is missing"
            )
        try:
            track_path = _inside(task.package_dir, str(definition.get("path") or ""))
            frame_path = _inside(
                task.package_dir,
                str(definition_evidence.get("reference_screenshot") or ""),
            )
        except ValueError as exc:
            raise ProgramBenchError(
                f"approved Playwright take {identifier} has unsafe retained evidence"
            ) from exc
        if (
            track_path.is_symlink()
            or frame_path.is_symlink()
            or not track_path.is_file()
            or not frame_path.is_file()
            or _sha256_file(track_path)
            != definition_evidence.get("trajectory_sha256")
            or _sha256_file(frame_path)
            != definition_evidence.get("reference_screenshot_sha256")
        ):
            raise ProgramBenchError(
                f"approved Playwright take {identifier} retained evidence drifted"
            )
        entry = entries.get(identifier)
        artifacts = entry.get("artifacts") if isinstance(entry, Mapping) else None
        digests = entry.get("artifact_digests") if isinstance(entry, Mapping) else None
        if not isinstance(artifacts, Mapping) or not isinstance(digests, Mapping):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} is missing judge-compatible artifacts"
            )
        artifact_root = evaluation_root / "trajectories" / identifier
        validated_paths: dict[str, Path] = {}
        for name in ("video", "judge_trajectory", "session_metadata"):
            relative = artifacts.get(name)
            if not isinstance(relative, str) or not relative:
                raise ProgramBenchError(
                    f"candidate trajectory {identifier} is missing {name} artifact"
                )
            try:
                artifact_path = _inside(artifact_root, relative)
            except ValueError as exc:
                raise ProgramBenchError(
                    f"candidate trajectory {identifier} has an unsafe {name} artifact"
                ) from exc
            lexical = artifact_root / relative
            if (
                lexical.is_symlink()
                or not artifact_path.is_file()
                or (name != "judge_trajectory" and artifact_path.stat().st_size < 1)
                or digests.get(relative) != _sha256_file(artifact_path)
            ):
                raise ProgramBenchError(
                    f"candidate trajectory {identifier} {name} artifact or digest is invalid"
                )
            validated_paths[name] = artifact_path
        if entry.get("backend") == "gamegym":
            from bench_builder.evaluation.optional_backend import require_backend
            require_backend().load_browser_session(artifact_root)
            continue
        quality_gate = entry.get("quality_gate") if isinstance(entry, Mapping) else None
        components = entry.get("components") if isinstance(entry, Mapping) else None
        if (
            not isinstance(quality_gate, Mapping)
            or quality_gate.get("schema") != WEBGAME_TEMPORAL_GATE_SCHEMA
            or quality_gate.get("required") is not True
            or not isinstance(quality_gate.get("dynamic_evidence_passed"), bool)
            or not isinstance(components, Mapping)
        ):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} is missing temporal motion evidence"
            )
        expected_motion = (
            1.0 if quality_gate["dynamic_evidence_passed"] else 0.0
        )
        try:
            motion_component = float(components.get("motion"))
            trajectory_component = float(components.get("trajectory"))
        except (TypeError, ValueError) as exc:
            raise ProgramBenchError(
                f"candidate trajectory {identifier} temporal scores are invalid"
            ) from exc
        if motion_component != expected_motion or trajectory_component != expected_motion:
            raise ProgramBenchError(
                f"candidate trajectory {identifier} temporal scores conflict with its gate"
            )
        checkpoints = artifacts.get("temporal_checkpoints")
        if not isinstance(checkpoints, Mapping):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} is missing temporal checkpoint artifacts"
            )
        for label in ("early", "middle", "late"):
            relative = checkpoints.get(label)
            if not isinstance(relative, str) or not relative:
                raise ProgramBenchError(
                    f"candidate trajectory {identifier} is missing its {label} checkpoint"
                )
            try:
                checkpoint_path = _inside(artifact_root, relative)
            except ValueError as exc:
                raise ProgramBenchError(
                    f"candidate trajectory {identifier} has an unsafe {label} checkpoint"
                ) from exc
            if (
                (artifact_root / relative).is_symlink()
                or not checkpoint_path.is_file()
                or checkpoint_path.stat().st_size < 1
                or digests.get(relative) != _sha256_file(checkpoint_path)
            ):
                raise ProgramBenchError(
                    f"candidate trajectory {identifier} {label} checkpoint or digest is invalid"
                )
        try:
            metadata = _read_json(validated_paths["session_metadata"])
        except ProgramBenchError as exc:
            raise ProgramBenchError(
                f"candidate trajectory {identifier} session metadata is invalid"
            ) from exc
        if (
            metadata.get("schema") != "gamegym.browser.session.v1"
            or metadata.get("status") != "complete"
        ):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} is not a completed judge-compatible session"
            )


def _candidate_evaluation_root(
    result: Mapping[str, Any], run_dir: Path | None
) -> Path | None:
    if run_dir is not None:
        return run_dir.resolve() / "candidate_evaluation"
    candidate = result.get("candidate")
    project = candidate.get("project") if isinstance(candidate, Mapping) else None
    if isinstance(project, str) and project:
        candidate_path = Path(project).resolve()
        if candidate_path.name == "candidate":
            return candidate_path.parent / "candidate_evaluation"
    return None


def _validate_retained_trajectory_results(
    task: ProgramBenchTask,
    evaluation: Mapping[str, Any],
    evaluation_root: Path,
) -> None:
    entries = evaluation.get("trajectories")
    if not isinstance(entries, list):
        raise ProgramBenchError("candidate trajectories are missing")
    for definition, entry in zip(task.trajectories, entries, strict=True):
        identifier = str(definition.get("id") or "")
        result_path = evaluation_root / "trajectories" / identifier / "result.json"
        process = entry.get("process") if isinstance(entry, Mapping) else None
        if not isinstance(process, Mapping):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} process is missing"
            )
        payload: Mapping[str, Any] | None = None
        if result_path.is_file() and not result_path.is_symlink():
            payload = _read_json(result_path)
        elif isinstance(process.get("stdout"), str) and process["stdout"].strip():
            try:
                parsed = json.loads(process["stdout"])
            except json.JSONDecodeError:
                parsed = None
            payload = parsed if isinstance(parsed, Mapping) else None
        if payload is None:
            raise ProgramBenchError(
                f"candidate trajectory {identifier} retained evaluator result is missing"
            )
        try:
            raw_score = float(payload.get("score", 0.0))
        except (TypeError, ValueError) as exc:
            raise ProgramBenchError(
                f"candidate trajectory {identifier} evaluator score is invalid"
            ) from exc
        if not math.isfinite(raw_score):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} evaluator score is invalid"
            )
        expected_score = min(1.0, max(0.0, raw_score))
        if process.get("returncode") != 0 or process.get("timed_out") is not False:
            expected_score = 0.0
        if (
            float(entry.get("score")) != expected_score
            or entry.get("metrics") != payload.get("metrics", {})
            or entry.get("components") != payload.get("components", {})
            or entry.get("quality_gate") != payload.get("quality_gate", {})
            or entry.get("artifacts")
            != (
                dict(payload["artifacts"])
                if isinstance(payload.get("artifacts"), Mapping)
                else {}
            )
        ):
            raise ProgramBenchError(
                f"candidate trajectory {identifier} conflicts with its retained evaluator result"
            )


def validate_candidate_evaluation(
    task: ProgramBenchTask,
    result: Mapping[str, Any],
    *,
    run_dir: Path | None = None,
) -> tuple[dict[str, Any], ...]:
    """Bind one formal candidate result to current evaluator semantics and bytes."""

    candidate = result.get("candidate")
    if not isinstance(candidate, Mapping):
        raise ProgramBenchError("formal run is missing its candidate evaluation")
    artifacts = result.get("artifacts")
    if (
        not isinstance(artifacts, Mapping)
        or artifacts.get("candidate_evaluation")
        != "candidate_evaluation/evaluation.json"
    ):
        raise ProgramBenchError(
            "formal run does not bind the retained candidate evaluation path"
        )
    strict = _is_indexed_repository_task(task)
    _validate_evaluation_scores(
        task, candidate, require_metric_completeness=strict
    )
    run_scores = result.get("scores")
    candidate_scores = candidate.get("scores")
    if not isinstance(run_scores, Mapping) or not isinstance(candidate_scores, Mapping):
        raise ProgramBenchError("formal run score evidence is missing")
    run_overall = _finite_score(run_scores.get("overall"), label="formal run overall score")
    candidate_overall = _finite_score(
        candidate_scores.get("overall"), label="candidate overall score"
    )
    if abs(run_overall - candidate_overall) > 1e-9:
        raise ProgramBenchError("formal run score does not match candidate overall score")
    run_components = run_scores.get("components")
    candidate_components = candidate_scores.get("components")
    if not isinstance(run_components, Mapping) or not isinstance(
        candidate_components, Mapping
    ) or any(
        component not in run_components
        or _finite_score(
            run_components[component], label=f"formal run {component} component"
        )
        != _finite_score(
            candidate_components[component], label=f"candidate {component} component"
        )
        for component in _METRIC_COMPONENTS
    ):
        raise ProgramBenchError("formal run component scores do not match the candidate")

    evaluation_root = _candidate_evaluation_root(result, run_dir)
    if evaluation_root is not None:
        evaluation_path = evaluation_root / "evaluation.json"
        if evaluation_path.is_symlink() or not evaluation_path.is_file():
            raise ProgramBenchError("retained candidate evaluation is missing or linked")
        retained = _read_json(evaluation_path)
        if retained != dict(candidate) or _json_digest(retained) != _json_digest(candidate):
            raise ProgramBenchError(
                "retained candidate evaluation does not match the embedded candidate result"
            )
        if strict:
            _validate_retained_trajectory_results(task, candidate, evaluation_root)
    elif strict:
        raise ProgramBenchError("retained candidate evaluation path cannot be resolved")
    _validate_indexed_webgame_candidate_artifacts(
        task, candidate, evaluation_root=evaluation_root
    )
    evaluator_image = str(task.manifest.get("evaluator", {}).get("image") or "")
    if result.get("mode") == "lite":
        return ()
    return _validate_evaluator_attestations(task, candidate, image=evaluator_image)


def _validate_calibration_attestations(
    task: ProgramBenchTask,
    calibration: Mapping[str, Any],
    *,
    evaluator_image: str,
) -> tuple[dict[str, Any], ...]:
    if calibration.get("mode") != "docker":
        raise ProgramBenchError("formal Docker evidence requires Docker calibration")
    evaluations: list[Mapping[str, Any]] = []
    reference_runs = calibration.get("reference_runs")
    if isinstance(reference_runs, list):
        for item in reference_runs:
            result = item.get("result") if isinstance(item, Mapping) else None
            if isinstance(result, Mapping):
                evaluations.append(result)
    starter = calibration.get("starter_run")
    starter_result = starter.get("result") if isinstance(starter, Mapping) else None
    if isinstance(starter_result, Mapping):
        evaluations.append(starter_result)
    if not evaluations:
        raise ProgramBenchError("Docker calibration has no retained evaluator evidence")
    validated = tuple(
        evidence
        for evaluation in evaluations
        for evidence in _validate_evaluator_attestations(
            task, evaluation, image=evaluator_image
        )
    )
    _assert_unique_container_attestations(validated)
    return validated


def _accepted_container_evidence(
    task: ProgramBenchTask,
    *,
    profile: AgentProfile,
    calibration: Mapping[str, Any],
    policy: Mapping[str, Any],
    agent_process: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    del policy
    agent_attestation = _validate_container_attestation(
        agent_process,
        image=profile.image,
        expected_mounts={
            "/workspace": False,
            "/inputs": True,
            "/task/prompt.md": True,
        },
        expected_command=_format_command(
            profile.argv,
            {
                "workspace": "/workspace",
                "inputs": "/inputs",
                "prompt": "/task/prompt.md",
            },
        ),
    )
    evaluator_image = str(calibration.get("evaluator_image") or "")
    if not evaluator_image:
        raise ProgramBenchError("calibration is missing its evaluator image identity")
    candidate_attestations = _validate_evaluator_attestations(
        task, candidate_result, image=evaluator_image
    )
    calibration_attestations = _validate_calibration_attestations(
        task, calibration, evaluator_image=evaluator_image
    )
    _assert_unique_container_attestations(
        (agent_attestation, *candidate_attestations, *calibration_attestations)
    )
    return agent_attestation, candidate_attestations, calibration_attestations


def _docker_acceptance_evidence(
    task: ProgramBenchTask,
    *,
    profile: AgentProfile,
    calibration: Mapping[str, Any],
    policy: Mapping[str, Any],
    agent_process: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    evaluator_image = str(task.manifest.get("evaluator", {}).get("image") or "")
    validate_candidate_evaluation(
        task,
        {
            "candidate": candidate_result,
            "scores": candidate_result.get("scores", {}),
            "artifacts": {
                "candidate_evaluation": "candidate_evaluation/evaluation.json"
            },
        },
        run_dir=run_dir,
    )
    evaluation_path = run_dir / "candidate_evaluation" / "evaluation.json"
    if not evaluation_path.is_file() or evaluation_path.is_symlink():
        raise ProgramBenchError("retained candidate evaluation is missing or linked")
    calibration_with_image = dict(calibration)
    calibration_with_image["evaluator_image"] = evaluator_image
    agent_attestation, candidate_attestations, calibration_attestations = (
        _accepted_container_evidence(
            task,
            profile=profile,
            calibration=calibration_with_image,
            policy=policy,
            agent_process=agent_process,
            candidate_result=candidate_result,
        )
    )
    return {
        "schema": _ISOLATION_ACCEPTANCE_SCHEMA,
        "status": "verified",
        "mode": "docker",
        "calibration_id": str(calibration.get("calibration_id") or ""),
        "calibration_evidence_sha256": str(calibration.get("evidence_sha256") or ""),
        "agent_image": profile.image,
        "evaluator_image": evaluator_image,
        "policy_sha256": _json_digest(_isolation_policy_payload(policy)),
        "agent_process_sha256": _json_digest(agent_process),
        "candidate_evaluation_sha256": _json_digest(candidate_result),
        "candidate_evaluation_file_sha256": _sha256_file(evaluation_path),
        "agent_container_sha256": _json_digest(agent_attestation),
        "candidate_containers_sha256": _json_digest(candidate_attestations),
        "calibration_containers_sha256": _json_digest(calibration_attestations),
    }


def _validate_macos_shell_attestation(
    attestation: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    candidate: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Validate native Seatbelt evidence without relying on Windows ACL fields."""

    policy = attestation.get("policy")
    codex = attestation.get("codex")
    bindings = attestation.get("bindings")
    workspace = attestation.get("workspace")
    vault = attestation.get("vault")
    canary = attestation.get("canary")
    process = attestation.get("process")
    goal = attestation.get("goal")
    browser = attestation.get("browser")
    events_path = run_dir / "agent" / "codex-events.jsonl"
    goal_mode = expected.get("goal_mode") is True
    process_completed = (
        process.get("returncode") == 0 and process.get("timed_out") is False
    ) if isinstance(process, Mapping) else False
    retained_goal_timeout = (
        goal_mode
        and isinstance(process, Mapping)
        and process.get("returncode") == 124
        and process.get("timed_out") is True
        and process.get("goal_satisfied") is False
    )
    if (
        attestation.get("schema") != "program-bench.lite-agent-attestation.v2"
        or attestation.get("assurance") != "macos_seatbelt_codex_v1"
        or attestation.get("status") != "verified"
        or attestation.get("sandbox_backend") != "seatbelt"
        or not all(isinstance(value, Mapping) for value in (policy, codex, bindings, workspace, vault, canary, process))
        or policy.get("approval_policy") != "never"
        or policy.get("network") != "disabled"
        or bool(policy.get("ephemeral")) == goal_mode
        or bool(policy.get("goal_mode")) != goal_mode
        or any(policy.get(field) is not False for field in ("web_search", "apps", "mcp", "hooks"))
        or policy.get("ignore_user_config") is not True
        or policy.get("ignore_rules") is not True
        or policy.get("shell_tool") is not True
        or vault.get("backend") != "seatbelt-deny-rules"
        or vault.get("read_denied") is not True
        or vault.get("write_denied") is not True
        or vault.get("unchanged") is not True
        or vault.get("content_before_sha256") != vault.get("content_after_sha256")
        or canary.get("verified") is not True
        or canary.get("backend") != "seatbelt"
        or any(
            canary.get(field) is not True
            for field in (
                "workspace_write",
                "outside_write_denied",
                "symlink_escape_denied",
                "network_denied",
            )
        )
        or not all(canary.get("hidden_reads_denied") or ())
        or not all(canary.get("hidden_writes_denied") or ())
        or not (process_completed or retained_goal_timeout)
        or workspace.get("toolchain_sha256") != expected.get("toolchain_sha256")
        or workspace.get("tools_sha256") != expected.get("tools_sha256")
        or workspace.get("node_version") != expected.get("node_version")
        or workspace.get("chromium_revision") != expected.get("chromium_revision")
        or workspace.get("godot_version") != expected.get("godot_version")
        or workspace.get("public_relative") != _SHELL_PUBLIC_RELATIVE
        or workspace.get("toolchain_relative") != _SHELL_TOOLCHAIN_RELATIVE
        or tuple(workspace.get("digest_exclusions") or ()) != _SHELL_DIGEST_EXCLUSIONS
        or bindings.get("prompt_sha256") != expected.get("prompt_sha256")
        or bindings.get("public_tree_sha256") != expected.get("public_capsule_sha256")
        or bindings.get("public_unchanged") is not True
        or bindings.get("public_tree_after_sha256") != bindings.get("public_tree_sha256")
        or bindings.get("candidate_initial_tree_sha256") != expected.get("candidate_initial_tree_sha256")
        or bindings.get("candidate_final_tree_sha256") != _governed_tree_sha256(candidate, exclude=_SHELL_DIGEST_EXCLUSIONS)
        or not isinstance(bindings.get("events_count"), int)
        or events_path.is_symlink()
        or not events_path.is_file()
        or bindings.get("events_sha256") != _sha256_file(events_path)
        or (goal_mode and not isinstance(goal, Mapping))
        or (goal_mode and process_completed and goal.get("satisfied") is not True)
        or (
            expected.get("browser_broker") is True
            and (
                not isinstance(browser, Mapping)
                or browser.get("schema") != "program-bench.chromium-broker.v1"
                or browser.get("status") != "verified"
                or browser.get("backend") != "host-playwright-loopback"
                or browser.get("network") != "exact-loopback-origin-only"
                or isinstance(browser.get("request_count"), bool)
                or not isinstance(browser.get("request_count"), int)
                or browser.get("request_count", -1) < 0
                or isinstance(browser.get("successful_screenshots"), bool)
                or not isinstance(browser.get("successful_screenshots"), int)
                or browser.get("successful_screenshots", -1) < 0
                or browser.get("request_count", -1) < browser.get(
                    "successful_screenshots", 0
                )
            )
        )
    ):
        raise ProgramBenchError("macOS Seatbelt shell isolation attestation is invalid")
    for label, value in (
        ("Codex binary", codex.get("binary_sha256")),
        ("Seatbelt profile", policy.get("profile_sha256")),
        ("shell transcript", bindings.get("transcript_sha256")),
        ("shell events", bindings.get("events_sha256")),
        ("shell toolchain", workspace.get("toolchain_sha256")),
        ("shell harness scripts", workspace.get("tools_sha256")),
        ("private tree before", vault.get("content_before_sha256")),
        ("private tree after", vault.get("content_after_sha256")),
        ("shell argv", process.get("argv_sha256")),
    ):
        _require_sha256(value, label=label)
    return dict(attestation)


def _validate_windows_shell_attestation(
    attestation: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    candidate: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Validate the shell backend's exact-root evidence.

    The evidence binds the exact-root vault and canary checks, workspace
    toolchain, positive Node and browser capability probes, retained transcript,
    and unchanged public capsule.
    """

    if attestation.get("schema") == "program-bench.lite-agent-attestation.v2":
        return _validate_macos_shell_attestation(
            attestation, expected=expected, candidate=candidate, run_dir=run_dir
        )
    policy = attestation.get("policy")
    codex = attestation.get("codex")
    bindings = attestation.get("bindings")
    workspace = attestation.get("workspace")
    vault = attestation.get("vault")
    canary = attestation.get("canary")
    process = attestation.get("process")
    goal = attestation.get("goal")
    events_path = run_dir / "agent" / "codex-events.jsonl"
    goal_mode = expected.get("goal_mode") is True
    process_completed = (
        process.get("returncode") == 0 and process.get("timed_out") is False
    ) if isinstance(process, Mapping) else False
    retained_goal_timeout = (
        goal_mode
        and isinstance(process, Mapping)
        and process.get("returncode") == 124
        and process.get("timed_out") is True
        and process.get("goal_satisfied") is False
    )
    if (
        attestation.get("schema") != _SHELL_AGENT_ATTESTATION_SCHEMA
        or attestation.get("assurance") != _SHELL_AGENT_BACKEND
        or attestation.get("status") != "verified"
        or not isinstance(codex, Mapping)
        or not isinstance(policy, Mapping)
        or not isinstance(bindings, Mapping)
        or not isinstance(workspace, Mapping)
        or not isinstance(vault, Mapping)
        or not isinstance(canary, Mapping)
        or not isinstance(process, Mapping)
        or (goal_mode and not isinstance(goal, Mapping))
        or not isinstance(codex.get("version"), str)
        or not isinstance(codex.get("release_id"), str)
        or policy.get("approval_policy") != "never"
        or policy.get("network") != "disabled"
        or bool(policy.get("ephemeral")) == goal_mode
        or bool(policy.get("goal_mode")) != goal_mode
        or bool(policy.get("goals_feature")) != goal_mode
        or policy.get("ignore_user_config") is not True
        or policy.get("ignore_rules") is not True
        or any(
            policy.get(field) is not False
            for field in ("web_search", "apps", "mcp", "hooks")
        )
        or policy.get("shell_tool") is not True
        or policy.get("environment") != "workspace_toolchain_allowlist"
        or vault.get("read_denied") is not True
        or vault.get("write_denied") is not True
        or vault.get("unchanged") is not True
        or vault.get("restored") is not True
        or vault.get("content_before_sha256") != vault.get("content_after_sha256")
        or any(
            canary.get(field) is not True
            for field in (
                "candidate_read",
                "candidate_write",
                "parent_read_denied",
                "parent_write_denied",
                "external_read_denied",
                "external_write_denied",
                "private_reads_denied",
                "private_writes_denied",
                "network_denied",
                "node_exec",
                "browser_exec",
                "webgl",
                "workspace_write",
            )
        )
        or not (process_completed or retained_goal_timeout)
        or (
            goal_mode
            and (
                not isinstance(process.get("turn_count"), int)
                or int(process.get("turn_count")) < 1
            )
        )
        or (
            goal_mode
            and (
                goal.get("enabled") is not True
                or goal.get("satisfied") is not process.get("goal_satisfied")
                or (process_completed and goal.get("satisfied") is not True)
                or (retained_goal_timeout and goal.get("satisfied") is not False)
            )
        )
        or workspace.get("toolchain_sha256") != expected.get("toolchain_sha256")
        or workspace.get("tools_sha256") != expected.get("tools_sha256")
        or workspace.get("node_version") != expected.get("node_version")
        or workspace.get("chromium_revision") != expected.get("chromium_revision")
        or workspace.get("public_relative") != _SHELL_PUBLIC_RELATIVE
        or workspace.get("toolchain_relative") != _SHELL_TOOLCHAIN_RELATIVE
        or tuple(workspace.get("digest_exclusions") or ()) != _SHELL_DIGEST_EXCLUSIONS
        or bindings.get("prompt_sha256") != expected.get("prompt_sha256")
        or bindings.get("public_tree_sha256") != expected.get("public_capsule_sha256")
        or bindings.get("public_unchanged") is not True
        or bindings.get("public_tree_after_sha256")
        != bindings.get("public_tree_sha256")
        or bindings.get("candidate_initial_tree_sha256")
        != expected.get("candidate_initial_tree_sha256")
        or bindings.get("candidate_final_tree_sha256")
        != _governed_tree_sha256(candidate, exclude=_SHELL_DIGEST_EXCLUSIONS)
        or not isinstance(bindings.get("events_count"), int)
        or events_path.is_symlink()
        or not events_path.is_file()
        or bindings.get("events_sha256") != _sha256_file(events_path)
    ):
        raise ProgramBenchError("Windows shell isolation attestation is invalid")
    for label, value in (
        ("Codex binary", codex.get("binary_sha256")),
        ("Windows shell profile", policy.get("profile_sha256")),
        ("Windows shell transcript", bindings.get("transcript_sha256")),
        ("Windows shell events", bindings.get("events_sha256")),
        ("Windows shell toolchain", workspace.get("toolchain_sha256")),
        ("Windows shell harness scripts", workspace.get("tools_sha256")),
        ("Windows shell vault ACL", vault.get("acl_sha256")),
        ("Windows shell vault before", vault.get("content_before_sha256")),
        ("Windows shell vault after", vault.get("content_after_sha256")),
        ("Windows shell canary", canary.get("evidence_sha256")),
        ("Windows shell capability", canary.get("capability_sha256")),
        ("Windows shell argv", process.get("argv_sha256")),
    ):
        _require_sha256(value, label=label)
    return dict(attestation)


def _validated_lite_agent_attestation(
    process: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    candidate: Path,
    run_dir: Path,
) -> dict[str, Any]:
    goal_mode = expected.get("goal_mode") is True
    process_completed = (
        isinstance(process, Mapping)
        and process.get("returncode") == 0
        and process.get("timed_out") is False
    )
    retained_goal_timeout = (
        goal_mode
        and isinstance(process, Mapping)
        and process.get("returncode") == 124
        and process.get("timed_out") is True
    )
    if not (process_completed or retained_goal_timeout):
        raise ProgramBenchError("Lite Agent process did not complete successfully")
    attestation = process.get("container_evidence")
    if not isinstance(attestation, Mapping):
        raise ProgramBenchError("Lite Agent isolation attestation is missing")
    if attestation.get("assurance") != _SHELL_AGENT_BACKEND:
        raise ProgramBenchError("Lite Agent evidence must come from the native shell harness")
    return _validate_windows_shell_attestation(
        attestation,
        expected=expected,
        candidate=candidate,
        run_dir=run_dir,
    )


def _lite_acceptance_evidence(
    task: ProgramBenchTask,
    *,
    calibration: Mapping[str, Any],
    agent_process: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
    timestamps: Mapping[str, Any],
    run_dir: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    if calibration.get("mode") != "lite":
        raise ProgramBenchError("formal Lite evidence requires Lite calibration")
    # The Agent attestation already proves that every hidden root stayed unchanged
    # for the duration of the build.  The hidden evaluator is intentionally authored
    # and calibrated *after* that build, so its current tree must not be required to
    # match the historical pre-build snapshot.  ``_required_calibration`` (and the
    # retained-calibration validator) binds the evaluator tree used below instead.
    evaluation_private_tree = _lite_private_tree_snapshot(task)
    if (
        _governed_tree_sha256(run_dir / "public-inputs")
        != expected.get("public_tree_sha256")
        or _sha256_file(run_dir / "prompt.md") != expected.get("prompt_sha256")
    ):
        raise ProgramBenchError("Lite public capsule or prompt changed during the run")
    agent_finished = _parse_evidence_timestamp(
        timestamps.get("agent_finished_at"), label="Agent completion"
    )
    evaluator_started = _parse_evidence_timestamp(
        timestamps.get("evaluator_started_at"), label="evaluator start"
    )
    if agent_finished >= evaluator_started:
        raise ProgramBenchError("hidden evaluator must start after the Lite Agent finishes")
    attestation = _validated_lite_agent_attestation(
        agent_process,
        expected=expected,
        candidate=run_dir / "candidate",
        run_dir=run_dir,
    )
    process_attestation = attestation.get("process")
    process_attestation = (
        process_attestation if isinstance(process_attestation, Mapping) else {}
    )
    attestation_started_value = attestation.get(
        "agent_started_at", process_attestation.get("started_at")
    )
    attestation_finished_value = attestation.get(
        "agent_completed_at", process_attestation.get("finished_at")
    )
    attestation_started = _parse_evidence_timestamp(
        attestation_started_value,
        label="attested Agent start",
    )
    attestation_finished = _parse_evidence_timestamp(
        attestation_finished_value,
        label="attested Agent completion",
    )
    if (
        attestation_started >= attestation_finished
        or attestation_finished > evaluator_started
    ):
        raise ProgramBenchError("Lite Agent attestation chronology is invalid")
    validate_candidate_evaluation(
        task,
        {
            "mode": "lite",
            "candidate": candidate_result,
            "scores": candidate_result.get("scores", {}),
            "artifacts": {
                "candidate_evaluation": "candidate_evaluation/evaluation.json"
            },
        },
        run_dir=run_dir,
    )
    evaluation_path = run_dir / "candidate_evaluation" / "evaluation.json"
    return {
        "schema": _LITE_ISOLATION_ACCEPTANCE_SCHEMA,
        "status": "verified",
        "mode": "lite",
        "assurance": attestation.get("assurance"),
        "calibration_id": str(calibration.get("calibration_id") or ""),
        "calibration_evidence_sha256": str(calibration.get("evidence_sha256") or ""),
        "agent_attestation_sha256": _json_digest(attestation),
        "public_tree_sha256": str(expected.get("public_tree_sha256") or ""),
        "prompt_sha256": str(expected.get("prompt_sha256") or ""),
        "candidate_initial_tree_sha256": str(
            expected.get("candidate_initial_tree_sha256") or ""
        ),
        "candidate_final_tree_sha256": _governed_tree_sha256(
            run_dir / "candidate", exclude=_SHELL_DIGEST_EXCLUSIONS
        ),
        "private_tree_sha256": _json_digest(evaluation_private_tree),
        "agent_private_tree_sha256": _json_digest(expected["private_tree_sha256"]),
        "candidate_evaluation_sha256": _json_digest(candidate_result),
        "candidate_evaluation_file_sha256": _sha256_file(evaluation_path),
        "agent_finished_at": str(timestamps.get("agent_finished_at") or ""),
        "evaluator_started_at": str(timestamps.get("evaluator_started_at") or ""),
    }


def validate_isolation_acceptance(
    task: ProgramBenchTask,
    result: Mapping[str, Any],
    *,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate retained proof that an accepted run stayed inside Docker sandboxes."""

    if result.get("mode") == "lite":
        if run_dir is None:
            candidate = result.get("candidate")
            project = candidate.get("project") if isinstance(candidate, Mapping) else None
            if not isinstance(project, str) or not project:
                raise ProgramBenchError("retained Lite run directory cannot be resolved")
            candidate_path = Path(project).resolve()
            run_dir = candidate_path.parent if candidate_path.name == "candidate" else None
        if run_dir is None:
            raise ProgramBenchError("retained Lite run directory cannot be resolved")
        policy = result.get("policy")
        agent = result.get("agent")
        process = agent.get("process") if isinstance(agent, Mapping) else None
        candidate = result.get("candidate")
        timestamps = result.get("timestamps")
        expected = policy.get("lite_expected") if isinstance(policy, Mapping) else None
        retained = policy.get("acceptance_evidence") if isinstance(policy, Mapping) else None
        if (
            not isinstance(policy, Mapping)
            or policy.get("acceptance") != "lite_isolated"
            or not isinstance(process, Mapping)
            or not isinstance(candidate, Mapping)
            or not isinstance(timestamps, Mapping)
            or not isinstance(expected, Mapping)
            or not isinstance(retained, Mapping)
        ):
            raise ProgramBenchError("formal Lite isolation evidence is incomplete")
        current_task = load_task(task.manifest_path)
        recomputed = _lite_acceptance_evidence(
            current_task,
            calibration=_current_calibration(current_task),
            agent_process=process,
            candidate_result=candidate,
            timestamps=timestamps,
            run_dir=run_dir,
            expected=expected,
        )
        if retained != recomputed:
            raise ProgramBenchError("retained Lite isolation acceptance evidence is invalid")
        return dict(retained)
    if result.get("mode") != "docker":
        raise ProgramBenchError("formal benchmark export requires a Docker reproduction run")
    policy = result.get("policy")
    if not isinstance(policy, Mapping) or policy.get("acceptance") != "docker_isolated":
        raise ProgramBenchError("formal benchmark export requires verified Docker isolation evidence")
    mounts = policy.get("mounts")
    expected_mounts = {
        "/workspace": False,
        "/inputs": True,
        "/task/prompt.md": True,
    }
    if (
        not isinstance(mounts, list)
        or len(mounts) != 3
        or not all(isinstance(item, Mapping) for item in mounts)
        or {
            str(item.get("target")): item.get("read_only")
            for item in mounts
            if isinstance(item, Mapping)
        }
        != expected_mounts
    ):
        raise ProgramBenchError("retained Docker isolation policy has invalid agent mounts")
    user = str(policy.get("user") or "")
    if (
        policy.get("network") != "none"
        or not user
        or user.split(":", 1)[0] == "0"
        or policy.get("read_only_root") is not True
        or tuple(policy.get("tmpfs") or ()) != ("/tmp:rw,noexec,nosuid,size=512m",)
        or any(
            not isinstance(policy.get(field), (int, float)) or policy.get(field) <= 0
            for field in ("cpus", "memory_mb", "pids_limit", "timeout_seconds")
        )
    ):
        raise ProgramBenchError("retained Docker isolation policy is not fail-closed")

    current_task = load_task(task.manifest_path)
    evaluator_image = str(current_task.manifest.get("evaluator", {}).get("image") or "")
    agent = result.get("agent")
    process = agent.get("process") if isinstance(agent, Mapping) else None
    candidate = result.get("candidate")
    agent_image = str(agent.get("image") or "") if isinstance(agent, Mapping) else ""
    locked_agent_argv: tuple[str, ...] | None = None
    if _is_indexed_repository_task(current_task):
        from bench_builder.runtime_bootstrap import validate_runtime_lock

        runtime_lock = validate_runtime_lock(
            current_task,
            agent_image=agent_image,
            evaluator_image=evaluator_image,
        )
        locked_agent_argv = tuple(str(item) for item in runtime_lock["agent_argv"])
    evidence = policy.get("acceptance_evidence")
    calibration = _current_calibration(current_task)
    try:
        candidate_attestations = validate_candidate_evaluation(
            current_task, result, run_dir=run_dir
        )
        evaluation_root = _candidate_evaluation_root(result, run_dir)
        if evaluation_root is None:
            raise ProgramBenchError("retained candidate evaluation path cannot be resolved")
        evaluation_path = evaluation_root / "evaluation.json"
        if not evaluation_path.is_file() or evaluation_path.is_symlink():
            raise ProgramBenchError("retained candidate evaluation is missing or linked")
        candidate_file_sha256 = _sha256_file(evaluation_path)
        agent_attestation = (
            _validate_container_attestation(
                process,
                image=agent_image,
                expected_mounts={
                    "/workspace": False,
                    "/inputs": True,
                    "/task/prompt.md": True,
                },
                expected_command=locked_agent_argv,
            )
            if isinstance(process, Mapping)
            else None
        )
        calibration_attestations = _validate_calibration_attestations(
            current_task, calibration, evaluator_image=evaluator_image
        )
        if agent_attestation is not None:
            _assert_unique_container_attestations(
                (agent_attestation, *candidate_attestations, *calibration_attestations)
            )
    except ProgramBenchError as exc:
        raise ProgramBenchError(
            "retained Docker isolation acceptance evidence is invalid: " + str(exc)
        ) from exc
    if (
        not isinstance(evidence, Mapping)
        or evidence.get("schema") != _ISOLATION_ACCEPTANCE_SCHEMA
        or evidence.get("status") != "verified"
        or evidence.get("mode") != "docker"
        or not IMMUTABLE_IMAGE.fullmatch(agent_image)
        or not IMMUTABLE_IMAGE.fullmatch(evaluator_image)
        or evidence.get("agent_image") != agent_image
        or evidence.get("evaluator_image") != evaluator_image
        or evidence.get("calibration_id") != result.get("calibration_id")
        or evidence.get("calibration_evidence_sha256")
        != calibration.get("evidence_sha256")
        or not isinstance(process, Mapping)
        or process.get("returncode") != 0
        or process.get("timed_out") is not False
        or not isinstance(candidate, Mapping)
        or evidence.get("policy_sha256")
        != _json_digest(_isolation_policy_payload(policy))
        or evidence.get("agent_process_sha256") != _json_digest(process)
        or evidence.get("candidate_evaluation_sha256") != _json_digest(candidate)
        or evidence.get("candidate_evaluation_file_sha256")
        != candidate_file_sha256
        or agent_attestation is None
        or evidence.get("agent_container_sha256") != _json_digest(agent_attestation)
        or evidence.get("candidate_containers_sha256")
        != _json_digest(candidate_attestations)
        or evidence.get("calibration_containers_sha256")
        != _json_digest(calibration_attestations)
    ):
        raise ProgramBenchError("retained Docker isolation acceptance evidence is invalid")
    return dict(evidence)


def run_agent_build(
    task: ProgramBenchTask,
    *,
    profile: AgentProfile,
    mode: str = "docker",
    root: Path = RUN_ROOT,
    on_started: Callable[[ProgramBenchRun], None] | None = None,
    previous_run: ProgramBenchRun | None = None,
    build_round: int = 1,
    goal_mode: bool = False,
    autoplay_demo: bool = False,
    harness_plugin_id: str = "acpx",
    harness_options: Mapping[str, Any] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    timeout_seconds: int | None = None,
    completion_threshold_percent: int = 100,
    display_name: str = "",
) -> ProgramBenchRun:
    """Run one configured Agent without starting hidden calibration or evaluation."""

    if previous_run is not None:
        revision = (previous_run.result or {}).get("development_inputs", {}).get("revision")
        if revision:
            from bench_builder.development_inputs import _id
            task = replace(task, development_inputs=task.package_dir / "development" / "revisions" / _id(revision))

    if task.development_inputs is not None:
        from bench_builder.development_inputs import verify
        verify(task.development_inputs)
        task = replace(task, manifest={**task.manifest, "inputs": {"starter": task.manifest["inputs"]["starter"]}})

    from bench_builder.harness_plugins import HarnessPluginError, get_harness_plugin
    from bench_builder.builder_progress_tools import (
        LOCAL_BUILDER_PROGRESS_HARNESSES,
        prepare_builder_progress_prompt,
    )

    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 86400:
            raise ValueError("Harness timeout must be between 1 and 86400 seconds")
        task = replace(task, manifest={**task.manifest, "sandbox": {
            **task.manifest.get("sandbox", {}), "timeout_seconds": timeout_seconds,
        }})

    try:
        harness_plugin = get_harness_plugin(harness_plugin_id)
        normalized_harness_options = harness_plugin.validate_options(harness_options)
    except HarnessPluginError as exc:
        raise ProgramBenchError(f"Harness plugin configuration is invalid: {exc}") from exc
    progress_tools_available = (
        mode == "lite"
        and task.engine.casefold() == "webgame"
        and harness_plugin.descriptor.plugin_id in LOCAL_BUILDER_PROGRESS_HARNESSES
    )
    quality_profile = normalized_harness_options.get("tripo_quality_profile", "manifest")
    if normalized_harness_options.get("subscription_only") == "on" and mode != "lite":
        raise ProgramBenchError("Subscription-only builds require the host-side Lite harness")
    if quality_profile == "extreme" and mode != "lite":
        raise ProgramBenchError("Extreme Tripo textures require a Lite build with host-side Tripo tools")
    browser_broker_available = _uses_screenshot_broker(mode, harness_plugin.descriptor.plugin_id)
    build_input_errors = validate_agent_build_inputs(task.package_dir, task.manifest)
    if build_input_errors:
        raise ProgramBenchError(
            "Agent build inputs are invalid: " + "; ".join(build_input_errors)
        )
    _require_indexed_workflow(task)
    if not profile.enabled or task.engine.casefold() not in profile.runtime_engines:
        raise ProgramBenchError("selected agent profile is not enabled for this runtime")
    if mode == "docker" and not IMMUTABLE_IMAGE.fullmatch(profile.image):
        raise ProgramBenchError("agent profile image must use an immutable digest")
    if mode not in {"docker", "lite", "local"}:
        raise ValueError("execution mode must be docker, lite, or local")
    if not isinstance(build_round, int) or isinstance(build_round, bool) or build_round < 1:
        raise ValueError("build_round must be a positive integer")
    if goal_mode and mode != "lite":
        raise ValueError("goal mode is available only for the Lite Harness")
    if goal_mode and not harness_plugin.descriptor.supports_goal_mode:
        raise ValueError(
            f"goal mode is not supported by the {harness_plugin.descriptor.display_name} plugin"
        )
    if not isinstance(autoplay_demo, bool):
        raise ValueError("autoplay_demo must be a boolean")
    if mode == "lite":
        model_id = _harness_model_id(
            profile,
            required=harness_plugin.descriptor.default_model is not None,
        )
        expected_profile = harness_plugin.profile(
            runtime_engine=task.engine,
            model=model_id,
            options=normalized_harness_options,
        )
        if (
            profile.profile_id != expected_profile.profile_id
            or profile.image != expected_profile.image
            or tuple(profile.argv) != tuple(expected_profile.argv)
            or tuple(profile.runtime_engines) != tuple(expected_profile.runtime_engines)
        ):
            raise ProgramBenchError(
                "selected Agent profile does not match the harness plugin configuration"
            )
    if previous_run is None:
        if build_round != 1:
            raise ValueError("a fresh Agent build must start at round 1")
    elif mode != "lite" or build_round < 2:
        raise ValueError("continued Agent builds require Lite mode and round 2 or later")
    if mode == "docker" and _is_indexed_repository_task(task):
        from bench_builder.runtime_bootstrap import validate_runtime_lock

        validate_runtime_lock(
            task,
            agent_image=profile.image,
            agent_argv=profile.argv,
            evaluator_image=str(task.manifest.get("evaluator", {}).get("image") or ""),
        )
    run_id, run_dir = (
        (previous_run.run_id, previous_run.run_dir)
        if previous_run is not None
        else _new_run_dir(root, task.task_id, profile.profile_id)
    )
    previous_build = (
        previous_run.result.get("build")
        if previous_run is not None and isinstance(previous_run.result, Mapping)
        else None
    )
    conversation_id = (
        str(previous_build.get("conversation_id") or previous_run.run_id)
        if isinstance(previous_build, Mapping) and previous_run is not None
        else run_id
    )
    candidate = run_dir / "candidate"
    inputs = run_dir / "public-inputs"
    prompt_path = run_dir / "prompt.md"
    if previous_run is None:
        source_candidate = task.starter_dir
        source_label = "public starter"
    else:
        governed_runs = (root.resolve() / task.task_id).resolve()
        previous_dir = previous_run.run_dir.resolve(strict=True)
        source_candidate = previous_dir / "candidate"
        if (
            previous_run.task_id != task.task_id
            or previous_run.result_path.resolve() != (previous_dir / RESULT_NAME).resolve()
            or not previous_dir.is_relative_to(governed_runs)
            or source_candidate.is_symlink()
            or not source_candidate.is_dir()
        ):
            raise ProgramBenchError("continued Agent build source is invalid")
        source_label = "previous Agent candidate"
    if previous_run is None:
        _reject_links(source_candidate, label=source_label)
    else:
        _reject_escaping_links(source_candidate, label=source_label)
    with _agent_workspace_lifecycle(candidate, mode=mode, engine=task.engine):
        if previous_run is None:
            if task.development_inputs is None:
                shutil.copytree(source_candidate, candidate, symlinks=True)
            else:
                candidate.mkdir(parents=True)
                if task.engine == "godot":
                    (candidate / "project.godot").write_text('config_version=5\n[application]\nrun/main_scene="res://main.tscn"\n[rendering]\nrenderer/rendering_method="gl_compatibility"\n')
                    (candidate / "main.tscn").write_text('[gd_scene format=3]\n[node name="Main" type="Node2D"]\n')
                else:
                    (candidate / "index.html").write_text('<!doctype html><html><body><canvas></canvas></body></html>')
            _reject_links(candidate, label="materialized candidate")
            if task.development_inputs is not None or not is_local_task(task):
                _prepare_workspace_assets(task, candidate)
        _make_unprivileged_tree_writable(candidate, user=_container_user())
        if previous_run is None:
            _prepare_public_inputs(task, inputs)
            if task.development_inputs is not None:
                shutil.copy2(task.development_inputs / "inputs.json", run_dir / "development-inputs.json")
        if previous_run is None:
            _write_json(run_dir / "progress-policy.json", {"version": 2, "reporting": "versioned" if progress_tools_available else "legacy"})
        if task.development_inputs is not None:
            from bench_builder.development_inputs import prepare_progress_contract
            prepare_progress_contract(run_dir)
        shell_workspace: ShellWorkspace | None = None
        if mode == "lite":
            shell_workspace = _prepare_shell_workspace(
                task, candidate=candidate, public_inputs=inputs, root=root,
                **({"resume": True} if previous_run is not None else {}),
            )
        from bench_builder.independent_review import independent_review_enabled

        reviewed = (progress_tools_available and shell_workspace is not None
                    and independent_review_enabled(normalized_harness_options, task.engine, run_dir))
        prompt = agent_harness_prompt_text(
            task,
            mode=mode,
            build_round=build_round,
            goal_mode=goal_mode,
            autoplay_demo=autoplay_demo,
            shell_workspace=shell_workspace,
            browser_broker_available=browser_broker_available,
            completion_threshold_percent=completion_threshold_percent,
            progress_tools_available=progress_tools_available,
            independent_review=reviewed,
        )
        if previous_run is not None:
            from gamedev_bench_harness import (
                accepted_turn_continuation_prompt,
                native_goal_continuation_prompt,
                session_loop_continuation_prompt,
            )

            current_instructions = prompt
            prompt = accepted_turn_continuation_prompt()
            if goal_mode:
                prompt = (
                    native_goal_continuation_prompt()
                    if normalized_harness_options.get("agent") == "codex"
                    else session_loop_continuation_prompt()
                )
            prompt += "\n\nCurrent runtime and verification instructions follow. These supersede conflicting "
            prompt += "earlier runtime guidance; retain the existing game and requirement IDs.\n\n"
            prompt += current_instructions
        progress_servers: tuple[Mapping[str, Any], ...] = ()
        pregenerate: Callable[..., Any] | None = None
        if progress_tools_available and shell_workspace is not None:
            from bench_builder.independent_review import prepare_independent_review

            if reviewed:
                mark = normalized_harness_options.get("review_min_fidelity")
                prompt = prepare_independent_review(
                    prompt, run_dir=run_dir, target_percent=completion_threshold_percent,
                    **({"min_fidelity": float(mark)} if mark else {}),
                )
            if previous_run is not None:
                from bench_builder.build_autopilot import continuation_findings

                # A review whose findings had no turn left (the round ran out of review rounds).
                prompt = continuation_findings(prompt, run_dir=run_dir, previous_result=previous_run.result)
            prompt, progress_servers = prepare_builder_progress_prompt(
                prompt, run_dir=run_dir, candidate=candidate, public=shell_workspace.public,
                plugin_id=harness_plugin.descriptor.plugin_id, resume=previous_run is not None,
            )
        if shell_workspace is not None:
            from bench_builder.workflow_features import option_on, replay_tools_enabled

            if option_on(normalized_harness_options, "subscription_only"):
                from bench_builder.subscription_auth import require_chatgpt_subscription

                try:
                    require_chatgpt_subscription(candidate)
                except HarnessPluginError as exc:
                    raise ProgramBenchError(str(exc)) from exc
            if option_on(normalized_harness_options, "tripo_assets"):
                from bench_builder.tripo_tools import prepare_tripo_skill

                # Identical on Continue (paths only), so the saved MCP binding still matches.
                prompt, tripo_servers = prepare_tripo_skill(
                    prompt, run_dir=run_dir, candidate=candidate,
                    plugin_id=harness_plugin.descriptor.plugin_id, quality_profile=quality_profile,
                )
                if quality_profile == "extreme" and not tripo_servers:
                    raise ProgramBenchError("Extreme Tripo textures requested but the Tripo tools are unavailable")
                progress_servers = (*progress_servers, *tripo_servers)
                if tripo_servers:
                    from bench_builder.asset_pregen import prepare_asset_pregeneration

                    # The prompt only points at assets.json; the host writes it before the first turn.
                    prompt, pregenerate = prepare_asset_pregeneration(
                        prompt, run_dir=run_dir, candidate=candidate,
                        plugin_id=harness_plugin.descriptor.plugin_id, runs_root=root,
                        fallback_game=task.task_id, quality_profile=quality_profile,
                        original_characters=normalized_harness_options.get("tripo_original_characters") == "on",
                    )
            if harness_plugin.descriptor.plugin_id == "acpx":
                from bench_builder.usage_policy import BUILDER_DISCIPLINE

                prompt += BUILDER_DISCIPLINE
            if option_on(normalized_harness_options, "render_kit"):
                from bench_builder.render_kit import RenderKitError, prepare_render_kit

                # Reinstalled every round (Continue too), so the kit tracks this checkout.
                try:
                    prompt = prepare_render_kit(prompt, candidate=candidate)
                except RenderKitError as exc:
                    raise ProgramBenchError(f"render kit: {exc}") from exc
            if option_on(normalized_harness_options, "reconstruction") and task.engine.casefold() == "webgame":
                from bench_builder.reconstruction import prepare_reconstruction

                # A new build starts from the place as the recording shows it, a game that exists gets it beside it; every round is told what is in it.
                prompt = prepare_reconstruction(prompt, run_dir=run_dir, candidate=candidate, public=inputs, fresh=previous_run is None,
                                                figures=option_on(normalized_harness_options, "tripo_assets"),
                                                view=str(normalized_harness_options.get("reconstruction_view") or ""))
            if replay_tools_enabled(normalized_harness_options) and task.engine.casefold() == "webgame":
                from bench_builder.render_kit import RenderKitError, install_spatial

                # The replays record the scene probe these helpers publish; installed every round like the kit.
                try:
                    install_spatial(candidate)
                except RenderKitError as exc:
                    raise ProgramBenchError(f"spatial helpers: {exc}") from exc
                prompt += (
                    "\n\n## Spatial helpers\n\n`lib/render-kit/spatial.js` (see `lib/render-kit/README.md`) places "
                    "cameras from measured rigs (`placeShotCamera`, `rigAt`), builds roads, frontage, vehicle "
                    "cabins and floor plans to contract dimensions (`buildRoad`, `buildFrontage`, `buildCabin`, "
                    "`buildRooms` with `resolveWalls` for collision) and publishes the scene probe "
                    "(`installSceneProbe`, `tagObject`) and a top-down capture (`installTopDownProbe`). "
                    "With the probe installed, every replay measures your camera and tagged objects against the "
                    "contract's camera rigs and reference boxes (`spatial` in the replay_compare report).\n")
                # A gameplay task's instruction is the user's brief: the measured space reaches the builder here.
                if "## Space (build it to size" not in prompt:
                    from bench_builder.independent_review import _base_contract
                    from bench_builder.video_build_task import _space_lines

                    try:
                        base = _base_contract(run_dir)
                        measured = json.loads(base.read_text(encoding="utf-8-sig")) if base else {}
                    except (OSError, ValueError):
                        measured = {}
                    if isinstance(measured, dict) and (measured.get("places") or measured.get("player_camera")
                                                       or measured.get("rule_probes")
                                                       or measured.get("wiki_research")):
                        prompt += "\n\n" + _space_lines(measured)
            if replay_tools_enabled(normalized_harness_options):
                from bench_builder.replay_compare_tools import prepare_replay_compare

                prompt, replay_servers = prepare_replay_compare(
                    prompt, run_dir=run_dir, candidate=candidate,
                    plugin_id=harness_plugin.descriptor.plugin_id, engine=task.engine,
                    align_videos=option_on(normalized_harness_options, "align_videos"),
                )
                progress_servers = (*progress_servers, *replay_servers)
            if option_on(normalized_harness_options, "no_network"):
                from bench_builder.workflow_features import NO_NETWORK_PROMPT

                prompt += NO_NETWORK_PROMPT
        prompt_path.write_text(prompt, encoding="utf-8")
        _reject_links(prompt_path, label="agent prompt")
        lite_expected: dict[str, Any] | None = None
        if mode == "lite" and shell_workspace is not None:
            lite_expected = {
                "public_tree_sha256": "",
                "public_capsule_sha256": "",
                "prompt_sha256": _sha256_file(prompt_path),
                "candidate_initial_tree_sha256": "",
                "private_tree_sha256": {},
                "assurance": harness_plugin.descriptor.assurance,
                "harness_plugin": harness_plugin.descriptor.plugin_id,
                "formal_harness": harness_plugin.descriptor.formal,
                "toolchain_sha256": shell_workspace.toolchain_sha256,
                "tools_sha256": shell_workspace.tools_sha256,
                "node_version": shell_workspace.node_version,
                "chromium_revision": shell_workspace.chromium_revision,
                "godot_version": shell_workspace.godot_version,
                "goal_timeout_seconds": int(
                    task.manifest["sandbox"].get("timeout_seconds", 1800)
                ),
                "goal_mode": goal_mode,
                "autoplay_demo": autoplay_demo,
                "browser_broker": browser_broker_available,
            }
        mounts = (
            (candidate, "/workspace", False),
            (inputs, "/inputs", True),
            (prompt_path, "/task/prompt.md", True),
        )
        policy = _agent_policy(task, mounts)
        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "task_id": task.task_id,
            "task_name": task.name,
            "status": "running",
            "mode": mode,
            "calibration_id": "",
            "display_name": display_name or (previous_run.result.get("display_name", "") if previous_run else ""),
            "build": {
                "round": build_round,
                "continuation": previous_run is not None,
                "conversation_id": conversation_id,
                "goal_mode": goal_mode,
                "completion_threshold_percent": completion_threshold_percent,
                "autoplay_demo": autoplay_demo,
                "parent_run_id": previous_run.run_id if previous_run is not None else "",
                "harness_plugin": harness_plugin.descriptor.plugin_id,
                "harness_options": dict(normalized_harness_options),
            },
            "policy": {
                "network": policy.network,
                "user": policy.user,
                "cpus": policy.cpus,
                "memory_mb": policy.memory_mb,
                "pids_limit": policy.pids_limit,
                "timeout_seconds": policy.timeout_seconds,
                "read_only_root": policy.read_only_root,
                "tmpfs": list(policy.tmpfs),
                "mounts": [
                    {"target": target, "read_only": read_only}
                    for _host, target, read_only in policy.mounts
                ],
                "acceptance": "diagnostic_only" if mode == "local" else "pending_host_evidence",
            },
            "agent": {
                "profile_id": profile.profile_id,
                "name": profile.display_name,
                "image": profile.image,
                "harness_plugin": harness_plugin.descriptor.plugin_id,
            },
            "candidate": None,
            "scores": {"overall": 0.0, "components": _component_scores({})},
            "diagnostics": [],
            "artifacts": {
                "candidate": "candidate",
                "prompt": "prompt.md",
                "public_inputs": "public-inputs",
                "agent_process": "agent/process.json",
                "agent_trajectory": "agent/trajectory.log",
                "agent_events": f"agent/{harness_plugin.descriptor.events_name}",
                "harness_metrics": "agent/build-metrics.json",
            },
            "timestamps": {"started_at": datetime.now(timezone.utc).isoformat()},
        }
        if lite_expected is not None:
            result["policy"]["lite_expected"] = lite_expected
        if task.development_inputs is not None:
            result["development_inputs"] = _read_json(task.development_inputs / "inputs.json")
        result_path = _write_json(run_dir / RESULT_NAME, result)
        if on_started is not None:
            on_started(ProgramBenchRun(result_path, dict(result)))
        _write_json(run_dir / "workspace-state.json", {
            "status": "running", "pid": os.getpid(),
            "started_at": result["timestamps"]["started_at"],
        })
        if pregenerate is not None:
            pregeneration = pregenerate(cancel_requested)
            if pregeneration.get("status") == "failed":
                result["diagnostics"].append(f"Tripo asset pre-generation failed: {pregeneration.get('error')}")
                _write_json(result_path, result)
        try:
            if mode == "lite" and shell_workspace is not None:
                agent_outcome, events_name, harness_artifacts = _run_lite_harness_plugin(
                    task,
                    plugin_id=harness_plugin.descriptor.plugin_id,
                    plugin_options=normalized_harness_options,
                    profile=profile,
                    workspace=shell_workspace,
                    prompt_path=prompt_path,
                    agent_dir=run_dir / "agent",
                    previous_run=previous_run,
                    conversation_id=conversation_id,
                    turn_index=build_round,
                    goal_mode=goal_mode,
                    mcp_servers=progress_servers,
                    cancel_requested=cancel_requested,
                )
                result["artifacts"]["agent_events"] = f"agent/{events_name}"
                for key, relative in harness_artifacts.items():
                    if not re.fullmatch(r"harness_[a-z0-9_]{1,55}", str(key)):
                        raise ProgramBenchError(
                            "Harness plugin returned an unsafe artifact name"
                        )
                    safe_relative = Path(str(relative))
                    if safe_relative.is_absolute() or ".." in safe_relative.parts:
                        raise ProgramBenchError("Harness plugin returned an unsafe artifact path")
                    result["artifacts"][str(key)] = f"agent/{safe_relative.as_posix()}"
            else:
                agent_outcome = _run_agent(
                    task,
                    command=profile.argv,
                    candidate=candidate,
                    inputs=inputs,
                    prompt_path=prompt_path,
                    mode=mode,
                    image=profile.image,
                )
        except ProgramBenchError as exc:
            result["status"] = "agent_failed"
            result["diagnostics"].append(str(exc))
            result["timestamps"]["finished_at"] = datetime.now(timezone.utc).isoformat()
            _write_json(result_path, result)
            return ProgramBenchRun(result_path, result)
    agent_dir = run_dir / "agent"
    _write_json(agent_dir / "process.json", _retained_process(agent_outcome))
    (agent_dir / "trajectory.log").write_text(
        _bounded_text(agent_outcome.stdout + ("\n" if agent_outcome.stdout else "") + agent_outcome.stderr),
        encoding="utf-8",
    )
    result["agent"]["process"] = _retained_process(agent_outcome)
    result["timestamps"]["agent_finished_at"] = datetime.now(timezone.utc).isoformat()
    from bench_builder.metrics import ROUNDS_NAME, finish_round
    from bench_builder.metrics.core import safely

    # result.json describes this round only; the rounds file keeps every round of the run.
    if safely(finish_round, agent_dir, build_round=build_round, agent=str(normalized_harness_options.get("agent") or ""),
              started_at=result["timestamps"]["started_at"], finished_at=result["timestamps"]["agent_finished_at"],
              duration_seconds=agent_outcome.duration_seconds) is not None:
        result["artifacts"]["harness_metrics_rounds"] = f"agent/{ROUNDS_NAME}"
    retained_process_failure = (
        mode == "lite"
        and isinstance(agent_outcome.container_evidence, Mapping)
        and agent_outcome.container_evidence.get("status") == "verified"
        and (
            (
                task.engine.casefold() == "godot"
                and (candidate / "project.godot").is_file()
            )
            or (
                task.engine.casefold() == "webgame"
                and (_candidate_web_root(task, candidate) / "index.html").is_file()
            )
            or task.engine.casefold() not in {"webgame", "godot"}
        )
    )
    if not agent_outcome.succeeded and not retained_process_failure:
        result["status"] = "agent_failed"
        result["diagnostics"].append("Agent process did not exit successfully")
        result["timestamps"]["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(result_path, result)
        return ProgramBenchRun(result_path, result)

    if retained_process_failure:
        result["diagnostics"].append(
            "The Agent stopped before a clean exit; its playable candidate was retained. "
            "Use Continue Build to keep working."
        )
    result["status"] = "agent_complete"
    _write_json(result_path, result)
    return ProgramBenchRun(result_path, result)


def validate_agent_build_artifacts(
    task: ProgramBenchTask,
    result: Mapping[str, Any],
    *,
    run_dir: Path,
) -> dict[str, Any]:
    """Validate retained Build artifacts without Eval-grade evidence checks."""

    if result.get("task_id") != task.task_id:
        raise ProgramBenchError("Agent build belongs to a different benchmark task")
    if result.get("status") not in {
        "agent_complete",
        "evaluating",
        "evaluator_failed",
        "isolation_unverified",
        "candidate_failed",
        "evaluated",
        "complete",
    }:
        raise ProgramBenchError("Agent build did not retain a completed candidate")
    resolved_run = run_dir.resolve()
    candidate = resolved_run / "candidate"
    prompt = resolved_run / "prompt.md"
    public_inputs = resolved_run / "public-inputs"
    if not candidate.is_dir() or not prompt.is_file() or not public_inputs.is_dir():
        raise ProgramBenchError("retained Agent build artifacts are incomplete")
    _reject_escaping_links(candidate, label="retained candidate")
    _reject_links(prompt, label="retained Agent prompt")
    _reject_links(public_inputs, label="retained public inputs")
    web_root = _candidate_web_root(task, candidate)
    if task.engine.casefold() == "webgame" and not (web_root / "index.html").is_file():
        raise ProgramBenchError("retained Agent candidate is not browser-ready")
    if task.engine.casefold() == "godot" and not (candidate / "project.godot").is_file():
        raise ProgramBenchError("retained Godot Agent candidate has no project.godot")
    return {"candidate": candidate, "web_root": web_root}


def _required_calibration(task: ProgramBenchTask, *, mode: str) -> dict[str, Any]:
    calibration = _current_calibration(task)
    if mode == "docker" and calibration.get("mode") != "docker":
        raise ProgramBenchError(
            "a current Docker calibration is required for an accepted Docker run"
        )
    if mode == "lite" and calibration.get("mode") != "lite":
        raise ProgramBenchError(
            "a current Lite calibration is required for an accepted Lite run"
        )
    return calibration


def evaluate_reproduction(
    task: ProgramBenchTask,
    run: ProgramBenchRun,
    *,
    profile: AgentProfile,
    strict: bool = False,
) -> ProgramBenchRun:
    """Evaluate a candidate; formal acceptance is an explicit strict operation."""

    if strict and task.validation_errors:
        raise ProgramBenchError(
            "benchmark task is invalid: " + "; ".join(task.validation_errors)
        )
    _require_indexed_workflow(task)
    try:
        result = _read_json(run.result_path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ProgramBenchError("Agent build result is unreadable") from exc
    if not isinstance(result, dict):
        raise ProgramBenchError("Agent build result is invalid")
    run = ProgramBenchRun(run.result_path, result)
    mode = str(result.get("mode") or "")
    if mode not in {"docker", "lite", "local"}:
        raise ProgramBenchError("Agent build mode is invalid")
    if result.get("task_id") != task.task_id:
        raise ProgramBenchError("Agent build belongs to a different benchmark task")
    agent = result.get("agent")
    if (
        not isinstance(agent, Mapping)
        or agent.get("profile_id") != profile.profile_id
        or agent.get("image") != profile.image
    ):
        raise ProgramBenchError("Agent build profile does not match the evaluator request")
    if result.get("status") in {"complete", "candidate_failed", "evaluated"}:
        return run
    if result.get("status") not in {
        "agent_complete",
        "diagnostic_ready",
        "evaluating",
        "evaluator_failed",
        "isolation_unverified",
    }:
        raise ProgramBenchError("Agent build did not complete successfully")

    run_dir = run.run_dir.resolve()
    candidate = run_dir / "candidate"
    if run.result_path.resolve().parent != run_dir or not candidate.is_dir():
        raise ProgramBenchError("Agent candidate workspace is unavailable")
    _reject_escaping_links(candidate, label="retained candidate")
    if not strict:
        result.setdefault("diagnostics", [])
        try:
            candidate_result = evaluate_project(task, candidate, output_dir=run_dir / "candidate_evaluation", mode=mode)
            result.setdefault("artifacts", {})["candidate_evaluation"] = "candidate_evaluation/evaluation.json"
            result["candidate"] = candidate_result
            result["scores"] = dict(candidate_result.get("scores") or {})
            result["status"] = "diagnostic_ready"
        except ProgramBenchError as exc:
            result["status"] = "evaluator_failed"
            result["diagnostics"].append(str(exc))
        result.setdefault("timestamps", {})["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(run.result_path, result)
        return ProgramBenchRun(run.result_path, result)
    calibration = _required_calibration(task, mode=mode)
    policy = result.get("policy")
    if not isinstance(policy, dict):
        raise ProgramBenchError("Agent build isolation policy is missing")
    lite_expected = policy.get("lite_expected")
    if mode == "lite" and not isinstance(lite_expected, Mapping):
        raise ProgramBenchError("Lite Agent build evidence is incomplete")
    agent_process = agent.get("process")
    if not isinstance(agent_process, Mapping):
        raise ProgramBenchError("Agent process evidence is missing")

    result["status"] = "evaluating"
    result["calibration_id"] = calibration["calibration_id"]
    result.setdefault("artifacts", {})["candidate_evaluation"] = (
        "candidate_evaluation/evaluation.json"
    )
    _write_json(run.result_path, result)

    evaluation_error: ProgramBenchError | None = None
    candidate_result: dict[str, Any] | None = None
    try:
        result["timestamps"]["evaluator_started_at"] = datetime.now(timezone.utc).isoformat()
        candidate_result = evaluate_project(
            task,
            candidate,
            output_dir=run_dir / "candidate_evaluation",
            mode=mode,
        )
        if not isinstance(candidate_result.get("scores"), Mapping):
            raise ProgramBenchError("evaluator returned malformed scores")
    except ProgramBenchError as exc:
        evaluation_error = exc
        result["diagnostics"].append("evaluator failed while retaining candidate evidence")

    if candidate_result is not None:
        result["candidate"] = candidate_result
        result["scores"] = {
            **dict(candidate_result.get("scores") or {}),
            "components": _component_scores(candidate_result),
        }
    if evaluation_error is not None:
        result["status"] = "evaluator_failed"
    elif float(result["scores"].get("overall", 0.0) or 0.0) >= 1.0:
        result["status"] = "complete"
    else:
        result["status"] = "evaluated"
        result["outcome"] = "below_perfect_score"
    if mode == "docker" and evaluation_error is None and candidate_result is not None:
        try:
            acceptance_evidence = _docker_acceptance_evidence(
                task,
                profile=profile,
                calibration=calibration,
                policy=result["policy"],
                agent_process=agent_process,
                candidate_result=candidate_result,
                run_dir=run_dir,
            )
        except ProgramBenchError as exc:
            result["status"] = "isolation_unverified"
            result["diagnostics"].append(str(exc))
        else:
            result["policy"]["acceptance"] = "docker_isolated"
            result["policy"]["acceptance_evidence"] = acceptance_evidence
    elif mode == "lite" and evaluation_error is None and candidate_result is not None:
        try:
            acceptance_evidence = _lite_acceptance_evidence(
                task,
                calibration=calibration,
                agent_process=result["agent"]["process"],
                candidate_result=candidate_result,
                timestamps=result["timestamps"],
                run_dir=run_dir,
                expected=lite_expected or {},
            )
        except ProgramBenchError as exc:
            result["status"] = "isolation_unverified"
            result["diagnostics"].append(str(exc))
        else:
            result["policy"]["acceptance"] = "lite_isolated"
            result["policy"]["acceptance_evidence"] = acceptance_evidence
    result["timestamps"]["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run.result_path, result)
    return ProgramBenchRun(run.result_path, result)


def run_reproduction(
    task: ProgramBenchTask,
    *,
    profile: AgentProfile,
    mode: str = "docker",
    root: Path = RUN_ROOT,
) -> ProgramBenchRun:
    """Run an Agent and then evaluate it, preserving the original public API."""

    if mode not in {"docker", "lite", "local"}:
        raise ValueError("execution mode must be docker, lite, or local")
    _required_calibration(task, mode=mode)
    run = run_agent_build(task, profile=profile, mode=mode, root=root)
    if run.status != "agent_complete":
        return run
    return evaluate_reproduction(task, run, profile=profile, strict=True)


def run_benchmark(
    task: ProgramBenchTask,
    *,
    agent_name: str,
    agent_command: Sequence[str],
    mode: str = "docker",
    agent_image: str | None = None,
    root: Path = RUN_ROOT,
) -> ProgramBenchRun:
    if task.validation_errors:
        raise ProgramBenchError("benchmark task is invalid: " + "; ".join(task.validation_errors))
    if mode == "docker":
        raise ProgramBenchError(
            "accepted Docker runs require an administrator-approved agent profile; "
            "use run_reproduction instead of raw CLI agent commands"
        )
    calibration = calibrate_ground_truth(task, mode=mode, root=root)
    task = load_task(task.manifest_path)
    if calibration.status != "calibrated":
        run_id, run_dir = _new_run_dir(root, task.task_id, agent_name)
        result = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "task_id": task.task_id,
            "task_name": task.name,
            "status": calibration.status,
            "mode": mode,
            "agent": {"name": agent_name},
            "candidate": None,
            "scores": {"overall": 0.0, "ground_truth": 0.0},
            "artifacts": {},
        }
        result_path = _write_json(run_dir / RESULT_NAME, result)
        return ProgramBenchRun(result_path, result)
    profile = AgentProfile(
        profile_id=_safe_id(agent_name, "agent name"),
        display_name=agent_name,
        image=agent_image or ("local" if mode == "local" else ""),
        argv=_command(list(agent_command), "agent command"),
        enabled=True,
        runtime_engines=(task.engine.casefold(),),
    )
    run = run_reproduction(task, profile=profile, mode=mode, root=root)
    ground_truth = calibration.reference_runs[-1].get("result", {}) if calibration.reference_runs else {}
    run.result["ground_truth"] = ground_truth
    run.result["scores"]["ground_truth"] = float(
        ground_truth.get("scores", {}).get("overall", 0.0) or 0.0
    )
    _write_json(run.result_path, run.result)
    return run


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m bench_builder.program_bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate one benchmark package")
    validate.add_argument("package", type=Path)

    bootstrap = subparsers.add_parser("bootstrap", help="Add benchmark.json to task/task_gt")
    bootstrap.add_argument("package", type=Path)
    bootstrap.add_argument(
        "--local",
        action="store_true",
        help="Enable the local-task workbench without repository provenance",
    )

    enable_local = subparsers.add_parser(
        "enable-local",
        help="Enable the local-task workbench for an existing benchmark package",
    )
    enable_local.add_argument("package", type=Path)

    run = subparsers.add_parser(
        "run",
        help="Run a raw local diagnostic (not accepted benchmark evidence)",
    )
    run.add_argument("package", type=Path)
    run.add_argument("--agent", required=True)
    run.add_argument("--agent-command", required=True, help="JSON string array")
    run.add_argument("--agent-image")
    run.add_argument("--mode", choices=("docker", "local"), default="local")

    reproduce = subparsers.add_parser(
        "reproduce",
        help="Run an approved offline Agent profile in the formal Docker pipeline",
    )
    reproduce.add_argument("package", type=Path)
    reproduce.add_argument("--profile-id", required=True)
    reproduce.add_argument(
        "--profile-registry",
        type=Path,
        default=AGENT_PROFILE_PATH,
    )
    reproduce.add_argument("--output-root", type=Path, default=RUN_ROOT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "bootstrap":
        task = bootstrap_package(args.package)
        if args.local:
            task = enable_local_task_workflow(task.package_dir)
        print(task.manifest_path)
        return 0
    if args.command == "enable-local":
        task = enable_local_task_workflow(args.package)
        print(task.manifest_path)
        return 0
    task = load_task(args.package)
    if args.command == "validate":
        if task.validation_errors:
            print("\n".join(task.validation_errors))
            return 2
        print("valid")
        return 0
    if args.command == "reproduce":
        try:
            profiles = load_agent_profiles(
                args.profile_registry,
                runtime_engine=task.engine,
            )
            profile = next(
                (item for item in profiles if item.profile_id == args.profile_id),
                None,
            )
            if profile is None:
                raise ProgramBenchError(
                    "enabled agent profile is missing for this task runtime"
                )
            run = run_reproduction(
                task,
                profile=profile,
                mode="docker",
                root=args.output_root,
            )
        except (OSError, ProgramBenchError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
        print(json.dumps(run.result, ensure_ascii=False, indent=2))
        return 0
    try:
        command = json.loads(args.agent_command)
        run = run_benchmark(
            task,
            agent_name=args.agent,
            agent_command=_command(command, "agent command"),
            mode=args.mode,
            agent_image=args.agent_image,
        )
    except (json.JSONDecodeError, ProgramBenchError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(run.result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
