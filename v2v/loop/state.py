"""Coarse station-level run_state.json persistence, SHA-256 invalidation, and accepted-game isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Sequence

from v2v.contracts import WorldState
from v2v.contracts.base import ContractError, ContractModel, atomic_write_json, sha256_file, utc_now_iso
from v2v.core.verify import game_tree_sha256

ROUND_STATIONS = ("video", "coding", "accept")


def stage_order(rounds: int) -> list[str]:
    """Return coarse Agent-Native station sequence: r{k}:video -> r{k}:coding -> r{k}:accept -> deliver."""
    keys = []
    for r in range(rounds):
        for name in ROUND_STATIONS:
            keys.append(f"r{r}:{name}")
    keys.append("deliver")
    return keys


def _hash_value(val: Any) -> Any:
    if isinstance(val, Mapping) and set(val.keys()) == {"file"}:
        p = Path(str(val["file"]))
        return sha256_file(p) if p.is_file() else "<missing>"
    if isinstance(val, Mapping) and set(val.keys()) == {"dir"}:
        p = Path(str(val["dir"]))
        return game_tree_sha256(p) if p.is_dir() else "<missing>"
    if isinstance(val, Mapping):
        return {str(k): _hash_value(val[k]) for k in sorted(val.keys(), key=str)}
    if isinstance(val, (list, tuple)):
        return [_hash_value(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    return val


def fingerprint_inputs(spec: Mapping[str, Any]) -> str:
    canonical = _hash_value(spec)
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class StageRecord:
    status: str = "pending"  # pending | completed | waiting_manual | failed | invalidated
    input_fingerprint: str = ""
    output_fingerprint: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    attempts: int = 0
    error: str = ""
    updated_at: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageRecord:
        return cls(
            status=str(data.get("status") or "pending"),
            input_fingerprint=str(data.get("input_fingerprint") or ""),
            output_fingerprint=str(data.get("output_fingerprint") or ""),
            artifacts={str(k): str(v) for k, v in (data.get("artifacts") or {}).items()},
            attempts=int(data.get("attempts") or 0),
            error=str(data.get("error") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


def sync_accepted_game(candidate_dir: Path | str, accepted_dir: Path | str) -> Path:
    """Sync verified candidate into `accepted_dir` while keeping `accepted_dir/.git` history intact."""
    cand = Path(candidate_dir).resolve(strict=True)
    acc = Path(accepted_dir).resolve()
    acc.mkdir(parents=True, exist_ok=True)
    for item in list(acc.iterdir()):
        if item.name == ".git":
            continue
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in cand.iterdir():
        if item.name in {".git", "verification", "verification-snapshots", "node_modules", "__pycache__", ".DS_Store"}:
            continue
        dst = acc / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                dst,
                symlinks=False,
                ignore=shutil.ignore_patterns(".git", "verification", "verification-snapshots", "node_modules", "__pycache__", ".DS_Store"),
            )
        elif item.is_file():
            shutil.copy2(item, dst)
    return acc


@dataclass
class RunState(ContractModel):
    SCHEMA_VERSION = "v2v.loop_state.v1"

    run_dir: str
    idea: str
    engine: str = "threejs"
    style: str = "ancient-ruins"
    rounds: int = 3
    gate_round: int | None = 1
    status: str = "running"  # running | paused_for_manual | paused | failed | completed
    active_stage: str | None = None
    stages: dict[str, StageRecord] = field(default_factory=dict)
    world_snapshots: dict[str, str] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if not isinstance(self.run_dir, str) or not self.run_dir.strip():
            raise ContractError("RunState.run_dir must be non-empty")
        for key in stage_order(self.rounds):
            self.stages.setdefault(key, StageRecord())

    @property
    def root(self) -> Path:
        return Path(self.run_dir)

    @property
    def state_path(self) -> Path:
        return self.root / "run_state.json"

    @property
    def world_state_path(self) -> Path:
        return self.root / "world_state.json"

    @property
    def bootstrap_dir(self) -> Path:
        return self.root / "bootstrap"

    def round_dir(self, round_id: int) -> Path:
        return self.root / "rounds" / f"round-{round_id:03d}"

    def candidate_dir(self, round_id: int) -> Path:
        return self.round_dir(round_id) / "candidate"

    def verify_dir(self, round_id: int) -> Path:
        return self.round_dir(round_id) / "verify"

    @property
    def accepted_game_dir(self) -> Path:
        return self.root / "accepted_game"

    @property
    def delivery_dir(self) -> Path:
        return self.root / "delivery"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunState:
        cls.check_schema(data)
        raw_stages = data.get("stages") or {}
        return cls(
            run_dir=str(data["run_dir"]),
            idea=str(data.get("idea") or ""),
            engine=str(data.get("engine") or "threejs"),
            style=str(data.get("style") or "ancient-ruins"),
            rounds=int(data.get("rounds") or 3),
            gate_round=int(data["gate_round"]) if data.get("gate_round") is not None else None,
            status=str(data.get("status") or "running"),
            active_stage=str(data["active_stage"]) if data.get("active_stage") is not None else None,
            stages={str(k): StageRecord.from_dict(v) for k, v in raw_stages.items()},
            world_snapshots={str(k): str(v) for k, v in (data.get("world_snapshots") or {}).items()},
            schema_version=str(data["schema_version"]),
        )

    @classmethod
    def load_or_create(
        cls,
        run_dir: Path | str,
        *,
        idea: str = "",
        engine: str = "threejs",
        style: str = "ancient-ruins",
        rounds: int = 3,
        gate_round: int | None = 1,
    ) -> RunState:
        root = Path(run_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        path = root / "run_state.json"
        if path.is_file():
            state = cls.load(path)
            if str(root) != state.run_dir:
                state.run_dir = str(root)
            if rounds > state.rounds:
                state.rounds = rounds
                ordered = {key: state.stages.get(key, StageRecord()) for key in stage_order(rounds)}
                for key, rec in state.stages.items():
                    if key not in ordered:
                        ordered[key] = rec
                ordered["deliver"] = StageRecord(status="pending")
                state.stages = ordered
                state.status = "running"
                state.active_stage = state.next_incomplete_stage() or ""
                state.save()
            return state
        if not idea.strip():
            raise ValueError("Provide --idea when starting a new loop run")
        state = cls(
            run_dir=str(root),
            idea=idea.strip(),
            engine=engine,
            style=style,
            rounds=rounds,
            gate_round=gate_round,
        )
        state.save()
        return state

    def save(self) -> Path:
        self.validate_schema()
        payload = asdict(self)
        payload["schema_version"] = self.SCHEMA_VERSION
        return atomic_write_json(self.state_path, payload)

    def load_world_state(self) -> WorldState | None:
        if not self.world_state_path.is_file():
            return None
        return WorldState.load(self.world_state_path)

    def save_world_state(self, world: WorldState, *, snapshot_key: str | None = None) -> Path:
        path = world.save(self.world_state_path)
        if snapshot_key:
            snap_dir = self.root / ".world_snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_path = snap_dir / f"{snapshot_key}.json"
            world.save(snap_path)
            self.world_snapshots[snapshot_key] = str(snap_path)
        return path

    def mark_completed(
        self,
        stage_key: str,
        *,
        input_fp: str,
        artifacts: Mapping[str, str],
        attempts: int = 1,
        output_fp: str = "",
    ) -> None:
        self.stages[stage_key] = StageRecord(
            status="completed",
            input_fingerprint=input_fp,
            output_fingerprint=output_fp,
            artifacts={str(k): str(v) for k, v in artifacts.items()},
            attempts=attempts,
            error="",
            updated_at=utc_now_iso(),
        )
        self.active_stage = stage_key
        self.status = "completed" if stage_key == "deliver" else "running"
        self.save()

    def mark_waiting_manual(self, stage_key: str, *, input_fp: str, error: str = "") -> None:
        rec = self.stages.get(stage_key, StageRecord())
        rec.status = "waiting_manual"
        rec.input_fingerprint = input_fp
        rec.error = error
        rec.updated_at = utc_now_iso()
        self.stages[stage_key] = rec
        self.active_stage = stage_key
        self.status = "paused_for_manual"
        self.save()

    def mark_failed(
        self,
        stage_key: str,
        *,
        input_fp: str,
        error: str,
        artifacts: Mapping[str, str] | None = None,
        attempts: int = 1,
    ) -> None:
        rec = self.stages.get(stage_key, StageRecord())
        rec.status = "failed"
        rec.input_fingerprint = input_fp
        if artifacts:
            rec.artifacts = {str(k): str(v) for k, v in artifacts.items()}
        rec.attempts = attempts
        rec.error = error
        rec.updated_at = utc_now_iso()
        self.stages[stage_key] = rec
        self.active_stage = stage_key
        self.status = "failed"
        self.save()

    def _restore_world_for_stage(self, stage_key: str) -> None:
        if stage_key == "deliver":
            snap_key = f"r{self.rounds - 1}"
        else:
            round_part, _ = stage_key.split(":", 1)
            round_id = int(round_part[1:])
            snap_key = "init" if round_id == 0 else f"r{round_id - 1}"

        snap_file = Path(self.world_snapshots[snap_key]) if snap_key in self.world_snapshots else None
        if snap_file is not None and snap_file.is_file():
            world = WorldState.load(snap_file)
            world.save(self.world_state_path)
            if snap_key == "init":
                if self.accepted_game_dir.exists():
                    shutil.rmtree(self.accepted_game_dir)
            elif world.game_commit and (self.accepted_game_dir / ".git").is_dir():
                subprocess.run(
                    ["git", "-C", str(self.accepted_game_dir), "reset", "--hard", world.game_commit],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "-C", str(self.accepted_game_dir), "clean", "-fd"],
                    check=True,
                    capture_output=True,
                    text=True,
                )

    def invalidate_from(self, stage_key: str) -> list[str]:
        order = stage_order(self.rounds)
        if stage_key not in order:
            raise ValueError(f"Unknown stage key: {stage_key}")
        start_idx = order.index(stage_key)
        invalidated: list[str] = []
        for key in order[start_idx:]:
            rec = self.stages.get(key, StageRecord())
            if rec.status != "pending":
                invalidated.append(key)
            self.stages[key] = StageRecord(status="invalidated", updated_at=utc_now_iso())
        self._restore_world_for_stage(stage_key)
        self.status = "running"
        self.active_stage = stage_key
        self.save()
        return invalidated

    def reconcile_stage(
        self,
        stage_key: str,
        input_fp: str,
        required_outputs: Sequence[Path],
    ) -> bool:
        """Return True iff completed and inputs/outputs remain valid; else invalidate downstream."""
        rec = self.stages.get(stage_key, StageRecord())
        outputs_exist = all(Path(p).exists() for p in required_outputs)
        if rec.status == "completed" and rec.input_fingerprint == input_fp and outputs_exist:
            return True
        if rec.status in {"completed", "waiting_manual", "failed"}:
            self.invalidate_from(stage_key)
        return False

    def next_incomplete_stage(self) -> str | None:
        for key in stage_order(self.rounds):
            if self.stages.get(key, StageRecord()).status != "completed":
                return key
        return None
