"""World model provider SDK (Matrix-Game local/SSH + test fixtures)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any, Protocol, runtime_checkable

from v2v.contracts.base import atomic_write_json, read_json, sha256_file


@dataclass
class RolloutResult:
    video_path: Path
    provider: str
    model: str
    seed: int
    latent_frames: int
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class WorldModelProvider(Protocol):
    name: str

    def preflight(self) -> dict[str, Any]:
        """Validate configuration and host readiness for this world-model provider."""
        ...

    def rollout(
        self,
        anchor: Path,
        actions: Path,
        out_dir: Path,
        *,
        latent_frames: int = 15,
        seed: int = 42,
        timeout_seconds: int = 1800,
    ) -> RolloutResult:
        """Generate an exploration video clip from `anchor` and `actions`."""
        ...


def _ssh_cmd(host: str, command: str) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command]


def _run_logged(command: list[str], log_path: Path, *, timeout: int = 1800) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as handle:
        proc = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    if proc.returncode:
        raise RuntimeError(f"{command[0]} exited {proc.returncode}. See {log_path}")


def _video_filename(result_json: Path) -> str:
    name = read_json(result_json)["video"]
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+\.mp4", name):
        raise ValueError("Expected a relative MP4 filename in Matrix-Game result.json")
    return name


class _MatrixBase:
    MODEL_NAME = "Matrix-Game 2.0 Universal"

    def __init__(
        self,
        *,
        matrix_dir: str | Path | None = None,
        checkpoint: str | Path | None = None,
        vae_dir: str | Path | None = None,
        python_bin: str | None = None,
    ) -> None:
        self.matrix_dir = str(matrix_dir or os.environ.get("MATRIX_GAME_DIR", "")).strip()
        self.checkpoint = str(checkpoint or os.environ.get("MATRIX_GAME_CHECKPOINT", "")).strip()
        self.vae_dir = str(vae_dir or os.environ.get("MATRIX_GAME_VAE_DIR", "")).strip()
        self.python_bin = (python_bin or os.environ.get("MATRIX_GAME_PYTHON", "python")).strip()

    def _require_paths(self) -> tuple[str, str, str]:
        if not all((self.matrix_dir, self.checkpoint, self.vae_dir)):
            raise ValueError("Set MATRIX_GAME_DIR, MATRIX_GAME_CHECKPOINT, and MATRIX_GAME_VAE_DIR")
        return self.matrix_dir, self.checkpoint, self.vae_dir

    def _preflight_python_cmd(self, paths: tuple[str, str, str]) -> list[str]:
        return [
            self.python_bin,
            "-c",
            "from pathlib import Path; import sys, torch; "
            "root, ckpt, vae = map(Path, sys.argv[1:]); "
            "assert (root / 'inference.py').is_file(), 'Matrix-Game inference.py missing'; "
            "assert ckpt.is_file(), 'Universal checkpoint missing'; "
            "assert (vae / 'Wan2.1_VAE.pth').is_file(), 'Wan VAE missing'; "
            "assert torch.cuda.is_available(), 'CUDA unavailable'",
            *paths,
        ]


class MatrixGameLocalProvider(_MatrixBase):
    name = "matrix-local"

    def preflight(self) -> dict[str, Any]:
        raw = self._require_paths()
        resolved = tuple(str(Path(p).expanduser().resolve()) for p in raw)
        cmd = self._preflight_python_cmd(resolved)
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if proc.returncode:
            raise RuntimeError(f"Matrix-Game local preflight failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return {"ok": True, "provider": self.name, "matrix_dir": resolved[0]}

    def rollout(
        self,
        anchor: Path,
        actions: Path,
        out_dir: Path,
        *,
        latent_frames: int = 15,
        seed: int = 42,
        timeout_seconds: int = 1800,
    ) -> RolloutResult:
        matrix_dir, checkpoint, vae_dir = (str(Path(p).expanduser().resolve()) for p in self._require_paths())
        anchor = Path(anchor).resolve(strict=True)
        actions = Path(actions).resolve(strict=True)
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        results_dir = out_dir / "matrix"
        results_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "matrix.log"
        driver = Path(__file__).with_name("matrix_driver.py")
        atomic_write_json(
            out_dir / "inference.json",
            {
                "model": self.MODEL_NAME,
                "provider": self.name,
                "seed": seed,
                "latent_frames": latent_frames,
                "anchor_sha256": sha256_file(anchor),
                "actions_sha256": sha256_file(actions),
            },
        )
        _run_logged(
            [
                self.python_bin,
                str(driver),
                "--upstream",
                matrix_dir,
                "--checkpoint",
                checkpoint,
                "--vae-dir",
                vae_dir,
                "--latent-frames",
                str(latent_frames),
                "--seed",
                str(seed),
                "--anchor",
                str(anchor),
                "--actions",
                str(actions),
                "--output",
                str(results_dir),
            ],
            log_path,
            timeout=timeout_seconds,
        )
        video = results_dir / _video_filename(results_dir / "result.json")
        if not video.is_file() or not video.stat().st_size:
            raise RuntimeError(f"Matrix-Game did not write {video}")
        return RolloutResult(video_path=video, provider=self.name, model=self.MODEL_NAME, seed=seed, latent_frames=latent_frames)


class MatrixGameSSHProvider(_MatrixBase):
    name = "matrix-ssh"

    def __init__(
        self,
        ssh_host: str | None = None,
        *,
        matrix_dir: str | Path | None = None,
        checkpoint: str | Path | None = None,
        vae_dir: str | Path | None = None,
        python_bin: str | None = None,
    ) -> None:
        super().__init__(matrix_dir=matrix_dir, checkpoint=checkpoint, vae_dir=vae_dir, python_bin=python_bin)
        self.ssh_host = str(ssh_host or os.environ.get("MATRIX_GAME_SSH", "")).strip()

    def _validate_remote(self) -> tuple[str, str, str]:
        paths = self._require_paths()
        if not self.ssh_host or not re.fullmatch(r"[\w.][\w.@-]*", self.ssh_host):
            raise ValueError("Matrix SSH target must be a valid host alias or user@host")
        if any(not p.startswith("/") for p in paths):
            raise ValueError("Remote Matrix-Game paths must be absolute")
        return paths

    def preflight(self) -> dict[str, Any]:
        paths = self._validate_remote()
        cmd = shlex.join(self._preflight_python_cmd(paths))
        proc = subprocess.run(
            _ssh_cmd(self.ssh_host, cmd), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
        )
        if proc.returncode:
            raise RuntimeError(f"Matrix-Game SSH preflight failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return {"ok": True, "provider": self.name, "ssh_host": self.ssh_host, "matrix_dir": paths[0]}

    def rollout(
        self,
        anchor: Path,
        actions: Path,
        out_dir: Path,
        *,
        latent_frames: int = 15,
        seed: int = 42,
        timeout_seconds: int = 1800,
    ) -> RolloutResult:
        matrix_dir, checkpoint, vae_dir = self._validate_remote()
        anchor = Path(anchor).resolve(strict=True)
        actions = Path(actions).resolve(strict=True)
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        results_dir = out_dir / "matrix"
        results_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "matrix.log"
        driver = Path(__file__).with_name("matrix_driver.py")
        atomic_write_json(
            out_dir / "inference.json",
            {
                "model": self.MODEL_NAME,
                "provider": self.name,
                "ssh_host": self.ssh_host,
                "seed": seed,
                "latent_frames": latent_frames,
                "anchor_sha256": sha256_file(anchor),
                "actions_sha256": sha256_file(actions),
            },
        )
        remote = subprocess.check_output(
            _ssh_cmd(self.ssh_host, "mktemp -d /tmp/v2v-creation.XXXXXXXX"),
            text=True,
            timeout=30,
        ).strip()
        if not re.fullmatch(r"/tmp/v2v-creation\.[A-Za-z0-9]+", remote):
            raise RuntimeError("Matrix host returned an invalid temporary directory")
        scp = ["scp", "-q", "-o", "BatchMode=yes"]
        try:
            _run_logged([*scp, str(driver), str(anchor), str(actions), f"{self.ssh_host}:{remote}/"], log_path, timeout=120)
            command = [
                self.python_bin,
                f"{remote}/matrix_driver.py",
                "--upstream",
                matrix_dir,
                "--checkpoint",
                checkpoint,
                "--vae-dir",
                vae_dir,
                "--latent-frames",
                str(latent_frames),
                "--seed",
                str(seed),
                "--anchor",
                f"{remote}/{anchor.name}",
                "--actions",
                f"{remote}/{actions.name}",
                "--output",
                f"{remote}/output",
            ]
            _run_logged(_ssh_cmd(self.ssh_host, shlex.join(command)), log_path, timeout=timeout_seconds)
            _run_logged([*scp, f"{self.ssh_host}:{remote}/output/result.json", str(results_dir)], log_path, timeout=120)
            name = _video_filename(results_dir / "result.json")
            _run_logged([*scp, f"{self.ssh_host}:{remote}/output/{name}", str(results_dir)], log_path, timeout=120)
        finally:
            try:
                _run_logged(_ssh_cmd(self.ssh_host, f"rm -rf -- {shlex.quote(remote)}"), log_path, timeout=30)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                with log_path.open("a", encoding="utf-8") as handle:
                    print(f"Remote temporary directory cleanup failed: {exc}", file=handle)
        video = results_dir / name
        if not video.is_file() or not video.stat().st_size:
            raise RuntimeError(f"Matrix-Game did not write {video}")
        return RolloutResult(video_path=video, provider=self.name, model=self.MODEL_NAME, seed=seed, latent_frames=latent_frames)


class FixtureVideoProvider:
    name = "fixture"

    def __init__(self, fixture_path: Path | str) -> None:
        self.fixture_path = Path(fixture_path).resolve(strict=True)

    def preflight(self) -> dict[str, Any]:
        return {"ok": self.fixture_path.is_file(), "provider": self.name, "fixture_path": str(self.fixture_path)}

    def rollout(
        self,
        anchor: Path,
        actions: Path,
        out_dir: Path,
        *,
        latent_frames: int = 15,
        seed: int = 42,
        timeout_seconds: int = 1800,
    ) -> RolloutResult:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "rollout.mp4"
        shutil.copy2(self.fixture_path, target)
        atomic_write_json(
            out_dir / "inference.json",
            {
                "model": "fixture-video",
                "provider": self.name,
                "source": str(self.fixture_path),
                "seed": seed,
                "latent_frames": latent_frames,
                "anchor_sha256": sha256_file(anchor) if Path(anchor).is_file() else None,
                "actions_sha256": sha256_file(actions) if Path(actions).is_file() else None,
            },
        )
        return RolloutResult(video_path=target, provider=self.name, model="fixture-video", seed=seed, latent_frames=latent_frames)
