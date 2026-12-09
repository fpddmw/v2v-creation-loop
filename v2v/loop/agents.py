"""Shared AgentRunner (`CodexRunner` & `ManualRunner`) powering both Video Agent and Coding Agent Stations."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from typing import Protocol, runtime_checkable

from v2v.contracts import Task
from v2v.core.workspace import REPO_ROOT


@dataclass
class AgentRunResult:
    ok: bool
    runner: str
    returncode: int = 0
    log_path: str | None = None
    last_message_path: str | None = None
    notes: str = ""


class ManualPause(RuntimeError):
    """Raised cleanly when ManualRunner requires human or external agent station completion."""

    def __init__(self, *, stage_key: str, task_path: Path, expected_outputs: dict[str, str], instructions: str) -> None:
        super().__init__(instructions)
        self.stage_key = stage_key
        self.task_path = task_path
        self.expected_outputs = expected_outputs
        self.instructions = instructions


@runtime_checkable
class AgentRunner(Protocol):
    name: str

    def run(self, task: Task, task_path: Path, log_dir: Path) -> AgentRunResult:
        """Execute a station `Task` (reads `task_path` & `task.skills`, uses `./bin/v2v`, produces `task.outputs`)."""
        ...


def build_station_skills(station: str, *, round_id: int = 0, engine: str = "threejs") -> list[str]:
    """Resolve static Skill paths for autonomous `video` or `coding` stations."""
    if station == "video":
        skills = [
            "skills/video/director/SKILL.md",
            "skills/video/director/references/matrix-game-2.md",
            "skills/video/director/references/camera-and-continuity.md",
            "skills/video/review/SKILL.md",
            "skills/video/review/references/failure-diagnosis.md",
            "skills/core/video-observation/SKILL.md",
            "skills/core/creation-delta/SKILL.md",
        ]
        if round_id == 0:
            return [
                "skills/video/bootstrap/SKILL.md",
                "skills/video/bootstrap/references/image-prompting.md",
                *skills,
            ]
        return skills

    if station == "coding":
        if engine != "threejs":
            return [
                "skills/INDEX.md",
                "skills/core/builder-discipline/SKILL.md",
                "skills/core/creation-world-seam/SKILL.md",
            ]
        return [
            "skills/core/builder-discipline/SKILL.md",
            "skills/core/creation-world-seam/SKILL.md",
            "skills/engines/threejs/core/SKILL.md",
            "skills/engines/threejs/render-kit/SKILL.md",
            "skills/engines/threejs/spatial-probe/SKILL.md",
            "skills/engines/threejs/verify-loop/SKILL.md",
        ]

    raise ValueError(f"Unknown station {station!r}; expected 'video' or 'coding'")


class ManualRunner:
    """Pause-and-resume station runner accepting outputs created manually or by an external agent."""

    name = "manual"

    def run(self, task: Task, task_path: Path, log_dir: Path) -> AgentRunResult:
        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        missing = {
            k: v
            for k, v in task.outputs.items()
            if not (Path(v).is_file() and Path(v).stat().st_size > 0)
        }
        if not missing:
            return AgentRunResult(ok=True, runner=self.name, notes="All expected station outputs present.")

        instructions_path = log_dir / "MANUAL_INSTRUCTIONS.txt"
        lines = [
            f"Manual station pause: phase={task.phase} round={task.round_id} engine={task.engine}",
            f"Task JSON: {task_path}",
            f"Workspace: {task.workspace_dir}",
            "",
            "Skills to load:",
            *[f"  - {s}" for s in task.skills],
            "",
            "Inputs:",
            *[f"  - {k}: {v}" for k, v in task.inputs.items()],
            "",
            "Missing required outputs (create using ./bin/v2v tools, then run with --resume):",
            *[f"  - {k}: {v}" for k, v in missing.items()],
        ]
        if task.previous_failure:
            lines.extend(["", "Previous failure to repair:", task.previous_failure])
        if task.notes:
            lines.extend(["", "Notes:", *[f"  - {n}" for n in task.notes]])
        instructions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        station = "video" if task.phase in {"bootstrap", "plan", "analyze"} else "coding"
        raise ManualPause(
            stage_key=f"r{task.round_id}:{station}",
            task_path=task_path,
            expected_outputs=dict(task.outputs),
            instructions=f"Manual action required for r{task.round_id}:{station}. See {instructions_path}",
        )


DEFAULT_CODEX_MODEL = "gpt-6.2-sol"
DEFAULT_CODEX_REASONING = "xhigh"
DEFAULT_CODEX_SANDBOX = "danger-full-access"
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_IMAGE_INPUT_PRIORITY = (
    "anchor",
    "source_image",
    "evidence_sheet",
    "contact_sheet",
    "frontier_view_0",
    "frontier_view_1",
    "style_reference_0",
)


def resolve_codex_binary(configured: str | None = None) -> str | None:
    """Resolve an executable Codex CLI binary from config, PATH, or macOS app bundles."""
    candidate = (configured if configured is not None else os.environ.get("V2V_CODEX_BIN", "codex")).strip()
    if not candidate:
        candidate = "codex"
    direct = Path(candidate).expanduser()
    if direct.is_file() and os.access(direct, os.X_OK):
        return str(direct.resolve())
    on_path = shutil.which(candidate)
    if on_path:
        return on_path
    if candidate != "codex":
        return None

    env_cli = (os.environ.get("CODEX_CLI_PATH") or "").strip()
    fallbacks: list[Path] = []
    if env_cli:
        fallbacks.append(Path(env_cli).expanduser())
    fallbacks.append(Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"))
    daemon_releases = sorted(
        Path.home().glob(".codex/packages/app-server-daemon/releases/*/codex"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    )
    fallbacks.extend(daemon_releases)
    for path in fallbacks:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    return None


class CodexRunner:
    """Invoke `codex exec` for one autonomous station session using Task JSON + static Skill paths."""

    name = "codex"

    def __init__(
        self,
        *,
        codex_bin: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        timeout_seconds: int = 1800,
        repo_root: Path | str | None = None,
        full_auto: bool = True,
        sandbox_mode: str | None = None,
        codex_home: str | Path | None = None,
    ) -> None:
        self.codex_bin = (codex_bin or os.environ.get("V2V_CODEX_BIN", "codex")).strip() or "codex"
        self.model = model or os.environ.get("V2V_CODEX_MODEL") or DEFAULT_CODEX_MODEL
        self.reasoning_effort = reasoning_effort or os.environ.get("V2V_CODEX_REASONING") or DEFAULT_CODEX_REASONING
        self.timeout_seconds = int(timeout_seconds)
        self.repo_root = Path(repo_root).resolve() if repo_root else REPO_ROOT
        self.full_auto = bool(full_auto)
        self.sandbox_mode = (
            sandbox_mode
            or os.environ.get("V2V_CODEX_SANDBOX")
            or (DEFAULT_CODEX_SANDBOX if full_auto else "workspace-write")
        )
        env_home = os.environ.get("V2V_CODEX_HOME", "").strip()
        self.codex_home = codex_home or (env_home or None)

    def _subprocess_env(self) -> dict[str, str]:
        """Strip OpenAI API keys so Codex CLI uses subscription auth while keeping image key-file path intact."""
        env = dict(os.environ)
        env.pop("OPENAI_API_KEY", None)
        env.pop("OPENAI_BASE_URL", None)
        if self.codex_home:
            env["CODEX_HOME"] = str(Path(self.codex_home).expanduser().resolve())
        return env

    def _collect_images(self, task: Task) -> list[str]:
        images: list[str] = []
        seen: set[str] = set()
        ordered_keys = [*_IMAGE_INPUT_PRIORITY, *(k for k in task.inputs if k not in _IMAGE_INPUT_PRIORITY)]
        for key in ordered_keys:
            raw = task.inputs.get(key)
            if not isinstance(raw, str) or not raw:
                continue
            path = Path(raw).expanduser()
            if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
                continue
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            images.append(resolved)
            if len(images) >= 4:
                break
        return images

    def build_command(self, task: Task, task_path: Path, last_message_path: Path) -> tuple[list[str], str]:
        cmd = [
            self.codex_bin,
            "--ask-for-approval",
            "never",
            "exec",
            "--sandbox",
            self.sandbox_mode,
            "--color",
            "never",
            "--cd",
            str(self.repo_root),
            "--skip-git-repo-check",
            "--output-last-message",
            str(last_message_path),
        ]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.reasoning_effort:
            cmd.extend(["-c", f"model_reasoning_effort={self.reasoning_effort}"])
        for img in self._collect_images(task):
            cmd.extend(["--image", img])
        cmd.append("-")

        repair_line = (
            "\nPrevious verification failed — inspect task.inputs.verify_summary and task.previous_failure before editing."
            if task.previous_failure
            else ""
        )
        prompt = (
            f"Read AGENTS.md and the Task JSON at `{task_path}`.\n"
            f"Load the static Skill files listed in `task.skills`, inspect `task.inputs`, "
            f"and operate autonomously via `./bin/v2v` inside `task.workspace_dir` until `task.outputs` are complete.\n"
            f"Strictly follow `task.notes` permissions and do not modify `v2v/`, `runtime/`, or `tests/`."
            f"{repair_line}\n"
        )
        return cmd, prompt

    def run(self, task: Task, task_path: Path, log_dir: Path) -> AgentRunResult:
        exe = resolve_codex_binary(self.codex_bin)
        if not exe:
            raise FileNotFoundError(
                f"Codex CLI binary {self.codex_bin!r} not found. "
                "Install `codex`, set V2V_CODEX_BIN, or pass `--runner manual`."
            )
        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "codex.log"
        last_msg_path = log_dir / "codex_last_message.txt"
        cmd, prompt = self.build_command(task, Path(task_path).resolve(), last_msg_path)
        proc = subprocess.run(
            [exe, *cmd[1:]],
            input=prompt,
            env=self._subprocess_env(),
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        combined = (proc.stdout or "") + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
        log_path.write_text(combined, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"CodexRunner exited with status {proc.returncode}. See {log_path}")
        return AgentRunResult(
            ok=True,
            runner=self.name,
            returncode=proc.returncode,
            log_path=str(log_path),
            last_message_path=str(last_msg_path) if last_msg_path.is_file() else None,
        )
