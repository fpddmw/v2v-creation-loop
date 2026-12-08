"""Isolated subprocesses, cross-process file locks, and heavy-job slot limiting."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO, Callable, Iterator, Mapping, Sequence

DRAIN_SECONDS = 5
LIMIT_ENV = "V2V_HEAVY_JOB_LIMIT"
LEGACY_LIMIT_ENV = "GBB_HEAVY_JOB_LIMIT"
LOCK_DIR_ENV = "V2V_LOCK_DIR"
LEGACY_LOCK_DIR_ENV = "GBB_HEAVY_JOB_LOCK_DIR"
DEFAULT_LIMIT = 1
REPLAY_SLOTS = "headless-replay"
POLL_SECONDS = 0.5
REPORT_EVERY_SECONDS = 30.0
_TICKET_GRACE_SECONDS = 5.0
_DEFAULT_LOCK_DIR = Path(__file__).resolve().parents[2] / "runs" / ".locks"
_held = threading.local()


def process_group_options() -> dict[str, object]:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_process_group(process: subprocess.Popen) -> None:
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        process.kill()
    except OSError:
        pass


def drain(process: subprocess.Popen) -> tuple[str, str]:
    try:
        stdout, stderr = process.communicate(timeout=DRAIN_SECONDS)
    except subprocess.TimeoutExpired:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()
        stdout = stderr = ""
    return stdout or "", stderr or ""


def run_isolated(
    argv: Sequence[str],
    timeout: float,
    *,
    input: str | None = None,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run `argv` in its own process group and kill the whole group on timeout."""
    process = subprocess.Popen(
        list(argv),
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=None if cwd is None else str(cwd),
        env=None if env is None else dict(env),
        **process_group_options(),
    )
    try:
        stdout, stderr = process.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_group(process)
        stdout, stderr = drain(process)
        raise subprocess.TimeoutExpired(process.args, timeout, output=stdout, stderr=stderr) from None
    except BaseException:
        kill_process_group(process)
        drain(process)
        raise
    if check and process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, list(argv), stdout, stderr)
    return subprocess.CompletedProcess(list(argv), process.returncode, stdout, stderr)


def tail(text: str | bytes | None, limit: int = 300) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:limit] if lines else ""


def _try_lock(stream: BinaryIO) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(stream: BinaryIO) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def exclusive_file_lock(path: Path, *, timeout: float = 60) -> Iterator[None]:
    """Hold an exclusive lock on `path` across processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        deadline = time.monotonic() + timeout
        while True:
            if _try_lock(stream):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"{path.name} is still locked after {timeout:g} s")
            time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(stream)


class HeavyJobQueueTimeout(TimeoutError):
    """No heavy-job slot became free within `max_wait_seconds`."""


@dataclass
class HeavyJobSlot:
    name: str
    index: int
    label: str
    waited_seconds: float = 0.0
    queued_behind: list[str] = field(default_factory=list)


def lock_dir() -> Path:
    raw = os.environ.get(LOCK_DIR_ENV) or os.environ.get(LEGACY_LOCK_DIR_ENV)
    return Path(raw).expanduser() if raw else _DEFAULT_LOCK_DIR


def configured_limit() -> int:
    raw = str(os.environ.get(LIMIT_ENV) or os.environ.get(LEGACY_LIMIT_ENV) or "").strip()
    if not raw:
        return DEFAULT_LIMIT
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    return DEFAULT_LIMIT


def _open_lock_file(path: Path) -> BinaryIO:
    stream = path.open("a+b")
    if os.name == "nt" and stream.tell() == 0:
        stream.write(b"\0")
        stream.flush()
    return stream


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid() or os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_record(path: Path) -> dict[str, Any] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _running(directory: Path) -> list[dict[str, Any]]:
    records = (_read_record(path) for path in sorted(directory.glob("slot-*.json")))
    return [record for record in records if record and _pid_alive(record.get("pid"))]


def _live_tickets(queue: Path, own: str) -> list[str]:
    names: list[str] = []
    for path in sorted(queue.glob("*.ticket")):
        if path.name != own:
            try:
                fresh = time.time() - path.stat().st_mtime < _TICKET_GRACE_SECONDS
            except FileNotFoundError:
                continue
            if not fresh:
                try:
                    with path.open("rb") as stream:
                        dead = _try_lock(stream)
                        if dead:
                            _unlock(stream)
                    if dead:
                        path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
        names.append(path.name)
    return names


@contextmanager
def heavy_job(
    label: str,
    *,
    name: str = REPLAY_SLOTS,
    limit: int | None = None,
    root: Path | None = None,
    on_wait: Callable[[str], None] | None = None,
    max_wait_seconds: float | None = None,
    poll_seconds: float = POLL_SECONDS,
    report_every_seconds: float = REPORT_EVERY_SECONDS,
) -> Iterator[HeavyJobSlot]:
    """Serialize heavy headless browser replays across processes."""
    report = on_wait or (lambda msg: print(msg, file=sys.stderr, flush=True))
    resolved_root = (root or lock_dir()).expanduser()
    key = (str(resolved_root.resolve()), name)
    held: dict[tuple[str, str], HeavyJobSlot] = getattr(_held, "slots", None) or {}
    _held.slots = held
    if key in held:
        yield held[key]
        return
    limit = limit or configured_limit()
    directory = resolved_root / name
    queue = directory / "queue"
    try:
        queue.mkdir(parents=True, exist_ok=True)
        ticket_name = f"{time.time_ns():020d}-{os.getpid()}-{secrets.token_hex(4)}.ticket"
        ticket_path = queue / ticket_name
        ticket = ticket_path.open("x+b")
    except OSError:
        yield HeavyJobSlot(name, -1, label)
        return

    started = time.monotonic()
    slot_stream: BinaryIO | None = None
    slot = HeavyJobSlot(name, -1, label)
    try:
        _try_lock(ticket)
        ticket.write(json.dumps({"pid": os.getpid(), "label": label}).encode("utf-8"))
        ticket.flush()
        next_report = 0.0
        while slot_stream is None:
            tickets = _live_tickets(queue, ticket_name)
            position = tickets.index(ticket_name) if ticket_name in tickets else 0
            if position < limit:
                for index in range(limit):
                    stream = _open_lock_file(directory / f"slot-{index}.lock")
                    if _try_lock(stream):
                        slot_stream, slot.index = stream, index
                        break
                    stream.close()
            if slot_stream is not None:
                break
            waited = time.monotonic() - started
            current = _running(directory)
            for record in current:
                desc = f"pid {record.get('pid')} {record.get('label') or 'heavy job'}"
                if desc not in slot.queued_behind:
                    slot.queued_behind.append(desc)
            if max_wait_seconds is not None and waited >= max_wait_seconds:
                raise HeavyJobQueueTimeout(f"No {name} slot became free within {int(max_wait_seconds)} s")
            if waited >= next_report:
                report(f"Queued for {name} slot ({position} ahead).")
                next_report = waited + report_every_seconds
            time.sleep(poll_seconds)
    finally:
        _unlock(ticket)
        ticket.close()
        ticket_path.unlink(missing_ok=True)

    slot.waited_seconds = round(time.monotonic() - started, 1)
    record_path = directory / f"slot-{slot.index}.json"
    record = {
        "pid": os.getpid(),
        "label": label,
        "name": name,
        "slot": slot.index,
        "started_unix": round(time.time(), 3),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "waited_seconds": slot.waited_seconds,
    }
    try:
        tmp = directory / f".slot-{slot.index}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
        os.replace(tmp, record_path)
    except OSError:
        pass
    held[key] = slot
    try:
        yield slot
    finally:
        held.pop(key, None)
        if (_read_record(record_path) or {}).get("pid") == os.getpid():
            record_path.unlink(missing_ok=True)
        _unlock(slot_stream)
        slot_stream.close()


__all__ = [
    "HeavyJobQueueTimeout",
    "HeavyJobSlot",
    "configured_limit",
    "drain",
    "exclusive_file_lock",
    "heavy_job",
    "kill_process_group",
    "lock_dir",
    "process_group_options",
    "run_isolated",
    "tail",
]
