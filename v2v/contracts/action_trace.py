"""Action schedule and time-synchronized browser input trace contracts (`v2v.action_trace.v1`)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, ClassVar, Mapping

from .base import ContractError, ContractModel, atomic_write_json, read_json, utc_now_iso

SESSION_SCHEMA = "gamegym.browser.session.v1"
MOVEMENT_KEYS = {
    "idle": (0, 0, 0, 0),
    "forward": (1, 0, 0, 0),
    "back": (0, 1, 0, 0),
    "left": (0, 0, 1, 0),
    "right": (0, 0, 0, 1),
    "forward_left": (1, 0, 1, 0),
    "forward_right": (1, 0, 0, 1),
}
YAW_RATES = {"still": 0.0, "gentle_left": -0.04, "left": -0.1, "gentle_right": 0.04, "right": 0.1}
PITCH_RATES = {"still": 0.0, "gentle_down": -0.04, "down": -0.1, "gentle_up": 0.04, "up": 0.1}


@dataclass
class ActionSegment:
    movement: str
    yaw: str = "still"
    pitch: str = "still"
    weight: int = 1

    def __post_init__(self) -> None:
        if self.movement not in MOVEMENT_KEYS:
            raise ContractError(f"Unsupported movement {self.movement!r}")
        if self.yaw not in YAW_RATES:
            raise ContractError(f"Unsupported yaw {self.yaw!r}")
        if self.pitch not in PITCH_RATES:
            raise ContractError(f"Unsupported pitch {self.pitch!r}")
        if type(self.weight) is not int or not 1 <= self.weight <= 8:
            raise ContractError("ActionSegment.weight must be an integer in [1, 8]")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionSegment:
        return cls(
            movement=str(data["movement"]),
            yaw=str(data.get("yaw") or "still"),
            pitch=str(data.get("pitch") or "still"),
            weight=data.get("weight", 1),  # type: ignore[arg-type]
        )


@dataclass
class ActionSchedule(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.action_schedule.v1"

    keyboard: list[list[int]]
    mouse: list[list[float]]
    latent_frames: int = 15
    fps: float = 12.0
    goal: str = ""
    segments: list[ActionSegment] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if self.latent_frames <= 0 or self.latent_frames % 3:
            raise ContractError("ActionSchedule.latent_frames must be a positive multiple of 3")
        expected = 4 * (self.latent_frames - 1) + 1
        if len(self.keyboard) != expected or len(self.mouse) != expected:
            raise ContractError(f"ActionSchedule rows must have length {expected}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionSchedule:
        cls.check_schema(data)
        return cls(
            keyboard=[list(row) for row in data["keyboard"]],
            mouse=[list(row) for row in data["mouse"]],
            latent_frames=int(data.get("latent_frames", 15)),
            fps=float(data.get("fps", 12.0)),
            goal=str(data.get("goal") or ""),
            segments=[ActionSegment.from_dict(item) for item in data.get("segments") or []],
            schema_version=str(data["schema_version"]),
        )


@dataclass
class ActionTrace(ContractModel):
    SCHEMA_VERSION: ClassVar[str] = "v2v.action_trace.v1"

    events: list[dict[str, Any]]
    fps: float
    duration_seconds: float
    mouse_deg_per_px: float = 0.1
    mouse_calibration: list[dict[str, Any]] = field(default_factory=list)
    origin: str = "matrix-game"
    width: int = 640
    height: int = 352
    audio: bool = False
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate_schema()
        if not any(event.get("event") in {"key_press", "mouse_move"} for event in self.events):
            raise ContractError("ActionTrace must contain at least one key_press or mouse_move event")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionTrace:
        cls.check_schema(data)
        return cls(
            events=[dict(event) for event in data["events"]],
            fps=float(data["fps"]),
            duration_seconds=float(data["duration_seconds"]),
            mouse_deg_per_px=float(data.get("mouse_deg_per_px", 0.1)),
            mouse_calibration=[dict(row) for row in data.get("mouse_calibration") or []],
            origin=str(data.get("origin") or "matrix-game"),
            width=int(data.get("width", 640)),
            height=int(data.get("height", 352)),
            audio=bool(data.get("audio", False)),
            schema_version=str(data["schema_version"]),
        )

    def to_gamegym_session(self, video_path: Path | str, session_dir: Path | str, *, title: str = "", url: str = "") -> Path:
        """Materialize a standard GameGym replay session directory (`input.jsonl` + `session_metadata.json`)."""
        from v2v.internal.ffmpeg import clip_info

        clip = Path(video_path)
        session = Path(session_dir)
        info = clip_info(clip)
        session.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clip, session / "recording.mp4")
        now = utc_now_iso()
        fps = float(info["fps"] or self.fps or 12.0)
        duration = float(info["duration"] or self.duration_seconds)
        rate = f"{fps:g}"
        metadata = {
            "schema": SESSION_SCHEMA,
            "status": "complete",
            "mode": "import",
            "created_at_utc": now,
            "completed_at_utc": now,
            "started_at": now,
            "source": {
                "kind": "gameplay",
                "creation_origin": self.origin,
                "title": title or clip.stem,
                "url": url,
            },
            "viewport": {"width": int(info["width"]), "height": int(info["height"])},
            "video": {
                "filename": "recording.mp4",
                "format": "mp4",
                "audio": bool(info["audio"]),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "duration_seconds": duration,
                "frame_count": round(duration * fps),
                "frame_rate": rate,
            },
            "timing": {
                "duration_seconds": duration,
                "source_duration_seconds": duration,
                "frame_rate": rate,
                "time_origin": "first frame of the clip; frame i starts at i / frame_rate seconds",
            },
            "input": {
                "event_count": len(self.events),
                "event_counts": dict(Counter(row["event"] for row in self.events)),
                "device": "keyboard_mouse",
                "derived_from": (
                    "test fixture action schedule and measured fixture video motion"
                    if self.origin == "fixture"
                    else "Matrix-Game conditioning and measured video motion"
                ),
                "mouse_deg_per_px": self.mouse_deg_per_px,
                "mouse_calibration": self.mouse_calibration,
            },
        }
        atomic_write_json(session / "session_metadata.json", metadata)
        (session / "input.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.events), encoding="utf-8"
        )
        return session

    @classmethod
    def from_gamegym_session(cls, session_dir: Path | str) -> ActionTrace:
        root = Path(session_dir)
        metadata = read_json(root / "session_metadata.json")
        events = [
            json.loads(line)
            for line in (root / "input.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        video = metadata.get("video") or {}
        timing = metadata.get("timing") or {}
        inp = metadata.get("input") or {}
        viewport = metadata.get("viewport") or {}
        fps = float(video.get("frame_rate") or timing.get("frame_rate") or 12.0)
        duration = float(timing.get("duration_seconds") or video.get("duration_seconds") or 0.0)
        return cls(
            events=events,
            fps=fps,
            duration_seconds=duration,
            mouse_deg_per_px=float(inp.get("mouse_deg_per_px") or 0.1),
            mouse_calibration=[dict(row) for row in inp.get("mouse_calibration") or []],
            origin=str((metadata.get("source") or {}).get("creation_origin") or "matrix-game"),
            width=int(viewport.get("width") or video.get("width") or 640),
            height=int(viewport.get("height") or video.get("height") or 352),
            audio=bool(video.get("audio") or False),
        )
