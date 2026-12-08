"""Resolve external session videos."""

from __future__ import annotations

import json
from pathlib import Path

VIDEO_SUFFIXES = {".webm", ".mp4", ".mkv", ".mov"}


def session_video(session: Path) -> Path:
    session = Path(session)
    metadata_path = session / "session_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    filename = (metadata.get("video") or {}).get("filename")
    candidates = [session / filename] if isinstance(filename, str) else []
    candidates += [session / f"recording{suffix}" for suffix in (".webm", ".mp4", ".mkv", ".mov")]
    for path in candidates:
        if (
            (path.parent == session or path.parent.resolve() == session.resolve())
            and not path.is_symlink()
            and path.suffix.lower() in VIDEO_SUFFIXES
            and path.is_file()
        ):
            return path
    raise ValueError("Session has no supported recording video (WebM, MP4, MKV or MOV)")
