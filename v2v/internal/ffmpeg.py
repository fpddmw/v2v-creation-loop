"""FFmpeg discovery, PATH shimming for GameGym workers, and clip inspection."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any


def ffmpeg_exe() -> str:
    """Return bundled `imageio_ffmpeg` binary path (falling back to `ffmpeg` on PATH)."""
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise RuntimeError("No ffmpeg executable found (install imageio-ffmpeg or system ffmpeg)")


def ensure_ffmpeg_on_path(work_dir: Path) -> None:
    """Expose bundled `imageio-ffmpeg` as `ffmpeg` on PATH when the host lacks a system binary."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
        if not exe.is_file():
            return
        bin_dir = (Path(work_dir) / ".bin").resolve()
        bin_dir.mkdir(parents=True, exist_ok=True)
        shim = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not shim.exists():
            try:
                shim.symlink_to(exe)
            except OSError:
                shutil.copy2(exe, shim)
                shim.chmod(0o755)
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception:  # noqa: BLE001 - best-effort fallback
        return


def clip_info(clip: Path | str) -> dict[str, Any]:
    """Read width, height, fps, duration, and audio presence via `imageio_ffmpeg`."""
    import imageio_ffmpeg

    target = Path(clip)
    reader = imageio_ffmpeg.read_frames(str(target))
    try:
        meta = next(reader)
    finally:
        reader.close()
    width, height = (int(value) for value in meta["size"])
    fps = float(meta.get("fps") or 30.0)
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(target))
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frames": int(frames),
        "duration": float(seconds),
        "audio": bool(meta.get("audio_codec")),
        "source_size": [width, height],
    }
