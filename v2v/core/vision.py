"""Core Vision Python API: deterministic video metadata, frame sampling, view geometry, and camera motion."""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageStat

from v2v.contracts import Observation, SampleFrame, VideoMeta, atomic_write_json
from v2v.internal import motion_track as _motion_track, spatial_measure as _spatial_measure
from v2v.internal.ffmpeg import clip_info, ffmpeg_exe


def _resolve_video(video_path: Path | str) -> Path:
    path = Path(video_path).resolve(strict=True)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Video must be an existing regular file: {video_path}")
    return path


def meta(video_path: Path | str, *, video_id: str | None = None) -> VideoMeta:
    """Inspect a video clip and return a validated `VideoMeta` contract object."""
    path = _resolve_video(video_path)
    info = clip_info(path)
    return VideoMeta(
        id=video_id or path.stem,
        path=str(path),
        duration_seconds=round(float(info["duration"]), 6),
        fps=round(float(info["fps"]), 6),
        width=int(info["width"]),
        height=int(info["height"]),
    )


def sample(
    video_path: Path | str,
    *,
    out_dir: Path | str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    count: int = 8,
    crop_box: list[float] | None = None,
    width: int | None = None,
    height: int | None = None,
    allow_upscale: bool = False,
    sheet_path: Path | str | None = None,
) -> dict[str, Any]:
    """Extract evenly spaced PNG frames (and optional contact sheet) with exact FFmpeg PTS timestamps."""
    source = _resolve_video(video_path)
    info = clip_info(source)
    duration = float(info["duration"])
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 24:
        raise ValueError("count must be an integer from 1 through 24")
    start = float(start_seconds)
    end = duration if end_seconds is None else float(end_seconds)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start or end > duration + 0.001:
        raise ValueError(f"sample range must stay within 0–{duration:.3f} seconds")
    end = min(end, duration)
    if crop_box is not None:
        if len(crop_box) != 4 or not (0 <= crop_box[0] < crop_box[2] <= 1 and 0 <= crop_box[1] < crop_box[3] <= 1):
            raise ValueError("crop_box must be normalized [left, top, right, bottom]")

    source_width, source_height = int(info["width"]), int(info["height"])
    source_bounds = (
        [
            math.floor(source_width * crop_box[0]),
            math.floor(source_height * crop_box[1]),
            math.ceil(source_width * crop_box[2]),
            math.ceil(source_height * crop_box[3]),
        ]
        if crop_box is not None
        else [0, 0, source_width, source_height]
    )
    left, top, right, bottom = source_bounds
    native_width, native_height = right - left, bottom - top
    filter_steps: list[str] = []
    if crop_box is not None:
        filter_steps.append(f"crop={native_width}:{native_height}:{left}:{top}:exact=1")
    scales = []
    if width is not None:
        scales.append(int(width) / native_width)
    if height is not None:
        scales.append(int(height) / native_height)
    scale = min(scales) if scales else 1.0
    if not allow_upscale:
        scale = min(scale, 1.0)
    out_w = max(1, round(native_width * scale))
    out_h = max(1, round(native_height * scale))
    if (out_w, out_h) != (native_width, native_height):
        filter_steps.append(f"scale={out_w}:{out_h}:flags=lanczos")
    filters = ("-vf", ",".join([*filter_steps, "showinfo"]))

    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    interval = (end - start) / count
    timestamps = tuple(start + (index + 0.5) * interval for index in range(count))
    ffmpeg = ffmpeg_exe()
    frames: list[dict[str, Any]] = []
    for index, timestamp in enumerate(timestamps):
        millis = round(timestamp * 1000)
        target = target_dir / f"frame-{index:04d}-t{millis:010d}ms.png"
        completed = subprocess.run(
            (
                ffmpeg,
                "-nostdin",
                "-v",
                "info",
                "-copyts",
                "-ss",
                f"{timestamp:.6f}",
                "-i",
                str(source),
                "-frames:v",
                "1",
                "-fps_mode",
                "passthrough",
                *filters,
                "-map_metadata",
                "-1",
                "-y",
                str(target),
            ),
            capture_output=True,
            timeout=120,
            check=False,
        )
        if completed.returncode != 0 or not target.is_file():
            raise RuntimeError("FFmpeg could not extract a video frame")
        stderr = completed.stderr.decode("utf-8", errors="replace")
        actual = re.search(r"\bn:\s*0\s+pts:\s*\S+\s+pts_time:([\d.eE+-]+)", stderr)
        if actual is None:
            raise RuntimeError("FFmpeg did not report the extracted frame timestamp")
        actual_ts = float(actual.group(1))
        with Image.open(target) as extracted:
            image_size = list(extracted.size)
        frames.append(
            {
                "index": index,
                "timestamp_seconds": round(actual_ts, 6),
                "requested_timestamp_seconds": round(timestamp, 6),
                "path": str(target),
                "image_size": image_size,
                "crop_box": crop_box,
                "source_image_size": [source_width, source_height],
                "source_bbox_xyxy": source_bounds,
                "native_image_size": [native_width, native_height],
                "scale_xy": [image_size[0] / native_width, image_size[1] / native_height],
                "upscaled": image_size[0] > native_width or image_size[1] > native_height,
            }
        )

    sheet_written: str | None = None
    if sheet_path is not None and frames:
        sp = Path(sheet_path).resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        cols = min(3, len(frames))
        rows_count = math.ceil(len(frames) / cols)
        sheet = Image.new("RGB", (428 * cols, 263 * rows_count), "#181c20")
        draw = ImageDraw.Draw(sheet)
        for idx, frame in enumerate(frames):
            x, y = 428 * (idx % cols), 263 * (idx // cols)
            with Image.open(frame["path"]) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail((420, 236))
                sheet.paste(thumb, (x, y))
            draw.text((x + 4, y + 240), f"Frame {idx}  {frame['timestamp_seconds']:.2f}s", fill="white")
        sheet.save(sp, quality=93)
        sheet_written = str(sp)

    payload = {
        "video": str(source),
        "out_dir": str(target_dir),
        "start_seconds": round(start, 6),
        "end_seconds": round(end, 6),
        "actual_timestamps": [frame["timestamp_seconds"] for frame in frames],
        "frames": frames,
        **({"sheet": sheet_written} if sheet_written else {}),
    }
    atomic_write_json(target_dir / "frames.json", payload)
    return payload


def _gray_span(source: Path, info: dict[str, Any], start: float, end: float, fps: float, width: int) -> tuple[list[Any], list[float]]:
    import numpy as np

    source_w, source_h = int(info["width"]), int(info["height"])
    height = max(2, round(width * source_h / source_w / 2) * 2)
    completed = subprocess.run(
        (
            ffmpeg_exe(),
            "-nostdin",
            "-v",
            "info",
            "-copyts",
            "-ss",
            f"{start:.6f}",
            "-t",
            f"{end - start:.6f}",
            "-i",
            str(source),
            "-vf",
            f"fps={fps},scale={width}:{height},format=gray,showinfo",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ),
        capture_output=True,
        timeout=180,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("FFmpeg could not decode span for camera motion")
    size = width * height
    count = len(completed.stdout) // size
    frames = [np.frombuffer(completed.stdout[i * size : (i + 1) * size], np.uint8).reshape(height, width) for i in range(count)]
    stderr = completed.stderr.decode("utf-8", errors="replace")
    times = [float(v) for v in re.findall(r"\bn:\s*\d+\s+pts:\s*\S+\s+pts_time:([\d.eE+-]+)", stderr)]
    if len(times) != count:
        times = [start + index / fps for index in range(count)]
    return frames, [max(start, t) for t in times]


def measure_view(
    video_path: Path | str,
    timestamps: Sequence[float],
    *,
    out_dir: Path | str,
    height: int | None = 300,
) -> dict[str, Any]:
    """Estimate horizon, roll, FOV, pitch, and annotated 0..1 grid overlays at 1-8 timestamps."""
    source = _resolve_video(video_path)
    info = clip_info(source)
    duration = float(info["duration"])
    stamps = [float(t) for t in timestamps]
    if not 1 <= len(stamps) <= 8:
        raise ValueError("timestamps must contain 1 to 8 numbers")
    if any(not math.isfinite(t) or not 0 <= t <= duration for t in stamps):
        raise ValueError(f"timestamps must stay within 0–{duration:.3f} seconds")

    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    frames_out: list[dict[str, Any]] = []
    half = 0.0005
    for idx, t in enumerate(stamps):
        centre = min(max(t, half), max(half, duration - half))
        sub = sample(
            source,
            out_dir=target_dir / f"t-{idx:02d}",
            start_seconds=max(0.0, centre - half),
            end_seconds=min(duration, centre + half),
            count=1,
            height=height,
        )
        frame = sub["frames"][0]
        frame_path = Path(frame["path"])
        with Image.open(frame_path) as opened:
            img = opened.convert("RGB")
        view = _spatial_measure.estimate_view(img)
        grid_path = frame_path.with_name(f"{frame_path.stem}-grid.png")
        _spatial_measure.grid_overlay(img).save(grid_path)
        frames_out.append(
            {
                "timestamp_seconds": frame["timestamp_seconds"],
                "path": str(frame_path),
                "grid_path": str(grid_path),
                "image_size": frame["image_size"],
                "view": view,
            }
        )
    return {"video": str(source), "frames": frames_out}


def measure_motion(
    video_path: Path | str,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    hfov_deg: float | None = None,
) -> dict[str, Any]:
    """Measure camera yaw/pitch rotation rates (deg/s) at 6 fps over 0.4-30 s."""
    source = _resolve_video(video_path)
    info = clip_info(source)
    duration = float(info["duration"])
    start = float(start_seconds)
    end = min(duration, duration if end_seconds is None else float(end_seconds))
    if not (0 <= start < end <= duration + 0.001) or not 0.4 <= end - start <= 30.0:
        raise ValueError("measure_motion span must be 0.4–30 seconds inside video duration")
    notes: list[str] = []
    if hfov_deg is not None:
        hfov, fov_source = float(hfov_deg), "caller"
    else:
        probes, probe_times = _gray_span(source, info, start, end, min(6.0, 5.0 / (end - start)), 640)
        readings = []
        for probe, probe_t in zip(probes[:5], probe_times[:5]):
            view = _spatial_measure.estimate_view(Image.fromarray(probe))
            if view["hfov_deg"] is not None and view["confidence"] != "low":
                readings.append((view["hfov_deg"], probe_t))
        values = sorted(v for v, _ in readings)
        agreeing = [v for v in values if sum(abs(v - other) <= 10 for other in values) >= 2]
        if agreeing:
            hfov = agreeing[len(agreeing) // 2]
            fov_source = "estimate_view_median"
        else:
            hfov, fov_source = 60.0, "default"
            notes.append("Assumed hfov 60 deg (no two agreeing VP FOV readings).")
    frames, times = _gray_span(source, info, start, end, 6.0, 384)
    if len(frames) < 2:
        raise RuntimeError("Span decoded to fewer than two frames")
    rates = _spatial_measure.camera_rates(frames, times, hfov)
    samples = [[s["t0"], s["yaw_deg_per_s"], s["pitch_deg_per_s"], s["confident"]] for s in rates["samples"]]
    return {
        "video": str(source),
        "start_seconds": round(start, 3),
        "end_seconds": round(end, 3),
        "sample_fps": 6,
        "hfov_deg": round(hfov, 1),
        "hfov_source": fov_source,
        "summary": rates["summary"],
        "samples_columns": ["t", "yaw_deg_per_s", "pitch_deg_per_s", "confident"],
        "samples": samples,
        "notes": notes,
    }


def motion_track(
    video_path: Path | str,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    fps: float = 6.0,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Extract optical block-flow motion track (pan/tilt/expand/energy/cuts) across the video."""
    source = _resolve_video(video_path)
    track = _motion_track.measure_motion(source, start=start_seconds, end=end_seconds, fps=fps)
    if out_path is not None:
        atomic_write_json(Path(out_path), track)
    return track


def observe(
    video_path: Path | str,
    *,
    round_id: int = 0,
    out_dir: Path | str,
    count: int = 6,
    sample_width: int = 420,
) -> Observation:
    """Run the standard vision observation suite and persist an `Observation` contract (`observation.json`)."""
    source = _resolve_video(video_path)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    vmeta = meta(source)
    sampled = sample(
        source,
        out_dir=out / "frames",
        start_seconds=0.0,
        end_seconds=vmeta.duration_seconds,
        count=count,
        width=sample_width,
        sheet_path=out / "evidence.jpg",
    )
    stamps = [f["timestamp_seconds"] for f in sampled["frames"][::2]]
    view = measure_view(source, stamps, out_dir=out / "view", height=300)
    motion = measure_motion(source, start_seconds=0.0, end_seconds=min(30.0, vmeta.duration_seconds))
    track = motion_track(source, out_path=out / "motion_track.json")
    obs = Observation(
        round_id=round_id,
        video=vmeta,
        frames=[
            SampleFrame(
                index=f["index"],
                timestamp_seconds=f["timestamp_seconds"],
                path=f["path"],
                image_size=f["image_size"],
            )
            for f in sampled["frames"]
        ],
        view=view,
        motion=motion,
        motion_track=track,
        player_camera={"mode": "first_person", "hfov_deg": motion["hfov_deg"], "eye_height_m": 1.65},
    )
    obs.save(out / "observation.json")
    return obs


def check_sanity(observation: Observation | Path | str, *, out_path: Path | str | None = None) -> dict[str, Any]:
    """Run deterministic R2V video decode, pixel variance, and static-camera flicker diagnostics."""
    import numpy as np

    obs = observation if isinstance(observation, Observation) else Observation.load(observation)
    issues: list[str] = []
    vmeta = obs.video
    if vmeta.width < 320 or vmeta.height < 180:
        issues.append(f"video resolution too low ({vmeta.width}x{vmeta.height})")
    if vmeta.duration_seconds < 1.0:
        issues.append(f"video too short ({vmeta.duration_seconds:.2f}s < 1.0s)")
    if len(obs.frames) < 3:
        issues.append(f"too few sampled frames ({len(obs.frames)} < 3)")

    frame_stds: list[float] = []
    first_arr = None
    last_arr = None
    for idx, frame in enumerate(obs.frames):
        fpath = Path(frame.path)
        if not fpath.is_file():
            issues.append(f"missing sampled frame {fpath.name}")
            continue
        with Image.open(fpath) as img:
            rgb = img.convert("RGB")
            stat = ImageStat.Stat(rgb)
            frame_stds.append(float(sum(stat.stddev) / 3.0))
            if idx == 0:
                first_arr = np.asarray(rgb, dtype=np.float32)
            last_arr = np.asarray(rgb, dtype=np.float32)

    mean_std = round(sum(frame_stds) / len(frame_stds), 2) if frame_stds else 0.0
    if frame_stds and mean_std < 6.0:
        issues.append(f"frames appear flat or collapsed (mean RGB std={mean_std:.2f} < 6.0)")

    first_last_diff = 0.0
    if first_arr is not None and last_arr is not None and first_arr.shape == last_arr.shape:
        first_last_diff = round(float(np.mean(np.abs(last_arr - first_arr))), 2)

    motion_summary = (obs.motion or {}).get("summary") or {}
    yaw_total = abs(float(motion_summary.get("yaw_total_deg") or 0.0))
    pitch_total = abs(float(motion_summary.get("pitch_total_deg") or 0.0))

    rows = (obs.motion_track or {}).get("rows") or []
    energy_vals = [float(r.get("energy") or 0.0) for r in rows]
    expand_vals = [abs(float(r.get("expand") or 0.0)) for r in rows]
    pan_vals = [abs(float(r.get("pan") or 0.0)) for r in rows]
    mean_energy = round(sum(energy_vals) / len(energy_vals), 4) if energy_vals else 0.0
    mean_expand = round(sum(expand_vals) / len(expand_vals), 4) if expand_vals else 0.0
    mean_pan = round(sum(pan_vals) / len(pan_vals), 4) if pan_vals else 0.0
    cuts = len((obs.motion_track or {}).get("cuts") or [])

    static_camera_warning = bool(
        yaw_total < 2.0 and pitch_total < 2.0 and mean_expand < 0.03 and mean_pan < 0.03 and mean_energy > 0.05
    )

    payload = {
        "schema_version": "v2v.vision_sanity.v1",
        "ok": len(issues) == 0,
        "issues": issues,
        "diagnostics": {
            "mean_frame_std": mean_std,
            "first_last_diff": first_last_diff,
            "yaw_total_deg": round(yaw_total, 2),
            "pitch_total_deg": round(pitch_total, 2),
            "mean_energy": mean_energy,
            "mean_expand": mean_expand,
            "mean_pan": mean_pan,
            "cuts": cuts,
            "static_camera_warning": static_camera_warning,
        },
    }
    if out_path is not None:
        atomic_write_json(Path(out_path), payload)
    return payload
