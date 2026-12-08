"""Deterministic replay-fidelity metric: does a replay frame look like the reference moment?

Independent LLM reviewers judge replay fidelity, but a review round costs hundreds of
thousands of tokens and its absolute scale drifts between reviewer sessions. This module
scores the same reference/replay frame pairs with a cheap, deterministic image similarity,
so every replay gets a fidelity curve and every review round gets a second signal that
does not drift. It complements the reviewers; it does not replace them.

Both frames of a pair are compared inside one shared mask that drops the HUD margins, the
privacy boxes the importer burnt into the reference, and any other region that stays black
throughout the reference. Three components are measured on a 256x144 thumbnail:

- structure: SSIM of each colour channel over the whole compared region (the evaluator's
  ``visual.ssim`` formula restricted to that region): brightness, contrast and the
  pixel-by-pixel correlation of the two frames;
- edges: a spatial pyramid of gradient-orientation histograms (where the edges are and which
  way they run), which follows camera direction and scene geometry;
- colour: CIELab mean, spread and skew of the compared region (palette and lighting).

Each component distance is divided by its median between moments of the reference itself
that are at least 30 s apart, so every component is measured in units of "an unrelated
moment of this clip". The score is 1 / (1 + mean normalised distance): 1 is identical, 0.5
is no more alike than two unrelated moments of the reference, and lower is worse.

Validation against two independent review rounds, and the alternatives that lost (local
multi-scale SSIM, gridded colour moments, a DINOv2 embedding), are in
docs/research/2026-10-21-replay-fidelity-metric.md.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

from v2v.internal.ffmpeg import ffmpeg_exe
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

METRIC_ID = "replay-frame-similarity.v2"
ANALYSIS_SIZE = (256, 144)
DECODE_SIZE = (640, 360)  # the review pairs' tile size; frames are decoded once at this size
HUD_MARGIN = 0.12
COMPONENTS = ("structure", "edges", "colour")
CALIBRATION_SEPARATION_SECONDS = 30.0
# Median distance between moments of the cyberpunk2077-rescue reference at least 30 s apart
# (36 frames, 561 pairs). Used only when a recording is too short to calibrate itself.
DEFAULT_BASELINES = {"structure": 0.89, "edges": 0.31, "colour": 4.66}
HOW_TO_READ = ("fidelity_metric compares each replay frame with the reference frame at the same time, "
               "ignoring the HUD margins and privacy boxes: 1 = identical, 0.5 = no more alike than two "
               "unrelated moments of the reference, lower = worse. Components: structure (brightness, "
               "contrast and pixel layout), edges (geometry and camera direction), colour (palette and "
               "lighting). It catches a replay in the wrong place, not fine detail: a cheap screen, not "
               "a verdict. Open the sheets for the lowest windows first.")

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the frame

_MIN_CALIBRATION_PAIRS = 6
_BLACK_LEVEL = 10
_BLACK_PERSISTENCE = 0.9
_MIN_FRAMES_FOR_DETECTION = 4
_MAX_DETECTED_MASK = 0.35
_BOX_PAD = 0.015
_C1, _C2 = 0.01 ** 2, 0.03 ** 2
_HOG_BINS = 9
_HOG_GRIDS = ((1, 1), (3, 2), (6, 4))
_BLANK_GRADIENT = 0.002  # mean gradient magnitude (luma per pixel) below which a frame has no edges
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _pool(x: np.ndarray) -> np.ndarray:
    return 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _cells(shape: tuple[int, int], grid: tuple[int, int]) -> np.ndarray:
    height, width = shape
    columns, rows = grid
    return (np.arange(height)[:, None] * rows // height) * columns + np.arange(width)[None, :] * columns // width


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339],
                             [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]], dtype=np.float32)
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


# Frames and masks ---------------------------------------------------------------------------

def thumbnail(image: Any) -> np.ndarray:
    """``ANALYSIS_SIZE`` uint8 RGB array from a path, a PIL image or an RGB array."""
    from PIL import Image

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return thumbnail(opened.convert("RGB"))
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)
        if image.shape[:2] == (ANALYSIS_SIZE[1], ANALYSIS_SIZE[0]):
            return np.ascontiguousarray(image[..., :3])
        image = Image.fromarray(np.ascontiguousarray(image[..., :3]))
    image = image.convert("RGB")
    if image.size != ANALYSIS_SIZE:
        image = image.resize(ANALYSIS_SIZE, Image.Resampling.BOX)
    return np.asarray(image, dtype=np.uint8)


def scene_dropouts(reference: Path | None, candidate: Path, offset: float, seconds: int) -> dict | None:
    """Locate near-black scene frames while the reference is lit, excluding HUD edges."""
    if not reference or not reference.is_file() or not candidate.is_file():
        return None
    rate = 25
    reference_start = max(0.0, -offset)
    duration = seconds - reference_start
    if duration <= 0:
        return None

    def brightness(video: Path, skip: float) -> np.ndarray:
        # Average the interior in RGB. The reference's right-side redaction stays outside this region.
        filters = (f"fps={rate},scale=64:36:flags=area,format=rgb24,"
                   "crop=42:25:4:5,scale=1:1:flags=area,format=rgb24")
        raw = subprocess.run(
            [ffmpeg_exe(), "-v", "error", "-threads", "1", "-ss", str(skip), "-i", str(video),
             "-t", str(duration), "-filter_threads", "1", "-vf", filters,
             "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True, timeout=max(30, seconds),
        ).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).mean(axis=1)

    try:
        actual = brightness(candidate, max(0.0, offset))
        if not actual.size:
            return None
        dark = actual < 2
        count = actual.size
        if dark.any():
            expected = brightness(reference, reference_start)
            count = min(count, expected.size)
            if not count:
                return None
            dark = dark[:count] & (expected[:count] >= 12)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    starts = np.flatnonzero(dark & ~np.r_[False, dark[:-1]])
    ends = np.flatnonzero(dark & ~np.r_[dark[1:], False]) + 1
    return {"sample_rate": rate, "frames_checked": int(count), "unexpected_dark_frames": int(dark.sum()),
            "windows": [[round(reference_start + int(start) / rate, 3), round(reference_start + int(end) / rate, 3)]
                        for start, end in zip(starts[:20], ends[:20])],
            "window_count": len(starts)}


def grab(video: Path, at_seconds: float, size: tuple[int, int] = DECODE_SIZE) -> np.ndarray | None:
    """One RGB frame at ``at_seconds`` (the same FFmpeg seek and scale the review pairs use)."""
    width, height = size
    result = subprocess.run(
        [ffmpeg_exe(), "-loglevel", "error", "-ss", f"{max(0.0, at_seconds):.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=60, check=False)
    if result.returncode or len(result.stdout) < width * height * 3:
        return None
    return np.frombuffer(result.stdout[:width * height * 3], dtype=np.uint8).reshape(height, width, 3)


def recorded_privacy_boxes(session: Path) -> list[Box]:
    """Mask boxes the NitroGen importer drew into the reference, as fractions of the output frame.

    The importer draws them in source-footage pixels before cropping and scaling.
    """
    try:
        render = json.loads((session / "nitrogen" / "import.json").read_text(encoding="utf-8")).get("render") or {}
        crop = render.get("crop") or {}
        x0, y0 = float(crop.get("x", 0)), float(crop.get("y", 0))
        width, height = ((float(crop["width"]), float(crop["height"])) if crop
                         else tuple(float(v) for v in render["sourceSize"]))
        boxes = []
        for box in render.get("masks") or []:
            left, top = (float(box["x"]) - x0) / width, (float(box["y"]) - y0) / height
            right, bottom = left + float(box["width"]) / width, top + float(box["height"]) / height
            if right > 0 and bottom > 0 and left < 1 and top < 1:
                boxes.append((max(0.0, left), max(0.0, top), min(1.0, right), min(1.0, bottom)))
        return boxes
    except (OSError, ValueError, TypeError, KeyError):
        return []


def comparison_mask(reference: Sequence[np.ndarray] = (), boxes: Iterable[Box] = (), *,
                    margin: float = HUD_MARGIN) -> np.ndarray:
    """Pixels both frames are compared on (True): all but the HUD margins and privacy boxes.

    Boxes the importer recorded are padded to cover codec bleed. Regions that stay black in
    nearly every reference thumbnail are privacy boxes burnt into the footage (the game itself
    is never that dark in one place for a whole clip); detection needs a few frames and gives
    up when it would mask most of the frame, as in a clip that really is mostly black.
    """
    width, height = ANALYSIS_SIZE
    masked = np.zeros((height, width), dtype=bool)
    dy, dx = round(height * margin), round(width * margin)
    if dy:
        masked[:dy] = masked[height - dy:] = True
    if dx:
        masked[:, :dx] = masked[:, width - dx:] = True
    for left, top, right, bottom in boxes:
        masked[max(0, math.floor((top - _BOX_PAD) * height)):min(height, math.ceil((bottom + _BOX_PAD) * height)),
               max(0, math.floor((left - _BOX_PAD) * width)):min(width, math.ceil((right + _BOX_PAD) * width))] = True
    if len(reference) >= _MIN_FRAMES_FOR_DETECTION:
        black = np.mean([frame.max(axis=2) <= _BLACK_LEVEL for frame in reference], axis=0) >= _BLACK_PERSISTENCE
        black = _dilate(black, 2)
        if black.mean() <= _MAX_DETECTED_MASK:
            masked |= black
    return ~masked


# Similarity ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameFeatures:
    means: np.ndarray                     # per-channel mean of the compared pixels
    variances: np.ndarray                 # per-channel variance
    centred: np.ndarray                   # (pixels, 3) compared pixels minus their means
    edges: tuple[np.ndarray | None, ...]  # unit orientation histograms per grid; None = no edges
    colour: np.ndarray                    # (channel, moment) CIELab mean, spread, cube-root skew


class FrameSimilarity:
    """Compares reference/replay thumbnails inside one shared mask, calibrated on the reference."""

    def __init__(self, valid: np.ndarray, baselines: Mapping[str, float] | None = None, *,
                 calibration_pairs: int = 0):
        self.valid = valid
        self.baselines = dict(baselines or DEFAULT_BASELINES)
        self.calibration = "reference" if baselines is not None else "default"
        self.calibration_pairs = calibration_pairs
        weight = _pool(valid.astype(np.float32))  # 128x72: fraction of each pooled pixel that is valid
        self._weight = weight
        full = weight >= 0.999
        inner = full.copy()
        inner[1:] &= full[:-1]
        inner[:-1] &= full[1:]
        inner[:, 1:] &= full[:, :-1]
        inner[:, :-1] &= full[:, 1:]
        self._gradient_valid = inner.astype(np.float32)  # a gradient never straddles the mask edge
        self._hog_cells = tuple((_cells(full.shape, grid), grid[0] * grid[1]) for grid in _HOG_GRIDS)

    @classmethod
    def calibrated(cls, reference: Mapping[float, Any], *, boxes: Iterable[Box] = (), margin: float = HUD_MARGIN,
                   separation: float | None = None) -> FrameSimilarity:
        """Mask and component baselines from reference frames keyed by timestamp (seconds)."""
        thumbnails = {float(t): thumbnail(image) for t, image in reference.items()}
        times = sorted(thumbnails)
        valid = comparison_mask([thumbnails[t] for t in times], boxes, margin=margin)
        scorer = cls(valid)
        span = times[-1] - times[0] if times else 0.0
        separation = min(CALIBRATION_SEPARATION_SECONDS, span / 3) if separation is None else separation
        pairs = [(a, b) for index, a in enumerate(times) for b in times[index + 1:]
                 if separation > 0 and b - a >= separation - 1e-6]
        if len(pairs) < _MIN_CALIBRATION_PAIRS:
            return scorer
        features = {t: scorer.features(thumbnails[t]) for t in times}
        distances: dict[str, list[float]] = {name: [] for name in COMPONENTS}
        for a, b in pairs:
            for name, value in scorer.distances(features[a], features[b]).items():
                distances[name].append(value)
        baselines = {name: max(float(np.median(values)), 1e-6) for name, values in distances.items()}
        return cls(valid, baselines, calibration_pairs=len(pairs))

    def features(self, image: Any) -> FrameFeatures:
        rgb = thumbnail(image).astype(np.float32) / 255.0
        pixels = rgb[self.valid]
        means = pixels.mean(axis=0) if len(pixels) else np.zeros(3, dtype=np.float32)
        centred = pixels - means
        weight = self._weight
        # Pool weighted sums, not averages, so masked pixels never bleed into valid ones.
        safe = np.maximum(weight, 1e-6)
        mask = self.valid.astype(np.float32)
        luma = np.where(weight > 0, _pool((rgb @ _LUMA) * mask) / safe, 0.0)
        pooled = np.where(weight[..., None] > 0, _pool(rgb * mask[..., None]) / safe[..., None], 0.0)
        return FrameFeatures(means, (centred ** 2).mean(axis=0) if len(pixels) else means, centred,
                             self._edge_histograms(luma), self._colour_moments(pooled))

    def _edge_histograms(self, luma: np.ndarray) -> tuple[np.ndarray | None, ...]:
        gy, gx = np.gradient(luma)
        magnitude = np.hypot(gx, gy) * self._gradient_valid
        if magnitude.sum() < _BLANK_GRADIENT * max(self._gradient_valid.sum(), 1.0):
            return (None,) * len(self._hog_cells)
        position = (np.arctan2(gy, gx) % np.pi) / (np.pi / _HOG_BINS) - 0.5
        low = np.floor(position)
        upper = position - low
        first = low.astype(np.int64) % _HOG_BINS
        second = (first + 1) % _HOG_BINS
        histograms = []
        for cells, count in self._hog_cells:
            size = count * _HOG_BINS
            histogram = (np.bincount((cells * _HOG_BINS + first).ravel(), (magnitude * (1 - upper)).ravel(), size)
                         + np.bincount((cells * _HOG_BINS + second).ravel(), (magnitude * upper).ravel(), size))
            norm = float(np.linalg.norm(histogram))
            histograms.append(histogram / norm if norm > 0 else None)
        return tuple(histograms)

    def _colour_moments(self, rgb: np.ndarray) -> np.ndarray:
        weight = self._weight.ravel()
        lab = _srgb_to_lab(rgb).reshape(-1, 3)
        total = max(float(weight.sum()), 1e-6)
        mean = (weight[:, None] * lab).sum(axis=0) / total
        deviation = lab - mean
        spread = np.sqrt((weight[:, None] * deviation ** 2).sum(axis=0) / total)
        skew = np.cbrt((weight[:, None] * deviation ** 3).sum(axis=0) / total)
        return np.stack([mean, spread, skew], axis=1)

    def distances(self, a: FrameFeatures, b: FrameFeatures) -> dict[str, float]:
        """Raw component distances (0 = identical)."""
        covariance = (a.centred * b.centred).mean(axis=0) if len(a.centred) else np.zeros(3)
        ssim = (((2 * a.means * b.means + _C1) * (2 * covariance + _C2))
                / ((a.means ** 2 + b.means ** 2 + _C1) * (a.variances + b.variances + _C2)))
        edges = []
        for first, second in zip(a.edges, b.edges):
            if first is None or second is None:
                edges.append(1.0 if first is None and second is None else 0.0)
            else:
                edges.append(float(np.dot(first, second)))
        return {"structure": 1.0 - float(ssim.mean()),
                "edges": 1.0 - float(np.mean(edges)),
                "colour": float(np.abs(a.colour - b.colour).mean())}

    def compare(self, reference: Any, replay: Any) -> dict[str, float]:
        """``score`` in (0, 1] plus each component as 1 / (1 + normalised distance)."""
        first = reference if isinstance(reference, FrameFeatures) else self.features(reference)
        second = replay if isinstance(replay, FrameFeatures) else self.features(replay)
        normalised = {name: value / self.baselines[name] for name, value in self.distances(first, second).items()}
        result = {"score": 1.0 / (1.0 + float(np.mean(list(normalised.values()))))}
        result.update({name: 1.0 / (1.0 + normalised[name]) for name in COMPONENTS})
        return result

    def describe(self) -> dict[str, Any]:
        return {"id": METRIC_ID, "calibration": self.calibration, "calibration_pairs": self.calibration_pairs,
                "baselines": {name: round(value, 4) for name, value in self.baselines.items()},
                "masked_fraction": round(1.0 - float(self.valid.mean()), 3)}


# Calibration and summaries ------------------------------------------------------------------

def calibration_times(duration: float) -> list[float]:
    """Reference timestamps the baselines come from: the whole recording, whatever was replayed."""
    step = 10.0 if duration >= 120 else 5.0 if duration >= 30 else 1.0
    return [index * step for index in range(int(duration // step) + 1)]


def reference_scorer(video: Path, session: Path, duration: float,
                     decoded: Mapping[float, Any] | None = None) -> FrameSimilarity:
    """A scorer calibrated on the reference recording, reusing frames that are already decoded."""
    known = {round(float(t), 3): frame for t, frame in (decoded or {}).items() if frame is not None}
    grid = {}
    for at in calibration_times(duration):
        frame = known.get(round(at, 3))
        if frame is None:
            frame = grab(video, at)
        if frame is not None:
            grid[at] = frame
    return FrameSimilarity.calibrated(grid, boxes=recorded_privacy_boxes(session))


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation with tied ranks averaged; None when undefined."""
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if len(x) != len(y) or len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    _unique, starts, counts = np.unique(values[order], return_index=True, return_counts=True)
    for start, count in zip(starts, counts):
        if count > 1:
            ranks[order[start:start + count]] = start + (count - 1) / 2
    return ranks


def window_summary(samples: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                   key: str = "fidelity_metric") -> list[dict[str, Any]]:
    """Mean and minimum per ``fidelity.replay.*`` window (samples on a boundary count in both)."""
    windows = []
    for row in rows:
        start, end = row["fidelity_window"]
        values = [float(s[key]) for s in samples if s.get(key) is not None and start <= float(s["t"]) <= end]
        windows.append({"id": row["id"], "window": [start, end], "samples": len(values),
                        "mean": round(float(np.mean(values)), 3) if values else None,
                        "min": round(min(values), 3) if values else None})
    return windows


def summarize(scorer: FrameSimilarity, samples: Sequence[Mapping[str, Any]],
              rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The curve's summary: mean over samples and per ``fidelity.replay.*`` window."""
    values = [float(s["fidelity_metric"]) for s in samples if s.get("fidelity_metric") is not None]
    return {**scorer.describe(), "mean": round(float(np.mean(values)), 3) if values else None,
            "samples": len(values), "windows": window_summary(samples, rows), "how_to_read": HOW_TO_READ}
