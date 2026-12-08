"""Deterministic colour/exposure matching of a build's replay against the reference recording.

``replay_compare`` replays the reference inputs against a build and keeps the capture. Builds never
line up with the reference pixel for pixel, so this module does not fit raw per-pixel pairs: it pools
the unmasked pixels of every reference/replay pair sampled at the same input times inside a window and
matches region statistics in Oklab — lightness quantiles (histogram matching) and, per lightness band,
the mean and covariance of chroma. That covers exposure, tone curve, white balance, split toning and
saturation, but never invents hue swaps from content the build lacks. The grade is baked into a 3D LUT
that a three.js build applies as its last post-processing pass (``.cube`` for ``LUTCubeLoader``, a PNG
strip for ``LUTImageLoader``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Iterator, Sequence

import numpy as np

ANALYSIS_SIZE = (320, 180)
PREVIEW_SIZE = (480, 270)
LUT_SIZE = 17
WINDOW_SECONDS = 30.0
HUD_MARGIN = 0.15
BLACK_LEVEL = 6  # max(R, G, B) at or below this (of 255) counts as black
MAX_CAPTURE_GAP = 0.5  # seconds from a sample to the nearest frame the replay really captured
MAX_SAMPLES = 240
BANDS = 8  # equal-count lightness bands for chroma statistics
FIT_PIXELS = 1_500_000  # pooled pixels per side and fit, at most
_LEVELS = np.linspace(0.005, 0.995, 199)
_TONE_KNOTS = 33
_TONE_SMOOTHING = 2.0
_TONE_PRIOR = 0.5  # pull toward black/white beyond the build's darkest/brightest pixels
_CHROMA_SCALE = (0.5, 2.0)  # bounds on the per-band chroma stretch
_CHROMA_GATE = 3.0  # standard deviations of the build's chroma beyond which the chroma stretch fades out
_GATE_FLOOR = 0.01  # chroma standard deviation floor (Oklab) so a near-uniform build is not all "outside"
_ROWS_PER_SHEET = 6

# Oklab (Björn Ottosson, 2020) from linear sRGB.
_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                 [0.2119034982, 0.6806995451, 0.1073969566],
                 [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                 [1.9779984951, -2.4285922050, 0.4505937099],
                 [0.0259040371, 0.7827717662, -0.8086757660]])
_LMS_INV = np.linalg.inv(_LMS)
_LAB_INV = np.linalg.inv(_LAB)
_LUMA = np.array([0.2126, 0.7152, 0.0722])
# Oklab hue angles of familiar colours, for describing a cast in words.
_HUES = ((29, "red"), (60, "orange"), (110, "yellow"), (142, "green"), (195, "cyan/teal"),
         (264, "blue"), (300, "purple"), (328, "magenta"))


class GradeMatchError(ValueError):
    """An expected failure whose message is safe to show the agent."""


# Colour spaces -------------------------------------------------------------------------------
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0.0031308) ** (1 / 2.4) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Display sRGB in [0, 1] (..., 3) to Oklab (..., 3)."""
    return np.cbrt(srgb_to_linear(rgb) @ _LMS.T) @ _LAB.T


def _oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    return ((lab @ _LAB_INV.T) ** 3) @ _LMS_INV.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Oklab back to display sRGB; out-of-gamut colours lose chroma at constant lightness, not hue."""
    lab = np.array(lab, dtype=np.float64)
    lab[..., 0] = np.clip(lab[..., 0], 0.0, 1.0)
    linear = _oklab_to_linear(lab)
    outside = np.any((linear < -1e-7) | (linear > 1 + 1e-7), axis=-1)
    if outside.any():
        sub = lab[outside]
        low, high = np.zeros(len(sub)), np.ones(len(sub))
        for _ in range(24):
            mid = (low + high) / 2
            trial = _oklab_to_linear(np.concatenate([sub[:, :1], sub[:, 1:] * mid[:, None]], axis=1))
            inside = np.all((trial >= -1e-7) & (trial <= 1 + 1e-7), axis=1)
            low, high = np.where(inside, mid, low), np.where(inside, high, mid)
        sub[:, 1:] *= low[:, None]
        lab[outside] = sub
        linear = _oklab_to_linear(lab)
    return linear_to_srgb(np.clip(linear, 0.0, 1.0))


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Linear-light luminance Y of display sRGB."""
    return srgb_to_linear(rgb) @ _LUMA


def brightness(rgb8: np.ndarray) -> float:
    """Mean 0-255 luma like PIL's ``convert("L")``: the number replay_compare reports."""
    return float(np.mean(rgb8.reshape(-1, 3).astype(np.float64) @ np.array([0.299, 0.587, 0.114])))


# Grade model ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grade:
    """Lightness tone curve plus lightness-dependent chroma transfer, both in Oklab.

    The chroma transfer is a cast shift (difference of band means, applied to every colour like a white
    balance) plus a stretch about the build's band mean (saturation and hue spread). The stretch is only
    trusted near the build's colours and fades out ``gate`` standard deviations away, so a LUT fitted on
    warm beige walls does not extrapolate its stretch onto neutral greys and turn them blue.
    """

    tone_x: np.ndarray  # knots on the build's lightness
    tone_y: np.ndarray  # matched reference lightness
    band_lightness: np.ndarray  # (B,) band centres on the build's lightness
    build_mean: np.ndarray  # (B, 2) chroma means
    reference_mean: np.ndarray  # (B, 2)
    chroma_map: np.ndarray  # (B, 2, 2) symmetric Gaussian transport maps
    build_precision: np.ndarray  # (B, 2, 2) inverse chroma covariance of the build (floored)
    gate: float | None = None

    def apply_oklab(self, lab: np.ndarray) -> np.ndarray:
        lab = np.asarray(lab, dtype=np.float64)
        lightness = lab[..., 0]
        position = np.interp(lightness, self.band_lightness, np.arange(len(self.band_lightness), dtype=np.float64))
        low = np.minimum(np.floor(position).astype(np.intp), len(self.band_lightness) - 1)
        high = np.minimum(low + 1, len(self.band_lightness) - 1)
        weight = (position - low)[..., None]

        def blend(values: np.ndarray) -> np.ndarray:
            fraction = weight.reshape(weight.shape + (1,) * (values.ndim - 2))
            return values[low] * (1 - fraction) + values[high] * fraction

        build_mean = blend(self.build_mean)
        offset = lab[..., 1:] - build_mean
        # reference_mean + map·offset, split into a cast shift (applies to every colour, like white
        # balance) and a stretch about the build's mean (saturation/hue spread), trusted only near it.
        stretch = np.einsum("...ij,...j->...i", blend(self.chroma_map) - np.eye(2), offset)
        if self.gate:
            distance2 = np.einsum("...i,...ij,...j->...", offset, blend(self.build_precision), offset)
            stretch = stretch * np.exp(-distance2 / (2 * self.gate ** 2))[..., None]
        out = np.empty_like(lab)
        out[..., 0] = np.interp(lightness, self.tone_x, self.tone_y)
        out[..., 1:] = lab[..., 1:] + (blend(self.reference_mean) - build_mean) + stretch
        return out

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Grade display sRGB in [0, 1]."""
        return oklab_to_srgb(self.apply_oklab(srgb_to_oklab(rgb)))


def _rank_bands(lightness: np.ndarray, bands: int = BANDS) -> np.ndarray:
    """Equal-count band index per pixel by lightness rank (ties split deterministically)."""
    order = np.argsort(lightness, kind="stable")
    index = np.empty(len(lightness), dtype=np.intp)
    index[order] = np.arange(len(lightness)) * bands // max(1, len(lightness))
    return index


def _band_statistics(lab: np.ndarray, bands: int = BANDS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = _rank_bands(lab[:, 0], bands)
    centres, means, covariances = np.zeros(bands), np.zeros((bands, 2)), np.zeros((bands, 2, 2))
    for band in range(bands):
        members = lab[index == band]
        if len(members) < 8:
            members = lab
        centres[band] = np.median(members[:, 0])
        means[band] = members[:, 1:].mean(axis=0)
        covariances[band] = np.cov(members[:, 1:].T)
    return centres, means, covariances


def _sqrtm(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T


def _transport_map(build: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Linear Monge map between two 2-D Gaussians, with its stretch bounded so noise is not amplified."""
    floor = (0.004 ** 2) * np.eye(2)
    root = _sqrtm(build + floor)
    inverse = np.linalg.inv(root)
    mapping = inverse @ _sqrtm(root @ (reference + floor) @ root) @ inverse
    values, vectors = np.linalg.eigh((mapping + mapping.T) / 2)
    return (vectors * np.clip(values, *_CHROMA_SCALE)) @ vectors.T


def fit_tone_curve(build_lightness: np.ndarray, reference_lightness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth monotone curve through matched lightness quantiles (histogram matching)."""
    x = np.quantile(build_lightness, _LEVELS)
    y = np.quantile(reference_lightness, _LEVELS)
    knots = np.linspace(0.0, 1.0, _TONE_KNOTS)
    step = 1.0 / (_TONE_KNOTS - 1)
    position = np.clip(x, 0.0, 1.0) / step
    left = np.minimum(np.floor(position).astype(np.intp), _TONE_KNOTS - 2)
    fraction = position - left
    design = np.zeros((len(x), _TONE_KNOTS))
    rows = np.arange(len(x))
    design[rows, left] = 1 - fraction
    design[rows, left + 1] = fraction
    second = np.diff(np.eye(_TONE_KNOTS), n=2, axis=0)
    # Beyond the build's darkest and brightest pixels the curve heads straight for black and white
    # instead of extrapolating (frames outside this window may hold such colours).
    anchors = [(0.0, 0.0)] + [(a, b) for a, b in ((x[0], y[0]), (x[-1], y[-1])) if 0.0 < a < 1.0] + [(1.0, 1.0)]
    anchors = [anchors[0]] + [point for previous, point in zip(anchors, anchors[1:]) if point[0] > previous[0]]
    target = np.interp(knots, [a for a, _ in anchors], [b for _, b in anchors])
    prior = np.where((knots >= x[0] - step) & (knots <= x[-1] + step), 0.0, _TONE_PRIOR)
    lhs = design.T @ design + _TONE_SMOOTHING * second.T @ second + np.diag(prior)
    values = np.linalg.solve(lhs, design.T @ y + prior * target)
    return knots, np.maximum.accumulate(np.clip(values, 0.0, 1.0))


def fit_grade(build_lab: np.ndarray, reference_lab: np.ndarray) -> Grade:
    """Fit the grade that maps the build's colour statistics onto the reference's."""
    tone_x, tone_y = fit_tone_curve(build_lab[:, 0], reference_lab[:, 0])
    centres, build_mean, build_cov = _band_statistics(build_lab)
    _, reference_mean, reference_cov = _band_statistics(reference_lab)
    centres = centres + np.arange(len(centres)) * 1e-6  # np.interp needs increasing points
    maps = np.stack([_transport_map(build_cov[band], reference_cov[band]) for band in range(len(centres))])
    precision = np.linalg.inv(build_cov + (_GATE_FLOOR ** 2) * np.eye(2))
    return Grade(tone_x, tone_y, np.maximum.accumulate(centres), build_mean, reference_mean, maps, precision,
                 _CHROMA_GATE)


def exposure_and_gamma(build_rgb: np.ndarray, reference_rgb: np.ndarray) -> tuple[float, float]:
    """Stops between the median luminances, and gamma of Y_ref ≈ k·Y_build^gamma over the 5-95 % quantiles.

    The power law is fitted on cube-root luminance (the same exponent), so crushed or noisy near-black
    pixels have little leverage, unlike a log-log fit.
    """
    build_y, reference_y = luminance(build_rgb), luminance(reference_rgb)
    levels = np.linspace(0.05, 0.95, 37)
    x, y = np.cbrt(np.quantile(build_y, levels)), np.cbrt(np.quantile(reference_y, levels))
    gamma, best = 1.0, math.inf
    for candidate in np.exp(np.linspace(math.log(0.25), math.log(4.0), 241)):
        powered = x ** candidate
        scale = float(powered @ y) / max(float(powered @ powered), 1e-12)
        residual = float(np.sum((y - scale * powered) ** 2))
        if residual < best:
            gamma, best = float(candidate), residual
    stops = math.log2(max(float(np.median(reference_y)), 1e-5) / max(float(np.median(build_y)), 1e-5))
    return round(stops, 2), round(gamma, 2)


def lightness_levels(lab: np.ndarray) -> dict[str, float]:
    """Black point, median and white point (2 / 50 / 98 % lightness quantiles, Oklab ×100)."""
    black, median, white = np.quantile(lab[:, 0], (0.02, 0.5, 0.98))
    return {"black": round(100 * float(black), 1), "median": round(100 * float(median), 1),
            "white": round(100 * float(white), 1)}


# LUTs ----------------------------------------------------------------------------------------
def bake_lut(grade: Grade, size: int = LUT_SIZE) -> np.ndarray:
    """Sample the grade on a size³ lattice, indexed ``lut[r, g, b]``."""
    axis = np.linspace(0.0, 1.0, size)
    lattice = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.clip(grade.apply(lattice), 0.0, 1.0).reshape(size, size, size, 3)


def apply_lut(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Trilinear lookup, what the GPU does with the LUT: rgb (..., 3) in [0, 1]."""
    size = lut.shape[0]
    position = np.clip(rgb, 0.0, 1.0) * (size - 1)
    base = np.minimum(np.floor(position).astype(np.intp), size - 2)
    fraction = position - base
    r, g, b = base[..., 0], base[..., 1], base[..., 2]
    fr, fg, fb = fraction[..., 0:1], fraction[..., 1:2], fraction[..., 2:3]

    def along_red(dg: int, db: int) -> np.ndarray:
        return lut[r, g + dg, b + db] * (1 - fr) + lut[r + 1, g + dg, b + db] * fr

    near = along_red(0, 0) * (1 - fg) + along_red(1, 0) * fg
    far = along_red(0, 1) * (1 - fg) + along_red(1, 1) * fg
    return near * (1 - fb) + far * fb


def write_cube(path: Path, lut: np.ndarray, title: str) -> Path:
    """Adobe/Resolve .cube: red changes fastest; three's LUTCubeLoader reads it as (x, y, z) = (r, g, b)."""
    size = lut.shape[0]
    rows = lut.transpose(2, 1, 0, 3).reshape(-1, 3)
    body = "\n".join(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows)
    path.write_text(f'TITLE "{title.replace(chr(34), "")}"\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\n'
                    f"DOMAIN_MAX 1 1 1\n{body}\n", encoding="ascii")
    return path


def write_lut_strip(path: Path, lut: np.ndarray) -> Path:
    """Horizontal strip for three's LUTImageLoader (flip = false): tile = blue, column = red, row = green."""
    from PIL import Image

    size = lut.shape[0]
    strip = lut.transpose(1, 2, 0, 3).reshape(size, size * size, 3)
    Image.fromarray(np.round(strip * 255).astype(np.uint8), "RGB").save(path)
    return path


# Statistics ----------------------------------------------------------------------------------
def _w1(a: np.ndarray, b: np.ndarray, levels: np.ndarray = _LEVELS) -> float:
    """1-D Wasserstein-1 distance from matched quantiles."""
    return float(np.mean(np.abs(np.quantile(a, levels) - np.quantile(b, levels))))


def distances(reference_lab: np.ndarray, lab: np.ndarray) -> dict[str, float]:
    """Luminance: W1 of Oklab lightness. Colour: chroma W1 per rank-matched lightness band, sliced over
    12 hue directions, so 'teal highlights where the reference has warm ones' counts. Both ×100."""
    directions = np.stack([np.cos(np.arange(12) * np.pi / 12), np.sin(np.arange(12) * np.pi / 12)], axis=1)
    levels = np.linspace(0.01, 0.99, 50)
    reference_bands, bands = _rank_bands(reference_lab[:, 0]), _rank_bands(lab[:, 0])
    colour = 0.0
    for band in range(BANDS):
        reference_ab = reference_lab[reference_bands == band, 1:] @ directions.T
        ab = lab[bands == band, 1:] @ directions.T
        colour += np.mean([_w1(reference_ab[:, k], ab[:, k], levels) for k in range(len(directions))])
    return {"luminance": round(100 * _w1(reference_lab[:, 0], lab[:, 0]), 2),
            "colour": round(100 * float(colour) / BANDS, 2)}


def _hue_name(da: float, db: float) -> str:
    angle = math.degrees(math.atan2(db, da)) % 360
    return min(_HUES, key=lambda hue: min(abs(angle - hue[0]), 360 - abs(angle - hue[0])))[1]


def describe_cast(reference_lab: np.ndarray, build_lab: np.ndarray) -> dict[str, dict[str, Any]]:
    """How the reference differs per tonal range: chroma shift (Oklab ×100), its hue, saturation ratio."""
    reference_thirds, build_thirds = _rank_bands(reference_lab[:, 0], 3), _rank_bands(build_lab[:, 0], 3)
    cast = {}
    for third, name in enumerate(("shadows", "midtones", "highlights")):
        reference = reference_lab[reference_thirds == third, 1:]
        build = build_lab[build_thirds == third, 1:]
        shift = reference.mean(axis=0) - build.mean(axis=0)
        saturation = np.hypot(*reference.T).mean() / max(np.hypot(*build.T).mean(), 1e-6)
        cast[name] = {
            "shift_ab": [round(100 * float(shift[0]), 1), round(100 * float(shift[1]), 1)],
            "reference_is": ("about the same hue" if np.hypot(*shift) < 0.006
                             else f"shifted toward {_hue_name(*shift)}"),
            "saturation_ratio": round(float(saturation), 2),
        }
    return cast


# Frames --------------------------------------------------------------------------------------
def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _decode_options(video: Path) -> str:
    """scale-filter options decoding with the video's own YUV matrix and range, as a browser does."""
    probe = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                           timeout=60, check=False)
    stream = next((line for line in probe.stderr.splitlines() if "Video:" in line), "")
    matrix = "bt709" if "bt709" in stream else "bt601"  # untagged (Playwright's VP8) is BT.601
    full = "yuvj" in stream or "(pc" in stream
    return f"in_color_matrix={matrix}:in_range={'pc' if full else 'tv'}"


def read_frame(video: Path, seconds: float, size: tuple[int, int], options: str) -> np.ndarray | None:
    """One RGB frame (H, W, 3) at ``seconds`` (accurate seek), or None past the end."""
    width, height = size
    result = subprocess.run(
        [_ffmpeg(), "-nostdin", "-loglevel", "error", "-threads", "1", "-ss", f"{max(0.0, seconds):.3f}",
         "-i", str(video), "-frames:v", "1", "-vf", f"scale={width}:{height}:flags=area:{options}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=120, check=False)
    if result.returncode != 0 or len(result.stdout) != width * height * 3:
        return None
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)


def replay_timing(replay_dir: Path, report: dict) -> tuple[float, np.ndarray]:
    """(offset, capture times): replay video time = clip time + offset; captures on the clip clock."""
    stamps = replay_dir / "frame_timestamps.jsonl"
    times = np.array([int(json.loads(line).get("time_ns", 0)) / 1e9
                      for line in (stamps.read_text(encoding="utf-8").splitlines() if stamps.is_file() else [])
                      if line.strip()])
    times.sort()
    offset = report.get("video_offset_seconds")
    if offset is None:  # replay_compare before it recorded the offset: same rule, first capture is video t = 0
        offset = -float(times[0]) if times.size else 0.0
    return float(offset), times


def privacy_boxes(frames: np.ndarray, *, persistence: float = 0.9, min_area: float = 0.0015,
                  min_fill: float = 0.7) -> list[tuple[float, float, float, float]]:
    """Rectangles that stay pure black through the clip (privacy masks, letterbox bars), as fractions."""
    if len(frames) < 3:
        return []
    black = (frames.max(axis=-1) <= BLACK_LEVEL).mean(axis=0) >= persistence
    height, width = black.shape
    boxes = []
    for ys, xs in _components(black):
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        if len(xs) < min_area * width * height or len(xs) < min_fill * (x1 - x0) * (y1 - y0):
            continue
        boxes.append((round(x0 / width, 4), round(y0 / height, 4), round(x1 / width, 4), round(y1 / height, 4)))
    return boxes


def _components(mask: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """4-connected components of a boolean image as (ys, xs) index arrays."""
    seen = np.zeros(mask.shape, dtype=bool)
    height, width = mask.shape
    for start_y, start_x in zip(*np.nonzero(mask)):
        if seen[start_y, start_x]:
            continue
        seen[start_y, start_x] = True
        stack, ys, xs = [(int(start_y), int(start_x))], [], []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        yield np.array(ys), np.array(xs)


def analysis_mask(size: tuple[int, int], boxes: Sequence[tuple[float, float, float, float]],
                  margin: float) -> np.ndarray:
    """True where pixels are compared: inside the HUD margin and outside every black box."""
    width, height = size
    keep = np.zeros((height, width), dtype=bool)
    mx, my = round(margin * width), round(margin * height)
    keep[my:height - my, mx:width - mx] = True
    pad = 2  # compression ringing around box edges
    for x0, y0, x1, y1 in boxes:
        keep[max(0, math.floor(y0 * height) - pad):math.ceil(y1 * height) + pad,
             max(0, math.floor(x0 * width) - pad):math.ceil(x1 * width) + pad] = False
    return keep


# Orchestration -------------------------------------------------------------------------------
@dataclass
class Pair:
    t: float
    window: int
    reference: np.ndarray | None
    build: np.ndarray | None
    skipped: str = ""


def default_windows(duration: float, length: float = WINDOW_SECONDS) -> list[tuple[float, float]]:
    """Consecutive windows of ``length`` seconds; a short tail joins the previous window."""
    edges = list(np.arange(0.0, duration, length)) + [duration]
    if len(edges) > 2 and edges[-1] - edges[-2] < length / 3:
        edges.pop(-2)
    return [(round(float(a), 3), round(float(b), 3)) for a, b in zip(edges, edges[1:])]


def _normalise_windows(windows: Sequence[Sequence[float]] | None, duration: float) -> list[tuple[float, float]]:
    if not windows:
        return default_windows(duration)
    result = []
    for window in windows:
        if len(window) != 2:
            raise GradeMatchError("each window must be [start_seconds, end_seconds]")
        start, end = max(0.0, float(window[0])), min(duration, float(window[1]))
        if end - start < 1.0:
            raise GradeMatchError(f"window {list(window)} is shorter than 1 s inside the replayed {duration:g} s")
        result.append((start, end))
    if len(result) > 24:
        raise GradeMatchError("at most 24 windows")
    return result


def sample_times(windows: Sequence[tuple[float, float]], every: float, duration: float,
                 phase: float = 0.0) -> list[tuple[float, int]]:
    """(clip time, window index) every ``every`` seconds inside each window, starting ``phase`` in."""
    samples = []
    for index, (start, end) in enumerate(windows):
        t = start + phase
        while t < end and t <= duration - 0.25:
            samples.append((round(t, 3), index))
            t += every
    return samples


def collect_pairs(reference_video: Path, build_video: Path, samples: Sequence[tuple[float, int]], *,
                  offset: float, capture_times: np.ndarray, size: tuple[int, int] = ANALYSIS_SIZE,
                  workers: int = 4) -> list[Pair]:
    """Reference and replay frames at the same clip times; replay frames from capture gaps are skipped."""
    reference_options, build_options = _decode_options(reference_video), _decode_options(build_video)

    def load(sample: tuple[float, int]) -> Pair:
        t, window = sample
        if capture_times.size:
            nearest = float(np.min(np.abs(capture_times - t)))
            if nearest > MAX_CAPTURE_GAP:
                return Pair(t, window, None, None, f"replay captured no frame within {nearest:.1f} s")
        reference = read_frame(reference_video, t, size, reference_options)
        build = read_frame(build_video, t + offset, size, build_options)
        if reference is None or build is None:
            return Pair(t, window, reference, build, "no decodable frame at this time")
        return Pair(t, window, reference, build)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(load, samples))


def _pooled(arrays: Sequence[np.ndarray]) -> np.ndarray:
    pooled = np.concatenate(arrays) if arrays else np.zeros((0, 3))
    stride = max(1, math.ceil(len(pooled) / FIT_PIXELS))
    return pooled[::stride].astype(np.float64)


def _graded_lab(frame: np.ndarray, keep: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return srgb_to_oklab(apply_lut(frame[keep] / 255.0, lut))


def grade_match(replay_dir: Path, reference_video: Path, output_dir: Path, *,
                windows: Sequence[Sequence[float]] | None = None, every_seconds: float = 2.0,
                hud_margin: float = HUD_MARGIN, lut_size: int = LUT_SIZE, workers: int = 4,
                display_root: Path | None = None) -> dict[str, Any]:
    """Fit global and per-window grades for one replay_compare output and write LUTs plus a report."""
    started = time.monotonic()
    replay_dir, output_dir = Path(replay_dir), Path(output_dir)
    report_path = replay_dir / "report.json"
    build_video = next((path for path in (replay_dir / "recording.webm", replay_dir / "candidate.webm")
                        if path.is_file()), None)
    if not report_path.is_file() or build_video is None:
        raise GradeMatchError("replay_dir must be a replay_compare output with report.json and recording.webm")
    if not Path(reference_video).is_file():
        raise GradeMatchError("the reference recording is missing")
    if not 0.5 <= float(every_seconds) <= 30:
        raise GradeMatchError("every_seconds must be between 0.5 and 30")
    if not 0.0 <= float(hud_margin) <= 0.3:
        raise GradeMatchError("hud_margin must be between 0 and 0.3")
    replay_report = json.loads(report_path.read_text(encoding="utf-8"))
    offset, capture_times = replay_timing(replay_dir, replay_report)
    duration = float(replay_report.get("replayed_seconds") or (capture_times[-1] if capture_times.size else 0))
    spans = _normalise_windows(windows, duration)
    samples = sample_times(spans, float(every_seconds), duration)
    if len(samples) > MAX_SAMPLES:
        raise GradeMatchError(f"{len(samples)} samples; raise every_seconds or narrow the windows "
                              f"(at most {MAX_SAMPLES})")
    pairs = collect_pairs(Path(reference_video), build_video, samples, offset=offset,
                          capture_times=capture_times, workers=workers)
    loaded = [pair for pair in pairs if not pair.skipped]
    if len(loaded) < 2:
        raise GradeMatchError("fewer than two reference/replay frame pairs could be read")
    boxes = privacy_boxes(np.stack([pair.reference for pair in loaded]))
    boxes += [box for box in privacy_boxes(np.stack([pair.build for pair in loaded])) if box not in boxes]
    keep = analysis_mask(ANALYSIS_SIZE, boxes, float(hud_margin))
    if keep.mean() < 0.05:
        raise GradeMatchError("black boxes and the HUD margin leave under 5 % of the frame to compare")
    for pair in loaded:
        for side in (pair.reference, pair.build):
            if (side[keep].max(axis=-1) <= BLACK_LEVEL).mean() > 0.97:
                pair.skipped = "black frame (fade, loading or empty capture)"
    usable = [pair for pair in loaded if not pair.skipped]
    if len(usable) < 2:
        raise GradeMatchError("fewer than two usable frame pairs after skipping black frames")
    reference_lab = {id(pair): srgb_to_oklab(pair.reference[keep] / 255.0).astype(np.float32) for pair in usable}
    build_lab = {id(pair): srgb_to_oklab(pair.build[keep] / 255.0).astype(np.float32) for pair in usable}

    def fit(members: Sequence[Pair]) -> np.ndarray:
        return bake_lut(fit_grade(_pooled([build_lab[id(pair)] for pair in members]),
                                  _pooled([reference_lab[id(pair)] for pair in members])), lut_size)

    def held_out(fold_a: Sequence[Pair], fold_b: Sequence[Pair]) -> dict[int, np.ndarray]:
        """Each pair graded by a LUT fitted on the other fold, so 'after' is not scored on its own fit."""
        graded = {}
        for held, rest in ((fold_a, fold_b), (fold_b, fold_a)):
            if held and rest:
                lut = fit(rest)
                graded.update({id(pair): _graded_lab(pair.build, keep, lut) for pair in held})
        return graded

    def scored(folds: Sequence[Sequence[Pair]], graded: dict[int, np.ndarray] | None = None
               ) -> dict[str, float] | None:
        """Distances to the reference per fold, averaged: pooling both folds would let one fold's
        over-correction cancel the other's under-correction. None when no fold was held out."""
        source = build_lab if graded is None else graded
        scores = [distances(_pooled([reference_lab[id(pair)] for pair in fold]),
                            _pooled([source[id(pair)] for pair in fold]))
                  for fold in folds if fold and all(id(pair) in source for pair in fold)]
        if not scores:
            return None
        return {key: round(float(np.mean([score[key] for score in scores])), 2) for key in scores[0]}

    def statistics(members: Sequence[Pair], folds: Sequence[Sequence[Pair]]) -> dict[str, Any]:
        reference, build = (_pooled([lab[id(pair)] for pair in members]) for lab in (reference_lab, build_lab))
        stops, gamma = exposure_and_gamma(_pooled([pair.build[keep] for pair in members]) / 255.0,
                                          _pooled([pair.reference[keep] for pair in members]) / 255.0)
        return {
            "exposure_stops": stops, "gamma": gamma,
            "lightness": {"reference": lightness_levels(reference), "build": lightness_levels(build)},
            "brightness": {"reference": round(float(np.mean([brightness(p.reference[keep]) for p in members])), 1),
                           "build": round(float(np.mean([brightness(p.build[keep]) for p in members])), 1)},
            "reference_vs_build": describe_cast(reference, build),
            "distance_before": scored(folds),
        }

    members_of = {index: [pair for pair in usable if pair.window == index] for index in range(len(spans))}
    # Two folds of alternate samples inside every window, so both folds cover every zone.
    global_folds = ([pair for members in members_of.values() for pair in members[0::2]],
                    [pair for members in members_of.values() for pair in members[1::2]])
    global_held = held_out(*global_folds)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "windows").mkdir(exist_ok=True)
    global_lut = fit(usable)
    shown = (lambda path: _display(path, display_root))
    window_reports, window_luts = [], {}
    for index, (start, end) in enumerate(spans):
        members = members_of[index]
        entry: dict[str, Any] = {"window": [start, end], "samples": len(members)}
        if len(members) < 2:
            entry["note"] = "fewer than two usable pairs; no grade fitted for this window"
            window_reports.append(entry)
            continue
        window_luts[index] = lut = fit(members)
        stem = f"w{index + 1:02d}_{start:g}-{end:g}s"
        folds = (members[0::2], members[1::2])
        entry.update({
            **statistics(members, folds),
            "distance_after_global_lut": scored(folds, global_held),
            "distance_after_window_lut": scored(folds, held_out(*folds)),
            "cube": shown(write_cube(output_dir / "windows" / f"{stem}.cube", lut, f"grade_match {stem}")),
            "png": shown(write_lut_strip(output_dir / "windows" / f"{stem}.png", lut)),
        })
        window_reports.append(entry)
    _recommend_zones(window_reports)
    summary = {
        **statistics(usable, global_folds),
        "distance_after_global_lut": scored(global_folds, global_held),
        "cube": shown(write_cube(output_dir / "grade.cube", global_lut, "grade_match global")),
        "png": shown(write_lut_strip(output_dir / "grade-lut.png", global_lut)),
    }
    sheets = _preview_sheets(reference_video, build_video, usable, spans, offset, global_lut, window_luts,
                             window_reports, output_dir)
    zoned = [entry for entry in window_reports if entry.get("own_grade")]
    report = {
        "schema": "gamedevbench.grade-match.v1",
        "replay_dir": shown(replay_dir), "reference": shown(Path(reference_video)),
        "video_offset_seconds": round(offset, 3), "every_seconds": float(every_seconds),
        "lut_size": lut_size, "wall_seconds": round(time.monotonic() - started, 1),
        "masked": {"hud_margin": float(hud_margin), "black_boxes": [list(box) for box in boxes],
                   "kept_fraction": round(float(keep.mean()), 3)},
        "pairs": {"sampled": len(pairs), "used": len(usable),
                  "skipped": [{"t": pair.t, "reason": pair.skipped} for pair in pairs if pair.skipped]},
        "global": summary,
        "windows": window_reports,
        "per_zone_recommended": bool(zoned),
        "preview_sheets": [shown(path) for path in sheets],
        "how_to_read": (
            "exposure_stops > 0: the reference is brighter (median luminance, in stops); gamma < 1: the "
            "reference's darks sit higher relative to its brights (haze, lifted blacks), > 1: deeper contrast. "
            "lightness: black/median/white points (Oklab L ×100). reference_vs_build: chroma shift per tonal "
            "range (Oklab ×100) and saturation ratio. Distances are Oklab ×100 (luminance = lightness W1, "
            "colour = chroma W1 per lightness band), averaged over two halves of alternate samples; 'after' grades "
            "each half with a LUT fitted on the other half, so it is not scored on its own fit. Colours your build "
            "did not show only get the overall cast shift, so refit after changing lights. A LUT cannot add "
            "bloom, haze, emissive lights or missing objects: if 'after' stays far apart, fix lighting and content."),
        "how_to_apply": (
            "Copy the .cube into your project's assets and add it as the LAST post-processing pass, after "
            "OutputPass (the LUT maps displayed sRGB colours): `const {texture3D} = await new "
            "LUTCubeLoader().loadAsync(url); composer.addPass(new LUTPass({lut: texture3D}));` with three's own "
            "addons vendored into lib/ (no new dependencies); keep the HUD out of the pass. In your own final "
            f"shader instead: `texture(lut, rgb * {lut_size - 1}.0 / {lut_size}.0 + 0.5 / {lut_size}.0).rgb` "
            "with `uniform sampler3D lut` = that texture3D. LUTImageLoader reads the PNG strip but needs "
            "`document`; in a worker use the .cube. "
            + ("Windows differ strongly (own_grade marks those one shared LUT serves badly): rerun with your "
               "zones' time ranges as windows and switch the LUT per zone."
               if zoned else "One global LUT fits all windows about as well as per-window LUTs.")),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _recommend_zones(entries: list[dict[str, Any]]) -> None:
    """Flag windows whose own LUT clearly beats the global one: they want a per-zone grade."""
    for entry in entries:
        if not entry.get("distance_after_window_lut") or not entry.get("distance_after_global_lut"):
            continue
        own = sum(entry["distance_after_window_lut"].values())
        shared = sum(entry["distance_after_global_lut"].values())
        entry["own_grade"] = shared > 0 and (shared - own) / shared >= 0.25 and shared - own >= 1.0


def _display(path: Path, root: Path | None) -> str:
    path = Path(path).resolve()
    if root is not None and path.is_relative_to(Path(root).resolve()):
        return path.relative_to(Path(root).resolve()).as_posix()
    return str(path)


def _preview_sheets(reference_video: Path, build_video: Path, pairs: Sequence[Pair],
                    windows: Sequence[tuple[float, float]], offset: float, global_lut: np.ndarray,
                    window_luts: dict[int, np.ndarray], entries: Sequence[dict], output_dir: Path,
                    size: tuple[int, int] = PREVIEW_SIZE) -> list[Path]:
    """One row per window (its middle sample): reference | build | build + global LUT | + window LUT."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=15)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    reference_options, build_options = _decode_options(reference_video), _decode_options(build_video)
    rows = []
    for index in range(len(windows)):
        members = [pair for pair in pairs if pair.window == index]
        if not members:
            continue
        t = members[len(members) // 2].t
        reference = read_frame(reference_video, t, size, reference_options)
        build = read_frame(build_video, t + offset, size, build_options)
        if reference is None or build is None:
            continue
        graded = [np.round(apply_lut(build / 255.0, global_lut) * 255).astype(np.uint8)]
        if index in window_luts:
            graded.append(np.round(apply_lut(build / 255.0, window_luts[index]) * 255).astype(np.uint8))
        rows.append((index, t, [reference, build, *graded]))
    labels = ("REFERENCE", "BUILD (replay)", "BUILD + global LUT", "BUILD + window LUT")
    width, height = size
    sheets = []
    for first in range(0, len(rows), _ROWS_PER_SHEET):
        chunk = rows[first:first + _ROWS_PER_SHEET]
        sheet = Image.new("RGB", (width * 4, height * len(chunk)), (14, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for row, (index, t, tiles) in enumerate(chunk):
            start, end = windows[index]
            for column, tile in enumerate(tiles):
                x, y = column * width, row * height
                sheet.paste(Image.fromarray(tile, "RGB"), (x, y))
                text = f"{labels[column]}  w{index + 1:02d} {start:g}-{end:g}s  t={t:g}s"
                if column == 3 and entries[index].get("own_grade"):
                    text += "  (own grade)"
                draw.rectangle([x, y, x + width, y + 20], fill=(0, 0, 0))
                draw.text((x + 5, y + 2), text, fill=(255, 220, 0), font=font)
        path = output_dir / f"preview-{first // _ROWS_PER_SHEET + 1:02d}.jpg"
        sheet.save(path, quality=86)
        sheets.append(path)
    return sheets


def _parse_windows(text: str) -> list[list[float]] | None:
    if not text:
        return None
    try:
        return [[float(value) for value in part.split("-", 1)] for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("windows look like 0-30,30-95") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit a colour grade from a replay_compare output.")
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="the reference recording.mp4")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=_parse_windows, default=None, help="e.g. 0-30,30-95 (seconds)")
    parser.add_argument("--every", type=float, default=2.0)
    parser.add_argument("--hud-margin", type=float, default=HUD_MARGIN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    report = grade_match(args.replay_dir, args.reference, args.output, windows=args.windows,
                         every_seconds=args.every, hud_margin=args.hud_margin, workers=args.workers)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
