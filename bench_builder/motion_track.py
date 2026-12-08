"""Motion track: how the picture moves over time, measured the same way on a reference video and a replay.

The still-frame comparisons look at one frame every few seconds, so a build can match every sampled frame
and still turn the wrong way, crawl where the reference sprints, or miss every cut. This module reduces a
video to a small table of motion per time step and compares two such tables.

Method. One FFmpeg process decodes the video to 160x90 grey frames at ``fps * SUBSTEPS`` (12 per second by
default). For each pair of consecutive frames a 6x4 grid of 32x32 blocks inside the HUD margins is matched
to the next frame by phase correlation, each block on its own. A whole-frame phase correlation at half
size only supplies a starting offset for fast turns; it is never the measurement, because one global shift
is a poor camera yaw on 3D scenes with parallax. The field of block shifts is then fitted, with outlier
blocks dropped, by

    shift(x, y) = (tx, ty) + e * (x, y)          (x, y) from the frame centre

which gives per time step:

- ``pan``    -tx: frame-widths per second. POSITIVE = the picture content moves LEFT = the camera turns
             RIGHT (or the view strafes right). Negative = camera turns left.
- ``tilt``   +ty: frame-widths per second. Positive = the content moves DOWN = the camera tilts UP.
- ``expand`` e: 1/s. Positive = the content flows outward from the centre = moving forward or zooming in.
- ``energy`` the median block speed, frame-widths per second: how much the picture moves at all.
- ``spread`` the median distance of a block from the fitted field (same unit): parallax, moving objects.
- ``confidence`` the share of blocks that found themselves in the next frame (0 when too few did to fit a
  field); ``change`` the mean absolute luma change between the two frames (0..1), which exists even when
  no block matches.
- ``cut``    the picture jumped: it changed far more than just before or just after, and hardly any block
             found itself in the next frame.

``compare_motion`` puts both tracks into one-second bins on the reference clock and scores how well the
turning, the forward motion, the amount of motion, the still moments and the cuts agree, in units of how
much unrelated moments of the reference itself disagree (as replay_fidelity does for still frames).

Limits, stated plainly:

- It measures the picture, not the camera. Strafing reads as pan, a large object crossing the view moves
  blocks, and a third-person character or a first-person weapon is a static patch in the middle of the
  field. The median over blocks absorbs such patches until they cover about half of the frame.
- ``expand`` is the uniform part of a forward flow. Real forward motion moves the near ground fast and the
  far scene hardly at all, so its size depends on the scenery; trust its sign and timing more than its size.
- Only textured blocks can be matched. A build with a flat-shaded ground or road gives the near field
  nothing to track, so its ``expand`` and ``energy`` read lower than the reference's at the same travel
  speed (seen on a low-poly GTA V rebuild: energy_ratio 0.6 while driving alongside the reference).
- Two motions that each cover about half of the frame (a large static panel beside a moving scene) fit
  the model as a false expansion or contraction; mask the panel.
- ``pan`` is in frame-widths, so two cameras with different fields of view turning at the same angular rate
  read differently (multiply by the horizontal field of view for a rough angle).
- Very fast turns (more than about a third of the frame between two decoded frames) and motion blur leave
  no matching blocks: the step then has low ``confidence`` and counts as ``busy``, not as a turn.
- Flat or very dark pictures have no texture to match; they read as still when the picture does not change.
- A cut needs an abrupt change within one decoded step. Fades and dissolves are not cuts here. A bright
  full-screen flash, a hitch, and a camera flick too fast to follow are reported as cuts: on film-like
  footage the cuts are reliable (a 90 s trailer: 46 found, every one checked was real), on six minutes of
  first-person footage without any cut 13 flicks and flashes were reported.
- Replays captured under load repeat and skip frames; one-second bins average that out, single rows do not.
- Shifted blocks may reach into the HUD margin during fast pans; boxes in ``masks`` are always avoided.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bench_builder.replay_fidelity import HUD_MARGIN

TRACK_SCHEMA = "gamedevbench.motion-track.v1"
COMPARE_SCHEMA = "gamedevbench.motion-compare.v1"
FRAME_SIZE = (160, 90)        # decoded width, height
SUBSTEPS = 2                  # decoded frame pairs per output row
BLOCK = 32                    # block edge in decoded pixels
GRID = (6, 4)                 # block columns, rows inside the margins
MARGIN = HUD_MARGIN           # the outer 12% the still-frame comparison ignores as HUD, on every side
KINDS = ("still", "turning_left", "turning_right", "forward", "backward", "busy")

# Thresholds on a row. Speeds are frame-widths per second, expansion is 1/s, change is a 0..1 luma share.
STILL_ENERGY = 0.012          # below this typical block speed (0.16 px per decoded pair) the picture is still
STILL_CHANGE = 0.012          # ... provided the frames also barely differ
TURN_PAN = 0.05               # a turn: about 3.5 deg/s at a 70 degree field of view
MOVE_EXPAND = 0.06            # forward/backward: the frame edge moves outward at 0.03 frame-widths/s
MIN_SEGMENT_SECONDS = 0.5
CUT_CHANGE = 0.05             # mean luma change of a cut, at least
CUT_SPIKE = 3.0               # ... and this many times the change just before or just after
CUT_CONFIDENCE = 0.34         # ... while at most this share of blocks finds itself in the next frame
CUT_GAP = 0.3                 # seconds: two cuts are at least this far apart
CUT_TOLERANCE = 0.5           # seconds within which a reference cut and a build cut are the same cut

BIN_SECONDS = 1.0
MIN_BINS = 5
MAX_LAG = 1.0                 # seconds searched either way for best_lag
UNRELATED_SHIFTS = (30.0, 45.0, 60.0, 90.0)   # the reference against itself this far apart = "unrelated"
WEIGHTS = {"pan": 0.30, "expand": 0.20, "energy": 0.20, "still": 0.15, "cuts": 0.15}
# 1 - agreement between unrelated moments, used when the reference is too short to measure its own
# (medians of a third-person driving clip and a first-person shooter clip, 4 and 6 minutes).
DEFAULT_BASELINES = {"pan": 0.82, "expand": 0.6, "energy": 0.45, "still": 0.15, "cuts": 1.0}
MAX_WORST = 8
HOW_TO_READ = (
    "score = 1 / (1 + d): 1 = the build's picture moves exactly like the reference, about 0.5 = it moves no "
    "more like the reference than an unrelated moment of the reference does, lower = worse than that. d is "
    "the weighted mean of five distances, each divided by the same distance between moments of the "
    "reference at least 30 s apart (baselines): pan 0.30 (turning, sign and speed), expand 0.20 (moving "
    "forward/back), energy 0.20 (how much the picture moves), still 0.15 (seconds where one side is still "
    "and the other moves) and cuts 0.15 (1 - F1 of cut_recall and cut_precision). All are measured in "
    "one-second bins; parts lists the agreements, 1 - distance. For pan, expand and energy the agreement "
    "is 1 - sum|ref - build| / sum(|ref| + |build|): 1 for the same motion, 0 for the opposite turn or for "
    "one side moving while the other does not. A part with nothing to compare (no cuts on either side) is "
    "left out. Positive pan = camera turns right (content moves left); positive expand = moving forward. "
    "pan_correlation and expand_correlation are Pearson correlations over the bins; energy_ratio is build / "
    "reference median energy (above 1 = the build's picture moves faster). best_lag is how many seconds "
    "late (+) or early (-) the build would have to be read for the best score: a clear gain there means "
    "the build does the right things at the wrong time. A half-second timing slip alone costs about 0.2 "
    "of score. A 'cut' is any abrupt jump of the picture, so a flash or a camera flick too fast to follow "
    "counts too. worst lists the largest disagreements in reference seconds; look at frames before acting "
    "on one, the measurement follows the picture, not the camera.")

_CHUNK_PAIRS = 256
_MIN_TEXTURE = 2.5            # block luma standard deviation (of 255) below which there is nothing to match
_MIN_PEAK = 0.3               # normalised correlation peak of a matched block: 80-85% of blocks between
                              # consecutive frames reach it, 5% between unrelated frames (median 0.19)
_MIN_BLOCKS = 4               # matched blocks a field needs
_MASK_FREE = 0.9              # share of a block that must lie outside the mask boxes
_INLIER_PIXELS = 0.75         # residual tolerance of the field fit, at least
_INLIER_SPREAD = 1.5          # ... or this many median residuals: below 2, so that a second motion
                              # covering up to half of the blocks is dropped instead of averaged in
_PRIOR_PIXELS = 3             # global shifts below this need no starting offset
_PRIOR_PEAK = 0.05
_LOWPASS = 0.2                # cycles per pixel: the correlation peak becomes a 0.8 px Gaussian
_NOISE = {"pan": 0.01, "expand": 0.02, "energy": 0.006}   # per-bin values below this are noise, read as 0
_ACTIVE_SHARE = 0.08   # a kind of motion present in fewer bins than this, on both sides, is not compared
_BASELINE_FLOOR = 0.1          # a reference that never varies in a part still tolerates this much distance
_MIN_BASELINE_OVERLAP = 20.0  # seconds of the reference a shifted self-comparison must still cover
_MAX_BIN_SEVERITY = 6.0
_CUT_SEVERITY = 4.0


# Decoding ------------------------------------------------------------------------------------

def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # no system ffmpeg and no bundled one
        raise RuntimeError("motion_track needs ffmpeg on PATH (or the imageio-ffmpeg package)") from exc


def _frames(video: Path, start: float, end: float | None, rate: float):
    """Yield chunks of grey frames (n, height, width) uint8 from ONE ffmpeg process."""
    width, height = FRAME_SIZE
    command = [_ffmpeg(), "-nostdin", "-loglevel", "error"]
    if start > 0:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", str(video)]
    if end is not None:
        command += ["-t", f"{max(0.0, end - start):.3f}"]
    command += ["-an", "-sn", "-vf", f"fps={rate:.6g},scale={width}:{height}:flags=area",
                "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    size = width * height
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        total = 0
        try:
            while True:
                data = process.stdout.read(size * _CHUNK_PAIRS)
                count = len(data) // size
                if count:
                    total += count
                    yield np.frombuffer(data[:count * size], dtype=np.uint8).reshape(count, height, width)
                if len(data) < size * _CHUNK_PAIRS:
                    break
        finally:
            process.stdout.close()
            code = process.wait()
        if code and not total:
            errors.seek(0)
            raise RuntimeError(f"ffmpeg could not decode {video}: "
                               f"{errors.read().decode('utf-8', 'replace').strip()[-400:]}")


# Block matching ------------------------------------------------------------------------------

def _keep_masks(masks: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """(pixels outside the mask boxes, pixels outside the boxes and the margins) as (height, width) bool."""
    width, height = FRAME_SIZE
    free = np.ones((height, width), dtype=bool)
    for x0, y0, x1, y1 in masks:
        left, right = sorted((float(x0), float(x1)))
        top, bottom = sorted((float(y0), float(y1)))
        free[max(0, math.floor(top * height)):min(height, math.ceil(bottom * height)),
             max(0, math.floor(left * width)):min(width, math.ceil(right * width))] = False
    inner = free.copy()
    dx, dy = round(width * MARGIN), round(height * MARGIN)
    inner[:dy] = inner[height - dy:] = False
    inner[:, :dx] = inner[:, width - dx:] = False
    return free, inner


def _lowpass(shape: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Gaussian weights for an rfft2 cross-power spectrum and the peak height of a perfect match."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    weights = np.exp(-(fx * fx + fy * fy) / (2 * _LOWPASS ** 2)).astype(np.float32)
    return weights, float(np.fft.irfft2(weights, s=shape)[0, 0])


def _correlate(a: np.ndarray, b: np.ndarray, weights: np.ndarray, unit: float) -> tuple[np.ndarray, ...]:
    """Phase correlation of windowed patches (..., n, m): (dx, dy, peak) with b(x) = a(x - d).

    Sub-pixel by a Gaussian fit through the peak and its neighbours; ``peak`` is 1 for a perfect match."""
    shape = a.shape[-2:]
    spectrum = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a))
    spectrum *= weights / (np.abs(spectrum) + 1e-6)
    surface = np.fft.irfft2(spectrum, s=shape).reshape(*a.shape[:-2], -1)
    best = surface.argmax(axis=-1)
    peak = np.take_along_axis(surface, best[..., None], axis=-1)[..., 0]
    y, x = np.divmod(best, shape[1])

    def refine(step_y: int, step_x: int, size: int, position: np.ndarray) -> np.ndarray:
        lower = ((y - step_y) % shape[0]) * shape[1] + (x - step_x) % shape[1]
        upper = ((y + step_y) % shape[0]) * shape[1] + (x + step_x) % shape[1]
        low = np.take_along_axis(surface, lower[..., None], axis=-1)[..., 0]
        high = np.take_along_axis(surface, upper[..., None], axis=-1)[..., 0]
        floor = 1e-4 * np.maximum(peak, 1e-6)
        log_low, log_peak, log_high = (np.log(np.maximum(v, floor)) for v in (low, peak, high))
        curve = log_low - 2 * log_peak + log_high
        offset = np.where(curve < -1e-6, 0.5 * (log_low - log_high) / np.minimum(curve, -1e-6), 0.0)
        whole = np.where(position > size // 2, position - size, position)
        return whole + np.clip(offset, -0.5, 0.5)

    return refine(0, 1, shape[1], x), refine(1, 0, shape[0], y), peak / unit


class _Matcher:
    """Block shifts between consecutive frames for one set of masks."""

    def __init__(self, masks: Sequence[Sequence[float]]):
        width, height = FRAME_SIZE
        self.free, self.inner = _keep_masks(masks)
        dx, dy = round(width * MARGIN), round(height * MARGIN)
        xs = np.round(np.linspace(dx, width - dx - BLOCK, GRID[0])).astype(int)
        ys = np.round(np.linspace(dy, height - dy - BLOCK, GRID[1])).astype(int)
        self.x0 = np.tile(xs, len(ys))
        self.y0 = np.repeat(ys, len(xs))
        # Share of each possible block position that lies outside the mask boxes.
        table = np.pad(self.free.astype(np.float32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        self.free_share = (table[BLOCK:, BLOCK:] - table[:-BLOCK, BLOCK:] - table[BLOCK:, :-BLOCK]
                           + table[:-BLOCK, :-BLOCK]) / (BLOCK * BLOCK)
        self.usable = self.free_share[self.y0, self.x0] >= _MASK_FREE
        self.cx = (self.x0 + BLOCK / 2 - width / 2).astype(np.float32)
        self.cy = (self.y0 + BLOCK / 2 - height / 2).astype(np.float32)
        self.window = np.outer(np.hanning(BLOCK), np.hanning(BLOCK)).astype(np.float32)
        self.block_weights, self.block_unit = _lowpass((BLOCK, BLOCK))
        half = (height // 2, width // 2)
        pooled = self.inner[:half[0] * 2, :half[1] * 2].reshape(half[0], 2, half[1], 2).all(axis=(1, 3))
        self.half_window = (np.outer(np.hanning(half[0]), np.hanning(half[1])) * pooled).astype(np.float32)
        self.half_weights, self.half_unit = _lowpass(half)
        self.kept = max(1, int(self.inner.sum()))
        self._offsets = np.arange(BLOCK)

    def _blocks(self, frames: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Windowed, mean-free blocks (pairs, blocks, BLOCK, BLOCK) at per-pair positions, and their texture."""
        rows = (y[..., None] + self._offsets)[..., :, None]
        columns = (x[..., None] + self._offsets)[..., None, :]
        index = np.arange(len(frames))[:, None, None, None]
        blocks = frames[index, rows, columns]
        blocks = blocks - blocks.mean(axis=(-2, -1), keepdims=True)
        return blocks * self.window, blocks.std(axis=(-2, -1))

    def _match(self, a: np.ndarray, b: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, ...]:
        """Per-block (u, v, quality) with a starting offset (gx, gy) per pair, split between both frames."""
        width, height = FRAME_SIZE
        ax = np.clip(self.x0[None, :] - gx[:, None] // 2, 0, width - BLOCK)
        ay = np.clip(self.y0[None, :] - gy[:, None] // 2, 0, height - BLOCK)
        bx = np.clip(self.x0[None, :] + gx[:, None] - gx[:, None] // 2, 0, width - BLOCK)
        by = np.clip(self.y0[None, :] + gy[:, None] - gy[:, None] // 2, 0, height - BLOCK)
        blocks_a, texture_a = self._blocks(a, ax, ay)
        blocks_b, texture_b = self._blocks(b, bx, by)
        dx, dy, peak = _correlate(blocks_a, blocks_b, self.block_weights, self.block_unit)
        usable = ((np.minimum(texture_a, texture_b) >= _MIN_TEXTURE)
                  & (self.free_share[ay, ax] >= _MASK_FREE) & (self.free_share[by, bx] >= _MASK_FREE))
        return dx + (bx - ax), dy + (by - ay), np.where(usable, peak, 0.0)

    def measure(self, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
        """Field parameters per frame pair, in pixels per pair (a, b: (pairs, height, width) float32)."""
        count = len(a)
        zero = np.zeros(count, dtype=int)
        u, v, quality = self._match(a, b, zero, zero)
        # Fast turns: a half-size whole-frame correlation proposes a starting offset; a block keeps
        # whichever of the two answers matches better.
        half = (a.shape[1] // 2, a.shape[2] // 2)

        def pool(frames: np.ndarray) -> np.ndarray:
            small = frames[:, :half[0] * 2, :half[1] * 2].reshape(count, half[0], 2, half[1], 2).mean(axis=(2, 4))
            return (small - small.mean(axis=(1, 2), keepdims=True)) * self.half_window

        gx, gy, global_peak = _correlate(pool(a), pool(b), self.half_weights, self.half_unit)
        gx, gy = np.round(gx * 2).astype(int), np.round(gy * 2).astype(int)
        far = ((np.maximum(np.abs(gx), np.abs(gy)) >= _PRIOR_PIXELS) & (global_peak >= _PRIOR_PEAK)
               & (np.abs(gx) <= a.shape[2] // 2) & (np.abs(gy) <= a.shape[1] // 2))
        if far.any():
            u2, v2, quality2 = self._match(a[far], b[far], gx[far], gy[far])
            better = quality2 > quality[far]
            u[far] = np.where(better, u2, u[far])
            v[far] = np.where(better, v2, v[far])
            quality[far] = np.where(better, quality2, quality[far])
        matched = (quality >= _MIN_PEAK) & self.usable[None, :]
        fit = _fit_field(u, v, matched, self.cx, self.cy)
        fit["change"] = (np.abs(a - b) * self.inner).sum(axis=(1, 2)) / (255.0 * self.kept)
        fit["confidence"] = np.where(fit.pop("fitted"), matched.sum(axis=1), 0) / max(1, int(self.usable.sum()))
        return fit


def _masked_median(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Median of each row over its masked-in entries; 0 for a row with none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
        return np.nan_to_num(np.nanmedian(np.where(mask, values, np.nan), axis=1))


def _fit_field(u: np.ndarray, v: np.ndarray, matched: np.ndarray, cx: np.ndarray, cy: np.ndarray
               ) -> dict[str, np.ndarray]:
    """Robust fit of shift = (tx, ty) + e * (x, y) per pair; arrays are (pairs, blocks)."""
    enough = matched.sum(axis=1) >= _MIN_BLOCKS
    tx, ty = _masked_median(u, matched), _masked_median(v, matched)
    mean_x, mean_y = _masked_median(np.broadcast_to(cx, u.shape), matched), _masked_median(
        np.broadcast_to(cy, u.shape), matched)
    rx, ry = cx[None, :] - mean_x[:, None], cy[None, :] - mean_y[:, None]
    radius = rx * rx + ry * ry
    e = _masked_median(((u - tx[:, None]) * rx + (v - ty[:, None]) * ry) / np.maximum(radius, 1.0),
                       matched & (radius > 36.0))
    tx, ty = tx - e * mean_x, ty - e * mean_y
    inlier = matched
    for _ in range(2):
        residual = np.hypot(u - tx[:, None] - e[:, None] * cx[None, :], v - ty[:, None] - e[:, None] * cy[None, :])
        tolerance = np.maximum(_INLIER_PIXELS, _INLIER_SPREAD * _masked_median(residual, matched))
        inlier = matched & (residual <= tolerance[:, None])
        weight = inlier.astype(np.float32)
        total = np.maximum(weight.sum(axis=1), 1.0)
        mean_x, mean_y = (weight * cx).sum(axis=1) / total, (weight * cy).sum(axis=1) / total
        mean_u, mean_v = (weight * u).sum(axis=1) / total, (weight * v).sum(axis=1) / total
        rx, ry = cx[None, :] - mean_x[:, None], cy[None, :] - mean_y[:, None]
        spread = (weight * (rx * rx + ry * ry)).sum(axis=1)
        slope = (weight * ((u - mean_u[:, None]) * rx + (v - mean_v[:, None]) * ry)).sum(axis=1)
        e = np.where(spread > 1.0, slope / np.maximum(spread, 1.0), 0.0)
        tx, ty = mean_u - e * mean_x, mean_v - e * mean_y
    residual = np.hypot(u - tx[:, None] - e[:, None] * cx[None, :], v - ty[:, None] - e[:, None] * cy[None, :])
    enough &= inlier.sum(axis=1) >= _MIN_BLOCKS
    clear = lambda values: np.where(enough, values, 0.0)  # noqa: E731
    return {"tx": clear(tx), "ty": clear(ty), "e": clear(e),
            "speed": clear(_masked_median(np.hypot(u, v), matched)),
            "spread": clear(_masked_median(residual, matched)),
            "fitted": enough}


# Track ---------------------------------------------------------------------------------------

def _find_cuts(change: np.ndarray, confidence: np.ndarray, rate: float) -> np.ndarray:
    """Pairs whose change is abrupt and not explained by a field: a spike over the calmer side of it.

    A cut out of or into a hectic shot stands out against one side only, so the spike is measured
    against the calmer of "just before" and "just after"; of candidates closer than CUT_GAP seconds
    the largest wins."""
    cuts = np.zeros(len(change), dtype=bool)
    candidates = []
    for index in np.flatnonzero((change >= CUT_CHANGE) & (confidence <= CUT_CONFIDENCE)):
        before, after = change[max(0, index - 4):index], change[index + 1:index + 5]
        sides = [float(np.median(side)) for side in (before, after) if side.size >= 2]
        if not sides:
            continue
        nearest = max(float(before[-1]) if before.size else 0.0, float(after[0]) if after.size else 0.0)
        if change[index] >= CUT_SPIKE * max(min(sides), 1e-4) and change[index] >= nearest:
            candidates.append(int(index))
    gap = max(1, round(CUT_GAP * rate))
    for index in sorted(candidates, key=lambda i: -change[i]):
        if not cuts[max(0, index - gap):index + gap + 1].any():
            cuts[index] = True
    return cuts


def _row_kind(pan: float, expand: float, energy: float, change: float, confidence: float) -> str:
    if energy < STILL_ENERGY and change < STILL_CHANGE:
        return "still"
    if confidence <= 0.0:
        return "busy"
    if abs(pan) >= TURN_PAN and abs(pan) >= 0.35 * abs(expand):
        return "turning_right" if pan > 0 else "turning_left"
    if abs(expand) >= MOVE_EXPAND:
        return "forward" if expand > 0 else "backward"
    if abs(pan) >= TURN_PAN:
        return "turning_right" if pan > 0 else "turning_left"
    return "busy"


def _segments(rows: Sequence[Mapping[str, Any]], fps: float) -> list[dict[str, Any]]:
    """Runs of rows with one kind of motion; cuts always start a new segment."""
    if not rows:
        return []
    step = 1.0 / fps
    half = max(1, round(0.4 * fps))
    values = {key: np.array([float(row.get(key) or 0.0) for row in rows])
              for key in ("pan", "expand", "energy", "change", "confidence")}
    shots = np.cumsum([bool(row.get("cut")) for row in rows])
    kinds = []
    for index in range(len(rows)):
        window = slice(max(0, index - half), index + half + 1)
        same = shots[window] == shots[index]
        smooth = {key: float(np.median(series[window][same])) for key, series in values.items()}
        kinds.append(_row_kind(smooth["pan"], smooth["expand"], smooth["energy"], smooth["change"],
                               smooth["confidence"]))
    runs: list[list[Any]] = []  # [kind, first row, last row, shot]
    for index, kind in enumerate(kinds):
        if runs and runs[-1][0] == kind and runs[-1][3] == shots[index]:
            runs[-1][2] = index
        else:
            runs.append([kind, index, index, shots[index]])
    minimum = max(1, round(MIN_SEGMENT_SECONDS * fps))
    merged = True
    while merged:  # absorb the shortest too-short run into its longer neighbour of the same shot
        merged = False
        order = sorted(range(len(runs)), key=lambda i: runs[i][2] - runs[i][1])
        for i in order:
            kind, first, last, shot = runs[i]
            if last - first + 1 >= minimum:
                break
            neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(runs) and runs[j][3] == shot]
            if not neighbours:
                continue
            j = max(neighbours, key=lambda n: runs[n][2] - runs[n][1])
            runs[j][1], runs[j][2] = min(runs[j][1], first), max(runs[j][2], last)
            del runs[i]
            for k in range(len(runs) - 1, 0, -1):  # neighbours of one kind now touch
                if runs[k][0] == runs[k - 1][0] and runs[k][3] == runs[k - 1][3]:
                    runs[k - 1][2] = runs[k][2]
                    del runs[k]
            merged = True
            break
    segments = []
    for kind, first, last, _shot in runs:
        span = slice(first, last + 1)
        segments.append({"start": round(max(0.0, float(rows[first]["t"]) - step / 2), 3),
                         "end": round(float(rows[last]["t"]) + step / 2, 3), "kind": kind,
                         "pan": round(float(values["pan"][span].mean()), 4),
                         "expand": round(float(values["expand"][span].mean()), 4),
                         "energy": round(float(values["energy"][span].mean()), 4)})
    return segments


def measure_motion(video: Path, start: float = 0.0, end: float | None = None, fps: float = 6.0,
                   masks: Sequence[tuple[float, float, float, float]] = ()) -> dict[str, Any]:
    """The motion track of ``video`` between ``start`` and ``end`` seconds, ``fps`` rows per second.

    ``masks`` are boxes (x0, y0, x1, y1 as fractions of the frame) that are ignored (HUD, privacy boxes);
    the outer 12% of the frame is always ignored. Row ``t`` is the middle of the row's time step in video
    seconds. ``pan``/``tilt``/``energy``/``spread`` are frame-widths per second, ``expand`` is 1/s:
    positive pan = content moves LEFT = camera turns RIGHT; positive tilt = content moves down = camera
    tilts up; positive expand = moving forward / zooming in. See the module docstring for the limits.
    """
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(video)
    if fps <= 0:
        raise ValueError("fps must be positive")
    start = max(0.0, float(start))
    rate = fps * SUBSTEPS
    matcher = _Matcher(masks)
    width = FRAME_SIZE[0]
    parts: dict[str, list[np.ndarray]] = {}
    previous = None
    frames_read = 0
    for chunk in _frames(video, start, end, rate):
        frames_read += len(chunk)
        frames = chunk.astype(np.float32)
        if previous is not None:
            frames = np.concatenate([previous[None], frames])
        previous = frames[-1]
        if len(frames) >= 2:
            for key, values in matcher.measure(frames[:-1], frames[1:]).items():
                parts.setdefault(key, []).append(values)
    pairs = {key: np.concatenate(values) for key, values in parts.items()}
    count = len(pairs.get("tx", ()))
    rows: list[dict[str, Any]] = []
    cut_times: list[float] = []
    if count:
        cut = _find_cuts(pairs["change"], pairs["confidence"], rate)
        scale = rate / width
        series = {"pan": -pairs["tx"] * scale, "tilt": pairs["ty"] * scale, "expand": pairs["e"] * rate,
                  "energy": pairs["speed"] * scale, "spread": pairs["spread"] * scale,
                  "confidence": pairs["confidence"], "change": pairs["change"]}
        measured = (pairs["confidence"] > 0) & ~cut
        for index in range(0, count, SUBSTEPS):
            span = slice(index, min(count, index + SUBSTEPS))
            good, shown = measured[span], ~cut[span]
            row: dict[str, Any] = {"t": round(start + (index + (span.stop - index) / 2) / rate, 3)}
            for key in ("pan", "tilt", "expand", "energy", "spread"):
                row[key] = round(float(series[key][span][good].mean()), 4) if good.any() else 0.0
            row["cut"] = bool(cut[span].any())
            row["confidence"] = round(float(series["confidence"][span][shown].mean()), 3) if shown.any() else 0.0
            row["change"] = round(float(series["change"][span][shown].mean()), 4) if shown.any() else 0.0
            rows.append(row)
        cut_times = [round(float(start + (index + 1) / rate), 3) for index in np.flatnonzero(cut)]
    return {"schema": TRACK_SCHEMA, "video": str(video), "start": round(start, 3), "fps": float(fps),
            "duration": round(max(0, frames_read - 1) / rate, 3), "frame_size": list(FRAME_SIZE),
            "units": {"pan": "frame-widths/s, positive = content moves left = camera turns right",
                      "tilt": "frame-widths/s, positive = content moves down = camera tilts up",
                      "expand": "1/s, positive = moving forward / zooming in",
                      "energy": "frame-widths/s, median block speed"},
            "rows": rows, "cuts": cut_times, "segments": _segments(rows, float(fps))}


# Comparison ----------------------------------------------------------------------------------

def _span(track: Mapping[str, Any]) -> tuple[float, float]:
    rows = track.get("rows") or []
    if not rows:
        return 0.0, 0.0
    step = 0.5 / float(track.get("fps") or 1.0)
    return max(0.0, float(rows[0]["t"]) - step), float(rows[-1]["t"]) + step


def _bins(track: Mapping[str, Any], shift: float, first: float, count: int) -> dict[str, np.ndarray]:
    """Per-second means of a track on the reference clock (track time + shift), NaN where it has no rows."""
    keys = ("pan", "expand", "energy", "change")
    sums = {key: np.zeros(count) for key in keys}
    seen = np.zeros(count)
    for row in track.get("rows") or []:
        index = math.floor((float(row["t"]) + shift - first) / BIN_SECONDS)
        if 0 <= index < count:
            seen[index] += 1
            for key in keys:
                sums[key][index] += float(row.get(key) or 0.0)
    need = max(1.0, 0.5 * float(track.get("fps") or 1.0) * BIN_SECONDS)
    result = {key: np.where(seen >= need, sums[key] / np.maximum(seen, 1), np.nan) for key in keys}
    with np.errstate(invalid="ignore"):
        result["still"] = (result["energy"] < STILL_ENERGY) & (result["change"] < STILL_CHANGE)
    return result


def _agreement(reference: np.ndarray, build: np.ndarray, noise: float) -> float | None:
    """1 - sum|r - b| / sum(|r| + |b|) after reading values inside the noise floor as zero."""
    r = np.where(np.abs(reference) < noise, 0.0, reference)
    b = np.where(np.abs(build) < noise, 0.0, build)
    total = float((np.abs(r) + np.abs(b)).sum())
    # A handful of bins above the noise floor is not this kind of motion: a side-scroller has no forward
    # motion, and the stray bins its film shows scored a perfect build 0 on it (play calibration, 2D game).
    if total <= 0.0 or max(float((r != 0).mean()), float((b != 0).mean())) < _ACTIVE_SHARE:
        return None
    return 1.0 - float(np.abs(r - b).sum()) / total


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def _match_cuts(reference: Sequence[float], build: Sequence[float]) -> tuple[list[float], list[float], int]:
    """(unmatched reference cuts, unmatched build cuts, matched pairs) with one-to-one matching."""
    free = sorted(build)
    missed, matched = [], 0
    for cut in sorted(reference):
        nearest = min(free, key=lambda t: abs(t - cut), default=None)
        if nearest is not None and abs(nearest - cut) <= CUT_TOLERANCE + 1e-9:
            free.remove(nearest)
            matched += 1
        else:
            missed.append(cut)
    return missed, free, matched


def _aligned(reference: Mapping[str, Any], build: Mapping[str, Any], offset: float) -> dict[str, Any] | None:
    """Both tracks in shared one-second bins, with the cuts inside them; None without any overlap."""
    r0, r1 = _span(reference)
    b0, b1 = _span(build)
    first, last = max(r0, b0 + offset), min(r1, b1 + offset)
    count = int(math.floor((last - first) / BIN_SECONDS + 1e-6)) if last > first else 0
    if count < 1:
        return None
    ref, cand = _bins(reference, 0.0, first, count), _bins(build, offset, first, count)
    end = first + count * BIN_SECONDS
    return {"first": first, "end": end, "ref": ref, "build": cand,
            "valid": ~np.isnan(ref["energy"]) & ~np.isnan(cand["energy"]),
            "ref_cuts": [float(t) for t in reference.get("cuts") or [] if first <= float(t) <= end],
            "build_cuts": [float(t) + offset for t in build.get("cuts") or [] if first <= float(t) + offset <= end]}


def _parts(aligned: Mapping[str, Any]) -> dict[str, float | None]:
    """The five agreements (0..1, None = nothing to compare) of two aligned tracks."""
    ref, cand, valid = aligned["ref"], aligned["build"], aligned["valid"]
    cuts = len(aligned["ref_cuts"]) + len(aligned["build_cuts"])
    matched = _match_cuts(aligned["ref_cuts"], aligned["build_cuts"])[2]
    return {"pan": _agreement(ref["pan"][valid], cand["pan"][valid], _NOISE["pan"]),
            "expand": _agreement(ref["expand"][valid], cand["expand"][valid], _NOISE["expand"]),
            "energy": _agreement(ref["energy"][valid], cand["energy"][valid], _NOISE["energy"]),
            "still": 1.0 - float((ref["still"][valid] != cand["still"][valid]).mean()),
            "cuts": 2 * matched / cuts if cuts else None}


def _baselines(reference: Mapping[str, Any]) -> tuple[dict[str, float], str]:
    """How far apart (1 - agreement) unrelated moments of the reference are, per part."""
    r0, r1 = _span(reference)
    distances: dict[str, list[float]] = {key: [] for key in WEIGHTS}
    for shift in UNRELATED_SHIFTS:
        if r1 - r0 - shift < _MIN_BASELINE_OVERLAP:
            break
        aligned = _aligned(reference, reference, shift)
        if aligned is None or int(aligned["valid"].sum()) < MIN_BINS:
            continue
        for key, value in _parts(aligned).items():
            if value is not None:
                distances[key].append(1.0 - value)
    if not distances["energy"]:
        return dict(DEFAULT_BASELINES), "default"
    return {key: round(max(_BASELINE_FLOOR, float(np.median(values))) if values else DEFAULT_BASELINES[key], 4)
            for key, values in distances.items()}, "reference"


def _score(parts: Mapping[str, float | None], baselines: Mapping[str, float]) -> float:
    used = [key for key, value in parts.items() if value is not None]
    excess = sum(WEIGHTS[key] * (1.0 - parts[key]) / baselines[key] for key in used)
    return 1.0 / (1.0 + excess / sum(WEIGHTS[key] for key in used))


def _direction(pan: float) -> str:
    return "right" if pan > 0 else "left"


def _bin_issue(r: Mapping[str, float], b: Mapping[str, float]) -> tuple[str, float] | None:
    """The plainest thing wrong in one bin as (reason key, severity), or None."""
    rp, bp, re_, be = r["pan"], b["pan"], r["expand"], b["expand"]
    turn = abs(rp - bp) / TURN_PAN
    if abs(rp) >= TURN_PAN:
        if rp * bp < 0 and abs(bp) >= TURN_PAN:
            return f"opposite:{_direction(rp)}", turn
        if rp * bp <= 0 or abs(bp) < 0.5 * TURN_PAN:
            return f"missing_turn:{_direction(rp)}", turn
        if abs(bp) <= 0.4 * abs(rp) or abs(bp) >= 2.5 * abs(rp):
            return f"turn_{'faster' if abs(bp) > abs(rp) else 'slower'}:{_direction(rp)}", turn
    elif abs(bp) >= TURN_PAN:
        if rp * bp <= 0 or abs(rp) < 0.5 * TURN_PAN:
            return f"extra_turn:{_direction(bp)}", turn
        if abs(bp) >= 2.5 * abs(rp):
            return f"turn_faster:{_direction(rp)}", turn
    if r["still"] and not b["still"] and b["energy"] >= 2 * STILL_ENERGY:
        return "build_moves", 1.0 + b["energy"] / TURN_PAN
    if b["still"] and not r["still"] and r["energy"] >= 2 * STILL_ENERGY:
        return "build_still", 1.0 + r["energy"] / TURN_PAN
    advance = abs(re_ - be) / MOVE_EXPAND
    if abs(re_) >= MOVE_EXPAND:
        way = "forward" if re_ > 0 else "backward"
        if re_ * be < 0 and abs(be) >= MOVE_EXPAND:
            return ("forward_backward" if re_ > 0 else "backward_forward"), advance
        if re_ * be <= 0 or abs(be) < 0.5 * MOVE_EXPAND:
            return f"missing_{way}", advance
        if abs(be) <= 0.4 * abs(re_) or abs(be) >= 2.5 * abs(re_):
            return f"{way}_{'faster' if abs(be) > abs(re_) else 'slower'}", advance
    elif abs(be) >= MOVE_EXPAND:
        way = "forward" if be > 0 else "backward"
        if re_ * be <= 0 or abs(re_) < 0.5 * MOVE_EXPAND:
            return f"extra_{way}", advance
        if abs(be) >= 2.5 * abs(re_):
            return f"{way}_faster", advance
    if min(r["energy"], b["energy"]) >= 2 * STILL_ENERGY:
        ratio = b["energy"] / r["energy"]
        if ratio >= 3.0 or ratio <= 1 / 3:
            return ("energy_faster" if ratio > 1 else "energy_slower"), abs(r["energy"] - b["energy"]) / TURN_PAN
    return None


def _reason(key: str, seconds: float, ratio: float, jump: float | None) -> str:
    name, _, direction = key.partition(":")
    span = f"for {seconds:.0f} s here"
    times = f"about {max(ratio, 1 / max(ratio, 1e-6)):.1f}x"
    slow = "(it travels slower, or its ground has too little texture to track)"
    if name == "missing_turn" and jump is not None:
        return (f"reference turns {direction} {span}, the build does not turn: its picture jumps at "
                f"{jump:.1f} s instead")
    if name == "turn_slower" and jump is not None:
        return (f"both turn {direction} {span}, the build {times} slower than the reference: its picture "
                f"jumps at {jump:.1f} s instead of turning all the way")
    return {
        "opposite": f"reference turns {direction} {span}, the build turns "
                    f"{'left' if direction == 'right' else 'right'}",
        "missing_turn": f"reference turns {direction} {span}, the build keeps facing the same way",
        "extra_turn": f"the build turns {direction} {span}, the reference keeps facing the same way",
        "turn_faster": f"both turn {direction} {span}, the build {times} faster than the reference",
        "turn_slower": f"both turn {direction} {span}, the build {times} slower than the reference",
        "build_moves": f"reference holds still {span}, the build's picture keeps moving",
        "build_still": f"reference is moving {span}, the build's picture stands still",
        "forward_backward": f"reference moves forward {span}, the build moves backward",
        "backward_forward": f"reference moves backward {span}, the build moves forward",
        "missing_forward": f"reference moves forward {span}, the build shows little or no forward motion",
        "missing_backward": f"reference moves backward {span}, the build shows little or no backward motion",
        "extra_forward": f"the build moves forward {span}, the reference does not",
        "extra_backward": f"the build moves backward {span}, the reference does not",
        "forward_slower": f"both move forward {span}, the build's picture grows {times} slower {slow}",
        "forward_faster": f"both move forward {span}, the build's picture grows {times} faster",
        "backward_slower": f"both move backward {span}, the build's picture shrinks {times} slower {slow}",
        "backward_faster": f"both move backward {span}, the build's picture shrinks {times} faster",
        "energy_faster": f"the build's picture moves {times} faster than the reference {span}",
        "energy_slower": f"the build's picture moves {times} slower than the reference {span}",
    }[name]


def _worst(aligned: Mapping[str, Any]) -> list[dict[str, Any]]:
    reference, build, valid, first = aligned["ref"], aligned["build"], aligned["valid"], aligned["first"]
    missed, extra, _matched = _match_cuts(aligned["ref_cuts"], aligned["build_cuts"])
    spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for index in range(len(valid)):
        issue = None
        if valid[index]:
            issue = _bin_issue({key: float(reference[key][index]) for key in reference},
                               {key: float(build[key][index]) for key in build})
        if issue and current and current["key"] == issue[0] and current["bins"][-1] == index - 1:
            current["severity"] += min(issue[1], _MAX_BIN_SEVERITY)
            current["bins"].append(index)
        elif issue:
            current = {"key": issue[0], "severity": min(issue[1], _MAX_BIN_SEVERITY), "bins": [index]}
            spans.append(current)
        else:
            current = None
    worst = []
    for span in spans:
        bins = span["bins"]
        name = span["key"].partition(":")[0]
        quantity = ("pan" if name.startswith("turn_") else
                    "expand" if name.endswith(("_faster", "_slower")) and not name.startswith("energy") else "energy")
        r, b = float(np.abs(reference[quantity][bins]).mean()), float(np.abs(build[quantity][bins]).mean())
        start, end = first + bins[0] * BIN_SECONDS, first + (bins[-1] + 1) * BIN_SECONDS
        jump = next((cut for cut in extra if start - CUT_TOLERANCE <= cut <= end + CUT_TOLERANCE), None)
        worst.append({"start": round(start, 2), "end": round(end, 2),
                      "reason": _reason(span["key"], len(bins) * BIN_SECONDS, b / max(r, 1e-6), jump),
                      "severity": round(span["severity"], 2)})
    jump = "(a cut, a flash or a flick too fast to follow)"
    for cuts, text in ((missed, f"the reference picture jumps {jump} at {{:.1f}} s, the build has no jump there"),
                       (extra, f"the build's picture jumps {jump} at {{:.1f}} s, the reference has no jump there")):
        for cut in cuts:
            worst.append({"start": round(cut - CUT_TOLERANCE, 2), "end": round(cut + CUT_TOLERANCE, 2),
                          "reason": text.format(cut), "severity": _CUT_SEVERITY})
    worst.sort(key=lambda item: (-item["severity"], item["start"]))
    return worst[:MAX_WORST]


def compare_motion(reference: dict, build: dict, offset: float = 0.0, *, min_bins: int = MIN_BINS) -> dict:
    """Compare two motion tracks in one-second bins; ``build`` time + ``offset`` = ``reference`` time.

    The score is composed as HOW_TO_READ says: five agreements (pan, expand, energy, still, cuts), each
    turned into a distance, divided by the distance between unrelated moments of the reference, and
    combined as 1 / (1 + weighted mean). Identical tracks give 1; an unrelated moment gives about 0.5.

    Also returned: parts and baselines, pan_correlation, expand_correlation, energy_ratio (build /
    reference median energy), cut_recall and cut_precision (cuts matched within 0.5 s; None when that side
    has none), still_mismatch_share (bins where one side is still while the other moves), best_lag (how
    many seconds late the build would have to be read to score best, within 1 s) with score_at_best_lag,
    up to 8 ``worst`` spans in reference seconds, worst first, and how_to_read.
    With fewer than ``min_bins`` (default 5) comparable seconds: {"score": None, "reason": ...}.
    """
    result: dict[str, Any] = {"schema": COMPARE_SCHEMA, "offset": round(float(offset), 3)}
    aligned = _aligned(reference, build, float(offset))
    compared = int(aligned["valid"].sum()) if aligned else 0
    if compared < min_bins:
        return {**result, "score": None,
                "reason": f"too little to compare: {compared} s measured on both sides at this offset, "
                          f"need {min_bins} s", "how_to_read": HOW_TO_READ}
    ref, cand, valid = aligned["ref"], aligned["build"], aligned["valid"]
    parts = _parts(aligned)
    baselines, calibration = _baselines(reference)
    missed, extra, matched = _match_cuts(aligned["ref_cuts"], aligned["build_cuts"])
    ref_energy = float(np.median(ref["energy"][valid]))
    build_energy = float(np.median(cand["energy"][valid]))
    step = 1.0 / float(build.get("fps") or reference.get("fps") or 6.0)
    best_lag, best_score = 0.0, _score(parts, baselines)
    for index in range(-round(MAX_LAG / step), round(MAX_LAG / step) + 1):
        shifted = _aligned(reference, build, float(offset) - index * step) if index else None
        if shifted is not None and int(shifted["valid"].sum()) >= min_bins:
            score = _score(_parts(shifted), baselines)
            if score > best_score + 1e-9:
                best_lag, best_score = index * step, score
    result.update({
        "score": round(_score(parts, baselines), 3),
        "parts": {key: None if value is None else round(value, 3) for key, value in parts.items()},
        "baselines": baselines,
        "calibration": calibration,
        "pan_correlation": _correlation(ref["pan"][valid], cand["pan"][valid]),
        "expand_correlation": _correlation(ref["expand"][valid], cand["expand"][valid]),
        "energy_ratio": round(build_energy / ref_energy, 3) if ref_energy >= _NOISE["energy"] else None,
        "cut_recall": round(matched / len(aligned["ref_cuts"]), 3) if aligned["ref_cuts"] else None,
        "cut_precision": round(matched / len(aligned["build_cuts"]), 3) if aligned["build_cuts"] else None,
        "still_mismatch_share": round(float((ref["still"][valid] != cand["still"][valid]).mean()), 3),
        "best_lag": round(best_lag, 3),
        "score_at_best_lag": round(best_score, 3),
        "compared_seconds": compared,
        "window": [round(aligned["first"], 2) + 0.0, round(aligned["end"], 2)],
        "worst": _worst(aligned),
        "how_to_read": HOW_TO_READ,
    })
    return result


# Words ---------------------------------------------------------------------------------------

def _kind_words(segment: Mapping[str, Any]) -> str:
    kind = segment["kind"]
    if kind in ("turning_left", "turning_right"):
        return f"turning {kind.split('_')[1]} at {abs(segment['pan']):.2f} frame-widths/s"
    if kind in ("forward", "backward"):
        return f"moving {kind} (expand {segment['expand']:+.2f}/s)"
    if kind == "busy":
        return f"busy: the picture moves at {segment['energy']:.2f} frame-widths/s with no clear turn or advance"
    return "still"


def describe(track: dict) -> str:
    """A few plain-English lines about a motion track, for an LLM agent."""
    rows = track.get("rows") or []
    if not rows:
        return "Motion track: no frames were measured."
    segments = track.get("segments") or []
    cuts = track.get("cuts") or []
    first, last = _span(track)
    lines = [f"Motion track of {last - first:.1f} s ({first:.1f}-{last:.1f} s) at {track.get('fps', 0):g} rows/s. "
             "pan > 0 = camera turns right (content moves left); expand > 0 = moving forward."]
    total = sum(s["end"] - s["start"] for s in segments) or 1.0
    shares = {kind: sum(s["end"] - s["start"] for s in segments if s["kind"] == kind) / total for kind in KINDS}
    lines.append("Time by kind: " + ", ".join(f"{kind.replace('_', ' ')} {share:.0%}"
                                              for kind, share in shares.items() if share >= 0.005) + ".")
    energy = np.array([float(row.get("energy") or 0.0) for row in rows])
    pan = np.array([float(row.get("pan") or 0.0) for row in rows])
    step = 1.0 / float(track.get("fps") or 1.0)
    lines.append(f"Typical picture speed {float(np.median(energy)):.3f} frame-widths/s (90th percentile "
                 f"{float(np.percentile(energy, 90)):.3f}); net turn {float(pan.sum() * step):+.2f} frame-widths "
                 f"(right is positive), total turning {float(np.abs(pan).sum() * step):.2f}.")
    if cuts:
        shown = ", ".join(f"{t:.1f}" for t in cuts[:20]) + (" ..." if len(cuts) > 20 else "")
        lines.append(f"{len(cuts)} cut{'s' if len(cuts) != 1 else ''} at {shown} s.")
    else:
        lines.append("No cuts.")
    longest = sorted(segments, key=lambda s: s["start"] - s["end"])[:10]
    for segment in sorted(longest, key=lambda s: s["start"]):
        lines.append(f"- {segment['start']:.1f}-{segment['end']:.1f} s: {_kind_words(segment)}")
    if len(segments) > len(longest):
        lines.append(f"({len(segments) - len(longest)} shorter segments not listed.)")
    return "\n".join(lines)
