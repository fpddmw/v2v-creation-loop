"""Single-image camera geometry for the Video Agent: grid overlays, vanishing points, horizon, FOV.

Pure numpy + Pillow so it runs in the application process (no OpenCV, SciPy or torch).
Every estimate is evidence for the contract's camera rig, not ground truth: functions return
``None`` instead of a value when the image does not support one.

Conventions follow the shared spatial spec: normalised screen coordinates with x 0 = left,
1 = right and y 0 = top, 1 = bottom; angles in degrees.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Working width for line detection; larger images are downscaled first.
ANALYSIS_WIDTH = 640
# Segments shorter than this fraction of the image width are ignored.
MIN_SEGMENT_FRACTION = 0.04
# A segment supports a vanishing point when it points at it within this angle.
INLIER_DEGREES = 1.5
RANSAC_ITERATIONS = 900
# Plausible horizontal field of view for a game or film camera.
HFOV_RANGE = (25.0, 130.0)
# Three segments meet at a point by chance in textured frames; a VP needs at least this many.
MIN_VP_INLIERS = 4
# A VP with this many inlier segments is strong evidence; a horizon resting only on VPs with
# at least SOLID_VP_INLIERS each is reported with medium or high confidence.
STRONG_VP_INLIERS = 8
SOLID_VP_INLIERS = 6
# Roll beyond this is treated as a misread (game and film cameras rarely roll further).
MAX_ROLL_DEGREES = 25.0
# VPs farther than this many image sizes from the centre are too uncertain for a focal estimate.
FOCAL_VP_REACH = 8.0


# Grid overlay ----------------------------------------------------------------------------

def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def grid_overlay(image: Image.Image, step: float = 0.1) -> Image.Image:
    """A copy of ``image`` with a labelled normalised grid (lines every ``step``, labels on edges)."""
    base = image.convert("RGB")
    width, height = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(max(10, round(min(width, height) / 40)))
    count = round(1 / step)
    for index in range(count + 1):
        value = index / count
        major = index % 5 == 0
        colour = (255, 235, 0, 210) if major else (255, 255, 255, 140)
        line_width = 2 if major else 1
        x = min(width - 1, round(value * width))
        y = min(height - 1, round(value * height))
        draw.line([(x, 0), (x, height - 1)], fill=colour, width=line_width)
        draw.line([(0, y), (width - 1, y)], fill=colour, width=line_width)
    for index in range(1, count):
        value = index / count
        label = f"{value:.1f}"
        x = round(value * width)
        y = round(value * height)
        for text, position in ((label, (x + 2, 2)), (label, (x + 2, height - font_height(font) - 3)),
                               (label, (2, y + 2)), (label, (width - text_width(font, label) - 3, y + 2))):
            box = draw.textbbox(position, text, font=font)
            draw.rectangle((box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1), fill=(0, 0, 0, 170))
            draw.text(position, text, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def font_height(font: ImageFont.ImageFont) -> int:
    box = font.getbbox("0.9")
    return box[3] - box[1]


def text_width(font: ImageFont.ImageFont, text: str) -> int:
    box = font.getbbox(text)
    return box[2] - box[0]


# Line segments ---------------------------------------------------------------------------

def _gray_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        array = image.astype(np.float32)
        return array.mean(axis=2) if array.ndim == 3 else array
    return np.asarray(image.convert("L"), dtype=np.float32)


def _sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(gray, 1, mode="edge")
    gx = ((padded[:-2, 2:] + 2 * padded[1:-1, 2:] + padded[2:, 2:])
          - (padded[:-2, :-2] + 2 * padded[1:-1, :-2] + padded[2:, :-2]))
    gy = ((padded[2:, :-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:])
          - (padded[:-2, :-2] + 2 * padded[:-2, 1:-1] + padded[:-2, 2:]))
    return gx, gy


def _box_blur(array: np.ndarray, radius: int) -> np.ndarray:
    """Separable mean filter of half-width ``radius`` (edges replicated), applied twice."""
    size = 2 * radius + 1
    result = array.astype(np.float64)
    for _ in range(2):
        for axis in (0, 1):
            padded = np.pad(result, [(radius + 1, radius) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
            summed = np.cumsum(padded, axis=axis)
            if axis == 0:
                result = (summed[size:] - summed[:-size]) / size
            else:
                result = (summed[:, size:] - summed[:, :-size]) / size
    return result


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected-component labels of ``n`` nodes joined by edges ``a``-``b`` (hook + pointer jumping)."""
    labels = np.arange(n)
    if a.size == 0:
        return labels
    while True:
        la, lb = labels[a], labels[b]
        low = np.minimum(la, lb)
        before = labels.copy()
        np.minimum.at(labels, la, low)
        np.minimum.at(labels, lb, low)
        while True:
            jumped = labels[labels]
            if np.array_equal(jumped, labels):
                break
            labels = jumped
        if np.array_equal(labels, before):
            return labels


def line_segments(gray: Image.Image | np.ndarray, *, min_length: float | None = None,
                  bins: int = 8) -> np.ndarray:
    """Straight segments ``[[x1, y1, x2, y2], ...]`` (pixels of ``gray``) from edge-gradient regions.

    Edge pixels are binned by orientation (two half-bin-offset binnings so a line is never split
    at a bin boundary), joined into 8-connected regions per bin, and each long, thin region is
    fitted with PCA. Duplicates from the two binnings are merged.
    """
    array = _gray_array(gray)
    height, width = array.shape
    if min_length is None:
        min_length = max(8.0, MIN_SEGMENT_FRACTION * width)
    gx, gy = _sobel(array)
    magnitude = np.hypot(gx, gy)
    if not magnitude.any():
        return np.zeros((0, 4))
    # A fixed floor above compression noise, raised in busy images so texture does not merge lines.
    threshold = max(24.0, float(np.percentile(magnitude, 80)))
    mask = magnitude > threshold
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    # Orientation from the smoothed structure tensor: per-pixel gradients of aliased, shallow
    # lines zig-zag at every stair step, which would scatter one line over several bins.
    jxx, jyy, jxy = _box_blur(gx * gx, 2), _box_blur(gy * gy, 2), _box_blur(gx * gy, 2)
    gradient_angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    # Line direction is perpendicular to the gradient; orientation in [0, pi).
    orientation = np.mod(gradient_angle + np.pi / 2, np.pi)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 4))
    index = -np.ones((height, width), dtype=np.int64)
    index[ys, xs] = np.arange(ys.size)
    weight = magnitude[ys, xs]
    theta = orientation[ys, xs]
    bin_width = np.pi / bins
    segments: list[tuple[float, float, float, float, float]] = []
    for offset in (0.0, 0.5):
        pixel_bin = np.floor(np.mod(theta / bin_width + offset, bins)).astype(np.int64)
        edges_a, edges_b = [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ny, nx = ys + dy, xs + dx
            inside = (ny < height) & (nx >= 0) & (nx < width)
            neighbour = np.full(ys.size, -1)
            neighbour[inside] = index[ny[inside], nx[inside]]
            ok = neighbour >= 0
            source = np.nonzero(ok)[0]
            target = neighbour[ok]
            same = pixel_bin[source] == pixel_bin[target]
            edges_a.append(source[same])
            edges_b.append(target[same])
        labels = _components(ys.size, np.concatenate(edges_a), np.concatenate(edges_b))
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
        ends = np.r_[starts[1:], sorted_labels.size]
        for start, end in zip(starts, ends):
            if end - start < min_length * 0.8:
                continue
            members = order[start:end]
            px, py, w = xs[members].astype(np.float64), ys[members].astype(np.float64), weight[members]
            cx, cy = np.average(px, weights=w), np.average(py, weights=w)
            dx, dy = px - cx, py - cy
            cov = np.array([[np.average(dx * dx, weights=w), np.average(dx * dy, weights=w)],
                            [np.average(dx * dy, weights=w), np.average(dy * dy, weights=w)]])
            values, vectors = np.linalg.eigh(cov)
            direction = vectors[:, 1]
            projection = dx * direction[0] + dy * direction[1]
            length = float(projection.max() - projection.min())
            thickness = math.sqrt(max(values[0], 0.0))
            if length < min_length or thickness > 2.5 or length < 6 * (thickness + 0.5):
                continue
            lo, hi = float(projection.min()), float(projection.max())
            segments.append((cx + lo * direction[0], cy + lo * direction[1],
                             cx + hi * direction[0], cy + hi * direction[1], length))
    return _deduplicate(segments)


def _deduplicate(segments: list[tuple[float, float, float, float, float]]) -> np.ndarray:
    kept: list[tuple[float, float, float, float, float]] = []
    for segment in sorted(segments, key=lambda s: -s[4]):
        x1, y1, x2, y2, length = segment
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        angle = math.atan2(y2 - y1, x2 - x1)
        duplicate = False
        for other in kept:
            ox1, oy1, ox2, oy2, olength = other
            other_angle = math.atan2(oy2 - oy1, ox2 - ox1)
            difference = abs((angle - other_angle + math.pi / 2) % math.pi - math.pi / 2)
            if difference > math.radians(6):
                continue
            # Distance of this midpoint from the other line, and overlap along it.
            ux, uy = (ox2 - ox1) / olength, (oy2 - oy1) / olength
            along = (mx - ox1) * ux + (my - oy1) * uy
            across = abs(-(mx - ox1) * uy + (my - oy1) * ux)
            if across < 3 and -length / 2 < along < olength + length / 2:
                duplicate = True
                break
        if not duplicate:
            kept.append(segment)
    return np.array([s[:4] for s in kept], dtype=np.float64).reshape(-1, 4)


# Vanishing points ------------------------------------------------------------------------

def _lines(segments: np.ndarray, centre: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray,
                                                                            np.ndarray, np.ndarray]:
    """Normalised homogeneous lines, midpoints, unit directions and lengths of the segments."""
    p1 = (segments[:, :2] - centre) / scale
    p2 = (segments[:, 2:] - centre) / scale
    ones = np.ones((len(segments), 1))
    lines = np.cross(np.hstack([p1, ones]), np.hstack([p2, ones]))
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    midpoints = np.hstack([(p1 + p2) / 2, ones])
    delta = p2 - p1
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / lengths[:, None]
    return lines, midpoints, directions, lengths * scale


def _residual_degrees(points: np.ndarray, midpoints: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Angle (degrees) between each segment and the line from its midpoint to each point.

    ``points`` is (k, 3) homogeneous; the result is (k, n).
    """
    # Direction from midpoint m to homogeneous v: v_xy - v_w * m_xy (valid at infinity too).
    towards = points[:, None, :2] - points[:, None, 2:3] * midpoints[None, :, :2]
    norm = np.linalg.norm(towards, axis=2)
    cross = np.abs(towards[..., 0] * directions[None, :, 1] - towards[..., 1] * directions[None, :, 0])
    sine = np.divide(cross, norm, out=np.ones_like(cross), where=norm > 1e-12)
    return np.degrees(np.arcsin(np.clip(sine, 0, 1)))


def _refine(lines: np.ndarray, weights: np.ndarray) -> np.ndarray:
    matrix = (lines * weights[:, None]).T @ lines
    _values, vectors = np.linalg.eigh(matrix)
    point = vectors[:, 0]
    if abs(point[2]) > 1e-9 and point[2] < 0:
        point = -point
    return point


def vanishing_points(segments: np.ndarray, size: Sequence[float], *, max_points: int = 3,
                     inlier_degrees: float = INLIER_DEGREES, iterations: int = RANSAC_ITERATIONS,
                     seed: int = 0) -> list[dict[str, Any]]:
    """Up to ``max_points`` vanishing points by sequential RANSAC over segment pairs.

    Each result has ``point`` ([x, y] pixels, or None at infinity), ``direction`` (image direction
    for points at infinity), ``inliers`` (segment count), ``support`` (summed inlier length,
    pixels), ``inlier_indices`` and ``mean_segment_angle_deg`` (0 = horizontal, 90 = vertical).
    """
    width, height = float(size[0]), float(size[1])
    segments = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
    if len(segments) < 2:
        return []
    centre = np.array([width / 2, height / 2])
    scale = max(width, height) / 2
    lines, midpoints, directions, lengths = _lines(segments, centre, scale)
    tolerance = np.full(len(segments), float(inlier_degrees))
    remaining = np.arange(len(segments))
    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []
    min_support = 0.6 * width * 0.25  # e.g. a quarter of the width in total, with a 0.6 slack
    for _ in range(max_points):
        if remaining.size < 3:
            break
        probability = lengths[remaining] / lengths[remaining].sum()
        first = rng.choice(remaining, size=iterations, p=probability)
        second = rng.choice(remaining, size=iterations, p=probability)
        valid = first != second
        hypotheses = np.cross(lines[first[valid]], lines[second[valid]])
        norms = np.linalg.norm(hypotheses, axis=1)
        keep = norms > 1e-9
        hypotheses = hypotheses[keep] / norms[keep, None]
        if not len(hypotheses):
            break
        residual = _residual_degrees(hypotheses, midpoints[remaining], directions[remaining])
        inlier = residual < tolerance[remaining][None, :]
        score = (inlier * lengths[remaining][None, :]).sum(axis=1)
        best = int(np.argmax(score))
        members = remaining[inlier[best]]
        if members.size < MIN_VP_INLIERS or score[best] < min_support:
            break
        point = _refine(lines[members], lengths[members])
        refined_residual = _residual_degrees(point[None, :], midpoints[remaining], directions[remaining])[0]
        members = remaining[refined_residual < tolerance[remaining]]
        if members.size >= MIN_VP_INLIERS:
            point = _refine(lines[members], lengths[members])
        support = float(lengths[members].sum())
        if members.size < MIN_VP_INLIERS or support < min_support:
            break
        angles = np.degrees(np.arctan2(np.abs(directions[members, 1]), np.abs(directions[members, 0])))
        finite = abs(point[2]) > 1e-6 and np.all(np.abs(point[:2] / point[2]) < 1e4)
        record: dict[str, Any] = {
            "point": ([float(point[0] / point[2] * scale + centre[0]),
                       float(point[1] / point[2] * scale + centre[1])] if finite else None),
            "direction": None if finite else [float(point[0]), float(point[1])],
            "inliers": int(members.size),
            "support": round(support, 1),
            "inlier_indices": members.tolist(),
            "mean_segment_angle_deg": round(float(np.average(angles, weights=lengths[members])), 1),
        }
        results.append(record)
        remaining = np.setdiff1d(remaining, members)
    return results


def _is_vertical(vp: dict[str, Any], size: Sequence[float]) -> bool:
    """Vertical-direction VP: built from near-vertical segments and outside (or above/below) the frame."""
    if vp["mean_segment_angle_deg"] < 65:
        return False
    if vp["point"] is None:
        return True
    width, height = size
    x, y = vp["point"]
    return y < -0.25 * height or y > 1.25 * height


def horizon_from_vps(vps: Sequence[dict[str, Any]], size: Sequence[float]) -> dict[str, Any] | None:
    """Horizon line from the most supported finite non-vertical VPs.

    Two VPs: the line through them. One: a level line at its y (roll from a vertical VP when
    there is one). A lone VP far left/right of the frame is rejected: its y says nothing about the
    horizon at the centre without an exact roll. Returns ``{"y": pixel y at the centre column,
    "roll_deg", "points_used", "used": [the VPs]}`` or None.
    """
    width, height = float(size[0]), float(size[1])
    horizontal = sorted((vp for vp in vps if vp["point"] is not None and not _is_vertical(vp, size)
                         and abs(vp["point"][1] - height / 2) < 4 * height),
                        key=lambda vp: -vp["support"])
    if not horizontal:
        return None
    if len(horizontal) >= 2:
        first, second = horizontal[0], horizontal[1]
        (x1, y1), (x2, y2) = first["point"], second["point"]
        if abs(x2 - x1) > 0.25 * width:
            slope = (y2 - y1) / (x2 - x1)
            roll = math.degrees(math.atan(slope))
            if abs(roll) <= MAX_ROLL_DEGREES:
                y_centre = y1 + slope * (width / 2 - x1)
                return {"y": y_centre, "roll_deg": roll, "points_used": 2, "used": [first, second]}
    near = [vp for vp in horizontal if -width <= vp["point"][0] <= 2 * width]
    if not near:
        return None
    vertical = [vp for vp in vps if _is_vertical(vp, size)]
    roll: float | None = None
    if vertical:
        v = max(vertical, key=lambda vp: vp["support"])
        if v["point"] is None:
            dx, dy = v["direction"]
        else:
            dx, dy = v["point"][0] - width / 2, v["point"][1] - height / 2
        if dy < 0:
            dx, dy = -dx, -dy
        # Image-down direction of world verticals: a camera rolled counter-clockwise sees them
        # lean to the left of straight down.
        roll = math.degrees(math.atan2(-dx, dy))
        if abs(roll) > MAX_ROLL_DEGREES:
            roll = None
    x, y = near[0]["point"]
    slope = math.tan(math.radians(roll)) if roll is not None else 0.0
    return {"y": y + slope * (width / 2 - x), "roll_deg": roll, "points_used": 1, "used": [near[0]]}


def focal_from_orthogonal_vps(v1: Sequence[float], v2: Sequence[float],
                              principal: Sequence[float]) -> float | None:
    """Focal length (pixels) from two VPs of orthogonal world directions: f² = -(v1-p)·(v2-p).

    None when the dot product is not negative (the directions cannot be orthogonal).
    """
    a = np.asarray(v1, dtype=np.float64) - np.asarray(principal, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64) - np.asarray(principal, dtype=np.float64)
    dot = float(a @ b)
    if not dot < 0:
        return None
    return math.sqrt(-dot)


def hfov_from_focal(focal: float, width: float) -> float:
    return math.degrees(2 * math.atan(width / (2 * focal)))


def vfov_from_hfov(hfov_deg: float, width: float, height: float) -> float:
    return math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * height / width))


def pitch_from_horizon(horizon_y: float, hfov_deg: float, width: float, height: float) -> float:
    """Camera pitch (degrees, negative looks down) from the normalised horizon height."""
    vfov = math.radians(vfov_from_hfov(hfov_deg, width, height))
    return math.degrees(math.atan((horizon_y - 0.5) * 2 * math.tan(vfov / 2)))


# Whole-image estimate --------------------------------------------------------------------

def estimate_view(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Horizon, roll and horizontal FOV of one frame from its vanishing points.

    Returns ``horizon_y`` (normalised, None when no horizontal VP), ``roll_deg`` (three.js sense:
    positive = camera rolled counter-clockwise seen from behind, so the horizon falls to the
    right; None if unknown),
    ``hfov_deg`` (None unless two plausible orthogonal VPs exist), ``pitch_deg`` (only when both
    horizon and hfov are known), ``vanishing_points`` (normalised), ``confidence`` and ``notes``.
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    original_width, original_height = image.size
    gray = image.convert("L")
    if original_width > ANALYSIS_WIDTH:
        gray = gray.resize((ANALYSIS_WIDTH, max(1, round(original_height * ANALYSIS_WIDTH / original_width))),
                           Image.Resampling.BILINEAR)
    gray = gray.filter(ImageFilter.GaussianBlur(0.8))
    width, height = gray.size
    segments = line_segments(gray)
    vps = vanishing_points(segments, (width, height))
    notes: list[str] = [f"{len(segments)} straight segments; {len(vps)} vanishing points"]
    principal = (width / 2, height / 2)
    reported = []
    for vp in vps:
        entry: dict[str, Any] = {"inliers": vp["inliers"], "support_px": vp["support"],
                                 "mean_segment_angle_deg": vp["mean_segment_angle_deg"],
                                 "vertical": _is_vertical(vp, (width, height))}
        if vp["point"] is None:
            entry.update(at_infinity=True, direction=[round(v, 4) for v in vp["direction"]])
        else:
            entry.update(at_infinity=False, x=round(vp["point"][0] / width, 4), y=round(vp["point"][1] / height, 4))
        reported.append(entry)
    horizon = horizon_from_vps(vps, (width, height))
    horizon_y = None if horizon is None else horizon["y"] / height
    roll = None if horizon is None or horizon["roll_deg"] is None else horizon["roll_deg"]
    has_horizontal = any(vp["point"] is not None and not _is_vertical(vp, (width, height)) for vp in vps)
    if horizon is None and has_horizontal:
        notes.append("horizontal VPs lie far outside the frame (near-parallel lines): horizon not placed")
    elif horizon is None:
        notes.append("no finite non-vertical vanishing point: horizon not measured")
    elif horizon["points_used"] == 1:
        notes.append("horizon from a single vanishing point" +
                     ("; roll from vertical lines" if roll is not None else "; roll unknown (assumed level)"))
    if horizon_y is not None and not -0.25 <= horizon_y <= 1.25:
        notes.append(f"horizon estimate y={horizon_y:.2f} is outside the frame: reported as null "
                     "(single-frame VPs cannot place an off-screen horizon reliably)")
        horizon_y, roll, horizon = None, None, None
    # Very distant VPs carry almost no focal information and huge position error.
    reach = FOCAL_VP_REACH * max(width, height)
    finite = [vp for vp in vps if vp["point"] is not None
              and math.hypot(vp["point"][0] - principal[0], vp["point"][1] - principal[1]) < reach]
    hfov = None
    best_pair = None
    for i in range(len(finite)):
        for j in range(i + 1, len(finite)):
            focal = focal_from_orthogonal_vps(finite[i]["point"], finite[j]["point"], principal)
            if focal is None:
                continue
            # A VP close to the principal point makes f² = -(a·b) the product of a tiny, noisy
            # vector and a huge one: skip pairs where one VP is under ~14 deg off the axis.
            nearest = min(math.hypot(finite[k]["point"][0] - principal[0], finite[k]["point"][1] - principal[1])
                          for k in (i, j))
            if nearest < 0.25 * focal:
                continue
            fov = hfov_from_focal(focal, width)
            if not HFOV_RANGE[0] <= fov <= HFOV_RANGE[1]:
                continue
            if min(finite[i]["inliers"], finite[j]["inliers"]) < 5:
                continue
            weight = min(finite[i]["support"], finite[j]["support"])
            if best_pair is None or weight > best_pair[0]:
                best_pair = (weight, fov, finite[i], finite[j])
    if best_pair is not None:
        hfov = best_pair[1]
        notes.append("hfov assumes the two strongest finite VPs are orthogonal world directions "
                     "and the principal point is the image centre")
    elif len(finite) >= 2:
        notes.append("finite VPs are not consistent with orthogonal directions: hfov not measured")
    else:
        notes.append("fewer than two usable finite VPs (the rest are at or near infinity): hfov not measured")
    # Cross-check against the vertical VP: the horizon must be perpendicular to the direction
    # of world verticals and sit f²/D from the principal point on the other side (D = distance
    # to the vertical VP; at infinity the horizon passes through the principal point).
    checks: list[bool] = []
    vertical = [vp for vp in vps if _is_vertical(vp, (width, height))]
    if vertical and horizon is not None and horizon_y is not None:
        v = max(vertical, key=lambda vp: vp["support"])
        if v["point"] is None:
            direction, distance = np.array(v["direction"], dtype=np.float64), math.inf
        else:
            offset = np.array(v["point"]) - np.array(principal)
            distance = float(np.linalg.norm(offset))
            direction = offset
        direction = direction / np.linalg.norm(direction)
        horizon_roll = math.radians(horizon["roll_deg"] or 0.0)
        along = np.array([math.cos(horizon_roll), math.sin(horizon_roll)])
        if horizon["roll_deg"] is not None:
            skew = abs(math.degrees(math.asin(min(1.0, abs(float(along @ direction))))))
            checks.append(skew <= 3.0)
            if skew > 3.0:
                notes.append(f"horizon is {skew:.1f} deg off perpendicular to the vertical lines")
        if hfov is not None:
            focal = (width / 2) / math.tan(math.radians(hfov) / 2)
            expected = 0.0 if math.isinf(distance) else -focal ** 2 / distance
            actual = float((np.array([width / 2, horizon_y * height]) - np.array(principal)) @ direction)
            tolerance = 0.04 * height + 0.15 * abs(expected)
            checks.append(abs(actual - expected) <= tolerance)
            if abs(actual - expected) > tolerance:
                notes.append("horizon, hfov and the vertical VP disagree (one VP is probably spurious): "
                             "hfov withdrawn")
                hfov = None
    strong = [vp for vp in vps if vp["inliers"] >= STRONG_VP_INLIERS]
    # Solid: every VP the horizon rests on has enough segments, and one lies near the frame.
    horizon_solid = (horizon is not None and horizon_y is not None
                     and all(vp["inliers"] >= SOLID_VP_INLIERS for vp in horizon["used"])
                     and any(-0.5 * width <= vp["point"][0] <= 1.5 * width for vp in horizon["used"]))
    if not all(checks):
        confidence = "low"
    elif (horizon_solid and hfov is not None and horizon["points_used"] == 2 and len(strong) >= 2
          and checks):
        confidence = "high"
    elif horizon_solid:
        confidence = "medium"
    else:
        confidence = "low"
    # Report an FOV only on a checked geometry, or from two strong VPs; otherwise say what it read.
    if hfov is not None and confidence != "high" and (
            confidence == "low" or min(best_pair[2]["inliers"], best_pair[3]["inliers"]) < SOLID_VP_INLIERS):
        notes.append(f"unverified hfov reading {hfov:.0f} deg withdrawn (weak or unchecked VPs)")
        hfov = None
    pitch = None
    if horizon_y is not None and hfov is not None:
        pitch = pitch_from_horizon(horizon_y, hfov, width, height)
    return {
        "image_size": [original_width, original_height],
        "analysis_size": [width, height],
        "horizon_y": None if horizon_y is None else round(horizon_y, 4),
        "roll_deg": None if roll is None else round(roll, 2),
        "hfov_deg": None if hfov is None else round(hfov, 1),
        "pitch_deg": None if pitch is None else round(pitch, 2),
        "vanishing_points": reported,
        "segment_count": int(len(segments)),
        "confidence": confidence,
        "notes": notes,
    }


# Camera rotation rates -------------------------------------------------------------------

def _phase_shift(a: np.ndarray, b: np.ndarray, window: np.ndarray) -> tuple[float, float, float]:
    spectrum = np.fft.fft2(a * window) * np.conj(np.fft.fft2(b * window))
    spectrum /= np.abs(spectrum) + 1e-6
    correlation = np.fft.ifft2(spectrum).real
    y, x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    peak = float(correlation[y, x])
    height, width = correlation.shape
    row = correlation[y]
    left, centre, right = row[(x - 1) % width], row[x], row[(x + 1) % width]
    denominator = left - 2 * centre + right
    sub = 0.5 * (left - right) / denominator if abs(denominator) > 1e-9 else 0.0
    if y > height // 2:
        y -= height
    if x > width // 2:
        x -= width
    return x + sub, float(y), peak


def camera_rates(frames: Sequence[np.ndarray], timestamps: Sequence[float], hfov_deg: float,
                 *, crop: tuple[float, float, float, float] = (0.18, 0.72, 0.18, 0.82),
                 min_peak: float = 0.03) -> dict[str, Any]:
    """Yaw and pitch rates (deg/s) between consecutive grey frames by phase correlation.

    Positive yaw turns right; positive pitch tilts up. ``crop`` (y0, y1, x0, x1 fractions) keeps
    the measurement away from corner HUD. Pairs with a weak correlation peak (cuts, blur) are
    excluded from the summary but listed.
    """
    if len(frames) != len(timestamps) or len(frames) < 2:
        raise ValueError("camera_rates needs at least two frames with timestamps")
    height, width = np.asarray(frames[0]).shape[:2]
    y0, y1, x0, x1 = (int(height * crop[0]), int(height * crop[1]), int(width * crop[2]), int(width * crop[3]))
    window = np.outer(np.hanning(y1 - y0), np.hanning(x1 - x0)).astype(np.float32)
    focal = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    samples = []
    previous = None
    for frame, timestamp in zip(frames, timestamps):
        gray = _gray_array(frame)[y0:y1, x0:x1]
        gray = gray - gray.mean()
        if previous is not None:
            dx, dy, peak = _phase_shift(previous[0], gray, window)
            dt = float(timestamp) - previous[1]
            if dt <= 0:
                previous = (gray, float(timestamp))
                continue
            # The correlation reports the view's displacement: dx > 0 when the view moved right
            # (content slid left, camera turned right), dy > 0 when it moved down (tilted down).
            yaw = math.degrees(math.atan(dx / focal)) / dt
            pitch = -math.degrees(math.atan(dy / focal)) / dt
            samples.append({"t0": round(previous[1], 3), "t1": round(float(timestamp), 3),
                            "yaw_deg_per_s": round(yaw, 2), "pitch_deg_per_s": round(pitch, 2),
                            "peak": round(peak, 3), "confident": bool(peak >= min_peak)})
        previous = (gray, float(timestamp))
    confident = [s for s in samples if s["confident"]]
    summary: dict[str, Any] = {"pairs": len(samples), "confident_pairs": len(confident)}
    if confident:
        yaw = np.array([s["yaw_deg_per_s"] for s in confident])
        pitch = np.array([s["pitch_deg_per_s"] for s in confident])
        spans = np.array([s["t1"] - s["t0"] for s in confident])
        summary.update(
            yaw_deg_per_s_median=round(float(np.median(yaw)), 2),
            pitch_deg_per_s_median=round(float(np.median(pitch)), 2),
            yaw_deg_per_s_mean=round(float(np.average(yaw, weights=spans)), 2),
            pitch_deg_per_s_mean=round(float(np.average(pitch, weights=spans)), 2),
            yaw_total_deg=round(float((yaw * spans).sum()), 1),
            pitch_total_deg=round(float((pitch * spans).sum()), 1),
        )
    return {"hfov_deg": hfov_deg, "summary": summary, "samples": samples}
