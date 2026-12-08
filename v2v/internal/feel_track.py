"""Feel track: what the recorded hands did, and how the source answered them.

A gameplay recording carries the player's inputs next to the picture. Three things follow from holding the
two side by side, none of which a still frame or a contract written from frames can give:

``look``      How fast the source turns for how far the look stick is pushed (degrees per second per
              deflection, from the motion track's pan and the recorded stick), and how long after the
              stick the picture answers. This is the source's look response, the number a build's look
              speed has to match.
``seconds``   Per second: how hard the move stick was pushed while the picture really moved, in the
              camera's frame, and how far the picture turned. Summed over a place this is the travel the
              inputs imply, so a drawn route can be checked against the hands that walked it
              (``route_budget``): a 27 m route for 54 s of pushed stick is a route no build can follow at
              a believable walking speed.
``feedback``  For every button: does the picture change in the same spot shortly after it is pressed,
              more often than at other moments (``press_feedback``)? Presses are averaged per button, so
              a change that belongs to the press stands out against camera motion, which does not repeat
              in one spot. A replay of a build is measured the same way with the same presses
              (``compare_feedback``): a button the source answers and the build ignores is a missing
              reaction.

Limits, stated plainly:

- Stick values and presses come from the recording; for footage labelled by a model (NitroGen) they are
  estimates, and a deflection never quite reaches 1.
- Turn rates are picture pans times the contract's field of view. A wrong field of view scales them, but
  it scales a build using the same field of view identically, so the comparison holds.
- Sideways movement also pans the picture, so the look response only uses moments without it.
- Travel is stick time, not distance: walls, slow zones and sprinting are invisible to it. It supports
  "this route is several times too short or too long", not a position.
- A press reaction must be visible at 160x90 and repeat in the same screen area. One-off reactions, sound
  and reactions spread over the whole frame are not found; fewer than ``MIN_PRESSES`` presses are not judged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "gamedevbench.feel-track.v1"
FEEDBACK_SCHEMA = "gamedevbench.press-feedback.v1"
FILE = "feel_track.json"
STICK_KEYS = frozenset("wasdijkl")      # the replay's stick directions; motion_track covers those
MOVE_KEYS = frozenset("wasd")           # held to move in a keyboard recording too
DEFLECTIONS = (0.05, 0.2, 0.35, 0.5, 0.75, 1.01)
MIN_PRESSES = 4
RESPONSE_Z = 5.0                        # a button's mean change map must stand this far above other moments
RESPONSE_SHARE = 0.25                   # ... and this share of its presses must show it (above chance)
LOOK_RELIABLE = 0.6                     # stick-to-pan correlation below which the look curve is not trusted
BUDGET_FACTOR = 2.5                     # a place whose implied speed is this far from the typical one is
                                        # disputed (walking against sprinting stays inside it)
MIN_PUSH_SECONDS = 8.0

_FPS = 10.0
_GRID = (16, 9)
_AFTER = (2, 7)                         # frames after a press that are compared with the frame before it
_CONFIDENT = 0.4
_MOVING_ENERGY = 0.01


# Inputs ----------------------------------------------------------------------------------------

def _name(key: str) -> str:
    return "Space" if key == " " else key


def load_sticks(path: Path, start: float = 0.0, end: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(seconds, left stick [x, y], right stick [x, y]) from a ``gamepad.jsonl``; y is negative for up."""
    times, left, right = [], [], []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            t = float(row.get("time_ns") or 0) / 1e9
            if t < start or (end is not None and t > end):
                continue
            times.append(t)
            left.append(row.get("left_stick") or [0.0, 0.0])
            right.append(row.get("right_stick") or [0.0, 0.0])
    return np.array(times), np.array(left, dtype=float).reshape(-1, 2), np.array(right, dtype=float).reshape(-1, 2)


def trace_presses(trace: Path, start: float = 0.0, end: float | None = None) -> dict[str, list[float]]:
    """Seconds of every non-repeating key press in an ``input.jsonl``, by key, without the stick keys.

    I/J/K/L are a stick's directions only in a trace made from a gamepad (it has ``nitrogen/gamepad.jsonl``
    beside it); in a keyboard recording they are buttons like any other (inventory, journal, light)."""
    sticks = STICK_KEYS if (Path(trace).parent / "nitrogen" / "gamepad.jsonl").is_file() else MOVE_KEYS
    presses: dict[str, list[float]] = {}
    with Path(trace).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") != "key_press" or row.get("repeat"):
                continue
            key, t = str(row.get("key") or ""), float(row.get("time_ns") or 0) / 1e9
            if not key or key.casefold() in sticks or t < start or (end is not None and t > end):
                continue
            presses.setdefault(key, []).append(round(t - start, 3))
    return presses


def _per_row(times: np.ndarray, values: np.ndarray, rows: np.ndarray, step: float, lag: float) -> np.ndarray:
    """Mean of ``values`` over each row's interval, read ``lag`` seconds earlier (the hand leads the picture)."""
    total = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    low = np.searchsorted(times, rows - step / 2 - lag)
    high = np.searchsorted(times, rows + step / 2 - lag)
    count = np.maximum(high - low, 1)[:, None]
    return (total[high] - total[low]) / count


# Look response and travel ----------------------------------------------------------------------

def _motion_arrays(motion: Mapping[str, Any]) -> dict[str, np.ndarray]:
    rows = motion.get("rows") or []
    return {key: np.array([float(row.get(key) or 0.0) for row in rows]) for key in ("t", "pan", "energy", "confidence")}


def look_response(times: np.ndarray, left: np.ndarray, right: np.ndarray, motion: Mapping[str, Any],
                  hfov_deg: float) -> dict[str, Any] | None:
    """Degrees per second of turning per look-stick deflection, and the lag between stick and picture."""
    m = _motion_arrays(motion)
    if len(m["t"]) < 30 or len(times) < 30:
        return None
    step = float(np.median(np.diff(m["t"])))
    sure = m["confidence"] > _CONFIDENT
    best_lag, best = 0.0, -2.0
    for lag in np.arange(0.0, 0.31, 0.05):
        stick = _per_row(times, right, m["t"], step, float(lag))[:, 0]
        if stick[sure].std() < 1e-6 or m["pan"][sure].std() < 1e-6:
            return None
        value = float(np.corrcoef(stick[sure], m["pan"][sure])[0, 1])
        if value > best:
            best_lag, best = float(lag), value
    stick = _per_row(times, right, m["t"], step, best_lag)[:, 0]
    strafe = _per_row(times, left, m["t"], step, best_lag)[:, 0]
    usable = sure & (np.abs(strafe) < 0.15)
    rate = np.sign(stick) * m["pan"] * hfov_deg
    curve = []
    for low, high in zip(DEFLECTIONS, DEFLECTIONS[1:]):
        chosen = usable & (np.abs(stick) >= low) & (np.abs(stick) < high)
        if chosen.sum() >= 8:
            curve.append({"from": low, "to": min(high, 1.0), "deg_per_s": round(float(np.median(rate[chosen])), 1),
                          "upper_deg_per_s": round(float(np.percentile(rate[chosen], 75)), 1),
                          "samples": int(chosen.sum())})
    if not curve:
        return None
    rates = [row["deg_per_s"] for row in curve]
    # Trusted only when the stick explains the picture's turning and a harder push turns faster. In a
    # vehicle or behind an orbit camera the picture also turns with steering and with the character.
    reliable = bool(best >= LOOK_RELIABLE and len(curve) >= 2 and rates[-1] == max(rates) and rates[-1] > 0)
    return {"lag_s": round(best_lag, 2), "correlation": round(best, 3), "reliable": reliable,
            "hfov_deg": hfov_deg, "curve": curve,
            "full_deg_per_s": curve[-1]["deg_per_s"], "full_deflection": [curve[-1]["from"], curve[-1]["to"]]}


def travel_seconds(times: np.ndarray, left: np.ndarray, right: np.ndarray, motion: Mapping[str, Any],
                   hfov_deg: float, lag: float) -> list[list[float]]:
    """Per second ``[t, forward, right, turn_deg]``: mean move-stick push in the camera's frame while the
    picture moves, and how far the picture turned while the look stick was off centre."""
    m = _motion_arrays(motion)
    if not len(m["t"]):
        return []
    step = float(np.median(np.diff(m["t"]))) if len(m["t"]) > 1 else 1 / 6
    move = _per_row(times, left, m["t"], step, lag)
    look = _per_row(times, right, m["t"], step, lag)[:, 0]
    moving = m["energy"] > _MOVING_ENERGY
    pushed = (np.hypot(move[:, 0], move[:, 1]) > 0.2) & moving
    turned = np.abs(look) > 0.05
    rows = []
    for second in range(int(math.ceil(float(m["t"][-1])))):
        inside = (m["t"] >= second) & (m["t"] < second + 1)
        if not inside.any():
            continue
        share = 1.0 / inside.sum()
        rows.append([second,
                     round(float((-move[:, 1] * pushed)[inside].sum() * share), 3),
                     round(float((move[:, 0] * pushed)[inside].sum() * share), 3),
                     round(float((m["pan"] * turned)[inside].sum() * step * hfov_deg), 1)])
    return rows


def path(feel: Mapping[str, Any], speed_mps: float, start: float, end: float,
         pose: Sequence[float] = (0.0, 0.0, 0.0)) -> list[dict[str, float]]:
    """Dead-reckoned poses, one per second, from ``pose`` (x_m, z_m, yaw_deg; yaw 0 faces -Z, positive
    turns right). Stick time times one speed: walls and sprinting are not in it."""
    x, z, yaw = (float(v) for v in pose)
    poses = []
    for t, forward, right, turn in feel.get("seconds") or []:
        if t < start or t >= end:
            continue
        yaw += turn / 2
        heading = math.radians(yaw)
        x += (math.sin(heading) * forward + math.cos(heading) * right) * speed_mps
        z += (-math.cos(heading) * forward + math.sin(heading) * right) * speed_mps
        yaw += turn / 2
        poses.append({"t": t + 1, "x_m": round(x, 2), "z_m": round(z, 2), "yaw_deg": round(yaw, 1)})
    return poses


# Routes against the hands ------------------------------------------------------------------------

def _spans(place: Mapping[str, Any]) -> list[tuple[float, float]]:
    spans = [(float(a), float(b)) for a, b in (s for s in place.get("time_spans") or []
                                                 if isinstance(s, (list, tuple)) and len(s) == 2)]
    route = [p for p in place.get("route") or [] if isinstance(p, Mapping) and isinstance(p.get("t"), (int, float))]
    if not spans and len(route) > 1:
        spans = [(min(p["t"] for p in route), max(p["t"] for p in route))]
    return spans


def route_budget(design: Mapping[str, Any], feel: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per place with a route: its drawn length, the seconds of full push the hands spent there, and the
    speed that makes the two agree (``implied_mps``)."""
    seconds = feel.get("seconds") or []
    rows = []
    for place in design.get("places") or []:
        if not isinstance(place, Mapping) or not place.get("id"):
            continue
        route = sorted((p for p in (place.get("route") or []) if isinstance(p, Mapping)
                        and all(isinstance(p.get(k), (int, float)) for k in ("t", "x_m", "z_m"))), key=lambda p: p["t"])
        if len(route) < 2:
            continue
        spans = _spans(place)
        length = sum(math.hypot(b["x_m"] - a["x_m"], b["z_m"] - a["z_m"]) for a, b in zip(route, route[1:]))
        push = sum(math.hypot(forward, right) for t, forward, right, _ in seconds
                   if any(a <= t < b for a, b in spans))
        rows.append({"place": str(place["id"]), "route_m": round(length, 1), "push_seconds": round(push, 1),
                     "implied_mps": round(length / push, 2) if push >= MIN_PUSH_SECONDS else None})
    return rows


def disputed_routes(design: Mapping[str, Any], feel: Mapping[str, Any] | None) -> dict[str, str]:
    """Places whose route the recorded hands cannot have walked at the speed the footage as a whole
    implies: ``{place id: one sentence}``. The typical speed is the stick-time-weighted median over all
    places, so it needs at least two places with enough stick time; one place alone has nothing to be
    compared with."""
    if not feel:
        return {}
    rows = [row for row in route_budget(design, feel) if row["implied_mps"]]
    if len(rows) < 2:
        return {}
    typical = typical_speed(rows)
    disputed = {}
    for row in rows:
        ratio = row["implied_mps"] / typical
        if ratio > BUDGET_FACTOR or ratio < 1 / BUDGET_FACTOR:
            disputed[row["place"]] = (
                f"the route is {row['route_m']:g} m long but the move stick is pushed there, with the picture "
                f"moving, for {row['push_seconds']:g} s: {row['implied_mps']:g} m/s, against {typical:.2g} m/s over "
                f"the whole recording. Either the route leaves out most of the walking there (add the points the "
                f"hands walked) or the place is drawn about {max(ratio, 1 / ratio):.1f}x too "
                f"{'small' if ratio < 1 else 'large'}" if ratio < 1 else
                f"the route is {row['route_m']:g} m long but the move stick is pushed there, with the picture "
                f"moving, for only {row['push_seconds']:g} s: {row['implied_mps']:g} m/s, against {typical:.2g} m/s "
                f"over the whole recording. The route or the place is drawn about {ratio:.1f}x too long")
    return disputed


def typical_speed(rows: Sequence[Mapping[str, Any]]) -> float:
    """The stick-time-weighted median of the places' implied speeds."""
    ordered = sorted(rows, key=lambda row: row["implied_mps"])
    half, seen = sum(row["push_seconds"] for row in ordered) / 2, 0.0
    for row in ordered:
        seen += row["push_seconds"]
        if seen >= half:
            return float(row["implied_mps"])
    return float(ordered[-1]["implied_mps"])


def route_hints(design: Mapping[str, Any], feel: Mapping[str, Any] | None, every: int = 5) -> dict[str, list[dict]]:
    """For each disputed place: where the hands alone would have taken the camera, from the route's first
    pose at the recording's typical speed, one pose every ``every`` seconds. A starting point for redrawing
    the route; walls, pauses at a wall and sprinting are not in it."""
    disputed = disputed_routes(design, feel)
    if not disputed:
        return {}
    speed = typical_speed([row for row in route_budget(design, feel) if row["implied_mps"]])
    hints = {}
    for place in design.get("places") or []:
        if not isinstance(place, Mapping) or str(place.get("id")) not in disputed:
            continue
        first = min((p for p in place.get("route") or [] if isinstance(p, Mapping) and "t" in p), key=lambda p: p["t"])
        pose, poses = (first.get("x_m") or 0.0, first.get("z_m") or 0.0, first.get("yaw_deg") or 0.0), []
        for start, end in _spans(place):
            walked = path(feel, speed, start, end, pose)
            if walked:
                pose = (walked[-1]["x_m"], walked[-1]["z_m"], walked[-1]["yaw_deg"])
                poses += [p for p in walked if int(p["t"]) % every == 0]
        hints[str(place["id"])] = poses
    return hints


# Press feedback ----------------------------------------------------------------------------------

def _small_frames(video: Path, start: float, end: float | None) -> np.ndarray:
    from v2v.internal import motion_track

    chunks = list(motion_track._frames(Path(video), start, end, _FPS))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros((0, 90, 160), np.float32)


def _change_maps(frames: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    """For each index: how much each screen block changed between the frame before it and the frames
    0.2-0.6 s after it, minus that frame pair's typical block (camera motion moves every block)."""
    columns, rows = _GRID
    count, height, width = frames.shape
    idx = np.array([i for i in indices if 1 <= i and i + _AFTER[1] <= count - 1], dtype=int)
    if not len(idx):
        return np.zeros((0, rows, columns), np.float32)
    base = frames[idx - 1]
    best = np.zeros((len(idx), rows, columns), np.float32)
    for k in range(*_AFTER):
        difference = np.abs(frames[idx + k] - base)
        best = np.maximum(best, difference.reshape(len(idx), rows, height // rows, columns, width // columns)
                          .mean(axis=(2, 4)))
    return best - np.median(best.reshape(len(idx), -1), axis=1)[:, None, None]


def press_feedback(video: Path, presses: Mapping[str, Sequence[float]], start: float = 0.0,
                   end: float | None = None) -> dict[str, dict[str, Any]]:
    """Per key: whether the picture answers its presses. ``presses`` are seconds from ``start``.

    ``responds`` is True when the mean change map of the presses stands ``RESPONSE_Z`` standard errors
    above 1500 other moments of the same video in some screen block, and the share of presses showing a
    change there beats chance by ``RESPONSE_SHARE``. ``area`` is that block's centre, 0-1 from the top left."""
    frames = _small_frames(video, start, end)
    result: dict[str, dict[str, Any]] = {}
    if len(frames) < 60:
        return result
    control = _change_maps(frames, np.random.default_rng(7).integers(2, len(frames) - 8, 1500).tolist())
    mean, deviation = control.mean(axis=0), control.std(axis=0) + 1e-3
    columns, rows = _GRID
    for key, seconds in presses.items():
        maps = _change_maps(frames, [int(round(t * _FPS)) for t in seconds])
        entry: dict[str, Any] = {"presses": len(seconds), "measured": int(len(maps))}
        if len(maps) >= MIN_PRESSES:
            z = (maps.mean(axis=0) - mean) / (deviation / math.sqrt(len(maps)))
            row, column = np.unravel_index(int(np.argmax(z)), z.shape)
            limit = mean[row, column] + 2 * deviation[row, column]
            share = float((maps[:, row, column] > limit).mean())
            chance = float((control[:, row, column] > limit).mean())
            entry.update({"z": round(float(z.max()), 1), "share": round(share, 2), "chance": round(chance, 2),
                          "area": [round(float((column + 0.5) / columns), 2), round(float((row + 0.5) / rows), 2)],
                          "blocks": int((z > RESPONSE_Z).sum()),
                          "responds": bool(z.max() >= RESPONSE_Z and share - chance >= RESPONSE_SHARE)})
        result[key] = entry
    return result


def compare_feedback(reference: Path, build: Path, trace: Path, offset: float, seconds: float) -> dict[str, Any]:
    """Do the build's presses get an answer where the source's do? ``offset`` is where the replay starts in
    the build's video. ``score`` is the share of buttons the source answers that the build answers too;
    None when the source answers none (then there is nothing to hold the build to)."""
    presses = trace_presses(trace, 0.0, seconds)
    if not presses:
        return {"schema": FEEDBACK_SCHEMA, "score": None, "reason": "the trace has no button presses"}
    source = press_feedback(reference, presses, 0.0, seconds)
    answered = [key for key, entry in source.items() if entry.get("responds")]
    if not answered:
        return {"schema": FEEDBACK_SCHEMA, "score": None, "buttons": source,
                "reason": "no button of the source shows a repeatable picture change after its presses"}
    built = press_feedback(build, {key: presses[key] for key in answered}, max(0.0, offset), max(0.0, offset) + seconds)
    rows, missing = [], []
    for key in answered:
        ref, own = source[key], built.get(key) or {}
        # The build need not react in the same block, but it must react about as reliably as the source.
        reacts = bool(own.get("responds")) or (own.get("share", 0) - own.get("chance", 0)) >= 0.5 * (ref["share"] - ref["chance"])
        rows.append({"key": key, "presses": ref["presses"], "source_share": ref["share"], "source_area": ref["area"],
                     "build_share": own.get("share"), "build_area": own.get("area"), "build_reacts": reacts})
        if not reacts:
            missing.append(f"`{_name(key)}`: {round(100 * ref['share'])}% of {ref['presses']} presses change the source's "
                           f"picture around ({ref['area'][0]:g}, {ref['area'][1]:g}) within 0.6 s; the build shows "
                           + (f"that for {round(100 * own['share'])}%" if "share" in own else "no measurable reaction"))
    return {"schema": FEEDBACK_SCHEMA, "score": round(sum(r["build_reacts"] for r in rows) / len(rows), 3),
            "buttons": rows, "missing": missing,
            "unjudged": sorted(key for key, entry in source.items() if "responds" not in entry),
            "how_to_read": "Presses of one button are averaged, so a change that belongs to the press stands out "
                           "against camera motion. Areas are screen positions 0-1 from the top left. Buttons the "
                           f"source does not visibly answer, or pressed fewer than {MIN_PRESSES} times, are not judged."}


# The saved track ---------------------------------------------------------------------------------

def find_recording(package: Path) -> Path | None:
    """The first recording folder of a package that has both an input trace and analog gamepad frames."""
    for folder in sorted((Path(package) / "recordings").glob("*")):
        if (folder / "nitrogen" / "gamepad.jsonl").is_file() and (folder / "input.jsonl").is_file():
            return folder
    return None


def measure_feel(recording: Path, hfov_deg: float = 80.0) -> dict[str, Any] | None:
    """The feel track of one recording folder (``recording.mp4``, ``input.jsonl``, ``nitrogen/gamepad.jsonl``)."""
    from v2v.internal import motion_track

    recording = Path(recording)
    video, pad, trace = recording / "recording.mp4", recording / "nitrogen" / "gamepad.jsonl", recording / "input.jsonl"
    if not video.is_file() or not (pad.is_file() or trace.is_file()):
        return None
    from v2v.internal import input_response

    motion = motion_track.measure_motion(video)
    feel: dict[str, Any] = {"schema": SCHEMA, "recording": recording.name, "hfov_deg": hfov_deg,
                            # Every input the picture answers, whatever the game: sticks, held keys, mouse.
                            "response": input_response.measure(recording, motion)}
    if pad.is_file():
        times, left, right = load_sticks(pad)
        look = look_response(times, left, right, motion, hfov_deg)
        lag = look["lag_s"] if look else 0.1
        feel.update(look=look, seconds_columns=["t", "forward", "right", "turn_deg"],
                    seconds=travel_seconds(times, left, right, motion, hfov_deg, lag))
    if trace.is_file():
        feel["feedback"] = press_feedback(video, trace_presses(trace))
    return feel


def describe(feel: Mapping[str, Any]) -> str:
    """A few plain lines: the look response, the stick time, and which buttons the picture answers."""
    from v2v.internal import input_response

    lines = ["How the picture answers each input (speeds in frame-widths per second): " + line
             for line in input_response.describe(feel.get("response"))[:1]]
    lines += input_response.describe(feel.get("response"))[1:]
    look = feel.get("look")
    if look and look.get("reliable", True):
        steps = ", ".join(f"{row['from']:g}-{row['to']:g}: {row['deg_per_s']:g}" for row in look["curve"])
        lines.append(f"Look response (deg/s by stick deflection, at {look['hfov_deg']:g} deg field of view): {steps}. "
                     f"The picture answers the stick after about {look['lag_s']:g} s.")
    elif look:
        lines.append(f"No look response: the look stick explains too little of the picture's turning (correlation "
                     f"{look['correlation']:g}), as behind an orbit camera or in a vehicle, where steering and the "
                     "character turn the picture too.")
    seconds = feel.get("seconds") or []
    if seconds:
        push = sum(math.hypot(row[1], row[2]) for row in seconds)
        lines.append(f"The move stick is pushed, with the picture moving, for {push:.0f} of {len(seconds)} s.")
    feedback = feel.get("feedback") or {}
    answered = [f"`{_name(key)}` ({round(100 * e['share'])}% of {e['presses']} presses, around "
                f"({e['area'][0]:g}, {e['area'][1]:g}))" for key, e in feedback.items() if e.get("responds")]
    silent = [f"`{_name(key)}`" for key, e in feedback.items() if e.get("responds") is False]
    if answered:
        lines.append("Buttons the picture visibly answers within 0.6 s: " + "; ".join(answered) + ".")
    if silent:
        lines.append("Pressed without a repeatable visible answer: " + ", ".join(silent) + ".")
    return "\n".join(lines)


def save_feel_track(package: Path, directory: Path, hfov_deg: float = 80.0) -> str:
    """Write ``feel_track.json`` into ``directory`` when the package has an analog recording and the file is
    missing; returns its summary ('' without one). Never raises."""
    target = Path(directory) / FILE
    try:
        if target.is_file():
            return str(json.loads(target.read_text(encoding="utf-8")).get("summary") or "")
        recording = find_recording(package)
        feel = measure_feel(recording, hfov_deg) if recording else None
        if not feel:
            return ""
        summary = describe(feel)
        target.write_text(json.dumps({"schema": feel["schema"], "summary": summary,
                                      **{k: v for k, v in feel.items() if k != "schema"}},
                                     separators=(",", ":")) + "\n", encoding="utf-8")
        return summary
    except Exception:  # noqa: BLE001 - a measurement never fails the step that asked for it
        return ""


def look_against_source(controls: dict[str, Any], feel: Mapping[str, Any] | None) -> dict[str, Any]:
    """Add to a controls-probe result how the build's stick turn rate compares with the source's.

    The probe pushes the stick fully; the source's top deflection bin (model-labelled sticks stop near 0.9)
    has a median and an upper quartile, and a turn curve that steepens toward full push. A build is in
    range from 0.7x the source's median to 1.6x its upper quartile."""
    look = (feel or {}).get("look") or {}
    build = ((controls.get("feel") or {}) if isinstance(controls, dict) else {}).get("stick_turn_deg_per_s")
    if not look.get("curve") or not look.get("reliable", True) or not isinstance(build, (int, float)):
        return controls
    top = look["curve"][-1]
    low, high = 0.7 * top["deg_per_s"], 1.6 * max(top["upper_deg_per_s"], top["deg_per_s"])
    controls["look_against_source"] = {
        "build_deg_per_s": build, "source_deg_per_s": top["deg_per_s"], "source_upper_deg_per_s": top["upper_deg_per_s"],
        "range_deg_per_s": [round(low, 1), round(high, 1)], "within": bool(low <= abs(build) <= high),
        "source_curve": [[row["from"], row["to"], row["deg_per_s"]] for row in look["curve"]]}
    return controls


def run_feel_track(run_dir: Path) -> dict[str, Any] | None:
    """The feel track a build run was handed (None for a run without one)."""
    return load_feel_track(Path(run_dir) / "public-inputs" / "video_agent" / "analysis")


def load_feel_track(directory: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((Path(directory) / FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == SCHEMA else None
