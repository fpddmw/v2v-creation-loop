"""Measured space: where a build puts its camera and objects, against where the reference has them.

The reviewers judge frames by eye, and the frame metric mixes texture with geometry, so neither says
"the cap man is 0.2 of the screen too far right and half the size". A build can say exactly where its
things are: it publishes ``window.__gbbSceneProbe()`` (the render kit's ``installSceneProbe``), every
replay records it next to the story beats, and this module compares it with the contract's

- ``reference_instances``: each object's box at its evidence time, normalised to the full frame;
- ``shot_list[].camera.rig``: the measured lens, camera height, pitch, horizon and subject box per shot.

The result is feedback and a number beside the review, never a completion gate: the probe is the
build's own account, and the reviewers still grade what the frames show.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import base64
import io

def decode_data_url(url: str):
    from PIL import Image
    if not isinstance(url, str) or "," not in url or not url.startswith("data:image/"):
        return None
    try:
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    except Exception:
        return None

def pose_at(route, t: float):
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    pts = sorted((p for p in route if isinstance(p, Mapping) and all(num(p.get(k)) for k in ("t", "x_m", "z_m"))), key=lambda p: p["t"])
    if not pts: return None
    if t <= pts[0]["t"]: return {"x_m": pts[0]["x_m"], "z_m": pts[0]["z_m"], "yaw_deg": pts[0].get("yaw_deg") or 0.0}
    for a, b in zip(pts, pts[1:]):
        if a["t"] <= t <= b["t"]:
            k = (t - a["t"]) / (b["t"] - a["t"]) if b["t"] > a["t"] else 0.0
            ya, yb = a.get("yaw_deg") or 0.0, b.get("yaw_deg") or 0.0
            turn = (yb - ya + 180) % 360 - 180
            return {"x_m": a["x_m"] + (b["x_m"] - a["x_m"]) * k, "z_m": a["z_m"] + (b["z_m"] - a["z_m"]) * k, "yaw_deg": ya + turn * k}
    last = pts[-1]
    return {"x_m": last["x_m"], "z_m": last["z_m"], "yaw_deg": last.get("yaw_deg") or 0.0}

SCHEMA = "gamedevbench.spatial-compare.v1"
PROBE_LOG_SCHEMA = "gamedevbench.scene-probe-log.v1"
PROBE_NAME = "probe.json"
# A probe sample this close to an evidence time stands for it (the recorder polls every 250 ms).
_NEAREST_SECONDS = 0.35
# Thresholds a viewer notices; below them a difference is reported but not flagged.
_CENTRE_OFF = 0.08          # fraction of the frame
_SIZE_OFF = 1.35            # ratio of box heights, either way
_HFOV_OFF = 10.0            # degrees
_HORIZON_OFF = 0.08         # fraction of the frame height
_PITCH_OFF = 6.0            # degrees

# Installed into every replay page before its own scripts (as the story-beat recorder is). It polls the
# page's probe about every 250 ms and keeps each result with performance.now(); a missing or throwing probe
# leaves the log empty and never disturbs the game.
PROBE_RECORDER_SCRIPT = r"""
(() => {
  if (window.__gbbProbeLog) return;
  const log = [], topdowns = [];
  let lastShot;
  Object.defineProperty(window, "__gbbProbeLog", {value: log});
  Object.defineProperty(window, "__gbbTopDownLog", {value: topdowns});
  const poll = () => {
    try {
      const probe = window.__gbbSceneProbe;
      if (typeof probe === "function" && log.length < 4000) {
        const value = probe();
        if (value && typeof value === "object") {
          log.push({performance_ms: performance.now(), probe: value});
          // One top-down capture per shot (or one in all without shots), for the layout sheets.
          const shot = value.shot == null ? "all" : String(value.shot);
          if (shot !== lastShot && typeof window.__gbbTopDown === "function" && topdowns.length < 40
              && !topdowns.some(item => item.shot === shot)) {
            const url = window.__gbbTopDown({shot: value.shot});
            if (typeof url === "string" && url.startsWith("data:image/")) topdowns.push({shot, url});
          }
          lastShot = shot;
        }
      }
    } catch (error) {
      if (log.length < 4000) log.push({performance_ms: performance.now(), error: String(error).slice(0, 200)});
    }
  };
  // Four samples a second, on a grid that starts with the replay: two replays of one build are then
  // sampled at the same moments and can be compared sample by sample.
  let lastSlot = null;
  const check = () => {
    const replay = window.__gamegymReplayState;
    const origin = replay && typeof replay.start === "number" ? replay.start : 0;
    const slot = Math.floor((performance.now() - origin) / 250 + 1e-6);
    if (slot !== lastSlot) { lastSlot = slot; poll(); }
    requestAnimationFrame(check);
  };
  requestAnimationFrame(check);
})();
"""


def write_probe_log(page: Any, path: Path) -> None:
    """Save the probe results a replay page recorded, in seconds since the replay started (never raises)."""
    try:
        data = page.evaluate("""() => ({
          start: window.__gamegymReplayState ? window.__gamegymReplayState.start : null,
          samples: (window.__gbbProbeLog || []).slice(),
          topdowns: (window.__gbbTopDownLog || []).slice()})""")
        start = data.get("start")
        samples = []
        for item in data.get("samples") or []:
            if start is None or "probe" not in item:
                continue
            samples.append({"t": round((float(item["performance_ms"]) - float(start)) / 1000, 3), **item["probe"]})
        topdowns = {}
        for item in data.get("topdowns") or []:
            image = decode_data_url(item.get("url"))
            if image is not None:
                target = path.parent / "topdown" / f"{_safe_name(item.get('shot'))}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                image.save(target)
                topdowns[str(item.get("shot"))] = str(target.relative_to(path.parent))
        payload = {"schema": PROBE_LOG_SCHEMA, "replay_started": start is not None, "samples": samples,
                   "topdowns": topdowns, "errors": sum("error" in item for item in data.get("samples") or [])}
    except Exception as exc:  # probe collection must never fail the replay itself
        payload = {"schema": PROBE_LOG_SCHEMA, "replay_started": False, "samples": [], "error": str(exc)[:500]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _safe_name(value: Any) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value))[:60] or "shot"


def probe_topdowns(path: Path | None) -> dict[str, Path]:
    """Shot id -> the build's top-down capture saved beside the probe log."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        return {}
    return {shot: path.parent / rel for shot, rel in (payload.get("topdowns") or {}).items()
            if (path.parent / rel).is_file()}


def load_probe_log(path: Path | None, offset: float = 0.0) -> list[dict[str, Any]] | None:
    """Probe samples on the recording timeline (``offset`` = where the replay started); None without a log."""
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    samples = [{**item, "t": float(item["t"]) + offset} for item in payload.get("samples") or []
               if isinstance(item, dict) and item.get("t") is not None and float(item["t"]) >= -1]
    return sorted(samples, key=lambda item: item["t"])


# Reference geometry --------------------------------------------------------------------------

def _frame_size(contract: Mapping[str, Any]) -> tuple[float, float] | None:
    """The source frame size: the largest region any evidence image was cut from."""
    width = height = 0.0
    for item in contract.get("evidence") or []:
        box = item.get("source_bbox_xyxy") if isinstance(item, Mapping) else None
        if isinstance(box, Sequence) and len(box) == 4:
            width, height = max(width, float(box[2])), max(height, float(box[3]))
    return (width, height) if width > 0 and height > 0 else None


def reference_boxes(contract: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each reference instance's box, normalised to the full frame, at its evidence time."""
    size = _frame_size(contract)
    if size is None:
        return []
    evidence = {str(item.get("id")): item for item in contract.get("evidence") or [] if isinstance(item, Mapping)}
    boxes = []
    for instance in contract.get("reference_instances") or []:
        if not isinstance(instance, Mapping):
            continue
        item = evidence.get(str(instance.get("evidence_ref")))
        box = instance.get("bbox_xyxy")
        if not item or not isinstance(box, Sequence) or len(box) != 4 or item.get("timestamp_seconds") is None:
            continue
        source = item.get("source_bbox_xyxy") or [0, 0, *size]
        image = item.get("image_size") or [float(source[2]) - float(source[0]), float(source[3]) - float(source[1])]
        try:
            sx = (float(source[2]) - float(source[0])) / float(image[0])
            sy = (float(source[3]) - float(source[1])) / float(image[1])
            normalised = [(float(source[0]) + float(box[0]) * sx) / size[0], (float(source[1]) + float(box[1]) * sy) / size[1],
                          (float(source[0]) + float(box[2]) * sx) / size[0], (float(source[1]) + float(box[3]) * sy) / size[1]]
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        boxes.append({"instance_id": str(instance.get("instance_id") or ""), "type_id": str(instance.get("type_id") or ""),
                      "t": float(item["timestamp_seconds"]), "box": [round(v, 4) for v in normalised]})
    return boxes


def shot_rigs(contract: Mapping[str, Any]) -> list[dict[str, Any]]:
    rigs = []
    for shot in contract.get("shot_list") or []:
        rig = ((shot.get("camera") or {}).get("rig") if isinstance(shot, Mapping) else None)
        if isinstance(rig, Mapping) and shot.get("content", "game") != "non_game":
            rigs.append({"shot": str(shot.get("id")), "start": float(shot.get("start_seconds") or 0),
                         "end": float(shot.get("end_seconds") or 0), "rig": dict(rig)})
    return rigs


FLAT_CAMERA_MODES = {"side_2d", "top_down_2d", "fixed", "menu"}


def view_camera(contract: Mapping[str, Any], t: float) -> tuple[float, float] | None:
    """The reference camera's (horizontal FOV in degrees, height above the floor in metres) at ``t``:
    the shot's rig, else the contract's ``player_camera``, else (70, 1.0) meaning "unknown height:
    measure in camera heights". None for a source with no floor to stand on (a 2D game, a fixed screen,
    a menu): depth-based room scans mean nothing there and are skipped."""
    flat = contract.get("player_camera")
    if isinstance(flat, Mapping) and flat.get("mode") in FLAT_CAMERA_MODES:
        return None
    for item in shot_rigs(contract):
        if item["start"] <= t < item["end"] or (item["end"] <= item["start"] and t >= item["start"]):
            rig = item["rig"]
            if isinstance(rig.get("hfov_deg"), (int, float)):
                height = rig.get("height_m")
                return float(rig["hfov_deg"]), float(height) if isinstance(height, (int, float)) and height > 0 else 1.0
    player = contract.get("player_camera")
    if isinstance(player, Mapping) and isinstance(player.get("hfov_deg"), (int, float)):
        height = player.get("eye_height_m")
        return float(player["hfov_deg"]), float(height) if isinstance(height, (int, float)) and height > 0 else 1.0
    return 70.0, 1.0


# Comparison ----------------------------------------------------------------------------------

def _centre(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def _box(value: Any) -> list[float] | None:
    if isinstance(value, Sequence) and len(value) == 4:
        try:
            box = [float(v) for v in value]
        except (TypeError, ValueError):
            return None
        if box[2] > box[0] and box[3] > box[1]:
            return box
    return None


def _nearest(samples: Sequence[Mapping[str, Any]], t: float) -> Mapping[str, Any] | None:
    best = min(samples, key=lambda item: abs(item["t"] - t), default=None)
    return best if best is not None and abs(best["t"] - t) <= _NEAREST_SECONDS else None


def compare_instance(reference: Mapping[str, Any], sample: Mapping[str, Any] | None) -> dict[str, Any]:
    """One reference box against the build's object of the same instance (else type) at that time."""
    row = {"t": reference["t"], "instance_id": reference["instance_id"], "type_id": reference["type_id"],
           "reference_box": reference["box"]}
    if sample is None:
        return {**row, "status": "no_probe"}
    objects = [o for o in sample.get("objects") or [] if isinstance(o, Mapping) and _box(o.get("box"))]
    same = ([o for o in objects if o.get("instance_id") and o.get("instance_id") == reference["instance_id"]]
            or [o for o in objects if o.get("type_id") == reference["type_id"]])
    if not same:
        return {**row, "status": "missing"}
    ref = reference["box"]
    found = max(same, key=lambda o: (_iou(ref, _box(o["box"])),
                                     -math.dist(_centre(ref), _centre(_box(o["box"])))))
    box = _box(found["box"])
    (rx, ry), (bx, by) = _centre(ref), _centre(box)
    size = (box[3] - box[1]) / max(ref[3] - ref[1], 1e-6)
    off = math.dist((rx, ry), (bx, by)) > _CENTRE_OFF or not (1 / _SIZE_OFF <= size <= _SIZE_OFF)
    return {**row, "status": "off" if off else "match", "build_box": [round(v, 4) for v in box],
            "dx": round(bx - rx, 3), "dy": round(by - ry, 3), "height_ratio": round(size, 2),
            "iou": round(_iou(ref, box), 3)}


def _median(values: Sequence[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def compare_rig(shot: Mapping[str, Any], samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A shot's measured rig against the build's camera over the shot (probe ``shot`` id, else its span)."""
    rig = shot["rig"]
    inside = [s for s in samples if s.get("shot") == shot["shot"]] or \
             [s for s in samples if shot["start"] <= s["t"] < shot["end"]]
    row: dict[str, Any] = {"shot": shot["shot"], "samples": len(inside), "flags": []}
    if not inside:
        row["status"] = "no_probe"
        return row
    camera = [s.get("camera") or {} for s in inside]
    build = {key: _median([c.get(key) for c in camera if isinstance(c.get(key), (int, float))])
             for key in ("hfov_deg", "height_m", "pitch_deg", "horizon_y")}
    subject = str(rig.get("subject") or "")
    boxes = [_box(o.get("box")) for s in inside for o in s.get("objects") or []
             if isinstance(o, Mapping) and subject and subject in (o.get("type_id"), o.get("instance_id"))]
    boxes = [b for b in boxes if b]
    if boxes:
        build["subject_box"] = [round(statistics.median(b[i] for b in boxes), 3) for i in range(4)]
    row["build"] = build
    row["reference"] = {key: rig.get(key) for key in ("hfov_deg", "height_m", "pitch_deg", "horizon_y", "subject_box")
                        if rig.get(key) is not None}

    def delta(key: str, limit: float, relative: bool = False) -> None:
        want, have = rig.get(key), build.get(key)
        if isinstance(want, (int, float)) and isinstance(have, (int, float)):
            difference = have - want
            row[f"d_{key}"] = round(difference, 3)
            bound = max(limit, abs(want) * 0.3) if relative else limit
            if abs(difference) > bound:
                row["flags"].append(key)

    delta("hfov_deg", _HFOV_OFF)
    delta("height_m", 0.5, relative=True)
    delta("pitch_deg", _PITCH_OFF)
    delta("horizon_y", _HORIZON_OFF)
    want, have = _box(rig.get("subject_box")), build.get("subject_box")
    if want and have:
        (rx, ry), (bx, by) = _centre(want), _centre(have)
        row["subject_dx"], row["subject_dy"] = round(bx - rx, 3), round(by - ry, 3)
        row["subject_height_ratio"] = round((have[3] - have[1]) / max(want[3] - want[1], 1e-6), 2)
        if math.dist((rx, ry), (bx, by)) > _CENTRE_OFF or not 1 / _SIZE_OFF <= row["subject_height_ratio"] <= _SIZE_OFF:
            row["flags"].append("subject_box")
    elif want and not have and subject:
        row["flags"].append("subject_missing")
    row["status"] = "off" if row["flags"] else "match"
    return row


def compare_run(contract: Mapping[str, Any], probe_path: Path | None, *, offset: float = 0.0,
                feel: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Spatial comparison for one replay, or None when the contract has nothing to measure against.

    ``feel`` is the recording's feel track: a route the recorded hands cannot have walked
    (``feel_track.disputed_routes``) is reported as ``disputed`` instead of ``off``, because the replay plays
    those hands and a build that follows them cannot also follow that route.

    Without a probe log, a contract with rigs or places still gets a result saying the probe is missing,
    so the builder learns it can be measured."""
    references, rigs = reference_boxes(contract), shot_rigs(contract)
    routed = [place for place in contract.get("places") or [] if isinstance(place, Mapping)
              and len(place.get("route") or []) > 1 and place.get("id")]
    if not references and not rigs and not routed:
        return None
    samples = load_probe_log(probe_path, offset)
    if not samples:
        if not rigs and not contract.get("places"):
            return None
        return {"schema": SCHEMA, "probe": "missing", "probe_samples": 0,
                "note": "The build publishes no window.__gbbSceneProbe, so its camera and object placement "
                        "could not be measured against the contract's camera rigs and reference boxes."}
    instances = [compare_instance(reference, _nearest(samples, reference["t"])) for reference in references]
    cameras = [compare_rig(shot, samples) for shot in rigs]
    measured = [row for row in instances if row["status"] in ("match", "off")]
    counts = {status: sum(row["status"] == status for row in instances)
              for status in ("match", "off", "missing", "no_probe")}
    rigs_measured = [row for row in cameras if row["status"] != "no_probe"]
    summary = {
        "instances": counts,
        # Share of reference boxes the build places within the thresholds (missing ones count against it).
        "placement_score": round(counts["match"] / max(1, counts["match"] + counts["off"] + counts["missing"]), 3)
        if references else None,
        "median_iou": _median([row["iou"] for row in measured]),
        "cameras": {"match": sum(row["status"] == "match" for row in rigs_measured),
                    "off": sum(row["status"] == "off" for row in rigs_measured),
                    "unmeasured": len(cameras) - len(rigs_measured)},
    }
    worst = sorted((row for row in instances if row["status"] in ("off", "missing")),
                   key=lambda row: (row["status"] != "missing", row.get("iou", 0.0)))
    routes = [compare_route(place, samples) for place in routed]
    if routes and feel:
        from v2v.internal.feel_track import disputed_routes

        disputed = disputed_routes(contract, feel)
        for row in routes:
            if row["status"] == "off" and row["place"] in disputed:
                row["status"], row["dispute"] = "disputed", disputed[row["place"]]
    if routes:
        followed = [row for row in routes if row["status"] != "no_probe"]
        summary["routes"] = {"match": sum(row["status"] == "match" for row in followed),
                             "off": sum(row["status"] == "off" for row in followed),
                             "disputed": sum(row["status"] == "disputed" for row in followed),
                             "unmeasured": len(routes) - len(followed)}
    return {"schema": SCHEMA, "probe": "recorded", "probe_samples": len(samples), "summary": summary,
            "cameras": cameras, "instances": instances, "worst_instances": worst[:40], "routes": routes}


def space_gate(spatial: Mapping[str, Any] | None, depth: Mapping[str, Any] | None,
               reconstructed: bool = False) -> dict[str, Any]:
    """Whether the build's space is close enough to be worth dressing: pass, fail (with reasons) or unmeasured.

    Read from the probe comparison (cameras, placement, route) and from the room scans of the compared
    frames. It orders the builder's work (walls, cameras and routes before models and materials) and is
    reported first in the feedback; it does not decide completion, because single measurements are noisy.

    ``reconstructed``: the build stands on a place measured from the recording (splats and their cameras). Its
    route is the recording's own and its objects are in the splats, where the probe cannot name them; the
    contract's route is walking time by an estimated speed. Those two reasons are then not given: on Lantern
    Quay they sent a builder to "fix" 7.4 m of a route that was the measured one."""
    reasons: list[str] = []
    measured = False
    if spatial and not spatial.get("error"):
        if spatial.get("probe") == "missing":
            reasons.append("the build publishes no scene probe, so its cameras, placement and route are unmeasured")
        else:
            summary = spatial.get("summary") or {}
            cameras = summary.get("cameras") or {}
            if cameras.get("match", 0) + cameras.get("off", 0):
                measured = True
                if cameras["off"] > 0.3 * (cameras["match"] + cameras["off"]):
                    reasons.append(f"{cameras['off']} of {cameras['match'] + cameras['off']} measured cameras are off "
                                   "the contract's rig (lens, height, pitch, horizon or subject box)")
            counts = summary.get("instances") or {}
            placed = counts.get("match", 0) + counts.get("off", 0) + counts.get("missing", 0)
            if placed >= 6:
                measured = True
                if (summary.get("placement_score") or 0) < 0.5 and not reconstructed:
                    reasons.append(f"only {counts.get('match', 0)} of {placed} reference objects are in place "
                                   f"({counts.get('off', 0)} off, {counts.get('missing', 0)} missing from the probe)")
            for row in spatial.get("routes") or []:
                if row["status"] == "off":
                    measured = True
                    if reconstructed:
                        continue
                    reasons.append(f"the camera leaves the route of `{row['place']}` at {row['first_off']['t']:g} s "
                                   f"(up to {row['max_error_m']:g} m off)")
                elif row["status"] == "match":
                    measured = True
    room = (depth or {}).get("room") if isinstance(depth, Mapping) else None
    if isinstance(room, Mapping):
        sure = [m for m in (room.get("moments") or {}).values()
                if m.get("status") == "ok" and m.get("confidence") == "medium"]
        # Outdoors few frames show both a floor and a ceiling; a handful of scans is not a verdict.
        if len(sure) >= 10:
            measured = True
            wrong = sum(m["score"] < 0.5 for m in sure)
            if wrong > 0.35 * len(sure):
                reasons.append(f"{wrong} of {len(sure)} measured moments show a room of a different shape "
                               "(distance ahead, side clearance or ceiling at least about 2x off)")
    return {"status": "fail" if reasons else "pass" if measured else "unmeasured", "reasons": reasons}


ROUTE_OFF_M = 2.5       # the build's camera this far from the contract's route is in a different spot
ROUTE_YAW_OFF_DEG = 40.0


def compare_route(place: Mapping[str, Any], samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The build's camera path through one place against the contract's ``route``.

    The replay plays the recorded inputs, so a camera that ends up metres from the route means the build
    walks at a different speed, turns at a different rate, or hits a wall the source does not have."""
    name = str(place["id"])
    rows, last = [], None
    for sample in samples:
        here = (sample.get("camera") or {}).get("place") if isinstance(sample.get("camera"), Mapping) else None
        if not isinstance(here, Mapping) or str(here.get("id")) != name or not all(
                isinstance(here.get(k), (int, float)) for k in ("x_m", "z_m")):
            continue
        if last is not None and sample["t"] - last < 1.0:
            continue
        last = sample["t"]
        expected = pose_at(place["route"], sample["t"])
        if expected is None:
            continue
        error = math.hypot(here["x_m"] - expected["x_m"], here["z_m"] - expected["z_m"])
        turn = abs(((here.get("yaw_deg") or 0.0) - expected["yaw_deg"] + 180) % 360 - 180)
        rows.append({"t": round(sample["t"], 2), "error_m": round(error, 2), "yaw_error_deg": round(turn, 1),
                     "route": {k: round(v, 2) for k, v in expected.items()},
                     "build": {"x_m": here["x_m"], "z_m": here["z_m"], "yaw_deg": here.get("yaw_deg")}})
    if not rows:
        return {"place": name, "status": "no_probe",
                "note": "no probe sample reports camera.place for this place (installSceneProbe getPlace)"}
    off = [row for row in rows if row["error_m"] > ROUTE_OFF_M or row["yaw_error_deg"] > ROUTE_YAW_OFF_DEG]
    first = min(off, key=lambda row: row["t"]) if off else None
    return {"place": name, "status": "off" if len(off) > len(rows) * 0.15 else "match", "samples": len(rows),
            "mean_error_m": round(sum(row["error_m"] for row in rows) / len(rows), 2),
            "max_error_m": max(row["error_m"] for row in rows), "off_samples": len(off),
            "first_off": first, "worst": sorted(off, key=lambda row: -row["error_m"])[:5]}


def _box_text(box: Sequence[float]) -> str:
    x, y = _centre(box)
    return f"centre ({x:.2f}, {y:.2f}), height {box[3] - box[1]:.2f}"


def spatial_feedback(spatial: Mapping[str, Any] | None, limit: int = 12) -> list[str]:
    """Markdown lines for the builder: the largest measured camera and placement differences."""
    if not spatial or spatial.get("error"):
        return []
    if spatial.get("probe") == "missing":
        return ["", "### Measured space", "", spatial["note"] + " Install the scene probe (render kit "
                "`installSceneProbe`, tag objects with their contract type_id) so the next review can tell you "
                "exactly how far off each camera and object is."]
    lines = ["", "### Measured space (your scene probe against the contract)", ""]
    summary = spatial.get("summary") or {}
    counts = summary.get("instances") or {}
    if counts:
        lines.append(f"Reference boxes placed within tolerance: {counts.get('match', 0)}; off: {counts.get('off', 0)}; "
                     f"missing from the probe: {counts.get('missing', 0)}. Screen coordinates run 0-1 from the "
                     "top-left.")
    for row in [r for r in spatial.get("cameras") or [] if r.get("flags")][:limit]:
        parts = []
        reference, build = row.get("reference") or {}, row.get("build") or {}
        for key, label in (("hfov_deg", "horizontal FOV"), ("height_m", "camera height"), ("pitch_deg", "pitch"),
                           ("horizon_y", "horizon")):
            if key in row["flags"]:
                parts.append(f"{label} {build.get(key)} vs {reference.get(key)}")
        if "subject_box" in row["flags"]:
            parts.append(f"subject {row.get('subject_dx', 0):+.2f} x, {row.get('subject_dy', 0):+.2f} y, "
                         f"{row.get('subject_height_ratio')}x the reference height")
        if "subject_missing" in row["flags"]:
            parts.append("subject not in the probe")
        lines.append(f"- camera `{row['shot']}`: " + "; ".join(parts))
    for row in spatial.get("routes") or []:
        if row["status"] == "no_probe":
            lines.append(f"- route `{row['place']}`: not measured; pass `getPlace` to installSceneProbe so the "
                         "camera's position in the place frame is recorded")
        elif row["status"] == "disputed":
            lines.append(f"- route `{row['place']}`: not held against you. The contract's route there contradicts "
                         f"the recorded inputs: {row['dispute']}. Follow the inputs at the source's walking speed "
                         "and look response (`feel_track.json`), and size the place so that walk fits inside it.")
        elif row["status"] == "off":
            first = row["first_off"]
            lines.append(
                f"- route `{row['place']}`: the camera leaves the contract's route at {first['t']:g} s: route "
                f"({first['route']['x_m']:g}, {first['route']['z_m']:g}) facing {first['route']['yaw_deg']:g} deg, "
                f"build ({first['build']['x_m']:g}, {first['build']['z_m']:g}) facing "
                f"{first['build']['yaw_deg']:g} deg ({first['error_m']:g} m off); up to {row['max_error_m']:g} m off "
                f"later ({row['off_samples']} of {row['samples']} samples). The replay plays the recorded inputs, "
                "so check walking speed, turn rate and walls the camera collides with before that moment.")
    for row in (spatial.get("worst_instances") or [])[:limit]:
        if row["status"] == "missing":
            lines.append(f"- {row['t']:g} s `{row['instance_id'] or row['type_id']}`: not in the build's probe "
                         f"(reference {_box_text(row['reference_box'])})")
        else:
            lines.append(f"- {row['t']:g} s `{row['instance_id'] or row['type_id']}`: reference "
                         f"{_box_text(row['reference_box'])}; build {_box_text(row['build_box'])} "
                         f"(move {row['dx']:+.2f} x, {row['dy']:+.2f} y; {row['height_ratio']}x the height)")
    return lines
