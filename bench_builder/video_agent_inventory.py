"""Source-video inventory workflow. CV proposes locations; the Video Agent reviews them.

No game-specific labels, exemplars, requirements or identity decisions live here.
Torch stays in the separate CV worker environment.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from functools import wraps
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import uuid
from typing import Any

from bench_builder.asset_manifest import ASSET_MANIFEST_VERSION, draft_asset_manifest, validate_asset_manifest
from bench_builder.taxonomy import SUPPORTED_TAXONOMY_VERSIONS, validate_requirement_taxonomy


WORKFLOW_MARKER = "Source inventory workflow v1"
FLEXIBLE_WORKFLOW = "Video understanding skill v2"


@contextmanager
def _ledger_lock(path: Path):
    """Protect independent native subagent MCP processes, not just threads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as stream:
        # Byte-range locks may extend past EOF. Writing a sentinel before locking
        # races with another process acquiring that byte on Windows.
        deadline = time.monotonic() + 175
        while True:
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Video inventory is busy; retry after the active tool finishes")
                time.sleep(.05)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        # Agents may batch MCP calls in parallel. Keep ledger updates atomic
        # relative to each other so a later write cannot erase another checkpoint.
        with self._lock, _ledger_lock(self.path):
            return method(self, *args, **kwargs)
    return call


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cv_runtime() -> tuple[Path, Path]:
    root = Path(__file__).resolve().parents[1]
    python = Path(os.environ.get("GBB_CV_PYTHON") or root / "runs/cv-runtime" /
                  ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    model = Path(os.environ.get("GBB_YOLOE_MODEL") or root / "runs/cv-runtime/models/yoloe-26s-seg.pt")
    return python, model


SHOT_GAP_SECONDS = 0.15


def shot_list_pending(design: dict, evidence_ids: set[str]) -> list[str]:
    """Structural checks for a cinematic source's shot list (order, tiling, evidence, content, checkpoints)."""
    shots = design.get("shot_list")
    if not isinstance(shots, list) or not shots:
        return ["shot_list: a cinematic source needs one entry per shot"]
    pending, previous_end = [], None
    for index, shot in enumerate(shots, start=1):
        sid = shot.get("id") if isinstance(shot, dict) else None
        label = sid or f"shot_list[{index - 1}]"
        try:
            start, end = float(shot["start_seconds"]), float(shot["end_seconds"])
        except (KeyError, TypeError, ValueError):
            pending.append(f"{label}: record numeric start_seconds and end_seconds")
            continue
        if sid != f"shot-{index:02d}":
            pending.append(f"{label}: ids run shot-01, shot-02, … in order (expected shot-{index:02d})")
        if not end > start:
            pending.append(f"{label}: end_seconds must be after start_seconds")
        if previous_end is not None and abs(start - previous_end) > SHOT_GAP_SECONDS:
            pending.append(f"{label}: starts {start - previous_end:+.2f} s from the previous shot's end; "
                           "shots tile the clip")
        previous_end = end
        refs = shot.get("evidence_refs") or []
        if not refs or any(ref not in evidence_ids for ref in refs):
            pending.append(f"{label}: cite evidence images recorded in `evidence`")
        if shot.get("content") not in ("game", "non_game"):
            pending.append(f"{label}: set content to game, or non_game for a title/logo/platform/rating card")
    checkpoints = {c.get("id") for c in design.get("reference_checkpoints") or [] if isinstance(c, dict)}
    missing = [s.get("id") for s in shots if isinstance(s, dict) and s.get("id") and s.get("id") not in checkpoints]
    if missing:
        pending.append(f"reference_checkpoints: add one per shot (missing {', '.join(missing[:5])}"
                       + (" …)" if len(missing) > 5 else ")"))
    return pending


# Ranges a measured value must fall in; outside them it is a typo or a unit mix-up, not a measurement.
_RIG_RANGES = {"hfov_deg": (5, 150), "height_m": (-5, 2000), "distance_m": (0, 5000), "azimuth_deg": (-360, 720),
               "pitch_deg": (-90, 90), "roll_deg": (-90, 90), "horizon_y": (-1, 2)}
_PLACE_KINDS = {"road", "street", "alley", "bridge", "plaza", "interior", "vehicle_interior", "open", "rooms"}
# How the player's camera relates to the world. The 3D modes need measured places; the others do not.
_CAMERA_MODES_3D = {"first_person", "third_person", "vehicle"}
_CAMERA_MODES = _CAMERA_MODES_3D | {"side_2d", "top_down_2d", "fixed", "menu"}
_CONFIDENCE = {"low", "medium", "high"}


def _box_pending(value: object) -> bool:
    return not (isinstance(value, list) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value)
                and value[2] > value[0] and value[3] > value[1] and all(-0.5 <= v <= 1.5 for v in value))


def rig_pending(label: str, rig: object) -> list[str]:
    """Structure and ranges of one ``camera.rig`` (measured camera; see the contract)."""
    if not isinstance(rig, dict):
        return [f"{label}: measure camera.rig (at least confidence and method; see measure_view)"]
    pending = []
    if rig.get("confidence") not in _CONFIDENCE or not str(rig.get("method") or "").strip():
        pending.append(f"{label}: camera.rig needs confidence (low/medium/high) and the method used")
    # A blank cannot be built or checked; an honest estimate can, and the review measures the result.
    missing = [key for key in ("hfov_deg", "height_m") if not isinstance(rig.get(key), (int, float))]
    if not isinstance(rig.get("pitch_deg"), (int, float)) and not isinstance(rig.get("horizon_y"), (int, float)):
        missing.append("pitch_deg or horizon_y")
    if rig.get("subject") and rig.get("subject_box") is None:
        missing.append("subject_box")
    if missing:
        pending.append(f"{label}: camera.rig needs numbers for {', '.join(missing)}. Where a value cannot be "
                       "measured, give your best estimate and say so in method with confidence low (lens: about 80 "
                       "deg first person, 60-70 third-person chase, 30-45 close-ups; scan_walkthrough reports "
                       "pitch_deg and horizon_y per second; read subject_box off the measure_view grid)")
    for frame in [rig, *[k for k in rig.get("keyframes") or [] if isinstance(k, dict)]]:
        for key, (low, high) in _RIG_RANGES.items():
            value = frame.get(key)
            if value is not None and (not isinstance(value, (int, float)) or not low <= value <= high):
                pending.append(f"{label}: camera.rig {key} {value!r} is outside {low}..{high}")
        if frame.get("subject_box") is not None and _box_pending(frame["subject_box"]):
            pending.append(f"{label}: camera.rig subject_box is [x0, y0, x1, y1] normalised to 0-1")
    if not isinstance(rig.get("keyframes", []), list) or any(
            not isinstance(k, dict) or not isinstance(k.get("t"), (int, float)) for k in rig.get("keyframes") or []):
        pending.append(f"{label}: camera.rig keyframes are objects with a numeric t")
    return pending


def player_camera_pending(camera: object) -> list[str]:
    """Structure of ``player_camera`` (a gameplay source's camera; see the contract)."""
    if not isinstance(camera, dict) or camera.get("mode") not in _CAMERA_MODES:
        return ["player_camera: record how the player's camera sees the world: mode is one of "
                + ", ".join(sorted(_CAMERA_MODES)) + " (see the contract)"]
    if camera["mode"] not in _CAMERA_MODES_3D:
        return []
    pending = []
    hfov, height = camera.get("hfov_deg"), camera.get("eye_height_m")
    if not isinstance(hfov, (int, float)) or not 20 <= hfov <= 150:
        pending.append("player_camera: hfov_deg (20..150) from the game's settings, a wiki or measure_view")
    if not isinstance(height, (int, float)) or not 0.2 <= height <= 30:
        pending.append("player_camera: eye_height_m, the camera's height above the floor in metres (0.2..30)")
    if camera.get("confidence") not in _CONFIDENCE or not str(camera.get("method") or "").strip():
        pending.append("player_camera: needs confidence (low/medium/high) and the method used")
    return pending


def load_space_track(analysis_dir: Path, hfov_deg: object = None, eye_height_m: object = None) -> list[dict] | None:
    """Rows of ``analysis/space_track.json`` (one room scan per second of the source), or None when the
    file is missing or was measured for another lens or camera height than the ones given."""
    try:
        saved = json.loads((Path(analysis_dir) / "space_track.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or not isinstance(saved.get("rows"), list):
        return None
    for key, wanted in (("hfov_deg", hfov_deg), ("eye_height_m", eye_height_m)):
        if wanted is not None and (not isinstance(saved.get(key), (int, float)) or abs(saved[key] - wanted) > 1e-6):
            return None
    return [row for row in saved["rows"] if isinstance(row, dict)]


def _rig_horizon_pending(shot: dict, track: list[dict] | None) -> list[str]:
    """A shot's rig against the space track: where the rig says the horizon is, and where the frames' floor
    puts it. The horizon does not depend on the lens, so this holds even while hfov is an estimate."""
    rig = (shot.get("camera") or {}).get("rig") if isinstance(shot.get("camera"), dict) else None
    if not isinstance(rig, dict) or not track:
        return []
    horizon = rig.get("horizon_y")
    if not isinstance(horizon, (int, float)):
        pitch, hfov = rig.get("pitch_deg"), rig.get("hfov_deg")
        if not isinstance(pitch, (int, float)) or not isinstance(hfov, (int, float)) or not 5 <= hfov <= 150:
            return []
        # Focal length over frame height for a 16:9 picture; a camera looking down has its horizon above centre.
        horizon = 0.5 + math.tan(math.radians(pitch)) * (16 / 9) / (2 * math.tan(math.radians(hfov) / 2))
    try:
        start, end = float(shot["start_seconds"]), float(shot["end_seconds"])
    except (KeyError, TypeError, ValueError):
        return []
    seen = sorted(row["horizon_y"] for row in track if isinstance(row, dict) and row.get("status") == "ok"
                  and isinstance(row.get("horizon_y"), (int, float)) and start <= row.get("t", -1) < end)
    if len(seen) < 3:
        return []
    measured = seen[len(seen) // 2]
    if abs(measured - horizon) <= 0.15:
        return []
    return [f"{shot.get('id')}: camera.rig puts the horizon at {horizon:.2f} of the frame height, but the floor in "
            f"{len(seen)} measured frames puts it near {measured:.2f} (scan_walkthrough horizon_y); correct pitch_deg "
            "or horizon_y, or note in method why the floor reading is wrong for this shot"]


def spatial_disputes(design: dict, track: list[dict] | None = None) -> list[str]:
    """Plan-versus-footage disagreements small enough to hand on (see ``room_plan.plan_disputes``)."""
    from bench_builder import room_plan

    camera = design.get("player_camera") if isinstance(design.get("player_camera"), dict) else {}
    hfov = camera.get("hfov_deg") if isinstance(camera.get("hfov_deg"), (int, float)) else 80.0
    disputes: list[str] = []
    for place in design.get("places") or []:
        if isinstance(place, dict) and place.get("kind") == "rooms" and room_plan.well_formed_rooms(place):
            disputes.extend(room_plan.plan_disputes(f"places.{place.get('id')}", place, hfov, track))
    return disputes


def spatial_pending(design: dict, evidence_ids: set[str], track: list[dict] | None = None) -> list[str]:
    """Measured space. A cinematic source: every game shot has a camera rig and belongs to a place. A
    gameplay source: ``player_camera`` says how the world is seen, and a 3D camera needs places that cover
    the recording. Every ``places`` entry is well formed; ``rooms`` places hold a consistent floor plan."""
    from bench_builder import room_plan

    pending: list[str] = []
    cinematic = design.get("source_mode") == "cinematic"
    game_shots = [s for s in design.get("shot_list") or [] if isinstance(s, dict) and s.get("content") == "game"]
    if cinematic:
        for shot in game_shots:
            pending.extend(rig_pending(str(shot.get("id")), (shot.get("camera") or {}).get("rig")))
            pending.extend(_rig_horizon_pending(shot, track))
    else:
        pending.extend(player_camera_pending(design.get("player_camera")))
    walked = (not cinematic and isinstance(design.get("player_camera"), dict)
              and design["player_camera"].get("mode") in _CAMERA_MODES_3D)
    places = design.get("places")
    if places is None:
        if cinematic and game_shots:
            pending.append("places: describe each location the shots show, with its dimensions (see the contract)")
        if walked:
            pending.append("places: a 3D gameplay source needs its places measured: a `rooms` floor plan for "
                           "interiors, road/plaza for outdoors, each with time_spans and a route (see the contract)")
        return pending
    if not isinstance(places, list):
        return pending + ["places: a list of locations"]
    covered: set[str] = set()
    for index, place in enumerate(places):
        label = f"places[{index}]" if not isinstance(place, dict) or not place.get("id") else f"places.{place['id']}"
        if not isinstance(place, dict):
            pending.append(f"{label}: an object")
            continue
        if place.get("kind") not in _PLACE_KINDS:
            pending.append(f"{label}: kind is one of {', '.join(sorted(_PLACE_KINDS))}")
        if place.get("confidence") not in _CONFIDENCE:
            pending.append(f"{label}: confidence is low, medium or high")
        refs = place.get("evidence_refs") or []
        if not refs or any(ref not in evidence_ids for ref in refs):
            pending.append(f"{label}: cite evidence images recorded in `evidence`")
        covered.update(str(s) for s in place.get("shot_ids") or [])
        for block in ("road", "interior"):
            for key, value in (place.get(block) or {}).items() if isinstance(place.get(block), dict) else ():
                if key.endswith("_m") and value is not None and (not isinstance(value, (int, float)) or value < 0):
                    pending.append(f"{label}: {block}.{key} is a non-negative number of metres")
        for point in place.get("route") or []:
            if not isinstance(point, dict) or not all(isinstance(point.get(k), (int, float)) for k in ("t", "x_m", "z_m")):
                pending.append(f"{label}: route points need numeric t, x_m and z_m")
                break
        if place.get("kind") == "rooms":
            camera = design.get("player_camera") if isinstance(design.get("player_camera"), dict) else {}
            hfov = camera.get("hfov_deg") if isinstance(camera.get("hfov_deg"), (int, float)) else 80.0
            pending.extend(room_plan.plan_pending(label, place, hfov, track))
        if walked and not room_plan.time_spans(place):
            pending.append(f"{label}: time_spans [[start, end]] says which seconds of the recording happen here")
    duration = max((float(v.get("duration_seconds") or 0) for v in design.get("input_videos") or []
                    if isinstance(v, dict)), default=0.0)
    if walked and duration:
        holes = room_plan.uncovered([p for p in places if isinstance(p, dict)], duration)
        if holes:
            pending.append("places: no place covers " + ", ".join(f"{a:g}-{b:g} s" for a, b in holes[:6])
                           + "; every stretch of 3D gameplay happens in a measured place (menus and cutscenes "
                           "that hide the world can be a place of kind `open` with a low confidence)")
    missing = [str(s.get("id")) for s in game_shots if str(s.get("id")) not in covered]
    if cinematic and missing:
        pending.append(f"places: every game shot belongs to a place (missing {', '.join(missing[:5])}"
                       + (" …)" if len(missing) > 5 else ")"))
    return pending


def _creation_status(samples_dir: Path, analysis_dir: Path, design: dict) -> dict:
    """Verify the native evidence links for a short synthetic creation target."""
    pending = []
    requirements = design.get("observable_requirements", [])
    delta = design.get("creation_delta") or {}
    if not requirements or not delta.get("visible_additions"):
        pending.append("Creation target needs at least one evidence-linked visual addition.")
    for field in ("shared_landmarks", "inferred_fill", "ignored_artifacts"):
        if not isinstance(delta.get(field), list):
            pending.append(f"creation_delta.{field} must be a list.")
    evidence = {row["id"]: row for row in design.get("evidence", [])}
    ids = [row["id"] for row in requirements]
    if len(set(ids)) != len(ids):
        pending.append("Creation requirement IDs must be unique.")
    for item in requirements:
        refs = item.get("evidence_refs") or []
        if not refs or any(ref not in evidence for ref in refs):
            pending.append(f"{item['id']}: cite a sampled source frame.")
    package = analysis_dir.parent.resolve()
    for entry in evidence.values():
        frame = (package / entry["frame_path"]).resolve()
        if not frame.is_relative_to(samples_dir.resolve()) or not frame.is_file():
            pending.append(f"{entry['id']}: source frame is missing from the native sample package.")
            continue
        sampled = _read(frame.parent / "frames.json")
        if not any(row["path"] == entry["frame_path"] and row["timestamp_seconds"] == entry["timestamp_seconds"]
                   and row["image_size"] == entry["image_size"] for row in sampled.get("frames", [])):
            pending.append(f"{entry['id']}: frame and timestamp must match the native sampler receipt.")
    measured = _read(analysis_dir / "creation_measurements.json")
    if not measured.get("view") or not measured.get("motion") or not measured.get("sample"):
        pending.append("Creation target needs the native frame, view and motion measurements.")
    return {"ready": not pending, "pending": pending,
            "counts": {"requirements": len(requirements), "evidence": len(evidence)}}


def inventory_status(samples_dir: Path, analysis_dir: Path) -> dict:
    """Read-only progress, also used by the runner before handing off to Builder.

    These are bookkeeping checks, not a visual Judge or a claim of scene recall.
    """
    try:
        ledger = _read(samples_dir / "inventory.json")
        design = _read(analysis_dir / "game_design.json")
        if _read(analysis_dir.parent / "input-manifest.json").get("creation_mode") is True:
            return _creation_status(samples_dir, analysis_dir, design)
        camera = design.get("player_camera") if isinstance(design, dict) else None
        if isinstance(design, dict) and design.get("source_mode") == "cinematic":
            track = load_space_track(analysis_dir)   # scanned per shot with each rig's own lens
        else:
            track = (load_space_track(analysis_dir, camera.get("hfov_deg"), camera.get("eye_height_m"))
                     if isinstance(camera, dict) else None)
        status = _status(ledger, design, track)
        _add_route_disputes(status, design, analysis_dir)
        manifest = _read(analysis_dir.parent / "input-manifest.json")
        expected_version = manifest.get("taxonomy_version")
        if "taxonomy_version" in manifest and (
            not isinstance(expected_version, str) or expected_version not in SUPPORTED_TAXONOMY_VERSIONS
        ):
            status["pending"].append("input-manifest.json.taxonomy_version: expected a supported taxonomy version")
        status["pending"].extend(validate_requirement_taxonomy(
            design, expected_version=expected_version,
        ))
        from bench_builder.wiki_evidence import validate_wiki_evidence
        status["pending"].extend(validate_wiki_evidence(analysis_dir.parent, design))
        # Jobs with Wiki research owe the systems table and the maps item (pinned like the asset manifest).
        from bench_builder import wiki_systems
        wiki_coverage = wiki_systems.package_coverage(analysis_dir.parent, design)
        if wiki_coverage is not None:
            # First, so the lines survive the cut the status tool and the runner's feedback apply.
            status["pending"][:0] = wiki_coverage["pending"]
            status["wiki_coverage"] = {key: value for key, value in wiki_coverage.items() if key != "pending"}
        # Gameplay footage without a recorded trace owes the inputs read from it: the replay plays them.
        from bench_builder import inferred_input
        timeline = inferred_input.pending(analysis_dir.parent, design)
        status["pending"][len(wiki_coverage["pending"]) if wiki_coverage else 0:0] = timeline
        # Packages created since the asset manifest existed pin its version; older ones stay valid without it.
        if "asset_manifest_version" in manifest and manifest["asset_manifest_version"] != ASSET_MANIFEST_VERSION:
            status["pending"].append(f"input-manifest.json.asset_manifest_version: expected {ASSET_MANIFEST_VERSION}")
        status["pending"].extend(validate_asset_manifest(design, required="asset_manifest_version" in manifest))
        status["ready"] = not status["pending"]
        if ledger.get("workflow") != WORKFLOW_MARKER:
            from PIL import Image
            package = analysis_dir.parent.resolve()
            samples_root = samples_dir.resolve()
            allowed_roots = (samples_root, (package / "overview").resolve())
            last_manifest, record = None, {}
            last_image, image_size = None, None
            for evidence in design.get("evidence", []):
                path = (package / evidence.get("frame_path", "")).resolve()
                if not path.is_file() or not any(path.is_relative_to(root) for root in allowed_roots):
                    status["pending"].append(f"{evidence.get('id')}: evidence must reference a bound source image")
                    continue
                if path != last_image:
                    with Image.open(path) as image:
                        image_size = list(image.size)
                    last_image = path
                if evidence.get("image_size") != image_size:
                    status["pending"].append(f"{evidence.get('id')}: image_size does not match source evidence")
                if path.is_relative_to(samples_root):
                    manifest_path = path.parent / "frames.json"
                    if manifest_path != last_manifest:
                        record = _read(manifest_path)
                        last_manifest = manifest_path
                    relative = path.relative_to(package).as_posix()
                    frame = next((f for f in record.get("frames", []) if f.get("path") == relative), None)
                    if frame is None:
                        # Optional checkpoint region crops inherit the parent frame's time.
                        frame = next((c.get("frame") for c in ledger.get("checkpoints", [])
                                      if any(r.get("path") == relative
                                             for r in c.get("regions", []))), None)
                    timestamp = evidence.get("timestamp_seconds")
                    if (frame is None or record.get("video") != evidence.get("video_id") or
                        not isinstance(timestamp, (int, float)) or
                        not math.isclose(timestamp, frame["timestamp_seconds"], abs_tol=.001)):
                        status["pending"].append(f"{evidence.get('id')}: video/time must match the tool-owned source sample")
            status["ready"] = not status["pending"]
        return status
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"ready": False, "pending": [f"Repair inventory/contract JSON: {exc}"], "counts": {}}


def _status(ledger: dict, design: dict, track: list[dict] | None = None) -> dict:
    if ledger.get("schema_version", 1) >= 2 or not ledger:
        return _flexible_status(ledger, design, track)
    pending: list[str] = []
    checkpoints = ledger.get("checkpoints", [])
    if not checkpoints:
        pending.append("Call get_inventory_status to create the time/region inventory plan.")
    requirements = {r["id"]: r for r in design.get("observable_requirements", [])}
    instances = {r["instance_id"]: r for r in design.get("reference_instances", [])}
    reviews = {r["checkpoint_id"]: r for r in design.get("interval_inventory", []) if "checkpoint_id" in r}
    region_count = reviewed_count = proposal_count = 0
    for checkpoint in checkpoints:
        cid = checkpoint["checkpoint_id"]
        if not checkpoint.get("frame"):
            pending.append(f"{cid}: call inspect_checkpoint, then view its frame and all regions.")
        review = reviews.get(cid, {})
        regions = {r["region_id"]: r for r in review.get("regions", [])}
        for region in checkpoint["regions"]:
            region_count += 1
            rid = region["region_id"]
            item = regions.get(rid, {})
            ids = item.get("instance_ids", [])
            unknowns = item.get("unknowns", [])
            if not (item.get("evidence_ref") and
                    (ids or item.get("empty_reason") or unknowns)):
                pending.append(f"{rid}: record evidence_ref and instance_ids, empty_reason or unknowns.")
                continue
            reviewed_count += 1
            for iid in ids:
                if iid not in instances:
                    pending.append(f"{rid}: missing reference instance {iid}.")
        detection = checkpoint.get("detection", {})
        if detection.get("status") != "completed":
            pending.append(f"{cid}: call detect_objects after writing inspected catalog exemplars.")
        decisions = {p["proposal_id"]: p for p in review.get("proposal_reviews", [])}
        for proposal in detection.get("objects", []):
            proposal_count += 1
            pid = proposal["proposal_id"]
            decision = decisions.get(pid, {})
            status = decision.get("status")
            if status == "accepted" and decision.get("instance_id") in instances:
                continue
            if status in {"rejected", "uncertain"} and decision.get("reason"):
                continue
            pending.append(f"{pid}: accept with instance_id, or reject/mark uncertain with reason.")
    for iid, instance in instances.items():
        applicable = [r for r in requirements.values() if
                      iid in r.get("target_instance_ids", []) or
                      (not r.get("target_instance_ids") and r.get("scope") and
                       instance.get("type_id") in r.get("target_type_ids", []) and
                       (not r.get("target_states") or instance.get("state") in r["target_states"]))]
        if not applicable and not instance.get("remaining_unknowns"):
            pending.append(f"{iid}: no applicable requirement or explicit remaining_unknowns.")
    for requirement in requirements.values():
        rid = requirement["id"]
        if requirement.get("category") in {"visual", "ui"} and requirement.get("evaluation_unit") != "event":
            if not requirement.get("attribute") or len(requirement.get("expected_observations", [])) != 1:
                pending.append(f"{rid}: split appearance into one attribute and one expected observation per requirement.")
        for iid in requirement.get("target_instance_ids", []):
            if iid not in instances:
                pending.append(f"{rid}: target instance {iid} is missing.")
    coverage = design.get("coverage_matrix", [])
    for object_type in design.get("object_catalog", []):
        if object_type.get("reference_only"):
            continue
        tid = object_type["type_id"]
        for state in object_type.get("states") or ["visible"]:
            matches = [r for r in coverage if r.get("type_id") == tid and r.get("state") == state]
            if not any((r.get("requirement_ids") and all(x in requirements for x in r["requirement_ids"]))
                       or r.get("remaining_unknowns") for r in matches):
                pending.append(f"{tid}/{state}: add coverage_matrix row with requirement_ids or remaining_unknowns.")
    if not requirements:
        pending.append("No observable_requirements have been written.")
    if not design.get("object_catalog"):
        pending.append("No object_catalog has been written.")
    return {"ready": not pending, "pending": pending, "counts": {
        "checkpoints": len(checkpoints), "regions": region_count,
        "reviewed_regions": reviewed_count, "proposals": proposal_count,
        "instances": len(instances), "requirements": len(requirements)},
        "note": "Coverage bookkeeping only. Sparse samples and detector confidence do not prove completeness or fidelity."}


def _flexible_status(ledger: dict, design: dict, track: list[dict] | None = None) -> dict:
    """Check the output contract without requiring a particular tool sequence."""
    # Reuse identity, atomicity and discovered-state checks, excluding legacy scheduling.
    base = _status({"checkpoints": [{"checkpoint_id": "contract", "frame": {}, "regions": [],
                     "detection": {"status": "completed"}}]}, design)
    pending = [p for p in base["pending"] if not p.startswith("contract:")]
    collections = (("evidence", "id"), ("object_catalog", "type_id"),
                   ("reference_instances", "instance_id"), ("observable_requirements", "id"))
    for key, identity in collections:
        ids = [item.get(identity) for item in design.get(key, [])]
        if any(not item for item in ids) or len(ids) != len(set(ids)):
            pending.append(f"{key}: IDs must be nonempty and unique")
    evidence = {e["id"]: e for e in design.get("evidence", [])}
    types = {t["type_id"] for t in design.get("object_catalog", [])}
    instances = {i["instance_id"]: i for i in design.get("reference_instances", [])}
    requirements = {r["id"]: r for r in design.get("observable_requirements", [])}
    if not evidence:
        pending.append("Write the inspected-image evidence index in game_design.json.evidence")
    if not instances:
        pending.append("No reference_instances have been written")
    if not design.get("interval_inventory"):
        pending.append("Record actual reviewed time/regions and remaining sampling gaps in interval_inventory")
    for iid, item in instances.items():
        ref = evidence.get(item.get("evidence_ref"), {})
        if item.get("type_id") not in types or not ref:
            pending.append(f"{iid}: missing type or evidence reference")
        bounds, size = item.get("bbox_xyxy", []), ref.get("image_size", [])
        if len(bounds) != 4 or len(size) != 2 or not (0 <= bounds[0] < bounds[2] <= size[0] and 0 <= bounds[1] < bounds[3] <= size[1]):
            pending.append(f"{iid}: bbox must fit the cited evidence image")
    required_fields = ("priority", "category", "attribute", "evaluation_unit", "preconditions", "action",
                       "expected_observations", "forbidden_observations", "acceptance", "evaluation_method",
                       "evidence_status", "evidence_refs", "confidence")
    for rid, item in requirements.items():
        missing = [key for key in required_fields if key not in item]
        if missing:
            pending.append(f"{rid}: missing fields {', '.join(missing)}")
        if any(tid not in types for tid in item.get("target_type_ids", [])):
            pending.append(f"{rid}: unknown target type")
        refs = item.get("evidence_refs", [])
        if any(ref not in evidence for ref in refs) or (item.get("evidence_status") == "observed" and not refs):
            pending.append(f"{rid}: observed claims need valid evidence_refs")
        if item.get("evaluation_unit") == "instance" and not (item.get("target_instance_ids") or
                (item.get("scope") == "all_visible_instances" and item.get("target_type_ids"))):
            pending.append(f"{rid}: instance criteria need explicit targets or all_visible_instances scope")
    reviews = {r["proposal_id"]: r for r in design.get("proposal_reviews", [])}
    for row in design.get("interval_inventory", []):
        reviews.update({r["proposal_id"]: r for r in row.get("proposal_reviews", [])})
    proposals = [p for c in ledger.get("checkpoints", []) for p in c.get("detection", {}).get("objects", [])]
    for proposal in proposals:
        pid = proposal["proposal_id"]
        review = reviews.get(pid, {})
        if review.get("status") == "accepted" and review.get("instance_id") in instances:
            continue
        if review.get("status") in {"rejected", "uncertain"} and review.get("reason"):
            continue
        pending.append(f"{pid}: accept with instance_id, or reject/mark uncertain with reason")
    lifecycle = design.get("lifecycle", {})
    for key in ("victory_conditions", "failure_conditions", "restart"):
        value = lifecycle.get(key)
        items = value if isinstance(value, list) else [value]
        if not items or any(not isinstance(item, dict) or item.get("evidence_status") not in
                            {"observed", "inferred", "not_observed", "documented"} for item in items):
            pending.append(f"lifecycle.{key}: record observed or explicitly unshown behavior")
    if design.get("source_mode") == "cinematic":
        pending.extend(shot_list_pending(design, set(evidence)))
    pending.extend(spatial_pending(design, set(evidence), track))
    from bench_builder.rule_probes import probe_pending

    pending.extend(probe_pending(design, {str(c.get("id")) for c in design.get("reference_checkpoints") or []
                                          if isinstance(c, dict)}))
    status = {"ready": not pending, "pending": pending, "counts": {
        "checkpoints": len(ledger.get("checkpoints", [])), "evidence": len(evidence),
        "types": len(types), "instances": len(instances), "requirements": len(requirements),
        "proposals": len(proposals)}, "note": base["note"]}
    disputes = spatial_disputes(design, track)
    if disputes:
        status["disputes"] = disputes
        status["disputes_note"] = _DISPUTES_NOTE
    return status


_DISPUTES_NOTE = (
    "Not blocking. These are the few places where a floor plan and the measured footage still "
    "disagree. Look once at the frames: correct the plan or the route if they show why, otherwise "
    "leave them. They are handed to the builder as open, and the build is measured against the "
    "frames themselves.")


def _add_route_disputes(status: dict, design: Any, analysis_dir: Path) -> None:
    """Routes the recorded hands cannot have walked (``feel_track.disputed_routes``), with where the
    hands alone would have gone. Not blocking: stick time knows nothing of walls or sprinting."""
    from bench_builder import feel_track

    feel = feel_track.load_feel_track(analysis_dir)
    walked = feel_track.disputed_routes(design, feel) if isinstance(design, dict) else {}
    if not walked:
        return
    status["disputes"] = [*status.get("disputes", []), *(f"places.{place}: {text}" for place, text in walked.items())]
    status.setdefault("disputes_note", _DISPUTES_NOTE)
    status["route_hints"] = {
        "note": "Where the recorded sticks alone would take the camera in each disputed place (x_m, z_m, "
                "yaw_deg in the place frame, from the route's first point at the recording's typical speed). "
                "Walls and sprinting are not in it: use it to see how much walking the route leaves out.",
        "places": feel_track.route_hints(design, feel)}


class VideoInventoryService:
    def __init__(self, video_service: Any, analysis_dir: Path) -> None:
        self.video = video_service
        self.analysis_dir = analysis_dir.resolve()
        self.path = self.video.samples_dir / "inventory.json"
        self._lock = threading.RLock()

    def _ledger(self) -> dict:
        if self.path.is_file():
            return _read(self.path)
        ledger = {"schema_version": 2, "workflow": FLEXIBLE_WORKFLOW,
                  "checkpoints": [], "cv_runs": []}
        _save(self.path, ledger)
        return ledger

    @staticmethod
    def _checkpoint(cid: str, video: str, timestamp: float, interval: list) -> dict:
        return {"checkpoint_id": cid, "video_id": video,
                "timestamp_seconds": timestamp, "survey_interval_seconds": interval,
                "regions": [{"region_id": f"{cid}.r{row + 1}c{col + 1}",
                             "crop_box": [col / 3, row / 3, (col + 1) / 3, (row + 1) / 3]}
                            for row in range(3) for col in range(3)]}

    def _refresh_space_track(self) -> None:
        """Keep ``analysis/space_track.json`` in step with the contract's ``player_camera``: floor plans
        are checked against it, and the Builder reads it. Best effort: no CV runtime, no track."""
        try:
            design = _read(self.analysis_dir / "game_design.json")
            if not isinstance(design, dict):
                return
            video = next(iter(self.video._videos), None)
            if not video:
                return
            if design.get("source_mode") == "cinematic":
                # Each shot has its own lens and camera height: scan every second with its shot's rig.
                from bench_builder.spatial_compare import shot_rigs, view_camera

                if not shot_rigs(design):
                    return
                rows = self.video.space_track(video, 70.0, 1.0, lens=lambda t: view_camera(design, t))
                if rows is not None:
                    self.video.write_space_track(self.analysis_dir, video, None, None, rows)
                return
            camera = design.get("player_camera")
            if not isinstance(camera, dict) or camera.get("mode") not in _CAMERA_MODES_3D:
                return
            hfov, height = camera.get("hfov_deg"), camera.get("eye_height_m")
            if not isinstance(hfov, (int, float)) or not isinstance(height, (int, float)):
                return
            if load_space_track(self.analysis_dir, hfov, height) is not None:
                return
            rows = self.video.space_track(video, hfov, height)
            if rows is not None:
                self.video.write_space_track(self.analysis_dir, video, hfov, height, rows)
        except Exception:  # noqa: BLE001 - the status check never fails because a measurement did
            return

    def _refresh_channel_tracks(self) -> dict[str, str]:
        """Measure once what still frames cannot show (``bench_builder.source_tracks``) and return one line
        per saved file for the status. Best effort: the status check never fails because a measurement did."""
        try:
            video = next(iter(self.video._videos), None)
            if not video:
                return {}
            from bench_builder.source_tracks import save_source_tracks

            notes = save_source_tracks(Path(self.video._videos[video][0]), self.analysis_dir, video)
            from bench_builder import feel_track

            # A video task keeps recordings/ beside video_agent/, not inside the package.
            from bench_builder.wiki_systems import recordings_root

            feel = feel_track.save_feel_track(recordings_root(self.video.package_dir), self.analysis_dir,
                                              self._hfov())
            if feel:
                notes[feel_track.FILE] = feel[:600]
            return notes
        except Exception:  # noqa: BLE001
            return {}

    def _hfov(self) -> float:
        try:
            camera = json.loads((self.analysis_dir / "game_design.json").read_text(encoding="utf-8")).get("player_camera")
            return float(camera["hfov_deg"])
        except Exception:  # noqa: BLE001 - no contract yet, or no field of view in it
            return 80.0

    @_serialized
    def get_inventory_status(self) -> dict:
        """Check evidence references, atomic requirements and discovered-object coverage.

        No sampling schedule or required detection pass is created. Choose inspection
        tools using the skill; ready verifies bookkeeping, not visual correctness/recall.
        """
        ledger = self._ledger()
        self._refresh_space_track()
        tracks = self._refresh_channel_tracks()
        status = inventory_status(self.video.samples_dir, self.analysis_dir)
        python, model = cv_runtime()
        return {**status, "pending_count": len(status["pending"]), "pending": status["pending"][:60],
                **({"measured_tracks": tracks} if tracks else {}),
                "package_directory": str(self.video.package_dir),
                "inventory_path": self.video._agent_path(self.path),
                "cv_runtime": {"python_available": python.is_file(), "model_available": model.is_file(),
                               "model": model.name},
                "checkpoints": [{k: c[k] for k in ("checkpoint_id", "video_id", "timestamp_seconds", "survey_interval_seconds")}
                                for c in ledger["checkpoints"]],
                "review_schema": {"checkpoint_id": "returned checkpoint_id",
                    "regions": [{"region_id": "returned region_id", "evidence_ref": "inspected evidence ID",
                                 "instance_ids": ["canonical instance_id"], "empty_reason": "only if empty",
                                 "unknowns": ["occlusion or unresolved details"]}],
                    "proposal_reviews": [{"proposal_id": "returned proposal_id",
                                          "status": "accepted|rejected|uncertain",
                                          "instance_id": "required for accepted",
                                          "reason": "required for rejected/uncertain"}]}}

    @_serialized
    def inspect_checkpoint(self, checkpoint_id: str | None = None, video: str | None = None,
                           timestamp_seconds: float | None = None, include_regions: bool = False) -> dict:
        """Cache a frame at a chosen video/time, or reopen an existing checkpoint.

        Returns a native full frame. Optional include_regions adds nine region crops;
        sample_frames is more flexible for agent-chosen crops and temporal bursts.
        Repeating a checkpoint reuses the saved evidence. Regions are inspection aids,
        not game-object boundaries. Instances spanning regions retain one instance ID.
        """
        from PIL import Image

        ledger = self._ledger()
        if checkpoint_id is None:
            if video not in self.video._videos or timestamp_seconds is None:
                raise ValueError("Supply checkpoint_id or a bound video and timestamp_seconds")
            duration = self.video._videos[video][1]
            if not math.isfinite(timestamp_seconds) or not 0 <= timestamp_seconds < duration:
                raise ValueError("timestamp_seconds must be within the video")
            checkpoint_id = f"{video}.event-{round(timestamp_seconds * 1000):010d}"
            if not any(c["checkpoint_id"] == checkpoint_id for c in ledger["checkpoints"]):
                ledger["checkpoints"].append(self._checkpoint(
                    checkpoint_id, video, timestamp_seconds, [timestamp_seconds, timestamp_seconds]))
                if not include_regions:
                    ledger["checkpoints"][-1]["regions"] = []
        checkpoint = next((c for c in ledger["checkpoints"] if c["checkpoint_id"] == checkpoint_id), None)
        if checkpoint is None:
            raise ValueError("Unknown checkpoint_id; call get_inventory_status")
        if not checkpoint.get("frame"):
            timestamp = checkpoint["timestamp_seconds"]
            duration = self.video._videos[checkpoint["video_id"]][1]
            delta = min(.001, duration / 100)
            sampled = self.video.sample_frames(checkpoint["video_id"], max(0, timestamp - delta),
                                               min(duration, timestamp + delta), count=1)
            frame = sampled["frames"][0]
            checkpoint["frame"] = frame
            checkpoint["timestamp_seconds"] = frame["timestamp_seconds"]
            source = self.video.package_dir / frame["path"]
            with Image.open(source) as image:
                width, height = image.size
                for region in checkpoint["regions"]:
                    x0, y0, x1, y1 = region["crop_box"]
                    bounds = [math.floor(x0 * width), math.floor(y0 * height),
                              math.ceil(x1 * width), math.ceil(y1 * height)]
                    target = source.with_name(f"region-{region['region_id'].rsplit('.', 1)[1]}.png")
                    image.crop(bounds).save(target)
                    region.update(path=self.video._agent_path(target), source_bbox_xyxy=bounds)
            _save(self.path, ledger)
        return {"package_directory": str(self.video.package_dir), **checkpoint}

    def draft_asset_manifest(self) -> dict:
        """Derive skeleton asset_manifest entries from object_catalog and reference_instances.

        Read-only: returns entries with reference times/crops, kind defaults and
        observed instance counts. Write prompts and expected sizes, review the
        rest against the crops, then save the list in game_design.json yourself.
        """
        return draft_asset_manifest(_read(self.analysis_dir / "game_design.json"))

    def _exemplars(self, type_ids: list[str] | None) -> list[dict]:
        from PIL import Image

        design = _read(self.analysis_dir / "game_design.json")
        exemplars = []
        for entry in design.get("object_catalog", []):
            if entry.get("reference_only") or (type_ids is not None and entry["type_id"] not in type_ids):
                continue
            for exemplar in entry.get("exemplars", [])[:1]:
                frame = (self.video.package_dir / exemplar["frame_path"]).resolve()
                # Only bound source samples/overview files may be visual prompts.
                if not any(frame.is_relative_to(root) for root in
                           (self.video.samples_dir, self.video.overview_dir)) or not frame.is_file():
                    raise ValueError(f"Invalid source exemplar for {entry['type_id']}")
                bounds = exemplar["bbox_xyxy"]
                with Image.open(frame) as image:
                    if (len(bounds) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in bounds)
                            or not 0 <= bounds[0] < bounds[2] <= image.width
                            or not 0 <= bounds[1] < bounds[3] <= image.height):
                        raise ValueError(f"Exemplar bbox must use its actual frame pixels: {entry['type_id']}")
                exemplars.append({"type_id": entry["type_id"], "frame_path": str(frame), "bbox_xyxy": bounds})
        if not exemplars:
            raise ValueError("First inspect source crops and write object_catalog exemplars in game_design.json")
        if type_ids and set(type_ids) - {x["type_id"] for x in exemplars}:
            raise ValueError("Some requested type_ids have no valid exemplar")
        return exemplars

    @_serialized
    def detect_objects(self, checkpoint_ids: list[str] | None = None, type_ids: list[str] | None = None,
                       imgsz: int = 640, confidence: float = .1,
                       frame_paths: list[str] | None = None) -> dict:
        """Run YOLOE on 1–24 sample_frames paths OR cached checkpoint IDs.

        Exemplars come ONLY from the Video Agent's canonical object_catalog. Boxes use
        exemplar-image pixels. Default model yoloe-26s-seg.pt; dedicated CV environment.
        Review every proposal against native crops, and manually inventory missed UI,
        small/occluded objects and variants. Proposal IDs are NOT instance/track IDs.
        Rerunning replaces proposals for those checkpoints and requires new reviews.
        """
        if bool(checkpoint_ids) == bool(frame_paths):
            raise ValueError("Supply checkpoint_ids OR frame_paths from sample_frames")
        supplied = checkpoint_ids or frame_paths or []
        if not 1 <= len(supplied) <= 24 or len(set(supplied)) != len(supplied):
            raise ValueError("Select 1–24 distinct source frames")
        if imgsz not in {640, 960, 1280} or not math.isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError("imgsz must be 640/960/1280 and confidence between 0 and 1")
        ledger = self._ledger()
        if frame_paths:
            checkpoint_ids = []
            for name in frame_paths:
                path = (self.video.package_dir / name).resolve()
                if not path.is_relative_to(self.video.samples_dir) or not path.is_file():
                    raise ValueError("frame_paths must reference bound source samples")
                record = _read(path.parent / "frames.json")
                frame = next((f for f in record.get("frames", []) if f.get("path") == self.video._agent_path(path)), None)
                if frame is None or record.get("video") not in self.video._videos:
                    raise ValueError("Source frame is absent from the tool-owned sample manifest")
                cid = f"{record['video']}.{record['request_id']}.frame-{frame['index']:04d}"
                if not any(c["checkpoint_id"] == cid for c in ledger["checkpoints"]):
                    ledger["checkpoints"].append({"checkpoint_id": cid, "video_id": record["video"],
                        "timestamp_seconds": frame["timestamp_seconds"], "survey_interval_seconds": [],
                        "regions": [], "frame": frame})
                checkpoint_ids.append(cid)
        selected = [c for cid in checkpoint_ids for c in ledger["checkpoints"] if c["checkpoint_id"] == cid]
        if len(selected) != len(checkpoint_ids) or any(not c.get("frame") for c in selected):
            raise ValueError("Call inspect_checkpoint for each selected checkpoint first")
        exemplars = self._exemplars(type_ids)
        python, model = cv_runtime()
        if not python.is_file() or not model.is_file():
            raise RuntimeError("YOLOE runtime missing. Configure GBB_CV_PYTHON and GBB_YOLOE_MODEL; "
                               "no detector ran. Continue source inspection or retry when useful.")
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="video-agent-cv-") as temporary:
            work = Path(temporary)
            (work / "exemplars.json").write_text(json.dumps(exemplars), encoding="utf-8")
            frames = [{"frame_path": str(self.video.package_dir / c["frame"]["path"]),
                       "timestamp_seconds": c["timestamp_seconds"]} for c in selected]
            (work / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
            result = subprocess.run([
                str(python), str(Path(__file__).with_name("cv_inventory.py")), str(work / "frames.json"),
                "--exemplars", str(work / "exemplars.json"), "--output", str(work / "output"),
                "--model", str(model), "--device", os.environ.get("GBB_CV_DEVICE", "auto"),
                "--imgsz", str(imgsz), "--conf", str(confidence), "--compact"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=150,
                **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
            if result.returncode:
                raise RuntimeError(f"YOLOE worker failed; no detection completion recorded: {result.stderr[-2500:]}")
            detections = [json.loads(line) for line in (work / "output/detections.jsonl").read_text(encoding="utf-8").splitlines()]
            performance = _read(work / "output/performance.json")
        if len(detections) != len(selected):
            raise RuntimeError("YOLOE did not return every requested checkpoint")
        run_id = f"cv-{len(ledger['cv_runs']) + 1:04d}"
        for checkpoint, detection in zip(selected, detections):
            for ordinal, proposal in enumerate(detection["objects"]):
                proposal["proposal_id"] = f"{checkpoint['checkpoint_id']}.{run_id}.p{ordinal:04d}"
                proposal.pop("observation_id", None)
            checkpoint["detection"] = {"status": "completed", "run_id": run_id,
                                       "objects": detection["objects"]}
        performance["tool_wall_seconds"] = time.perf_counter() - started
        performance["source"] = "bound checkpoint frames"
        ledger["cv_runs"].append({"run_id": run_id, "checkpoint_ids": checkpoint_ids,
                                  "exemplars": [{**x, "frame_path": self.video._agent_path(Path(x["frame_path"]))}
                                                for x in exemplars], "performance": performance})
        _save(self.path, ledger)
        return {"package_directory": str(self.video.package_dir), "inventory_path": self.video._agent_path(self.path),
                "run_id": run_id, "performance": performance,
                "checkpoints": [{"checkpoint_id": c["checkpoint_id"], "frame": c["frame"],
                                 "detection": c["detection"]} for c in selected]}
