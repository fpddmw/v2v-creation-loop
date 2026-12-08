"""Make an analysed video project buildable when its source has no input trace.

The Video Agent writes its contract into the video project. A build that the replay and the
independent review can grade needs, in the task's default development draft, that contract, a
replayable recording session, replay checkpoints and an instruction. For a cinematic source
(``source_mode: cinematic``: a trailer, or edited footage with cuts) there is no input to record,
so the clip becomes a session with an empty input trace: with no input the build must play the
source shot by shot (trailer mode), which is exactly what the replay compares; a key press hands
control to the player (play mode).

The video task is prepared in place (its ``recordings/`` and default draft). The Builder gets the
Video Agent's contract unchanged; the instruction says which shots are a source's publisher,
title, logo, platform, rating or release-date content (``bench_builder.game_scope``), which is not
built and which the independent review does not grade. The task's brief is kept at the end
of the instruction and wins on look, identity and play mode.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SESSION_SCHEMA = "gamegym.browser.session.v1"
ANALYSIS_DOCUMENTS = ("GAMEPLAY.md", "game_design.json", "EVIDENCE.md",
                      "space_track.json", "motion_track.json", "audio_track.json", "feel_track.json")


class VideoBuildTaskError(ValueError):
    pass


def _clip_info(clip: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(clip))
    try:
        meta = next(reader)
    finally:
        reader.close()
    width, height = (int(value) for value in meta["size"])
    fps = float(meta.get("fps") or 30.0)
    _frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(clip))
    return {"width": width, "height": height, "fps": fps, "duration": float(seconds),
            "audio": bool(meta.get("audio_codec"))}


def write_silent_session(clip: Path, session: Path, *, title: str, url: str = "") -> Path:
    """A GameGym browser session for ``clip`` with an empty input trace (a cinematic source)."""
    info = _clip_info(clip)
    session.mkdir(parents=True, exist_ok=False)
    shutil.copy2(clip, session / "recording.mp4")
    now = datetime.now(timezone.utc).isoformat()
    rate = f"{info['fps']:g}"
    metadata = {
        "schema": SESSION_SCHEMA, "status": "complete", "mode": "import",
        "created_at_utc": now, "completed_at_utc": now, "started_at": now,
        "source": {"kind": "cinematic", "title": title, "url": url},
        "viewport": {"width": info["width"], "height": info["height"]},
        "video": {"filename": "recording.mp4", "format": "mp4", "audio": info["audio"],
                  "width": info["width"], "height": info["height"], "duration_seconds": info["duration"],
                  "frame_count": round(info["duration"] * info["fps"]), "frame_rate": rate},
        "timing": {"duration_seconds": info["duration"], "source_duration_seconds": info["duration"],
                   "frame_rate": rate,
                   "time_origin": "first frame of the clip; frame i starts at i / frame_rate seconds"},
        "input": {"event_count": 0, "event_counts": {}, "device": "none",
                  "derived_from": "none: an edited, non-interactive source (no player input to replay)"},
    }
    (session / "session_metadata.json").write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8")
    (session / "input.jsonl").write_text("", encoding="utf-8")
    return session


def checkpoints_for(contract: dict[str, Any], recording_id: str) -> dict[str, Any]:
    """Replay start states: clip-start plus, for a cinematic source, one per shot."""
    shots = {shot.get("id"): shot for shot in contract.get("shot_list") or [] if isinstance(shot, dict)}
    first = next((shot for shot in shots.values() if shot.get("content") != "non_game"), {})
    start = float(first.get("start_seconds") or 0.0)
    items = [{"id": "clip-start", "time_seconds": 0.0,
              "description": ("Trailer mode at its first frame: no title screen, menu, loading screen or "
                              "click/key gate; " + (f"black until the first game shot, {first.get('id')} at "
                                                    f"{start:g} s." if start > 0 else "the first shot plays at t = 0.")
                              if shots else "The game state at the first frame of the reference recording; "
                              "no title screen, menu or click/key gate.")}]
    for checkpoint in contract.get("reference_checkpoints") or []:
        if not isinstance(checkpoint, dict) or not checkpoint.get("id") or checkpoint["id"] == "clip-start":
            continue
        shot = shots.get(checkpoint["id"], {})
        item = {"id": checkpoint["id"], "description": str(checkpoint.get("description") or checkpoint.get("phase") or "")}
        if "start_seconds" in shot:
            item["time_seconds"] = float(shot["start_seconds"])
        items.append(item)
    if first:
        items[0]["shot_id"] = first.get("id")
    return {"checkpoints": items, "recordings": {recording_id: "clip-start"}}


def _scope_lines(contract: dict[str, Any], extra_types: Iterable[str] = ()) -> str:
    from bench_builder.game_scope import non_game_shots, non_game_types

    spans = [f"`{shot.get('id')}` {float(shot['start_seconds']):g}-{float(shot['end_seconds']):g} s"
             for shot in non_game_shots(contract, non_game_types(contract, extra_types))
             if "start_seconds" in shot and "end_seconds" in shot]
    if not spans:
        return ""
    return ("- **Only the game itself.** Publisher, title and logo cards, platform marks, rating badges, release "
            "dates and slogans are not part of the recreation: do not build them, and do not draw logos or "
            "marketing text over game shots either. "
            + (f"Non-game shots ({', '.join(spans)}) show plain black for their duration so every later cut keeps "
               "its time. " if spans else "")
            + "The independent review does not grade them.\n")


def _space_lines(contract: dict[str, Any], *, analysis_dir: Path | None = None,
                 recording_dir: Path | None = None, reviewed: bool = True) -> str:
    """How to build and check space: the contract's measured places and camera rigs, and the scene probe."""
    places = [p for p in contract.get("places") or [] if isinstance(p, dict)]
    rigs = sum(1 for shot in contract.get("shot_list") or []
               if isinstance(shot, dict) and isinstance((shot.get("camera") or {}).get("rig"), dict))
    lines = ["## Space (build it to size, then measure it)\n"]
    if places:
        lines.append(f"- `places` in `game_design.json` describes {len(places)} location(s) in metres: road lanes and "
                     "widths, median, frontage setbacks and heights, landmarks, vehicle interiors and their camera "
                     "mounts, and the subject's route. Build each to those dimensions before dressing it, and build "
                     "it once: every shot listed in its `shot_ids` is filmed in that one space. "
                     "`lib/render-kit/spatial.js` has `buildRoad`, `buildFrontage` and `buildCabin` that take these "
                     "blocks directly as a starting point.")
    walked = [p for p in places if p.get("kind") == "rooms"]
    camera = contract.get("player_camera") if isinstance(contract.get("player_camera"), dict) else {}
    if walked:
        rooms = sum(len(p.get("rooms") or []) for p in walked)
        lines.append(f"- {len(walked)} place(s) are floor plans ({rooms} rooms): each room's centre, width, length and "
                     "ceiling height in metres, the openings between rooms, fixtures pinned to walls, and `route`, "
                     "the camera's position and heading over time. Build the walls from the plan first, as grey "
                     "boxes, with `buildRooms(place)`, keep the walker out of them with `resolveWalls`, and only "
                     "then dress the rooms: the recorded inputs are replayed, so a corridor that is the wrong width "
                     "or a door in the wrong place puts every later frame in the wrong spot. Where the plan and the "
                     "frames disagree, the frames win: fix the room and note it.")
    if camera.get("mode") in ("first_person", "third_person", "vehicle"):
        eye_height = camera.get("eye_height_m")
        lines.append(f"- The player's camera: `player_camera` in `game_design.json` ({camera.get('mode')}, horizontal "
                     f"FOV {camera.get('hfov_deg')} deg"
                     + (f", {eye_height} m above the floor" if eye_height is not None else "")
                     + (f", walking {camera['walk_speed_mps']} m/s" if camera.get("walk_speed_mps") else "")
                     + "). Use those numbers"
                     + ("; distances in the review are measured with them." if reviewed else "."))
    if rigs:
        lines.append(f"- {rigs} shot(s) carry a measured `camera.rig` (lens, height, distance, side, pitch, horizon, "
                     "subject box, keyframes). Place those cameras from the numbers with `placeShotCamera` (and "
                     "`rigAt` for keyframes) instead of tuning them by eye; adjust only where the frames disagree, "
                     "and note why.")
    probe_line = ("- Publish the scene probe: call `installSceneProbe` once and `tagObject(object, type_id)` on every "
                  "object that has a contract type (characters, vehicles, props, landmarks). Every replay then "
                  "records where your camera and objects are, and `replay_compare` returns `spatial`: per-shot lens, "
                  "height, pitch, horizon and subject-box differences and the objects furthest from their reference "
                  "position and size.")
    if reviewed:
        probe_line += (" The independent review shows the same measurements. Fix space before look: "
                       "reviewers score space (place, camera, layout, placement) and look (models, materials, light) "
                       "separately.")
    lines.append(probe_line)
    if walked and reviewed:
        lines.append("- In a game the player walks through, also pass `getPlace` to `installSceneProbe` (the "
                     "current place id and where its frame sits in your world): the review then reports the first "
                     "moment your camera leaves the contract's route and by how many metres.")
    has_space_track = analysis_dir is None or (analysis_dir / "space_track.json").is_file()
    if has_space_track and (camera.get("mode") in ("first_person", "third_person", "vehicle") or rigs):
        lines.append("- `video_agent/analysis/space_track.json` is the source measured once a second: metres to the "
                     "wall or obstacle ahead, clearance to each side, ceiling height, the longest sightline. It needs "
                     "no camera position, so it is the firmest spatial fact you have: at each of those times your "
                     "replay has to see the same distances. Read it beside the floor plan; where they disagree, the "
                     "track is the footage.")
    if reviewed:
        lines.append("- The review also measures every compared frame itself, without your probe: from the depth of the "
                     "reference frame and of your frame it reads how far the wall ahead is, the clearance to each side "
                     "and the ceiling height, and lists the moments where your room is a different shape, with a "
                     "top-down picture of both. A hall where the source has a corridor shows up there whatever it is "
                     "textured with.\n")
    has_motion_track = analysis_dir is None or (analysis_dir / "motion_track.json").is_file()
    has_audio_track = analysis_dir is None or (analysis_dir / "audio_track.json").is_file()
    if has_motion_track or has_audio_track:
        lines.append("## Motion" + (" and sound" if has_audio_track else "")
                     + " (measured, because still frames cannot show them)\n")
    if has_motion_track:
        lines.append("- `video_agent/analysis/motion_track.json` is how the source's picture moves, six times a second: "
                     "turning left or right (`pan`), moving forward or back (`expand`), overall motion (`energy`) and "
                     "hard cuts, with a `summary` and `segments` first. Every replay is measured the same way and "
                     "`replay_compare` returns `motion_check`: the stretches where the source turns, moves or cuts and "
                     "your build does not. Turn rates, acceleration, camera easing and cut times are tuned against it, "
                     "not by eye.")
    if has_audio_track:
        lines.append("- `video_agent/analysis/audio_track.json` exists when the source has sound: loudness and eight "
                     "frequency bands ten times a second, the moments sounds start (`onsets`) and the stretches of "
                     "silence, steady sound and busy sound, with a `summary` first. Give the build sound to match: "
                     "an ambience or engine bed where the source is steady, a sound at each onset for the event the "
                     "frames show then (a shot, a door, a hit, a menu tick), silence where it is silent. Play it "
                     "through one `AudioContext` (synthesised or from files you make; started on the first input): "
                     "the replay listens to what reaches the context's destination, and `replay_compare` returns "
                     "`audio_check`. A silent build scores 0 there.\n")
    if camera.get("mode") in ("first_person", "third_person"):
        has_gamepad = recording_dir is None or (recording_dir / "nitrogen" / "gamepad.jsonl").is_file()
        lines.append("## Controls (a person plays this, not only the replay)\n")
        if has_gamepad:
            lines.append("- The replay reaches your page as key presses only: a gamepad's sticks became W/A/S/D and "
                         "I/J/K/L, its buttons other keys (`nitrogen/CONTROLS.md`). Implement those keys, and bind the "
                         "same actions to what a person uses. Write the game against actions (move vector, look "
                         "delta, each button) and feed them from three sources: the replayed keys; mouse and keyboard "
                         "(a click on the canvas calls `requestPointerLock()`, mouse movement turns and tilts the "
                         "camera through `movementX`/`movementY`, W/A/S/D move relative to the camera, the triggers' "
                         "actions sit on the mouse buttons); and a real gamepad through `navigator.getGamepads()` with "
                         "analog sticks (half a push moves and turns slower).")
            lines.append("- The footage was played on analog sticks, so its turns and walks have many speeds while a "
                         "replayed key has one. When the recording has `nitrogen/gamepad.jsonl`, every replay also "
                         "plays those stick values back, frame by frame on the replay clock, through a virtual gamepad "
                         "(`navigator.getGamepads()[0].axes`: left x, left y, right x, right y; forward is -1). Buttons "
                         "stay key presses. So: while a stick is pushed past your dead zone, use the stick and ignore "
                         "that stick's keys (W/A/S/D or I/J/K/L); otherwise use the keys. The replay then moves and "
                         "turns at the source's analog rates. How fast the source turns for how far the stick is "
                         "pushed is measured for you in `feel_track.json` (see Feel and feedback below).")
            lines.append("- `controls_check` (beside `replay_compare`) plays your build by hand, scripted: it clicks "
                         "in, moves the mouse, holds W/A/S/D and pushes a virtual gamepad, and reports what fails "
                         "(no mouse capture, mouse does not turn, inverted axis, a strafe that walks forward, sliding "
                         "after release, a faster diagonal, a stick read as a button) with the measured feel: degrees "
                         "per mouse pixel, walking speed, start delay, stop time, stick turn rate. Every independent "
                         "review runs it too. Run it whenever you touch input or the camera.\n")
        else:
            lines.append("- Implement standard keyboard and mouse controls: a click on the canvas calls "
                         "`requestPointerLock()`, mouse movement turns and tilts the camera through "
                         "`movementX`/`movementY`, and `WASD` moves relative to the camera. Replayed traces use "
                         "normal `KeyboardEvent` and `MouseEvent` inputs.")
            lines.append("- `controls_check` (beside `replay_compare`) plays your build with mouse and `WASD` to verify "
                         "mouse capture, look orientation, movement directions, start/stop responsiveness, and "
                         "diagonal speed. Run it whenever you touch input or the camera.\n")
    probes = [p for p in contract.get("rule_probes") or [] if isinstance(p, dict)]
    from bench_builder.wiki_systems import adopted_rules, checklist_rules

    rules = adopted_rules(contract)
    if rules:
        lines.append("## Game systems the Wiki documents\n")
        lines.append("Rules, numbers and timings the footage alone does not give, each with the requirements that "
                     "carry it (`wiki_research.systems` in `game_design.json` has every system, the quoted "
                     "passages are in `wiki/pages/`). Implement them as written:\n")
        lines.append("\n".join(rules) + "\n")
    items = checklist_rules(contract)
    if items:
        lines.append("## The Wiki checklist: every documented move, habit and number\n")
        lines.append("Each line is one item of the characters' and places' articles (`wiki_research.checklist`), with "
                     "the requirements that carry it. Build each one as written (its name, wind-up, timing, numbers "
                     "and counter, each with its own animation and telegraph), and expose the state its rule probe "
                     "reads; the probes run on your build and a requirement passes only once they do:\n")
        lines.append("\n".join(items) + "\n")
    if probes:
        paths = sorted({str(e.get("path")) for p in probes for e in p.get("expect") or []
                        if isinstance(e, dict) and e.get("path")})
        lines.append("## Documented rules (tested by script)\n")
        lines.append(f"- {len(probes)} rule(s) the recording never plays are tested by `rule_probes` in "
                     "`game_design.json`: each starts your build at `?checkpoint=<id>`, plays its scripted inputs "
                     "and reads `window.__gameState`. Keep `window.__gameState` a plain JSON-serializable object, "
                     "updated every simulated frame, that contains every path the probes read: "
                     + (", ".join(f"`{path}`" for path in paths) or "(none)") + ". The game never reads it back.")
        lines.append("- A missing path is reported as inconclusive, a wrong value or timing as a failed rule with "
                     "the Wiki quote. A checkpoint entrance must restore the full state, not only the position.\n")
    return "\n".join(lines) + "\n"


HOW_TO_WORK = (
    "## How to work\n\n"
    "1. **Make the recorded inputs play the game first.** Grey-box every place to its plan, wire the controls, "
    "and get a replay of `input.jsonl` to pass through the same places and story beats at the same times as "
    "`recording.mp4`. Every frame, beat and measurement is taken from where the replay stands, so nothing after "
    "a missed door or a wrong turn can score. Do this before any model, material or light.\n"
    "2. **Then climb the scorecard.** `replay_compare` returns a `scorecard` of three numbers: `scene` (what the "
    "frames show), `control` (what the inputs make happen) and `audio`, with the `weakest` one and its "
    "`weakest_part` named. Fix that and replay. Replays are exact: the same build gives the same numbers, so "
    "`since_last_replay` says whether your change helped. Keep what raises the scorecard, undo what lowers it. "
    "A scene number that stops rising is not fixed by tuning light and colour: the cause is usually structure "
    "(a missing or invented object, a mesh with no real material, one asset reused where the reference has "
    "many). The Harness watches for that and interrupts your turn with an independent critic's report.\n"
    "3. **Iterate on short replays** (60-120 s, or checkpoint segments) and run the full length before you "
    "claim completion.\n"
)


HOW_TO_WORK_CREATION = (
    "## How to work\n\n"
    "1. **Make the generated action trace play through the new area first.** Connect the scene at the shared "
    "landmark, wire controls and checkpoints, and replay `input.jsonl` from the round's checkpoint before "
    "polishing materials or lighting.\n"
    "2. **Then climb the scorecard.** `replay_compare` returns `scene` and `control` (including `motion_check`). "
    "Replays are exact: `since_last_replay` shows whether each edit helped. Keep what raises the scorecard, "
    "fix structural or placement gaps before tuning look, and use `look_fit` once geometry is right.\n"
    "3. **Verify on full short-clip replays** covering the generated rollout duration until geometry, motion, and look align.\n"
)


def instruction_for(contract: dict[str, Any], *, title: str, recording_id: str, duration: float,
                    non_game_types: Iterable[str] = (), analysis_dir: Path | None = None,
                    recording_dir: Path | None = None, reviewed: bool = True) -> str:
    cinematic = contract.get("source_mode") == "cinematic"
    shots = len(contract.get("shot_list") or [])
    folder = recording_id.removeprefix("imported-")
    scope = _scope_lines(contract, non_game_types)
    if contract.get("creation_delta"):
        return (f"# Implement the generated target for {title}\n\n"
                "The video proposes new content for an original browser game. Build the target's visible additions "
                "and connect them at the shared landmark. Use inferred geometry only to complete a playable space "
                "and omit the listed synthesis artifacts. Preserve the accepted world and its mechanics.\n\n"
                "Read the frozen game_design.json and EVIDENCE.md under video_agent/analysis, and replay "
                f"recordings/{folder}/ at its bound checkpoint. Use compare sheets to choose refinements.\n\n"
                + _space_lines(contract, analysis_dir=analysis_dir, recording_dir=recording_dir, reviewed=False)
                + "\n" + HOW_TO_WORK_CREATION)
    if not cinematic:
        return (f"# Recreate \"{title}\" as a playable browser game\n\n"
                "Build a browser game (three.js) that a viewer would mistake for this recording. Start exactly in "
                "the first frame's state with no title screen, menu or click/key gate.\n\n"
                + (scope.replace("- **Only", "**Only") + "\n" if scope else "")
                + "## Read first\n\n"
                "1. `video_agent/analysis/GAMEPLAY.md`, `game_design.json` (the requirements that are graded) "
                "and `EVIDENCE.md`.\n"
                f"2. `recordings/{folder}/`: the reference `recording.mp4`, the exact inputs `input.jsonl` and, for "
                "a NitroGen clip, `nitrogen/CONTROLS.md` (which key each gamepad input became).\n"
                "3. `wiki/` when present (articles in `wiki/pages/`, saved maps in `wiki/images/`).\n\n"
                + _space_lines(contract) + "\n"
                + HOW_TO_WORK)
    return (f"# Recreate \"{title}\" as a playable browser game\n\n"
            f"The reference is an edited cinematic source ({duration:.0f} s, {shots} shots), not a play session, "
            "so there is no input trace to follow. Build one three.js game with two modes.\n\n"
            "## 1. Trailer mode (scored)\n\n"
            "- With no input, starting at t = 0 with no title screen, menu or click/key gate, the game plays the "
            "source's game shots **shot by shot in real time**: the same cut times (within 0.1 s), shot order, "
            "framing, camera motion, subjects and actions, environments, lighting and colour grade.\n"
            + scope +
            "- It is deterministic: the same frames every run.\n"
            f"- `recordings/{folder}/input.jsonl` is empty on purpose. The evaluator replays it, so nothing is "
            "pressed, and compares your frames with `recording.mp4` at the same timestamps.\n"
            "- `?checkpoint=shot-NN` starts trailer mode at that shot (fast segmented replays); `clip-start` is "
            "the first shot. Set `window.__gameBeats` entries as each shot starts.\n"
            "- Everything is rendered in real time from models, materials, lights and cameras. Never put the "
            "source footage, frames or crops of it on screen (no `<video>`, no frame textures, no screenshots as "
            "billboards). That would not be a recreation, and reviewers treat it as a failure.\n\n"
            "## 2. Play mode (not scored against the source)\n\n"
            "- The first key press or click hands control to the player inside the world of the current shot, "
            "following `interaction_design` in `game_design.json`. On foot it is third person: WASD to move, "
            "mouse or IJKL to look, Space to jump. Get in and out of vehicles the shots show with F.\n"
            "- Make the spaces the shots show walkable, consistent and fun to move through; Esc returns to "
            "trailer mode.\n\n"
            "## Read first\n\n"
            "1. `video_agent/analysis/game_design.json`: `shot_list`, `observable_requirements` (what is graded), "
            "`asset_manifest`, `interaction_design`. Then `GAMEPLAY.md` and `EVIDENCE.md`.\n"
            f"2. `recordings/{folder}/recording.mp4`: the source itself.\n"
            "3. `wiki/` when present, for names and places (saved maps are under `wiki/images/`).\n\n"
            "## Priorities\n\n"
            "1. **Cut timing and shot order.** These are cheap to get exactly right.\n"
            "2. **Space: places and cameras.** Build each place to its measured size and place each shot's camera "
            "from its rig; cameras are scripted, so framing and motion can match.\n"
            "3. **Look.** Lighting, grade (use `grade_match`), environments and set dressing.\n"
            "4. **Models.** Use the pre-generated Tripo assets and reuse recurring characters and vehicles across "
            "shots.\n"
            "5. **Play mode.** It works and feels good, but it is never traded against trailer fidelity.\n\n"
            + _space_lines(contract) + "\n"
            "## Verify every round\n\n"
            "Replay with `replay_compare`, segmented by shot checkpoints, and check `beat_timeline` for the cut "
            "times. Read the report's `scorecard` first: fix its `weakest` number, replay, and keep the change "
            "only if `since_last_replay` shows it helped (replays are exact, so the numbers move only with your "
            "edits).\n")


TRAILER_FOLDER = "trailer"


def _brief(task) -> str:
    from bench_builder.program_bench import public_design_prompt_text

    return (public_design_prompt_text(task) or task.instruction or "").strip()


def _copy_analysis(package: Path, files: Path, contract: dict[str, Any], original_look: str | None) -> None:
    """Put what the Video Agent wrote and measured, and the saved Wiki, into a draft's files: a build
    only receives what is in its draft."""
    analysis = package / "video_agent" / "analysis"
    target = files / "video_agent" / "analysis"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for document in ANALYSIS_DOCUMENTS:
        if (analysis / document).is_file():
            shutil.copy2(analysis / document, target / document)
    if original_look:
        # The Video Agent's contract stays as analysed; only the build's copy says the look is its own.
        drafted = {**contract, "original_look": {"reason": original_look.strip()}}
        (target / "game_design.json").write_text(json.dumps(drafted, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    wiki = package / "video_agent" / "wiki"
    if (wiki / "manifest.json").is_file():
        if (files / "wiki").exists():
            shutil.rmtree(files / "wiki")
        (files / "wiki").mkdir()
        shutil.copy2(wiki / "manifest.json", files / "wiki" / "manifest.json")
        for folder in ("pages", "images"):   # articles, and the maps and diagrams saved by read_wiki_image
            if (wiki / folder).is_dir():
                shutil.copytree(wiki / folder, files / "wiki" / folder)


def _feel_lines(contract: dict[str, Any], feel: dict[str, Any] | None) -> str:
    """What the recorded hands and the source's answers to them measure (``feel_track.json``)."""
    if not feel:
        return ""
    from bench_builder import feel_track

    lines = ["\n## Feel and feedback (measured from the recording's inputs)\n",
             "`video_agent/analysis/feel_track.json` holds what the player's hands did next to what the picture "
             "did. Build to these numbers; every review measures your build the same way.\n"]
    lines += [f"- {line}" for line in feel_track.describe(feel).split("\n") if line]
    if (feel.get("response") or {}).get("pairs"):
        lines.append("- Those input responses are the game's feel. Every replay measures your picture with the same "
                     "inputs and returns `response_check`: match each speed, direction and delay, at every amount "
                     "of push, not only at full.")
    if (feel.get("look") or {}).get("reliable", True) and feel.get("look"):
        lines.append("- Give the look stick this response curve (it is not linear: a light push turns slowly). "
                     "`controls_check` reports your full-push turn rate beside the source's.")
    if any(entry.get("responds") for entry in (feel.get("feedback") or {}).values()):
        lines.append("- A button the source answers needs a visible answer in your build at the moment of the "
                     "press, in every replay: `replay_compare` returns `feedback_check`, which averages the "
                     "picture after each button's presses on both videos and lists the buttons your build leaves "
                     "unanswered. Find what each one does in the frames right after its presses "
                     "(`input.jsonl` has the times).")
    disputed = feel_track.disputed_routes(contract, feel)
    for place, text in disputed.items():
        lines.append(f"- The contract's route in `{place}` contradicts the inputs: {text}. Follow the inputs: the "
                     "replay plays them, and that route is not held against you.")
    return "\n".join(lines) + "\n"


def prepare_gameplay_task(package: Path, recording_id: str, *, non_game_types: Iterable[str] = (),
                          original_look: str | None = None) -> Any:
    """Give a gameplay video task's default draft the contract, the measurements, the Wiki and the
    instruction, with ``recording_id`` (a session with an input trace, already in the package) selected.

    Without this a build of a gameplay source starts from the recording alone: the contract the Video
    Agent wrote never reaches it, and the build is graded against a one-line fallback."""
    from bench_builder.development_inputs import draft_root, ensure_default, save
    from bench_builder.program_bench import load_task

    package = Path(package).resolve()
    analysis = package / "video_agent" / "analysis"
    if not (analysis / "game_design.json").is_file():
        raise VideoBuildTaskError("the video project has no Video Agent contract yet (run the Video Agent first)")
    contract = json.loads((analysis / "game_design.json").read_text(encoding="utf-8"))
    if contract.get("source_mode") == "cinematic":
        raise VideoBuildTaskError("the Video Agent marked this source cinematic: prepare it as a trailer instead")
    folder = recording_id.removeprefix("imported-")
    if not (package / "recordings" / folder).is_dir():
        raise VideoBuildTaskError(f"recording {folder} is not in the video project")
    task = load_task(package)
    brief = _brief(task)
    ensure_default(task)
    files = draft_root(task) / "files"
    from bench_builder import feel_track

    camera = contract.get("player_camera") if isinstance(contract.get("player_camera"), dict) else {}
    hfov = camera.get("hfov_deg") if isinstance(camera.get("hfov_deg"), (int, float)) else 80.0
    feel_track.save_feel_track(package, analysis, float(hfov))
    _copy_analysis(package, files, contract, original_look)
    clip = package / "reference_video" / "clip.mp4"
    duration = float(_clip_info(clip)["duration"]) if clip.is_file() else 0.0
    instruction = instruction_for(
        contract, title=str(task.name or task.task_id), recording_id=recording_id,
        duration=duration, non_game_types=non_game_types,
        analysis_dir=analysis, recording_dir=package / "recordings" / folder,
        reviewed=not bool(contract.get("creation_delta")),
    )
    instruction += _feel_lines(contract, feel_track.load_feel_track(analysis))
    if brief and brief not in instruction and not contract.get("creation_delta"):
        instruction += "\n## Brief\n\n" + brief + "\n"
    save(task, "default", instruction, [recording_id], "session")
    return load_task(package)


def prepare_cinematic_task(package: Path, *, non_game_types: Iterable[str] = (),
                           original_look: str | None = None) -> Any:
    """Give video task ``package`` an empty-input session and a complete default draft.

    ``original_look`` (the reason, e.g. "the brief asks for an invented crew and city") marks the build's
    look as deliberately its own: the draft contract records it, so reviewers grade space, camera, action
    and timing against the source and the look only for finish (see ``independent_review.source_context``).

    Refreshing (after a new Video Agent pass) rewrites the session, checkpoints and draft files;
    edits to other draft files are kept. Raises for a source that is not cinematic: gameplay
    footage is graded by replaying its recorded input, so it needs that recording instead.
    """
    from bench_builder.development_inputs import draft_root, ensure_default, save
    from bench_builder.program_bench import load_task

    package = Path(package).resolve()
    analysis = package / "video_agent" / "analysis"
    clip = package / "reference_video" / "clip.mp4"
    if not (analysis / "game_design.json").is_file():
        raise VideoBuildTaskError("the video project has no Video Agent contract yet (run the Video Agent first)")
    if not clip.is_file():
        raise VideoBuildTaskError("the video project has no selected clip")
    contract = json.loads((analysis / "game_design.json").read_text(encoding="utf-8"))
    if contract.get("source_mode") != "cinematic":
        raise VideoBuildTaskError(
            "the Video Agent did not mark this source cinematic, so it is graded by replaying recorded input: "
            "add a recording with its input trace (a recipe nitrogen section) instead of an empty-input session")
    task = load_task(package)
    source_file = package / "reference_video" / "video-source.json"
    source = json.loads(source_file.read_text(encoding="utf-8")) if source_file.is_file() else {}
    title = str(task.name or source.get("name") or (source.get("resolved") or {}).get("title") or task.task_id)
    url = str((source.get("input") or {}).get("url") or "")

    session = package / "recordings" / TRAILER_FOLDER
    if session.exists():
        shutil.rmtree(session)
    session.parent.mkdir(exist_ok=True)
    write_silent_session(clip, session, title=title, url=url)
    recording_id = f"imported-{TRAILER_FOLDER}"
    checkpoints = checkpoints_for(contract, recording_id)
    (package / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2) + "\n", encoding="utf-8")

    brief = _brief(task)
    ensure_default(task)
    files = draft_root(task) / "files"
    _copy_analysis(package, files, contract, original_look)
    (files / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2) + "\n", encoding="utf-8")
    instruction = instruction_for(contract, title=title, recording_id=recording_id,
                                  duration=float(_clip_info(clip)["duration"]), non_game_types=non_game_types)
    if original_look:
        instruction += ("\n## Original look\n\nThis build has its own look: " + original_look.strip() + ". "
                        "Reviewers grade place, layout, camera, framing, the position, size and motion of things, "
                        "timing and action against the source, and do not mark you down for characters, vehicles, "
                        "buildings or signage that look different, as long as your own design fills the same role, "
                        "place and size.\n")
    if brief:
        instruction += ("\n## Brief\n\nThe task's brief follows. Where it and the sections above disagree about "
                        "look, identity (names, characters, logos, liveries, HUD design) or what play mode is, the "
                        "brief wins; trailer mode's cut times, shot order, framing and camera motion still follow "
                        "the source.\n\n" + brief + "\n")
    save(task, "default", instruction, [recording_id], "session")
    return load_task(package)
