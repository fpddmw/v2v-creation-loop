"""Validate with native replay tools and capture the next exploration frontier."""

from __future__ import annotations

import base64
from math import ceil, dist, isfinite
from urllib.parse import urlsplit

from bench_builder.checkpoints import launch_url
from bench_builder.controls_probe import POINTER_LOCK_SCRIPT
from bench_builder.webgame_playwright import _launch_chromium, _new_isolated_context, _serve

from .contracts import native_tool
from .models import read_json, run_logged, sha256, write_json

CONTROL_KEYS = {"KeyW", "KeyA", "KeyS", "KeyD"}


def _camera(page):
    probe = page.evaluate("window.__gbbSceneProbe?.()")
    camera = (probe or {}).get("camera") or {}
    position = camera.get("position") or []
    if len(position) != 3 or not all(isinstance(value, (int, float)) and isfinite(value) for value in position):
        raise ValueError("Use native installSceneProbe() to report the real player camera")
    return camera


def _navigate(page, url, checkpoint=None):
    page.goto(launch_url(url, checkpoint), wait_until="load", timeout=30000)
    page.wait_for_function("!!window.__gbbSceneProbe?.()?.camera", timeout=10000)
    page.locator("canvas:visible").first.wait_for(timeout=10000)
    return _camera(page)


def _walk(page, leg, *, max_steps: int = 20):
    if not isinstance(leg, list) or not 1 <= len(leg) <= max_steps:
        raise ValueError(f"Each seam leg needs one to {max_steps} input commands")
    for action in leg:
        keys = action["keys"]
        milliseconds = action["ms"]
        dx, dy = action["dx"], action["dy"]
        if not isinstance(keys, list) or not set(keys) <= CONTROL_KEYS:
            raise ValueError("Invalid WASD route key")
        if type(milliseconds) is not int or not 20 <= milliseconds <= 2500:
            raise ValueError("Seam commands must specify 20–2500 ms")
        if not all(type(value) is int and abs(value) <= 2000 for value in (dx, dy)):
            raise ValueError("Seam look deltas must be bounded pixel counts")
        for key in dict.fromkeys(keys):
            page.keyboard.down(key)
        try:
            if dx or dy:
                page.evaluate("([dx, dy]) => window.__gbbMouseMove(dx, dy)", [dx, dy])
            page.wait_for_timeout(milliseconds)
        finally:
            for key in dict.fromkeys(keys):
                page.keyboard.up(key)
    return _camera(page)


def verify_browser(game, round_dir, checkpoint, historical, historical_routes=()):
    from playwright.sync_api import sync_playwright

    reports = []
    errors = []
    route = read_json(game / "creation_routes.json")
    if not all(key in route for key in ("outbound", "return_path")):
        raise ValueError("creation_routes.json must describe an outbound and return path")
    continuous_walk = None
    with _serve(game) as url, sync_playwright() as playwright:
        browser = _launch_chromium(playwright, headless=True, display=None, kiosk=False)
        context = _new_isolated_context(browser, viewport={"width": 640, "height": 352}, device_scale_factor=1)
        try:
            context.add_init_script(POINTER_LOCK_SCRIPT)
            origin = urlsplit(url).netloc
            context.route("**/*", lambda route: route.continue_()
                          if urlsplit(route.request.url).netloc == origin else route.abort())
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            spawn = _navigate(page, url)
            reports.append({"checkpoint": "spawn", "camera": spawn})
            for entrance in [*historical, checkpoint]:
                actual = _navigate(page, url, entrance)
                expected = entrance.get("pose")
                if expected and (dist(actual["position"], expected["position"]) > 0.5 or abs(
                    (actual["yaw_deg"] - expected["yaw_deg"] + 180) % 360 - 180
                ) > 10):
                    raise ValueError(f"Checkpoint {entrance['id']} did not restore the accepted position and heading")
                probed = page.evaluate("window.__gbbSceneProbe()?.objects || []")
                objects = {obj.get("instance_id") or obj["type_id"] for obj in probed}
                missing = set(entrance.get("objects") or ()) - objects
                if missing:
                    raise ValueError(f"Checkpoint {entrance['id']} lost tagged landmarks: {sorted(missing)}")
                reports.append({"checkpoint": entrance["id"], "camera": actual, "objects": sorted(objects)})

            page.locator("canvas:visible").first.click()
            start = _camera(page)
            before = page.screenshot()
            frontier = _walk(page, route["outbound"])
            if dist(start["position"], frontier["position"]) < 1:
                raise ValueError("The seam route did not move at least one metre")
            anchor = round_dir / "next_anchor.png"
            after = page.screenshot(path=anchor)
            if before == after:
                raise ValueError("The rendered view did not change while traversing the seam")
            shot = page.evaluate("window.__gbbSceneProbe()")
            frontier_objects = [obj for obj in (shot or {}).get("objects", []) if obj.get("visible", True)]
            if not frontier_objects:
                raise ValueError(
                    "The outbound frontier view shows no tagged landmark (tagObject); keep at least one "
                    "visible shared landmark in frame at the seam for the next round"
                )
            overhead = page.evaluate(
                "(centre) => window.__gbbTopDown?.({centre, size_m: 30, pixels: 512})", frontier["position"],
            )
            if not overhead or not overhead.startswith("data:image/png;base64,"):
                raise ValueError("Use native installTopDownProbe() to capture the frontier overview")
            topdown = round_dir / "frontier_topdown.png"
            topdown.write_bytes(base64.b64decode(overhead.split(",", 1)[1], validate=True))
            views = [topdown.name]
            for label, dx in (("left", -180), ("right", 360)):
                page.evaluate("(dx) => window.__gbbMouseMove(dx, 0)", dx)
                page.evaluate("() => new Promise(requestAnimationFrame)")
                view = round_dir / f"frontier_{label}.png"
                page.screenshot(path=view)
                views.append(view.name)
            page.evaluate("window.__gbbMouseMove(-180, 0)")
            page.evaluate("() => new Promise(requestAnimationFrame)")
            returned = _walk(page, route["return_path"])
            if dist(start["position"], returned["position"]) > 1.4:
                raise ValueError("The return route did not reach the old side of the seam")
            if historical:
                continuous_spawn = _navigate(page, url)
                page.locator("canvas:visible").first.click()
                continuous_leg = route.get("from_spawn") or (
                    [cmd for leg in historical_routes for cmd in leg] + route["outbound"]
                )
                continuous_end = _walk(page, continuous_leg, max_steps=60)
                goal_distance = dist(continuous_spawn["position"], frontier["position"])
                end_distance = dist(continuous_end["position"], frontier["position"])
                if dist(continuous_spawn["position"], continuous_end["position"]) < 1.5 or end_distance > max(
                    3.5, 0.25 * goal_distance
                ):
                    raise ValueError(
                        "Walking continuously from normal spawn did not reach the new frontier "
                        f"(distance {end_distance:.2f} m to frontier); keep prior routes unobstructed or "
                        "supply a continuous from_spawn route in creation_routes.json"
                    )
                continuous_walk = {
                    "start": continuous_spawn,
                    "end": continuous_end,
                    "target_frontier": frontier["position"],
                    "distance_to_frontier_m": round(end_distance, 3),
                }
            if errors:
                raise ValueError("Browser runtime errors: " + "; ".join(errors[:5]))
        finally:
            context.close()
            browser.close()
    feedback = {
        "checkpoint_probes": reports, "starting_pose": start, "frontier": frontier, "returned_pose": returned,
        "outbound": route["outbound"], "frontier_objects": frontier_objects, "observation": anchor.name,
        "observation_sha256": sha256(anchor), "views": views,
    }
    if continuous_walk is not None:
        feedback["continuous_walk"] = continuous_walk
    return feedback


def verify_native(prepared, native, round_dir, historical, historical_routes=()):
    from recreate import building

    name = native["name"]
    game = prepared["candidate"]
    progress_record = building.progress(name) or {}
    if not (progress_record.get("targetSatisfied") and progress_record.get("runtimeSatisfied")):
        runtime = ", ".join(
            f"{item.get('id')}={item.get('status')}" for item in (progress_record.get("runtimeChecks") or [])
        ) or "none"
        raise ValueError(
            "Native build progress is incomplete "
            f"(passed {progress_record.get('passed', 0)}/{progress_record.get('total', 0)}, "
            f"target {progress_record.get('targetPercent', 100)}%, runtimeChecks: {runtime}); "
            "call update_progress with verified requirement IDs and passing startup, core_controls, "
            "main_flow, and terminal_transition runtime_checks"
        )
    # A standard replay must produce the actual candidate capture and side-by-side sheets.
    compare = native_tool(name, "replay_compare", seconds=max(5, min(30, ceil(native["meta"]["duration_seconds"]))),
                          every_seconds=2)
    write_json(round_dir / "replay_compare.json", compare)
    expected = native["checkpoint"]["id"]
    diagnostics = compare.get("page_errors") or {}
    errors = diagnostics.get("count", 0) if isinstance(diagnostics, dict) else len(diagnostics)
    if (compare.get("stalled") or compare.get("checkpoint") != expected or not compare.get("sheets")
            or not compare.get("candidate_video") or not compare.get("scorecard") or errors):
        raise ValueError("Native replay did not finish with the expected checkpoint, scorecard and comparison sheets")
    controls = native_tool(name, "controls_check")
    write_json(round_dir / "controls_check.json", controls)
    if not (controls.get("self_check") or {}).get("playable"):
        raise ValueError("Native controls_check found no playable controls at spawn")
    feedback = verify_browser(game, round_dir, native["checkpoint"], historical, historical_routes)
    replay = project_path(prepared["run"], compare["candidate_video"])
    if not replay.is_file():
        raise ValueError(f"The native candidate replay is missing: {replay}")
    from imageio_ffmpeg import get_ffmpeg_exe

    run_logged([get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-i", str(replay), "-an",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(round_dir / "replay.mp4")],
               round_dir / "replay_encode.log")
    feedback.update(passed=True, scorecard=compare["scorecard"], replay_compare=str(round_dir / "replay_compare.json"))
    write_json(round_dir / "validation.json", feedback)
    return feedback


def project_path(run, reported):
    from pathlib import Path
    value = Path(reported)
    if value.is_absolute():
        return value
    candidate = run / value
    return candidate if candidate.is_file() else run / "candidate" / value
