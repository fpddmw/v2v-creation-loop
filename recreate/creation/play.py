"""Play the actual game, verify continuity, and capture the next observation."""

from __future__ import annotations

from math import dist, isfinite
from urllib.parse import urlsplit

from bench_builder.webgame_playwright import _launch_chromium, _new_isolated_context, _serve

from .models import read_json, run_logged, sha256, write_json

CONTROL_KEYS = {"KeyW", "KeyA", "KeyS", "KeyD"}


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _pose(page):
    value = page.evaluate("window.creation.getPose()")
    if not isinstance(value, dict):
        raise ValueError("getPose() must return an object")
    position = value.get("position")
    if not isinstance(position, list) or len(position) != 3 or not all(map(_finite, position)):
        raise ValueError("getPose() must return a finite 3D position")
    if not all(_finite(value.get(key)) for key in ("yaw", "pitch")):
        raise ValueError("getPose() must return finite yaw and pitch")
    return {key: value[key] for key in ("position", "yaw", "pitch")}


def _route(commands):
    if not isinstance(commands, list) or not 1 <= len(commands) <= 24:
        raise ValueError("Playtest route must contain 1–24 commands")
    for command in commands:
        if not isinstance(command, dict) or set(command) != {"keys", "frames", "yaw", "pitch"}:
            raise ValueError("Commands must contain keys, frames, yaw and pitch")
        keys = command["keys"]
        if not isinstance(keys, list) or not all(isinstance(key, str) and key in CONTROL_KEYS for key in keys):
            raise ValueError("Invalid WASD keys in playtest command")
        if type(command["frames"]) is not int or not 1 <= command["frames"] <= 240:
            raise ValueError("Each command must have 1–240 simulation frames")
        if not all(_finite(command[key]) and abs(command[key]) <= 6.3 for key in ("yaw", "pitch")):
            raise ValueError("Look delta must be a finite angle of at most one revolution")
    if sum(command["frames"] for command in commands) > 900:
        raise ValueError("A route may take at most 15 seconds")
    return commands


def _play_route(page, commands, capture):
    for command in commands:
        keys = list(dict.fromkeys(command["keys"]))
        for key in keys:
            page.keyboard.down(key)
        remaining = command["frames"]
        yaw, pitch = command["yaw"], command["pitch"]
        try:
            while remaining:
                frames = min(5, remaining)
                page.evaluate("(input) => window.creation.advance(input)", {
                    "frames": frames, "yaw": yaw, "pitch": pitch,
                })
                capture()
                remaining -= frames
                yaw, pitch = 0, 0
        finally:
            for key in keys:
                page.keyboard.up(key)
    return _pose(page)


def _implemented_features(game, features, target_features):
    if not isinstance(features, list) or len(features) != len(target_features):
        raise ValueError("List an implementation for each feature in the current target")
    expected = {feature["id"] for feature in target_features}
    for feature in features:
        expected.remove(feature["id"])
        source = (game / feature["source"]).resolve()
        if not source.is_relative_to(game) or not source.is_file() or not feature["description"].strip():
            raise ValueError(f"Missing implementation evidence for {feature['id']}")
        if source.relative_to(game).parts[0] in {"vendor", ".git", "playtest.json"}:
            raise ValueError(f"Expected game code or asset for {feature['id']}")
    return features


def play_and_verify(game, round_dir, previous_routes, target_features, attempt=0):
    from imageio_ffmpeg import get_ffmpeg_exe
    from playwright.sync_api import sync_playwright

    game = game.resolve()
    if not (game / "index.html").is_file():
        raise ValueError("The Coding Agent did not create index.html")
    if any(path.is_symlink() for path in game.rglob("*") if ".git" not in path.parts):
        raise ValueError("Playable files must be local regular files, not symbolic links")
    plan = read_json(game / "playtest.json")
    outbound, return_path = _route(plan["outbound"]), _route(plan["return_path"])
    implemented = _implemented_features(game, plan["implemented_features"], target_features)
    next_step = plan["next_exploration"]
    if next_step.get("direction") not in {"forward", "left", "right"} or not next_step.get("goal"):
        raise ValueError("Missing next exploration direction or goal")

    frames_dir = round_dir / f"replay_frames_{attempt}"
    frames_dir.mkdir()
    size = {"width": 640, "height": 352}
    next_anchor = round_dir / "next_anchor.png"
    errors = []
    with _serve(game) as url, sync_playwright() as playwright:
        browser = _launch_chromium(playwright, headless=True, display=None, kiosk=False)
        context = _new_isolated_context(browser, viewport=size, device_scale_factor=1)
        try:
            origin = urlsplit(url).netloc
            context.route("**/*", lambda route: route.continue_()
                          if urlsplit(route.request.url).netloc == origin else route.abort())
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"{url}?capture=1", wait_until="load", timeout=30000)
            page.wait_for_function(
                "typeof window.creation?.advance === 'function' && typeof window.creation?.getPose === 'function'",
                timeout=10000,
            )
            canvas = page.locator("canvas:visible").first
            canvas.wait_for(timeout=10000)
            number = 0

            def capture():
                nonlocal number
                number += 1
                page.screenshot(path=frames_dir / f"{number:05d}.png", timeout=10000)

            capture()
            for old in previous_routes:
                position = _play_route(page, old["outbound"], capture)["position"]
                if dist(position, old["frontier"]["position"]) > 0.6:
                    raise ValueError("A previously accepted route no longer reaches its frontier")
            start = _pose(page)
            before = page.screenshot(timeout=10000)
            frontier = _play_route(page, outbound, capture)
            if dist(start["position"], frontier["position"]) < 1:
                raise ValueError("The new outbound route moved less than one world unit")
            after = page.screenshot(path=next_anchor, timeout=10000)
            if before == after:
                raise ValueError("The game did not change the rendered view during movement")
            returned = _play_route(page, return_path, capture)
            if dist(start["position"], returned["position"]) > 1:
                raise ValueError("The return path did not reach the previous boundary")
            if errors:
                raise ValueError("Browser runtime errors: " + "; ".join(errors[:5]))
        finally:
            context.close()
            browser.close()

    replay = round_dir / "replay.mp4"
    run_logged([
        get_ffmpeg_exe(), "-nostdin", "-y", "-loglevel", "error", "-framerate", "12",
        "-i", str(frames_dir / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(replay),
    ], round_dir / "replay.log", timeout=120)
    feedback = {
        "passed": True, "outbound": outbound, "return_path": return_path, "starting_pose": start,
        "frontier": frontier, "returned_pose": returned, "next_exploration": next_step,
        "observation": next_anchor.name, "observation_sha256": sha256(next_anchor), "replay": replay.name,
        "implemented_features": implemented,
    }
    write_json(round_dir / "validation.json", feedback)
    return feedback
