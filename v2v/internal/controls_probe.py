"""Does the build play when a person holds the mouse, the keyboard or a gamepad?

Builds are graded by replaying the recorded inputs, which reach the page as key presses only (a
gamepad's sticks become W/A/S/D and I/J/K/L). Nothing ever moved a mouse or pushed a stick, so a build
could score well and still be unplayable: no mouse look, an inverted axis, a strafe that walks forward, a
character that keeps sliding. This probe opens the build in the same headless browser, clicks into it and
does what a person does first, reading the camera from the page's scene probe after every step:

- the click captures the mouse (pointer lock) in a first- or third-person game;
- moving the mouse right turns right, twice as far turns about twice as much, up looks up, and the
  pitch stops before the camera flips over;
- with no input nothing moves;
- W, S, A and D move forward, back, left and right of where the camera faces; movement starts promptly,
  stops soon after the key is released, and a diagonal is not faster;
- a gamepad's left stick moves and its right stick turns, and half a push gives less than a full one.

It also reports the numbers that make up feel (degrees per mouse pixel, walking speed, start delay, stop
time, stick turn rate), so they can be tuned against the source instead of by taste.

Limits, stated plainly. Numbers (degrees, metres, delays) need the build's scene probe
(``installSceneProbe``). Without one the probe falls back to the picture: it films the same gestures and
reads from the video whether the view turned, which way, and whether it moved (``motion_track``), which
answers "does the mouse do anything" for any build but gives no sizes and reads a strafe as a turn. It tests the opening moment only, so a game that opens on a menu, a cutscene or with its
back to a wall can fail movement for that reason: it retries forward after a quarter turn, and says so.
It knows nothing about what buttons should do; rule probes cover that. 2D and fixed-camera games are
skipped. A camera that eases behind the player (third person) is measured as the camera, not the player.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "gamedevbench.controls-probe.v1"
RESULT_NAME = "controls_probe.json"
MODES_3D = ("first_person", "third_person")
LIMIT_SECONDS = 360
_SLOWEST = 4.0               # a wait in page time gives up after this many times its length on the wall clock
                             # (the replay's own cut-off for a build that renders too slowly)
_VIEWPORT = (1280, 720)

# Thresholds a player notices.
_MIN_TURN_DEG = 1.0          # a 120 px mouse move must turn at least this much
_MIN_MOVE_M = 0.25           # a key held for a second must travel at least this far
_ALIGNED = 0.7               # cosine between the travel and the direction asked for
_IDLE_TURN_DEG = 1.0
_IDLE_MOVE_M = 0.12
_START_MS = 250              # from key down to the camera moving
_STOP_SECONDS = 1.0          # from key up to standing still
_DIAGONAL = 1.25             # diagonal speed over straight speed

# A gamepad the page sees through the standard Gamepad API; the probe sets its axes and buttons.
VIRTUAL_GAMEPAD_SCRIPT = r"""
(() => {
  if (window.__gbbPad) return;
  const button = () => ({pressed: false, touched: false, value: 0});
  const pad = {id: "Virtual standard gamepad (gamedevbench)", index: 0, connected: false, mapping: "standard",
               timestamp: 0, axes: [0, 0, 0, 0], buttons: Array.from({length: 17}, button), vibrationActuator: null};
  Object.defineProperty(window, "__gbbPad", {value: pad});
  const real = navigator.getGamepads ? navigator.getGamepads.bind(navigator) : () => [];
  navigator.getGamepads = () => {
    if (!pad.connected) return real();
    pad.timestamp = performance.now();
    return [pad, null, null, null];
  };
  window.__gbbPadConnect = () => {
    if (pad.connected) return;
    pad.connected = true;
    const event = new Event("gamepadconnected");
    Object.defineProperty(event, "gamepad", {value: pad});
    window.dispatchEvent(event);
  };
})();
"""

# Headless Chromium has no window to capture the mouse in, so requestPointerLock never succeeds there.
# This stands in for it the way the replay harness does: the request is granted and remembered, and the
# probe then delivers mouse travel as mousemove events carrying movementX/Y to the locked element.
POINTER_LOCK_SCRIPT = r"""
(() => {
  if (window.__gbbPointer) return;
  const state = {element: null, requests: 0, x: 640, y: 360};
  Object.defineProperty(window, "__gbbPointer", {value: state});
  const changed = () => document.dispatchEvent(new Event("pointerlockchange"));
  Element.prototype.requestPointerLock = function () {
    state.requests++;
    state.element = this;
    Promise.resolve().then(changed);
    return Promise.resolve();
  };
  Document.prototype.exitPointerLock = function () { if (state.element) { state.element = null; changed(); } };
  Object.defineProperty(Document.prototype, "pointerLockElement", {configurable: true, get: () => state.element});
  window.__gbbMouseMove = (dx, dy) => {
    state.x += dx; state.y += dy;
    const target = state.element || document.querySelector("canvas") || document.body;
    target.dispatchEvent(new MouseEvent("mousemove", {bubbles: true, cancelable: true, view: window,
      movementX: dx, movementY: dy, clientX: state.x, clientY: state.y, screenX: state.x, screenY: state.y}));
  };
})();
"""

_POSE = """() => {
  try {
    const probe = window.__gbbSceneProbe;
    const value = typeof probe === "function" ? probe() : null;
    const camera = value && value.camera;
    if (!camera || !Array.isArray(camera.position)) return null;
    return {x: camera.position[0], y: camera.position[1], z: camera.position[2],
            yaw: camera.yaw_deg, pitch: camera.pitch_deg, roll: camera.roll_deg || 0, t: performance.now()};
  } catch (error) { return null; }
}"""


def _turn(a: float, b: float) -> float:
    """Degrees turned from heading ``a`` to ``b``, positive to the right, in -180..180."""
    return (b - a + 180.0) % 360.0 - 180.0


def _travel(a: Mapping[str, float], b: Mapping[str, float]) -> tuple[float, float, float]:
    """Metres travelled on the ground from pose a to b: (distance, forward, right) relative to a's heading."""
    dx, dz = b["x"] - a["x"], b["z"] - a["z"]
    yaw = math.radians(a["yaw"])
    forward = dx * math.sin(yaw) - dz * math.cos(yaw)
    right = dx * math.cos(yaw) + dz * math.sin(yaw)
    return math.hypot(dx, dz), forward, right


def _check(identifier: str, verdict: str, note: str, **measured: Any) -> dict[str, Any]:
    return {"id": identifier, "verdict": verdict, "note": note,
            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in measured.items() if v is not None}}


def _passed(checks: Sequence[Mapping[str, Any]]) -> int:
    """Checks that passed: one that could not be measured is neither a pass nor a fail."""
    return sum(c["verdict"] == "pass" for c in checks)


class _Driver:
    """The page, with the few gestures the probe makes."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.x, self.y = _VIEWPORT[0] / 2, _VIEWPORT[1] / 2

    def pose(self) -> dict[str, float] | None:
        return self.page.evaluate(_POSE)

    def now(self) -> float:
        """The page's own clock in milliseconds (the fixed-step clock when the probe runs on one)."""
        return float(self.page.evaluate("() => performance.now()"))

    def wait(self, seconds: float) -> None:
        """Wait ``seconds`` of the page's own time. On the fixed-step clock a slow render plays in slow
        motion: a wall-clock second of a held key was then a fraction of a game second, read as "does not
        move". A page whose clock stands still is waited on ``_SLOWEST`` times as long, no longer."""
        try:
            _wait_game(self.page, seconds, limit_ms=max(1000.0, seconds * 1000 * _SLOWEST))
        except Exception:  # noqa: BLE001 - the pose read after the wait says what happened
            pass

    def settle(self, seconds: float) -> dict[str, float] | None:
        self.wait(seconds)
        return self.pose()

    def mouse(self, dx: float, dy: float, seconds: float = 0.3) -> None:
        """Mouse travel of (dx, dy) pixels in small steps, as movementX/Y (see POINTER_LOCK_SCRIPT)."""
        steps = max(4, round(seconds * 60))
        for _ in range(steps):
            self.page.evaluate("([dx, dy]) => window.__gbbMouseMove(dx, dy)", [dx / steps, dy / steps])
            self.page.wait_for_timeout(1000 * seconds / steps)

    def hold(self, keys: Sequence[str], seconds: float) -> dict[str, Any]:
        """Hold keys for ``seconds``; returns poses before, at release and at rest, the start delay and stop time."""
        before = self.pose()
        started = time.monotonic()
        for key in keys:
            self.page.keyboard.down(key)
        start_ms = None
        began = self.now()
        while self.now() - began < seconds * 1000 and time.monotonic() - started < seconds * _SLOWEST:
            self.page.wait_for_timeout(30)
            now = self.pose()
            if start_ms is None and before and now and _travel(before, now)[0] > 0.02:
                start_ms = now["t"] - before["t"]   # the page's own time: a busy machine does not add to it
        released_pose = self.pose()
        for key in keys:
            self.page.keyboard.up(key)
        released, released_ms = time.monotonic(), self.now()
        stop_seconds, last = None, released_pose
        while self.now() - released_ms < 2000 and time.monotonic() - released < 2.0 * _SLOWEST:
            self.wait(0.1)
            now = self.pose()
            if last and now and _travel(last, now)[0] < 0.01:
                stop_seconds = ((now["t"] - released_pose["t"]) / 1000 if released_pose
                                else time.monotonic() - released) - 0.1
                break
            last = now
        return {"before": before, "released": released_pose, "rest": self.pose(), "start_ms": start_ms,
                "stop_seconds": None if stop_seconds is None else max(0.0, stop_seconds),
                "seconds": (released_pose["t"] - before["t"]) / 1000 if before and released_pose
                and released_pose["t"] > before["t"] else seconds}

    def stick(self, axes: Sequence[float], seconds: float) -> tuple[dict | None, dict | None]:
        before = self.pose()
        self.page.evaluate("axes => { window.__gbbPadConnect(); axes.forEach((v, i) => window.__gbbPad.axes[i] = v); }",
                           list(axes))
        after = self.settle(seconds)
        self.page.evaluate("() => window.__gbbPad.axes.fill(0)")
        self.wait(0.5)
        return before, after


def _look_checks(driver: _Driver, checks: list[dict], feel: dict[str, Any]) -> float | None:
    """Mouse look; returns degrees per pixel when the mouse turns the camera."""
    start = driver.pose()
    driver.mouse(120, 0)
    first = driver.settle(0.25)
    driver.mouse(240, 0)
    second = driver.settle(0.25)
    driver.mouse(-360, 0)
    back = driver.settle(0.25)
    if not (start and first and second and back):
        checks.append(_check("mouse_look", "unmeasured", "the scene probe stopped answering"))
        return None
    small, large, home = _turn(start["yaw"], first["yaw"]), _turn(first["yaw"], second["yaw"]), _turn(second["yaw"], back["yaw"])
    if abs(small) < _MIN_TURN_DEG and abs(large) < _MIN_TURN_DEG:
        checks.append(_check("mouse_look", "fail", "moving the mouse does not turn the camera: a person cannot "
                             "look around. Turn with mouse movement (movementX/Y under pointer lock), as well as "
                             "the replayed look keys", turned_deg=small))
        return None
    if small < 0 and large < 0:
        checks.append(_check("mouse_look", "fail", "moving the mouse right turns the camera left", turned_deg=small))
    else:
        checks.append(_check("mouse_look", "pass", "moving the mouse right turns right", turned_deg=small))
    per_pixel = abs(large) / 240
    feel["look_deg_per_px"] = round(per_pixel, 4)
    ratio = abs(large) / max(abs(small), 1e-6)
    checks.append(_check("mouse_look_proportional", "pass" if 1.4 <= ratio <= 2.8 else "fail",
                         "twice the mouse travel turns about twice as far" if 1.4 <= ratio <= 2.8 else
                         f"twice the mouse travel turned {ratio:.1f}x as far: the turn is not proportional to the "
                         "mouse (acceleration, a rate cap, or smoothing that lags behind)", ratio=ratio))
    returned = abs(small + large + home)
    checks.append(_check("mouse_look_returns", "pass" if returned <= max(2.0, 0.15 * abs(small + large)) else "fail",
                         "moving back the same distance faces the same way again" if returned <= max(2.0, 0.15 * abs(small + large))
                         else "moving the mouse back the same distance does not face the same way again (drift or lag)",
                         off_by_deg=returned))
    # Up and down, then far up: the camera must not flip over.
    before = driver.pose()
    driver.mouse(0, -80)
    up = driver.settle(0.25)
    driver.mouse(0, 80)
    driver.settle(0.2)
    if before and up:
        tilt = up["pitch"] - before["pitch"]
        if abs(tilt) < _MIN_TURN_DEG:
            checks.append(_check("mouse_look_vertical", "fail", "moving the mouse up or down does not tilt the camera",
                                 tilted_deg=tilt))
        else:
            checks.append(_check("mouse_look_vertical", "pass" if tilt > 0 else "fail",
                                 "moving the mouse up looks up" if tilt > 0 else "moving the mouse up looks down (inverted)",
                                 tilted_deg=tilt))
            driver.mouse(0, -2500, 0.5)
            top = driver.settle(0.25)
            driver.mouse(0, 2500 - 0, 0.5)
            driver.mouse(0, 0)
            rest = driver.settle(0.25)
            flipped = top is not None and (abs(top["pitch"]) > 90.5 or abs(top["roll"]) > 45)
            checks.append(_check("pitch_limit", "fail" if flipped else "pass",
                                 "looking far up flips the camera over" if flipped else "looking far up stops before the camera flips",
                                 top_pitch_deg=None if top is None else top["pitch"]))
            if rest and before and abs(rest["pitch"] - before["pitch"]) > 20:
                driver.mouse(0, (rest["pitch"] - before["pitch"]) / max(per_pixel, 1e-3) * (1 if tilt > 0 else -1), 0.4)
                driver.settle(0.2)
    return per_pixel if small > 0 else -per_pixel


def _move_checks(driver: _Driver, checks: list[dict], feel: dict[str, Any], per_pixel: float | None,
                 walk_speed: float | None) -> None:
    forward = None
    for attempt in range(4):
        forward = driver.hold(["w"], 1.0)
        if forward["before"] and forward["released"] and _travel(forward["before"], forward["released"])[0] >= _MIN_MOVE_M:
            break
        if not per_pixel:
            break
        driver.mouse(90 / per_pixel, 0, 0.4)   # a wall ahead? turn a quarter and try again
        driver.settle(0.2)
    if not forward or not forward["before"] or not forward["released"]:
        checks.append(_check("move_forward", "unmeasured", "the scene probe stopped answering"))
        return
    distance, along, _side = _travel(forward["before"], forward["released"])
    if distance < _MIN_MOVE_M:
        checks.append(_check("move_forward", "fail", "holding W for a second does not move the player (tried "
                             f"{attempt + 1} direction(s)): movement keys are missing, or the opening moment locks "
                             "the player", moved_m=distance))
        return
    ok = along / distance >= _ALIGNED
    checks.append(_check("move_forward", "pass" if ok else "fail",
                         "W moves the way the camera faces" if ok else
                         "W does not move the way the camera faces", moved_m=distance, forward_m=along,
                         quarter_turns_tried=attempt))
    speed = distance / forward["seconds"]
    feel["walk_speed_mps"] = round(speed, 2)
    if forward["start_ms"] is not None:
        feel["start_delay_ms"] = round(forward["start_ms"])
        checks.append(_check("move_starts", "pass" if forward["start_ms"] <= _START_MS else "fail",
                             "movement starts as soon as the key goes down" if forward["start_ms"] <= _START_MS else
                             "movement starts late after the key goes down", start_ms=forward["start_ms"]))
    stop = forward["stop_seconds"]
    feel["stop_seconds"] = None if stop is None else round(stop, 2)
    coast = _travel(forward["released"], forward["rest"])[0] if forward["rest"] else None
    feel["coast_m"] = None if coast is None else round(coast, 2)
    checks.append(_check("move_stops", "pass" if stop is not None and stop <= _STOP_SECONDS else "fail",
                         "the player stops soon after the key is released" if stop is not None and stop <= _STOP_SECONDS
                         else "the player keeps moving after the key is released", stop_seconds=stop, coast_m=coast))
    if walk_speed and not 0.6 <= speed / walk_speed <= 1.6:
        checks.append(_check("walk_speed", "fail", f"walking covers {speed:.1f} m/s; the source walks about "
                             f"{walk_speed:g} m/s", speed_mps=speed, source_mps=walk_speed))
    wanted = {"s": ("move_back", "S moves back", lambda f, r: -f), "a": ("strafe_left", "A moves left", lambda f, r: -r),
              "d": ("strafe_right", "D moves right", lambda f, r: r)}
    for key, (identifier, words, component) in wanted.items():
        result = driver.hold([key], 0.7)
        if not result["before"] or not result["released"]:
            continue
        moved, along, side = _travel(result["before"], result["released"])
        if moved < _MIN_MOVE_M * 0.7:
            checks.append(_check(identifier, "fail", f"holding {key.upper()} does not move the player", moved_m=moved))
        else:
            ok = component(along, side) / moved >= _ALIGNED
            checks.append(_check(identifier, "pass" if ok else "fail", words if ok else
                                 f"{key.upper()} moves the wrong way relative to the camera", moved_m=moved,
                                 forward_m=along, right_m=side))
    diagonal = driver.hold(["w", "d"], 0.7)
    straight = driver.hold(["w"], 0.7)
    if diagonal["before"] and diagonal["released"] and straight["before"] and straight["released"]:
        a, b = _travel(diagonal["before"], diagonal["released"])[0], _travel(straight["before"], straight["released"])[0]
        if b >= _MIN_MOVE_M * 0.7:
            checks.append(_check("diagonal_speed", "pass" if a / b <= _DIAGONAL else "fail",
                                 "a diagonal is no faster than straight ahead" if a / b <= _DIAGONAL else
                                 "moving diagonally is faster than moving straight (the two axes are added "
                                 "without normalising)", ratio=a / b))


def _gamepad_checks(driver: _Driver, checks: list[dict], feel: dict[str, Any]) -> None:
    before, after = driver.stick([0, -1, 0, 0], 1.0)   # left stick forward
    if before and after:
        moved, along, _ = _travel(before, after)
        ok = moved >= _MIN_MOVE_M and along / max(moved, 1e-6) >= _ALIGNED
        checks.append(_check("gamepad_move", "pass" if ok else "fail",
                             "the left stick moves the player" if ok else
                             "pushing a gamepad's left stick forward does not move the player: read "
                             "navigator.getGamepads() each frame", moved_m=moved))
    before, full = driver.stick([0, 0, 1, 0], 0.8)     # right stick right
    before_half, half = driver.stick([0, 0, 0.5, 0], 0.8)
    if before and full and before_half and half:
        turn, slow = _turn(before["yaw"], full["yaw"]), _turn(before_half["yaw"], half["yaw"])
        if turn < _MIN_TURN_DEG:
            checks.append(_check("gamepad_look", "fail", "pushing a gamepad's right stick does not turn the camera"
                                 if abs(turn) < _MIN_TURN_DEG else "the right stick turns the wrong way", turned_deg=turn))
        else:
            feel["stick_turn_deg_per_s"] = round(turn / max((full["t"] - before["t"]) / 1000, 0.1), 1)
            checks.append(_check("gamepad_look", "pass", "the right stick turns the camera", turned_deg=turn))
            analog = 0.15 <= slow / turn <= 0.8
            checks.append(_check("gamepad_analog", "pass" if analog else "fail",
                                 "half a push turns slower than a full one" if analog else
                                 "half a push of the stick turns as fast as a full one (or not at all): the stick is "
                                 "read as a button, so the source's slow pans cannot be reproduced", half_over_full=slow / turn))


# Frame rate -----------------------------------------------------------------------------------

FRAME_RATE_ENV = "GBB_FRAME_RATE_CHECK"   # "off" skips the comparison
FRAME_RATES = (30, 120)     # steps a second: the replay's rate and a fast screen's
_RATE_RATIO = 1.25          # the same gesture may differ by this much between the two rates


def _wait_game(page: Any, seconds: float, limit_ms: float = 60_000) -> None:
    """Wait ``seconds`` of the page's own (fixed-step) time, at most ``limit_ms`` on the wall clock."""
    page.wait_for_function("until => performance.now() >= until",
                           arg=page.evaluate("() => performance.now()") + seconds * 1000, timeout=limit_ms)


def rate_sample(page: Any) -> dict[str, float] | None:
    """Walking speed, mouse turn and stick turn rate of a loaded page, in the page's own time."""
    driver = _Driver(page)
    deadline = time.monotonic() + 25
    while driver.pose() is None and time.monotonic() < deadline:
        page.wait_for_timeout(500)
    if driver.pose() is None:
        return None
    page.mouse.move(driver.x, driver.y)
    page.mouse.click(driver.x, driver.y)
    _wait_game(page, 0.6)
    sample: dict[str, float] = {}
    before = driver.pose()
    for _ in range(12):
        page.evaluate("() => window.__gbbMouseMove(10, 0)")
    _wait_game(page, 0.5)
    after = driver.pose()
    if before and after:
        sample["mouse_turn_deg"] = abs(_turn(before["yaw"], after["yaw"]))
    before = driver.pose()
    page.keyboard.down("w")
    _wait_game(page, 1.0)
    after = driver.pose()
    page.keyboard.up("w")
    _wait_game(page, 0.6)
    if before and after and after["t"] > before["t"]:
        sample["walk_mps"] = _travel(before, after)[0] / ((after["t"] - before["t"]) / 1000)
    before = driver.pose()
    page.evaluate("() => { window.__gbbPadConnect(); window.__gbbPad.axes[2] = 1; }")
    _wait_game(page, 0.8)
    after = driver.pose()
    page.evaluate("() => window.__gbbPad.axes.fill(0)")
    if before and after and after["t"] > before["t"]:
        sample["stick_turn_deg_per_s"] = abs(_turn(before["yaw"], after["yaw"])) / ((after["t"] - before["t"]) / 1000)
    return sample


def frame_rate_checks(samples: Mapping[int, Mapping[str, float] | None]) -> list[dict[str, Any]]:
    """Does the build move the same at every frame rate? ``samples`` maps steps per second to ``rate_sample``.

    The replay steps the game at one rate and a player's screen at another. A build that adds a constant per
    frame (or scales the mouse by the frame time) passes every replay and then runs at another speed in a
    player's hands; this is the one measurement that sees it."""
    rates = sorted(rate for rate, sample in samples.items() if sample)
    if len(rates) < 2:
        return []
    low, high = rates[0], rates[-1]
    gestures = (("walk_mps", "frame_rate_walk", "walking speed", "m/s", 0.25,
                 "multiply movement by the elapsed time, or step the simulation at a fixed rate"),
                ("mouse_turn_deg", "frame_rate_mouse", "the turn from the same mouse movement", "deg", 1.0,
                 "turn by the mouse's pixels alone, never scaled by the frame time"),
                ("stick_turn_deg_per_s", "frame_rate_stick", "the look stick's turn rate", "deg/s", 2.0,
                 "multiply the stick's turn by the elapsed time"))
    checks = []
    for key, identifier, name, unit, floor, fix in gestures:
        a, b = samples[low].get(key), samples[high].get(key)
        if a is None or b is None or max(a, b) < floor:
            continue
        ratio = max(a, b) / max(min(a, b), 1e-9)
        same = ratio <= _RATE_RATIO
        checks.append(_check(identifier, "pass" if same else "fail",
                             f"{name} is the same at {low} and {high} frames a second" if same else
                             f"{name} depends on the frame rate: {a:.3g} {unit} at {low} frames a second, {b:.3g} at "
                             f"{high} ({fix}). The replay runs at {low}; a player's screen runs at 60 to 144",
                             **{f"at_{low}": a, f"at_{high}": b, "ratio": ratio}))
    return checks


PROBE_CLOCK_HZ = 60         # the hands-on probe runs at a common screen's rate


def _clock_script(rate: int) -> str | None:
    """The replay harness's fixed-step clock at ``rate`` steps a second; None when replays use the wall clock."""
    try:
        from v2v.internal.browser import require_backend
        from v2v.internal.browser import replay_clock_hz

        if not replay_clock_hz():
            return None
        return require_backend("gamegym.browser").logical_clock_script(rate, auto_hold=False)
    except Exception:  # noqa: BLE001 - without the replay harness there is no clock
        return None


def _frame_rates(browser: Any, url: str) -> list[dict[str, Any]]:
    """Load the build once per rate on the fixed-step clock and compare; never raises."""
    if _clock_script(FRAME_RATES[0]) is None:
        return []
    samples: dict[int, dict[str, float] | None] = {}
    for rate in FRAME_RATES:
        context = browser.new_context(viewport={"width": _VIEWPORT[0], "height": _VIEWPORT[1]},
                                      device_scale_factor=1, service_workers="block")
        try:
            context.add_init_script(_clock_script(rate))
            context.add_init_script(VIRTUAL_GAMEPAD_SCRIPT)
            context.add_init_script(POINTER_LOCK_SCRIPT)
            page = context.new_page()
            page.goto(url, wait_until="load", timeout=30_000)
            samples[rate] = rate_sample(page)
        except Exception:  # noqa: BLE001 - one rate that will not load leaves the comparison out
            samples[rate] = None
        finally:
            context.close()
    return frame_rate_checks(samples)


# Picture fallback ---------------------------------------------------------------------------

_PICTURE_TURN = 0.04      # frame-widths per second of pan that counts as the view turning
_PICTURE_MOVE = 0.02      # typical block speed (frame-widths per second) that counts as the view moving
_GESTURE_SECONDS = 0.9


def _film(driver: _Driver, clock: Any) -> list[dict[str, Any]]:
    """Make each gesture for a moment with a pause between, and note when (seconds on ``clock``)."""
    page = driver.page

    def keys(names: Sequence[str]) -> Any:
        def act() -> None:
            for name in names:
                page.keyboard.down(name)
            page.wait_for_timeout(_GESTURE_SECONDS * 1000)
            for name in names:
                page.keyboard.up(name)
        return act

    def stick(axes: Sequence[float]) -> Any:
        def act() -> None:
            page.evaluate("axes => { window.__gbbPadConnect(); axes.forEach((v, i) => window.__gbbPad.axes[i] = v); }",
                          list(axes))
            page.wait_for_timeout(_GESTURE_SECONDS * 1000)
            page.evaluate("() => window.__gbbPad.axes.fill(0)")
        return act

    gestures = [
        ("idle", lambda: page.wait_for_timeout(_GESTURE_SECONDS * 1000)),
        ("mouse_right", lambda: driver.mouse(360, 0, _GESTURE_SECONDS)),
        ("mouse_left", lambda: driver.mouse(-360, 0, _GESTURE_SECONDS)),
        ("mouse_up", lambda: driver.mouse(0, -150, _GESTURE_SECONDS)),
        ("mouse_down", lambda: driver.mouse(0, 150, _GESTURE_SECONDS)),
        ("w", keys(["w"])), ("s", keys(["s"])), ("a", keys(["a"])), ("d", keys(["d"])),
        ("pad_forward", stick([0, -1, 0, 0])), ("pad_right", stick([0, 0, 1, 0])), ("pad_right_half", stick([0, 0, 0.5, 0])),
    ]
    windows = []
    for name, act in gestures:
        page.wait_for_timeout(450)
        start = clock()
        act()
        windows.append({"id": name, "start": start, "end": clock()})
    return windows


def picture_checks(track: Mapping[str, Any], windows: Sequence[Mapping[str, Any]], *, captured: bool,
                   include_gamepad: bool = False) -> dict[str, Any]:
    """Judge the filmed gestures from the video's motion track (see ``motion_track.measure_motion``)."""
    rows = track.get("rows") or []

    def mean(name: str, key: str) -> float | None:
        window = next((w for w in windows if w["id"] == name), None)
        if window is None:
            return None
        values = [abs(row[key]) if key == "energy" else row[key] for row in rows
                  if window["start"] + 0.15 <= row["t"] <= window["end"] + 0.1 and not row.get("cut")]
        return sum(values) / len(values) if values else None

    checks = [_check("mouse_capture", "pass" if captured else "fail",
                     "a click captures the mouse" if captured else
                     "a click on the game does not capture the mouse (canvas.requestPointerLock() on click): "
                     "the cursor leaves the window when a person looks around")]
    idle_pan, idle_energy = mean("idle", "pan"), mean("idle", "energy") or 0.0
    if idle_pan is not None:
        checks.append(_check("idle", "pass" if abs(idle_pan) < _PICTURE_TURN else "fail",
                             "with no input the view does not turn" if abs(idle_pan) < _PICTURE_TURN else
                             "the view turns with no input", pan=idle_pan))
    right, left = mean("mouse_right", "pan"), mean("mouse_left", "pan")
    if right is not None and left is not None:
        if abs(right) < _PICTURE_TURN and abs(left) < _PICTURE_TURN:
            checks.append(_check("mouse_look", "fail", "moving the mouse does not turn the view: a person cannot look "
                                 "around. Turn with mouse movement (movementX/Y under pointer lock), as well as the "
                                 "replayed look keys", pan_right=right, pan_left=left))
        elif right < 0 and left > 0:
            checks.append(_check("mouse_look", "fail", "moving the mouse right turns the view left", pan_right=right, pan_left=left))
        else:
            checks.append(_check("mouse_look", "pass", "moving the mouse turns the view the same way", pan_right=right, pan_left=left))
    up, down = mean("mouse_up", "tilt"), mean("mouse_down", "tilt")
    if up is not None and down is not None:
        if abs(up) < _PICTURE_TURN / 2 and abs(down) < _PICTURE_TURN / 2:
            checks.append(_check("mouse_look_vertical", "fail", "moving the mouse up or down does not tilt the view",
                                 tilt_up=up, tilt_down=down))
        else:
            checks.append(_check("mouse_look_vertical", "pass" if up > down else "fail",
                                 "moving the mouse up looks up" if up > down else "moving the mouse up looks down (inverted)",
                                 tilt_up=up, tilt_down=down))
    moving = max(_PICTURE_MOVE, 2.5 * idle_energy)
    move_rows = (("w", "move_forward", "W"), ("s", "move_back", "S"), ("a", "strafe_left", "A"), ("d", "strafe_right", "D"))
    if include_gamepad:
        move_rows = (*move_rows, ("pad_forward", "gamepad_move", "a gamepad's left stick"))
    for name, identifier, words in move_rows:
        energy, grow = mean(name, "energy"), mean(name, "expand")
        if energy is None:
            continue
        moved = energy >= moving or abs(grow or 0.0) >= 0.05
        note = f"{words} moves the view" if moved else f"holding {words} does not move the view"
        if moved and name == "w" and (grow or 0.0) < -0.05:
            moved, note = False, "W moves backward"
        if not moved and name == "pad_forward":
            note = "pushing a gamepad's left stick forward does not move the view: read navigator.getGamepads() each frame"
        checks.append(_check(identifier, "pass" if moved else "fail", note, energy=energy, expand=grow))
    if include_gamepad:
        full, half = mean("pad_right", "pan"), mean("pad_right_half", "pan")
        if full is not None:
            if full < _PICTURE_TURN:
                checks.append(_check("gamepad_look", "fail", "pushing a gamepad's right stick does not turn the view"
                                     if abs(full) < _PICTURE_TURN else "the right stick turns the wrong way", pan=full))
            else:
                checks.append(_check("gamepad_look", "pass", "the right stick turns the view", pan=full))
                if half is not None:
                    analog = 0.15 <= half / full <= 0.8
                    checks.append(_check("gamepad_analog", "pass" if analog else "fail",
                                         "half a push turns slower than a full one" if analog else
                                         "half a push of the stick turns as fast as a full one (or not at all): the stick "
                                         "is read as a button, so the source's slow pans cannot be reproduced",
                                         half_over_full=half / full))
    failed = [c for c in checks if c["verdict"] == "fail"]
    return {"schema": SCHEMA, "status": "measured", "method": "picture", "passed": _passed(checks),
            "failed": len(failed), "checks": checks, "feel": {},
            "note": "read from the filmed picture because the page publishes no scene probe: directions only, no sizes"}


def probe_page(page: Any, *, mode: str = "first_person", walk_speed_mps: float | None = None,
               clock: Any = None, include_gamepad: bool = False) -> dict[str, Any]:
    """Run the checks on a loaded page that has ``VIRTUAL_GAMEPAD_SCRIPT`` and ``POINTER_LOCK_SCRIPT`` installed."""
    checks: list[dict] = []
    feel: dict[str, Any] = {}
    driver = _Driver(page)
    deadline = time.monotonic() + 25
    while driver.pose() is None and time.monotonic() < deadline:
        page.wait_for_timeout(500)
    page.mouse.move(driver.x, driver.y)
    page.mouse.click(driver.x, driver.y)
    page.wait_for_timeout(600)
    locked = bool(page.evaluate("() => document.pointerLockElement !== null || window.__gbbPointer.requests > 0"))
    if driver.pose() is None:
        if clock is not None:   # no scene probe: film the gestures and read the picture afterwards
            return {"schema": SCHEMA, "status": "filmed", "mode": mode, "captured": locked, "windows": _film(driver, clock)}
        return {"schema": SCHEMA, "status": "unmeasured", "mode": mode, "checks": [], "feel": {},
                "reason": "the page publishes no scene probe (installSceneProbe), so its camera cannot be read"}
    checks.append(_check("mouse_capture", "pass" if locked else "fail",
                         "a click captures the mouse" if locked else
                         "a click on the game does not capture the mouse (canvas.requestPointerLock() on click): "
                         "the cursor leaves the window when a person looks around"))
    idle_before, idle_after = driver.pose(), driver.settle(1.0)
    if idle_before and idle_after:
        turned, moved = abs(_turn(idle_before["yaw"], idle_after["yaw"])), _travel(idle_before, idle_after)[0]
        still = turned <= _IDLE_TURN_DEG and moved <= _IDLE_MOVE_M
        checks.append(_check("idle", "pass" if still else "fail", "with no input the camera stays put" if still else
                             "the camera moves or turns with no input", turned_deg=turned, moved_m=moved))
    per_pixel = _look_checks(driver, checks, feel)
    _move_checks(driver, checks, feel, abs(per_pixel) if per_pixel else None, walk_speed_mps)
    if include_gamepad:
        _gamepad_checks(driver, checks, feel)
    failed = [c for c in checks if c["verdict"] == "fail"]
    return {"schema": SCHEMA, "status": "measured", "method": "scene_probe", "mode": mode,
            "passed": _passed(checks), "failed": len(failed), "checks": checks, "feel": feel}


def _serve(directory: Path) -> tuple[subprocess.Popen, int]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                               "-d", str(directory)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    return server, port


def _worker(job_path: Path) -> int:
    from playwright.sync_api import sync_playwright

    from v2v.internal.gl_backend import gl_backend_args

    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    server, port = _serve(Path(job["candidate"]))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=[
                "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows", "--enable-webgl", "--ignore-gpu-blocklist",
                *gl_backend_args()])
            context = browser.new_context(viewport={"width": _VIEWPORT[0], "height": _VIEWPORT[1]},
                                          device_scale_factor=1, service_workers="block",
                                          record_video_dir=str(out / "video"),
                                          record_video_size={"width": 640, "height": 360})
            clock = _clock_script(PROBE_CLOCK_HZ)
            if clock:   # game time, so the numbers do not depend on how busy the machine is
                context.add_init_script(clock)
            context.add_init_script(VIRTUAL_GAMEPAD_SCRIPT)
            context.add_init_script(POINTER_LOCK_SCRIPT)
            filming = time.monotonic()
            page = context.new_page()
            query = f"?checkpoint={job['checkpoint']}" if job.get("checkpoint") else ""
            page.goto(f"http://127.0.0.1:{port}/index.html{query}", wait_until="load", timeout=30_000)
            result = probe_page(page, mode=job.get("mode") or "first_person", walk_speed_mps=job.get("walk_speed_mps"),
                                clock=lambda: time.monotonic() - filming,
                                include_gamepad=bool(job.get("include_gamepad", False)))
            try:
                page.screenshot(path=str(out / "controls-last.png"))
            except Exception:  # noqa: BLE001
                pass
            video = page.video
            context.close()
            if result.get("status") == "measured" and os.environ.get(FRAME_RATE_ENV, "on").casefold() != "off":
                rates = _frame_rates(browser, f"http://127.0.0.1:{port}/index.html{query}")
                result["checks"] += rates
                failed = [c for c in result["checks"] if c["verdict"] == "fail"]
                result.update(passed=_passed(result["checks"]), failed=len(failed))
            browser.close()
            if result.get("status") == "filmed":
                from v2v.internal import motion_track

                track = motion_track.measure_motion(Path(video.path()), fps=10.0, masks=())
                result = {**picture_checks(track, result["windows"], captured=bool(result.get("captured")),
                                           include_gamepad=bool(job.get("include_gamepad", False))),
                          "mode": result.get("mode")}
    except Exception as exc:  # noqa: BLE001 - the probe reports, it does not raise
        result = {"schema": SCHEMA, "status": "error", "checks": [], "feel": {},
                  "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    finally:
        server.terminate()
    (out / RESULT_NAME).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


def camera_mode(contract: Mapping[str, Any] | None) -> tuple[str | None, float | None]:
    """(mode, walking speed) of the contract's player camera; mode None when the probe does not apply."""
    camera = (contract or {}).get("player_camera")
    if not isinstance(camera, Mapping) or camera.get("mode") not in MODES_3D:
        return None, None
    speed = camera.get("walk_speed_mps")
    return str(camera["mode"]), float(speed) if isinstance(speed, (int, float)) and speed > 0 else None


def run_controls_probe(candidate_dir: Path, out_dir: Path, *, mode: str = "first_person",
                       walk_speed_mps: float | None = None, checkpoint: str | None = None,
                       include_gamepad: bool = False) -> dict[str, Any]:
    """Probe the build in ``candidate_dir`` in an isolated browser process; the result is also saved in
    ``out_dir/controls_probe.json``. Never raises: a browser that will not start is an ``error`` result."""
    from v2v.internal.process import heavy_job, run_isolated

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gbb-controls-probe-") as scratch:
        job = Path(scratch) / "job.json"
        job.write_text(json.dumps({"candidate": str(Path(candidate_dir).resolve()), "out": str(out_dir.resolve()),
                                   "mode": mode, "walk_speed_mps": walk_speed_mps, "checkpoint": checkpoint,
                                   "include_gamepad": bool(include_gamepad)}),
                       encoding="utf-8")
        try:
            with heavy_job(f"controls_probe {Path(candidate_dir).name}"):
                run_isolated([sys.executable, "-m", "v2v.internal.controls_probe", "--worker", str(job)],
                             LIMIT_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return {"schema": SCHEMA, "status": "error", "checks": [], "feel": {},
                    "reason": "the browser did not finish and was stopped"}
    try:
        return json.loads((out_dir / RESULT_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema": SCHEMA, "status": "error", "checks": [], "feel": {}, "reason": "the probe left no result"}


def controls_feedback(result: Mapping[str, Any] | None) -> list[str]:
    """Lines for the builder: what a person at the mouse and keyboard would run into."""
    if not result or result.get("status") != "measured":
        if result and result.get("status") == "unmeasured":
            return ["", "### Playing it by hand (mouse, keyboard, gamepad)", "", f"- Not measured: {result.get('reason')}."]
        if result and result.get("status") == "error" and result.get("reason"):
            return ["", "### Playing it by hand (mouse, keyboard, gamepad)", "",
                    f"- The scripted player could not finish: {result['reason']}. Until it can, hands-on controls "
                    "count as 0 in the play score."]
        return []
    failed = [c for c in result.get("checks") or [] if c.get("verdict") == "fail"]
    feel = {k: v for k, v in (result.get("feel") or {}).items() if v is not None}
    look = result.get("look_against_source") or {}
    if not failed and look.get("within", True):
        return []
    lines = ["", "### Playing it by hand (mouse, keyboard, gamepad)", "",
             f"A scripted player clicked into the build and tried the mouse, W/A/S/D and a gamepad: "
             f"{result.get('passed', 0)} checks passed, {len(failed)} failed. The replay only presses keys, so these "
             "never show in its frames; a person meets them in the first ten seconds."]
    lines += [f"- {c['note']}." for c in failed]
    if look and not look["within"]:
        curve = ", ".join(f"{a:g}-{b:g}: {rate:g}" for a, b, rate in look["source_curve"])
        lines.append(f"- A full push of the look stick turns the build at {look['build_deg_per_s']:g} deg/s; the "
                     f"source turns at about {look['source_deg_per_s']:g} (up to {look['source_upper_deg_per_s']:g}) "
                     f"near full push. Match the source's response (deg/s by deflection: {curve}).")
    if feel:
        lines.append("- Measured feel: " + ", ".join(f"{k} {v}" for k, v in feel.items()) + ".")
    return lines


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--worker"]:
        return _worker(Path(argv[1]))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="first_person", choices=MODES_3D)
    parser.add_argument("--walk-speed", type=float)
    parser.add_argument("--checkpoint")
    args = parser.parse_args(argv)
    result = run_controls_probe(args.candidate, args.out, mode=args.mode, walk_speed_mps=args.walk_speed,
                                checkpoint=args.checkpoint)
    print(f"{result.get('status')}: {result.get('passed', 0)} passed, {result.get('failed', 0)} failed"
          + (f" ({result.get('reason')})" if result.get("reason") else ""))
    for check in result.get("checks") or []:
        print(f"  {check['verdict']:10s} {check['id']:24s} {check['note']}")
    if result.get("feel"):
        print("  feel:", json.dumps(result["feel"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
