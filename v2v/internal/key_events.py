"""DOM keyboard/mouse event fields and camera-motion trace compiler."""

from __future__ import annotations

import re
from typing import Any, Mapping

KEYS = ("KeyW", "KeyS", "KeyA", "KeyD")
MOUSE_DEG_PER_PX = 0.1
FALLBACK_DEG_PER_MODEL_UNIT = 18.0
TAP_SECONDS = 0.1
MIN_CONFIDENCE = 0.3
_BUTTON_MASK = {0: 1, 1: 4, 2: 2}

_NAMED_KEYS = {
    " ": ("Space", 32),
    "Enter": ("Enter", 13),
    "Escape": ("Escape", 27),
    "Tab": ("Tab", 9),
    "Backspace": ("Backspace", 8),
    "Shift": ("ShiftLeft", 16),
    "Control": ("ControlLeft", 17),
    "Alt": ("AltLeft", 18),
    "ArrowLeft": ("ArrowLeft", 37),
    "ArrowUp": ("ArrowUp", 38),
    "ArrowRight": ("ArrowRight", 39),
    "ArrowDown": ("ArrowDown", 40),
}
_CODE_KEYS = {code: key for key, (code, _) in _NAMED_KEYS.items()}
_CHARACTER_CODE = re.compile(r"(?:Key([A-Z])|Digit(\d))$")


def key_fields(event: Mapping[str, Any]) -> dict[str, Any]:
    key, code = event.get("key"), event.get("code")
    if not key:
        match = _CHARACTER_CODE.match(str(code))
        key = (match.group(1).lower() if match.group(1) else match.group(2)) if match else _CODE_KEYS.get(code, code)
    if not code:
        if len(key) == 1 and key.isascii() and key.isalnum():
            code = ("Digit" if key.isdigit() else "Key") + key.upper()
        else:
            code = _NAMED_KEYS.get(key, (key, 0))[0]
    single = len(key) == 1
    keycode = ord(key.upper()) if single and key.isascii() and key.isalnum() else _NAMED_KEYS.get(key, (code, 0))[1]
    return {
        "key": key,
        "code": code,
        "keycode": keycode,
        "unicode": ord(key) if single else 0,
        "repeat": False,
        "shift": False,
        "alt": False,
        "ctrl": False,
        "meta": False,
    }


def key_event(kind: str, code: str) -> dict[str, Any]:
    return {"event": kind, **key_fields({"code": code})}


def _mouse_button(kind: str, button: int, held: int, size: tuple[int, int]) -> dict[str, Any]:
    width, height = size
    return {
        "event": kind,
        "button": button,
        "buttons": held,
        "button_mask": held,
        "pointer_locked": True,
        "canvas_x": width / 2,
        "canvas_y": height / 2,
        "normalized_x": 0.5,
        "normalized_y": 0.5,
        "client_x": width // 2,
        "client_y": height // 2,
    }


def inferred_mouse_trace(
    timeline: Mapping[str, Any],
    motion: Mapping[str, Any] | None,
    hfov_deg: float,
    size: tuple[int, int] = (1920, 1080),
) -> list[dict[str, Any]]:
    """Compile an `input_timeline` + motion rows into GameGym events."""
    controls = timeline["controls"]
    per_px = float(timeline["mouse_deg_per_px"])
    timed: list[tuple[float, int, dict[str, Any]]] = []
    presses: list[tuple[float, float, str]] = []
    for item in timeline.get("actions") or []:
        binding = str(controls[item["action"]])
        start = float(item["t"])
        presses.append((start, start + max(TAP_SECONDS, float(item.get("hold") or 0)), binding))
    edges = sorted(
        [(start, 1, binding) for start, _, binding in presses] + [(end, 0, binding) for _, end, binding in presses],
        key=lambda edge: (edge[0], edge[1]),
    )
    held_keys: dict[str, int] = {}
    held_buttons: dict[int, int] = {}
    for at, down, binding in edges:
        if binding.startswith("Mouse"):
            button = int(binding[5:])
            count = held_buttons.get(button, 0)
            if down:
                held_buttons[button] = count + 1
                if count:
                    continue
            else:
                held_buttons[button] = max(0, count - 1)
                if held_buttons[button]:
                    continue
            mask = sum(_BUTTON_MASK[b] for b, n in held_buttons.items() if n)
            timed.append((at, 1, _mouse_button("mouse_press" if down else "mouse_release", button, mask, size)))
        else:
            count = held_keys.get(binding, 0)
            if down:
                held_keys[binding] = count + 1
                if count:
                    continue
            else:
                held_keys[binding] = max(0, count - 1)
                if held_keys[binding]:
                    continue
            timed.append((at, 1, key_event("key_press" if down else "key_release", binding)))
    intervals = sorted(
        (float(item["start"]), float(item["end"]), item.get("camera")) for item in timeline.get("control") or []
    )
    looking = [(start, end) for start, end, camera in intervals if camera == "mouse"]
    if looking or any(binding.startswith("Mouse") for _, _, binding in presses):
        first = min([start for start, _ in looking] + [start for start, _, _ in presses])
        timed.append((first, 0, {"event": "pointer_lock", "locked": True}))
    if motion and looking:
        fps = float(motion.get("fps") or 6.0)
        carry_x = carry_y = 0.0
        for row in motion.get("rows") or []:
            t = float(row.get("t") or 0)
            if not any(start <= t < end for start, end in looking) or row.get("cut") or float(row.get("confidence") or 0) < MIN_CONFIDENCE:
                continue
            carry_x += float(row.get("pan") or 0) * hfov_deg / fps / per_px
            carry_y -= float(row.get("tilt") or 0) * hfov_deg / fps / per_px
            dx, dy = round(carry_x), round(carry_y)
            if dx or dy:
                carry_x -= dx
                carry_y -= dy
                timed.append((t, 2, {"event": "mouse_move", "dx": float(dx), "dy": float(dy), "pointer_locked": True}))
    timed.sort(key=lambda item: (item[0], item[1]))
    events = [{"time_ns": round(at * 1_000_000_000), "seq": seq, **event} for seq, (at, _, event) in enumerate(timed)]
    held = 0
    for event in events:
        if event["event"] in ("mouse_press", "mouse_release"):
            held = event["buttons"]
        elif event["event"] == "mouse_move":
            event["buttons"] = event["button_mask"] = held
    return events
