"""Do two replays of one build agree, moment for moment?

Every replay leaves the camera it drew (``probe.json``) and, where the page keeps ``window.__gameState``, the
game's state (``state.json``), both sampled on the replay's own clock. Two replays of the same files with the
same inputs have to agree exactly at every moment both sampled: the clock, the timers and ``Math.random`` are
the harness's, so a difference is the page's own (the order things loaded in, ``crypto``, a worker, the wall
clock by a road the harness does not hold). Pictures cannot say this: two encodings of one replay already
differ by half a hundredth.

With ``shift`` the second replay had the same inputs that many seconds later (``direct_build``'s delayed
replay). Then only the camera is compared, at ``t`` and ``t + shift``: a game's own clock (a patrol, a timer)
rightly runs on, a camera that the inputs move does not.

    python -m v2v.internal.replay_repeat FIRST SECOND [--shift 1 --until 24]
"""
import argparse
import json
from pathlib import Path

STATE_NAME = "state.json"
from v2v.internal.spatial_compare import PROBE_NAME

_NONE = object()


def _samples(path: Path, pick) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["samples"] if data.get("replay_started") else []
    except (OSError, ValueError, KeyError, AttributeError):
        return {}
    return {round(float(row["t"]), 3): pick(row) for row in rows if pick(row) is not None}


def first_difference(a, b, path: str = ""):
    """``(path, a, b)`` for the first place two JSON values differ, or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            found = first_difference(a.get(key, _NONE), b.get(key, _NONE), f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return (path + ".length", len(a), len(b))
        return next((found for i, pair in enumerate(zip(a, b)) if (found := first_difference(*pair, f"{path}[{i}]"))), None)
    return None if a is not _NONE and b is not _NONE and a == b else (path, *(None if v is _NONE else v for v in (a, b)))


def compare(first: Path, second: Path, shift: float = 0.0, until: float | None = None,
            *, since: float = 0.0) -> dict:
    """``identical``, ``differs`` (with how often, and the first moment and value) or ``unmeasured`` (the two
    replays share fewer than ten sampled moments)."""
    camera = lambda row: row.get("camera") and {key: row["camera"].get(key) for key in ("position", "yaw_deg", "pitch_deg")}
    logs = [("camera", PROBE_NAME, camera)] + ([] if shift else [("state", STATE_NAME, lambda row: row.get("state"))])
    moments, differing, found = 0, 0, None
    for what, name, pick in logs:
        a, b = _samples(Path(first) / name, pick), _samples(Path(second) / name, pick)
        for t in sorted(a):
            later = round(t + shift, 3)
            if t < since or later not in b or (until is not None and later > until):
                continue
            moments += 1
            where = first_difference(a[t], b[later], what)
            if where:
                differing += 1
                found = found or {"t": t, "what": where[0], "first": where[1], "second": where[2]}
    if moments < 10:
        return {"status": "unmeasured", "moments": moments}
    return {"status": "differs" if differing else "identical", "moments": moments, "differing": differing,
            **({"first_difference": found} if found else {})}


def told(result: dict | None) -> str:
    """One line for a log or a builder."""
    if not result or result["status"] == "unmeasured":
        return "not measured"
    if result["status"] == "identical":
        return f"identical at {result['moments']} moments"
    d = result["first_difference"]
    return (f"differs at {result['differing']} of {result['moments']} moments, first at {d['t']} s: "
            f"{d['what']} {json.dumps(d['first'])[:80]} against {json.dumps(d['second'])[:80]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument("--until", type=float)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second, args.shift, args.until), indent=2))
