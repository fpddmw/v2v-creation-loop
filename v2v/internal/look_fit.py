"""Fit a build's look parameters to reference frames.

A build that draws through ``lib/render-kit/look.js`` (``createLook``) keeps everything that decides
how a frame looks in one parameter object: sun and sky, haze, exposure and grade, and each
surface's colour, roughness, dirt and wetness. This module renders the build from the camera
poses of a replay, compares the frames with the reference recording at the same moments, and
lets ``look-fit.js`` search those numbers until the frames agree. Rendering is repeatable and
takes milliseconds on a GPU, so it is a plain optimisation with no model call.

Known-answer check (the fitter given only pictures of a scene whose parameters were hidden):
difference 0.54 -> 0.07 in 62 s and 2,300 frames; sun azimuth 239 for 250, cloud cover 0.50 for
0.45, haze 0.33 for 0.40, surface colours within a few percent.

Limits: the page is fitted in the state it loads in (pass ``query`` to load a checkpoint), so
shots should be moments whose surroundings exist at load; geometry that is far off cannot be
fixed by colours and shows as a difference that stays.
"""

from __future__ import annotations

import base64
import functools
import http.server
import json
import math
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "gamedevbench.look-fit.v1"
FIT_SIZE = (160, 90)
READY_SECONDS = 90
DEFAULT_BUDGET_SECONDS = 150
LOOK_FILE = "look.json"

_PAGE_SCRIPT = """
async ({ shots, width, height, margin, sweeps, budgetMs }) => {
  const look = globalThis.__look;
  const { fitLook, loadPixels } = await import(new URL('lib/render-kit/look-fit.js', document.baseURI).href);
  const loaded = [];
  for (const shot of shots) loaded.push({ pose: shot.pose, pixels: await loadPixels(shot.url, width, height) });
  const picture = async (pose) => {
    look.capture(pose, 480, 270);
    const canvas = look._captureCanvas;
    if (canvas.convertToBlob) {
      const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
      return await new Promise((resolve) => { const r = new FileReader(); r.onload = () => resolve(r.result); r.readAsDataURL(blob); });
    }
    return canvas.toDataURL('image/jpeg', 0.9);
  };
  const before = [];
  for (const shot of loaded) before.push(await picture(shot.pose));
  const result = fitLook(look, loaded, { width, height, margin, sweeps, budgetMs });
  const after = [];
  for (const shot of loaded) after.push(await picture(shot.pose));
  return { ...result, pictures: { before, after } };
}
"""


class LookFitError(ValueError):
    """An expected failure whose message is safe to show the agent."""


def probe_pose(camera: Mapping[str, Any], aspect: float = 16 / 9) -> dict[str, Any]:
    """A scene-probe camera record as the pose ``Look.capture`` takes (three.js, YXZ order)."""
    yaw = -math.radians(float(camera.get("yaw_deg") or 0.0))
    pitch = math.radians(float(camera.get("pitch_deg") or 0.0))
    roll = math.radians(float(camera.get("roll_deg") or 0.0))
    c1, s1 = math.cos(yaw / 2), math.sin(yaw / 2)
    c2, s2 = math.cos(pitch / 2), math.sin(pitch / 2)
    c3, s3 = math.cos(roll / 2), math.sin(roll / 2)
    pose: dict[str, Any] = {
        "position": [float(v) for v in camera["position"][:3]],
        # THREE.Quaternion.setFromEuler, order 'YXZ' (x = pitch, y = yaw, z = roll)
        "quaternion": [round(c1 * s2 * c3 + s1 * c2 * s3, 6), round(s1 * c2 * c3 - c1 * s2 * s3, 6),
                       round(c1 * c2 * s3 - s1 * s2 * c3, 6), round(c1 * c2 * c3 + s1 * s2 * s3, 6)],
    }
    hfov = camera.get("hfov_deg")
    if hfov:
        pose["fov"] = round(math.degrees(2 * math.atan(math.tan(math.radians(float(hfov)) / 2) / aspect)), 3)
    return pose


def shots_from_probe(samples: Sequence[Mapping[str, Any]], times: Sequence[float], *, tolerance: float = 0.4
                     ) -> list[dict[str, Any]]:
    """The probe sample nearest each time as ``{t, pose}``; times with no sample that close are left out."""
    usable = [s for s in samples if isinstance(s.get("camera"), Mapping) and s["camera"].get("position")]
    shots = []
    for t in times:
        nearest = min(usable, key=lambda s: abs(float(s["t"]) - t), default=None)
        if nearest is not None and abs(float(nearest["t"]) - t) <= tolerance:
            shots.append({"t": round(float(t), 2), "pose": probe_pose(nearest["camera"])})
    return shots


def spread_times(samples: Sequence[Mapping[str, Any]], count: int = 8, *, end: float | None = None) -> list[float]:
    """``count`` moments spread over the probe log, away from its first and last second."""
    stamps = sorted(float(s["t"]) for s in samples if s.get("camera") and (end is None or float(s["t"]) <= end))
    if not stamps:
        return []
    first, last = stamps[0] + 1.0, stamps[-1] - 1.0
    if last <= first:
        return [stamps[len(stamps) // 2]]
    return [round(first + (last - first) * (i + 0.5) / count, 2) for i in range(count)]


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401 - silence the access log
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def _sheet(rows: list[tuple[Path, bytes, bytes]], output: Path) -> Path:
    """One row per shot: reference, build before, build after."""
    import io

    from PIL import Image

    tile = (480, 270)
    sheet = Image.new("RGB", (tile[0] * 3 + 16, (tile[1] + 8) * len(rows)), (16, 16, 16))
    for row, (reference, before, after) in enumerate(rows):
        pictures = (Image.open(reference), Image.open(io.BytesIO(before)), Image.open(io.BytesIO(after)))
        for column, picture in enumerate(pictures):
            sheet.paste(picture.convert("RGB").resize(tile), (column * (tile[0] + 8), row * (tile[1] + 8)))
    sheet.save(output, quality=88)
    return output


def fit_look(site: Path, shots: Sequence[Mapping[str, Any]], output: Path, *, query: str = "", margin: float = 0.12,
             sweeps: int = 8, budget_seconds: float = DEFAULT_BUDGET_SECONDS,
             environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Fit the look of the build served from ``site`` to ``shots`` (each ``{t, pose, reference: Path}``).

    Writes the fitted parameters to ``output/look.json`` and a reference/before/after sheet, and returns
    the report. ``site`` is a directory that serves the game at ``index.html``.
    """
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    from v2v.internal.gl_backend import gl_backend_args

    if not shots:
        raise LookFitError("no reference shot has a camera pose; replay with the scene probe installed first")
    output.mkdir(parents=True, exist_ok=True)
    payload = []
    for shot in shots:
        data = base64.b64encode(Path(shot["reference"]).read_bytes()).decode("ascii")
        payload.append({"pose": shot["pose"], "url": f"data:image/jpeg;base64,{data}"})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=gl_backend_args(environ))
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.on("pageerror", lambda error: errors.append(str(error)[:300]))
                page.goto(f"http://127.0.0.1:{server.server_port}/index.html{('?' + query) if query else ''}")
                try:
                    page.wait_for_function("() => globalThis.__look && globalThis.__look.capture", timeout=READY_SECONDS * 1000)
                except PlaywrightError:
                    raise LookFitError(
                        "the build did not create a look within "
                        f"{READY_SECONDS} s: draw through createLook() from lib/render-kit/look.js (it sets "
                        "globalThis.__look), then run this again"
                        + (f". Page errors: {'; '.join(errors[:3])}" if errors else "")) from None
                page.set_default_timeout((budget_seconds + 120) * 1000)
                result = page.evaluate(_PAGE_SCRIPT, {
                    "shots": payload, "width": FIT_SIZE[0], "height": FIT_SIZE[1], "margin": margin,
                    "sweeps": int(sweeps), "budgetMs": int(budget_seconds * 1000)})
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
    decode = lambda url: base64.b64decode(url.split(",", 1)[1])  # noqa: E731
    pictures = result.pop("pictures")
    sheet = _sheet([(Path(shot["reference"]), decode(before), decode(after))
                    for shot, before, after in zip(shots, pictures["before"], pictures["after"])], output / "sheet.jpg")
    params = result.pop("params")
    (output / LOOK_FILE).write_text(json.dumps(params, indent=1) + "\n", encoding="utf-8")
    before_shots, after_shots = result.pop("perShot")
    report = {
        "schema": SCHEMA, "before": round(result["before"], 4), "after": round(result["after"], 4),
        "frames_rendered": result["evaluations"] * len(shots), "seconds": round(result["ms"] / 1000, 1),
        "shots": [{"t": shot.get("t"), "before": round(b, 4), "after": round(a, 4)}
                  for shot, b, a in zip(shots, before_shots, after_shots)],
        "changed": result["changed"], "not_visible_in_these_shots": result["untouched"],
        "look": str(output / LOOK_FILE), "sheet": str(sheet), "page_errors": errors[:5],
    }
    (output / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report
