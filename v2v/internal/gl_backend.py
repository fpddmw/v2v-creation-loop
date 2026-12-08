"""Headless Chromium WebGL backend selection and GPU probing."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

GL_BACKEND_ENV = "V2V_GL_BACKEND"
LEGACY_GL_BACKEND_ENV = "GBB_GL_BACKEND"
CHOICES = ("software", "gpu", "auto")
_ANGLE = {"Darwin": "metal", "Windows": "d3d11"}
HIGH_PERFORMANCE_GPU = "--force_high_performance_gpu"
_SOFTWARE_RENDERERS = ("swiftshader", "llvmpipe", "softpipe", "software", "basic render")
SEARCH_TIMEOUT_SECONDS = 90

_RENDERER = """() => {
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
  if (!gl) return '';
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  return String(info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
}"""


def gl_backend(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    raw = env.get(GL_BACKEND_ENV)
    if raw is None:
        raw = env.get(LEGACY_GL_BACKEND_ENV, "software")
    choice = str(raw).strip().lower()
    if choice not in CHOICES:
        raise ValueError(f"{GL_BACKEND_ENV} must be software, gpu or auto, not {choice!r}")
    return choice


def gl_backend_args(environ: Mapping[str, str] | None = None, system: str | None = None) -> list[str]:
    choice = gl_backend(environ)
    system = platform.system() if system is None else system
    if choice == "software" or (choice == "auto" and system != "Darwin"):
        return ["--enable-unsafe-swiftshader"]
    return [
        f"--use-angle={_ANGLE.get(system, 'vulkan')}",
        "--enable-gpu",
        HIGH_PERFORMANCE_GPU,
        "--enable-unsafe-swiftshader",
    ]


def is_hardware_renderer(renderer: str) -> bool:
    text = renderer.casefold()
    return bool(text.strip()) and not any(name in text for name in _SOFTWARE_RENDERERS)


def probe_renderer() -> str:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=gl_backend_args({GL_BACKEND_ENV: "gpu"}))
        try:
            return str(browser.new_page().evaluate(_RENDERER) or "")
        finally:
            browser.close()


def search_gpu(runner=None) -> dict[str, str]:
    from v2v.internal.process import run_isolated

    try:
        completed = (runner or run_isolated)(
            (sys.executable, "-m", "v2v.internal.gl_backend", "--probe"),
            SEARCH_TIMEOUT_SECONDS,
            cwd=Path(__file__).resolve().parents[2],
            check=False,
        )
        lines = (completed.stdout or "").strip().splitlines()
        renderer = str(json.loads(lines[-1]).get("renderer") or "") if completed.returncode == 0 and lines else ""
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        renderer = ""
    hardware = is_hardware_renderer(renderer)
    return {"backend": "gpu" if hardware else "software", "renderer": renderer or "no WebGL renderer answered"}


@contextmanager
def searched_gpu(enabled: bool, environ: MutableMapping[str, str] | None = None) -> Iterator[dict[str, str] | None]:
    if not enabled:
        yield None
        return
    env = os.environ if environ is None else environ
    found = search_gpu()
    previous = env.get(GL_BACKEND_ENV)
    env[GL_BACKEND_ENV] = found["backend"]
    try:
        yield found
    finally:
        if previous is None:
            env.pop(GL_BACKEND_ENV, None)
        else:
            env[GL_BACKEND_ENV] = previous


if __name__ == "__main__":
    if sys.argv[1:] != ["--probe"]:
        raise SystemExit("usage: python -m v2v.internal.gl_backend --probe")
    print(json.dumps({"renderer": probe_renderer()}))
