"""Browser hosting, network guard, deterministic clock, snapshot isolation, and GameGym session runner."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Thread
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

from v2v.internal.ffmpeg import ffmpeg_exe
from v2v.internal.gl_backend import gl_backend_args

DIAGNOSTICS_SCHEMA = "v2v.browser.diagnostics.v1"
REPLAY_CLOCK_ENV = "V2V_REPLAY_CLOCK"
LEGACY_REPLAY_CLOCK_ENV = "GBB_REPLAY_CLOCK"
REPLAY_CLOCK_HZ = 30
LOADING_LIMIT_SECONDS = 30
LOADING_SETTLE_SECONDS = 2.0
_MAX_DIAGNOSTICS = 500
_IMPORT_MAP_TAG = re.compile(r"<script\b[^>]*\btype\s*=\s*['\"]importmap['\"]", re.I)
_HEAD_END = re.compile(r"</head\s*>", re.I)


def require_backend(module: str = "gamegym") -> Any:
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name not in {"gamegym", "evaluation"} and not str(exc.name).startswith(("gamegym.", "evaluation.")):
            raise
        raise ValueError("GameGym backend is unavailable. Run `uv sync` to install gamegym.") from exc


def replay_clock_hz(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(REPLAY_CLOCK_ENV)
    if raw is None:
        raw = env.get(LEGACY_REPLAY_CLOCK_ENV, "")
    value = str(raw).strip().casefold()
    if value in {"off", "wall", "0", "false", "no"}:
        return 0
    try:
        return max(10, min(240, int(value))) if value else REPLAY_CLOCK_HZ
    except ValueError:
        return REPLAY_CLOCK_HZ


def launch_url(url: str, checkpoint: Mapping[str, Any] | str | None) -> str:
    if not checkpoint:
        return url
    cid = checkpoint["id"] if isinstance(checkpoint, Mapping) else str(checkpoint)
    if not cid:
        return url
    return url + ("&" if "?" in url else "?") + urlencode({"checkpoint": cid})


def direct_webgame_index(root: Path) -> bytes:
    index = root / "index.html"
    original = index.read_bytes()
    if not (root / "node_modules" / "three" / "build" / "three.module.js").is_file():
        return original
    try:
        html = original.decode("utf-8")
    except UnicodeDecodeError:
        return original
    if _IMPORT_MAP_TAG.search(html):
        return original
    imports = {"three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/"}
    tag = '<script type="importmap">' + json.dumps({"imports": imports}, sort_keys=True, separators=(",", ":")) + "</script>"
    match = _HEAD_END.search(html)
    html = (tag + html) if match is None else (html[: match.start()] + tag + html[match.start() :])
    return html.encode("utf-8")


def copy_game_snapshot(source_dir: Path, snapshot_dir: Path) -> Path:
    """Copy a self-contained web game snapshot excluding verification outputs, VCS, and node_modules."""
    src_root = Path(source_dir).resolve()
    dst_root = Path(snapshot_dir)
    ignored = shutil.ignore_patterns(".git", ".godot", "node_modules", ".DS_Store", "__pycache__", "*.pyc")

    def _ignore(directory: str, names: list[str]) -> set[str]:
        excluded = set(ignored(directory, names))
        if Path(directory).resolve() == src_root:
            excluded.add("verification")
        return excluded

    shutil.copytree(src_root, dst_root, symlinks=False, ignore=_ignore)
    return dst_root


def new_isolated_context(browser: Any, **kwargs: Any) -> Any:
    kwargs["service_workers"] = "block"
    return browser.new_context(**kwargs)


def _diagnostic_url(raw_url: str) -> str:
    try:
        parsed = urlsplit(raw_url)
        if parsed.scheme == "data":
            return "data:<redacted>"
        hostname = parsed.hostname or ""
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        return urlunsplit((parsed.scheme, f"{hostname}{port}", parsed.path, "", ""))
    except (TypeError, ValueError):
        return "<malformed-url>"


def _append_diagnostic(diagnostics: list[dict[str, Any]], **entry: Any) -> None:
    if len(diagnostics) < _MAX_DIAGNOSTICS:
        diagnostics.append({key: value for key, value in entry.items() if value not in (None, "")})


def _origin_parts(origin: str) -> tuple[str, str, int]:
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or parsed.hostname != "127.0.0.1" or parsed.port is None:
        raise ValueError("Network guard requires an explicit 127.0.0.1 HTTP(S) origin with port")
    return parsed.scheme, parsed.hostname, parsed.port


def _request_is_allowed(raw_url: str, *, origin: str) -> bool:
    try:
        origin_scheme, origin_host, origin_port = _origin_parts(origin)
        if raw_url in {"about:blank", "about:srcdoc"} or raw_url.startswith("data:"):
            return True
        if raw_url.startswith("blob:"):
            return _request_is_allowed(raw_url.removeprefix("blob:"), origin=origin)
        parsed = urlsplit(raw_url)
        return (
            parsed.scheme == origin_scheme
            and parsed.hostname == origin_host
            and parsed.port == origin_port
            and parsed.username is None
            and parsed.password is None
        )
    except (TypeError, ValueError):
        return False


def _websocket_is_allowed(raw_url: str, *, origin: str) -> bool:
    try:
        origin_scheme, origin_host, origin_port = _origin_parts(origin)
        parsed = urlsplit(raw_url)
        return (
            parsed.scheme == ("ws" if origin_scheme == "http" else "wss")
            and parsed.hostname == origin_host
            and parsed.port == origin_port
            and parsed.username is None
            and parsed.password is None
        )
    except (TypeError, ValueError):
        return False


def install_network_guard(context: Any, *, origin: str, diagnostics: list[dict[str, Any]]) -> None:
    _origin_parts(origin)

    def guard(route: Any) -> None:
        request_url = str(route.request.url)
        if _request_is_allowed(request_url, origin=origin):
            route.continue_()
            return
        _append_diagnostic(diagnostics, kind="request_blocked", url=_diagnostic_url(request_url), reason="outside_loopback_origin")
        route.abort("blockedbyclient")

    def ws_guard(websocket: Any) -> None:
        ws_url = str(websocket.url)
        if _websocket_is_allowed(ws_url, origin=origin):
            websocket.connect_to_server()
            return
        _append_diagnostic(diagnostics, kind="websocket_blocked", url=_diagnostic_url(ws_url), reason="outside_loopback_origin")
        websocket.close(code=1008, reason="outside_loopback_origin")

    context.route("**/*", guard)
    context.route_web_socket("**/*", ws_guard)


def install_page_diagnostics(page: Any, diagnostics: list[dict[str, Any]]) -> None:
    if getattr(page, "_v2v_diagnostics_installed", False):
        return
    setattr(page, "_v2v_diagnostics_installed", True)

    def on_console(message: Any) -> None:
        if str(message.type).lower() != "error":
            return
        loc = message.location if isinstance(message.location, Mapping) else {}
        loc_url = _diagnostic_url(str(loc.get("url") or "")) if loc.get("url") else ""
        blocked = bool(
            loc_url
            and "ERR_BLOCKED_BY_CLIENT" in str(message.text)
            and any(item.get("kind") == "request_blocked" and item.get("url") == loc_url for item in diagnostics)
        )
        _append_diagnostic(
            diagnostics,
            kind="network_guard_console" if blocked else "console_error",
            message=str(message.text),
            url=loc_url or None,
            reason="blocked_third_party_resource" if blocked else None,
            line=loc.get("lineNumber"),
            column=loc.get("columnNumber"),
        )

    page.on("console", on_console)
    page.on("pageerror", lambda err: _append_diagnostic(diagnostics, kind="page_error", message=str(err)))


def install_context_diagnostics(context: Any, diagnostics: list[dict[str, Any]]) -> None:
    context.on(
        "requestfailed",
        lambda req: _append_diagnostic(
            diagnostics, kind="request_failed", url=_diagnostic_url(str(req.url)), failure=str(req.failure or "unknown")
        ),
    )
    context.on("page", lambda page: install_page_diagnostics(page, diagnostics))


def write_diagnostics(path: Path, *, status: str, mode: str, url: str, diagnostics: Sequence[Mapping[str, Any]]) -> None:
    payload = {
        "schema": DIAGNOSTICS_SCHEMA,
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "source": {"url": url},
        "count": len(diagnostics),
        "truncated": len(diagnostics) >= _MAX_DIAGNOSTICS,
        "entries": [dict(item) for item in diagnostics],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def install_deterministic_random(context: Any, seed: int | None) -> None:
    if seed is None:
        return
    context.add_init_script(
        script=(
            "(() => { let state = "
            + str(seed)
            + " >>> 0; Math.random = () => { state += 0x6D2B79F5; "
            "let value = state; value = Math.imul(value ^ (value >>> 15), value | 1); "
            "value ^= value + Math.imul(value ^ (value >>> 7), value | 61); "
            "return ((value ^ (value >>> 14)) >>> 0) / 4294967296; }; })();"
        )
    )


def verify_project_dir(path: Path) -> Path:
    project = Path(path).resolve()
    if not project.is_dir() or not (project / "index.html").is_file():
        raise ValueError(f"WebGame project must contain index.html: {project}")
    return project


@contextmanager
def serve_static(project: Path) -> Iterator[str]:
    project_dir = verify_project_dir(project)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(project_dir), **kwargs)

        def _serve_index(self, *, head_only: bool = False) -> None:
            payload = direct_webgame_index(project_dir)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if not head_only:
                self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            if urlsplit(self.path).path in {"/", "/index.html"}:
                self._serve_index()
                return
            super().do_GET()

        def do_HEAD(self) -> None:  # noqa: N802
            if urlsplit(self.path).path in {"/", "/index.html"}:
                self._serve_index(head_only=True)
                return
            super().do_HEAD()

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/index.html"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def launch_chromium(playwright: Any, *, headless: bool = True, display: str | None = None, kiosk: bool = False) -> Any:
    if display is not None and not re.fullmatch(r":[0-9]{1,4}", display):
        raise ValueError("Playwright X display must use :N format")
    if headless and (display is not None or kiosk):
        raise ValueError("headless Chromium cannot use an X display or kiosk mode")
    kwargs: dict[str, Any] = {"headless": headless, "args": list(gl_backend_args())}
    if display is not None:
        kwargs["env"] = {**os.environ, "DISPLAY": display}
    if kiosk:
        kwargs["args"] = [*kwargs["args"], "--kiosk", "--window-position=0,0", "--window-size=1280,720"]
    return playwright.chromium.launch(**kwargs)


def wait_until_loaded(page: Any, *, limit: float = LOADING_LIMIT_SECONDS, settle: float = LOADING_SETTLE_SECONDS) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=round(limit * 1000))
    except Exception:  # noqa: BLE001
        pass
    page.wait_for_timeout(round(settle * 1000))


def run_replay_session(args: Any) -> Path:
    """Execute one GameGym headless replay session with fixed-step clock & scene probe recording."""
    load_browser_session = require_backend().load_browser_session
    BrowserArtifacts = require_backend("gamegym.browser").BrowserArtifacts
    BrowserRunOptions = require_backend("gamegym.browser").BrowserRunOptions
    replay_browser_url = require_backend("gamegym.browser").replay_browser_url

    project = verify_project_dir(args.project)
    root = (getattr(args, "video", None) or args.screenshot).parent.resolve()
    root.mkdir(parents=True, exist_ok=True)
    artifacts = BrowserArtifacts(
        root,
        root / "recording.webm",
        root / "input.jsonl",
        root / "session_metadata.json",
        root / "frame_timestamps.jsonl",
        root / "browser.log",
    )
    for path in (artifacts.input, artifacts.frame_timestamps, artifacts.browser_log):
        path.touch(exist_ok=True)

    diagnostics: list[dict[str, Any]] = []
    diagnostics_path = getattr(args, "diagnostics", None) or root / "recording.diagnostics.json"
    determinism: dict[str, Any] = {}
    if getattr(args, "random_seed", None) is not None:
        determinism = {"math_random_seed": args.random_seed, "policy_version": "builder-random-v1"}
    probe_path = getattr(args, "probe", None)
    completed = False
    recover_screenshot = False

    with serve_static(project) as base_url:
        url = launch_url(base_url, getattr(args, "checkpoint", None))

        def configure(context: Any) -> None:
            install_network_guard(context, origin=url, diagnostics=diagnostics)
            install_context_diagnostics(context, diagnostics)
            install_deterministic_random(context, determinism.get("math_random_seed"))
            if probe_path:
                from v2v.internal.spatial_compare import PROBE_RECORDER_SCRIPT

                context.add_init_script(PROBE_RECORDER_SCRIPT)
            context.tracing.start(screenshots=False, snapshots=False, sources=False)

        def ready(page: Any) -> None:
            install_page_diagnostics(page, diagnostics)
            if getattr(args, "align_videos", False) or getattr(args, "wait_until_loaded", False):
                wait_until_loaded(page)

        def finished(page: Any) -> None:
            nonlocal recover_screenshot
            from playwright.sync_api import TimeoutError as ScreenshotTimeout

            if probe_path:
                from v2v.internal.spatial_compare import write_probe_log

                write_probe_log(page, probe_path)
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            try:
                page.screenshot(path=str(args.screenshot))
            except ScreenshotTimeout:
                if args.headless:
                    raise
                recover_screenshot = True
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            page.context.tracing.stop(path=str(args.trace))

        session_dir = Path(args.trajectory)
        if not session_dir.is_dir() or not (session_dir / "session_metadata.json").is_file():
            raise ValueError(f"Replay requires a valid GameGym session directory: {session_dir}")
        metadata = load_browser_session(session_dir)[1]
        determinism.update(metadata.get("determinism") or {})
        viewport = metadata.get("viewport") or {"width": 1280, "height": 720}
        options = BrowserRunOptions(
            headed=not args.headless,
            startup_timeout=args.timeout_seconds,
            configure_context=configure,
            on_ready=ready,
            on_finished=finished,
            stop_requested=getattr(args, "cancel_requested", None),
            frame_stepped=bool(getattr(args, "align_videos", False)),
            viewport=(viewport["width"], viewport["height"]),
            logical_clock_hz=replay_clock_hz(),
            logical_clock_auto_hold=not (getattr(args, "align_videos", False) or getattr(args, "wait_until_loaded", False)),
        )
        try:
            replay_browser_url(
                url=url,
                sessions_path=root.parent,
                session_prefix=root.name,
                options=options,
                artifacts=artifacts,
                source={"kind": "v2v-isolated-candidate", "url": url, "replay_source": str(session_dir)},
                replay_source=session_dir,
                use_godot_bridge=False,
            )
            if recover_screenshot:
                subprocess.run(
                    [
                        ffmpeg_exe(),
                        "-v",
                        "error",
                        "-abort_on",
                        "empty_output",
                        "-y",
                        "-sseof",
                        "-2",
                        "-i",
                        str(root / "recording.webm"),
                        "-an",
                        "-update",
                        "1",
                        str(args.screenshot),
                    ],
                    check=True,
                    timeout=45,
                )
            completed = True
        finally:
            write_diagnostics(
                diagnostics_path,
                status="complete" if completed else "failed",
                mode="replay",
                url=url,
                diagnostics=diagnostics,
            )
            if artifacts.metadata.is_file():
                meta = json.loads(artifacts.metadata.read_text(encoding="utf-8"))
                meta["determinism"] = determinism
                meta["builder_backend"] = "gamegym"
                if recover_screenshot and completed:
                    meta["screenshot_source"] = "final_recorded_frame"
                artifacts.metadata.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root
