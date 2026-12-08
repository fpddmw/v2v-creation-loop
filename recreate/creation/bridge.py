"""Expose round-bound native tools to an agent whose sandbox cannot launch Chromium."""

from contextlib import contextmanager
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
from threading import Thread
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from recreate import tools

ALLOWED = {
    "get_video_metadata", "sample_frames", "measure_view", "measure_camera_motion",
    "replay_compare", "replay_result", "look_fit", "grade_match", "controls_check",
}


def _compact(value):
    """Strip repetitive prose blocks like ``how_to_read`` from bridge tool responses."""
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items() if k != "how_to_read"}
    if isinstance(value, list):
        return [_compact(item) for item in value]
    return value


@contextmanager
def serve_tools(name, directory):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            header = self.headers.get("Authorization", "")
            if self.path != "/tool" or not compare_digest(header, f"Bearer {token}"):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 131072:
                    raise ValueError("Invalid tool request size")
                request = json.loads(self.rfile.read(length))
                tool = request.get("tool")
                args = request.get("args", {})
                if request.get("name") != name or not isinstance(args, dict):
                    raise ValueError("Only native tools bound to this creation round are available")
                if not tool:
                    result = {key: value for key, value in tools.catalogue(name).items()
                              if key.rsplit(".", 1)[-1] in ALLOWED}
                elif tool.rsplit(".", 1)[-1] in ALLOWED:
                    result = _compact(tools.call(name, tool, args))
                else:
                    raise ValueError(f"Tool {tool} is outside the creation toolset")
            except (Exception, SystemExit) as exc:
                result = {"error": str(exc)}
            payload = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        path = directory / f"creation-tool-bridge-{secrets.token_hex(6)}.json"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as config:
            json.dump({"url": f"http://127.0.0.1:{server.server_port}/tool", "token": token}, config)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield path
        finally:
            path.unlink(missing_ok=True)
            server.shutdown()
            thread.join()


def write_tool_wrapper(directory: Path, name: str, bridge_config: Path) -> Path:
    """Write a short executable wrapper script in ``directory`` for invoking round tools."""
    import shlex
    import sys

    wrapper = Path(directory) / "tool"
    root = Path(__file__).resolve().parents[2]
    command = " ".join([
        f"PYTHONPATH={shlex.quote(str(root))}",
        "PYTHONDONTWRITEBYTECODE=1",
        f"RECREATE_CREATION_TOOL_BRIDGE={shlex.quote(str(bridge_config))}",
        shlex.quote(sys.executable),
        "-m", "recreate", "tool", shlex.quote(name), '"$@"',
    ])
    wrapper.write_text(f"#!/usr/bin/env sh\nexec env {command}\n", encoding="utf-8")
    wrapper.chmod(0o700)
    return wrapper


def call_bridge(config, name, tool, args):
    connection = json.loads(Path(config).read_text(encoding="utf-8"))
    url = connection["url"]
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path != "/tool":
        raise ValueError("Creation tools require an authenticated loopback bridge")
    request = Request(url, data=json.dumps({"name": name, "tool": tool, "args": args}).encode(),
                      headers={"Authorization": f"Bearer {connection['token']}", "Content-Type": "application/json"})
    with urlopen(request, timeout=1200) as response:
        return json.load(response)
