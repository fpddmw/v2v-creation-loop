"""The pipeline's tools as commands: the calls it serves to a builder or a Video Agent, made from the command line.

    python -m recreate tool NAME                       every tool this recreation has now, with its arguments
    python -m recreate tool NAME TOOL ['{"json": "arguments"}']

The footage tools (sampling, measuring, the inventory, the Wiki when it is on) are there once the footage is
prepared; the build's tools (progress, the footage as the builder sees it, replays, probes, Tripo) once the build is.
They are the pipeline's own tool servers, started for the one call: whoever runs the command gets exactly what a
pipeline-started agent would get, and no agent is started here. A tool that answers `status: running` (a long
replay) is waited for, since its work ends with the call.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from recreate.project import ROOT, emit, load

SERVERS_FILE = "video-tools-mcp.json"       # under <run>/agent/: the build's tool servers, as the pipeline binds them
POLL = {"replay_compare": "replay_result"}  # a tool whose `status: running` answer is collected with another tool


def footage_server(name: str) -> dict[str, Any] | None:
    """The Video Agent's tool server on this recreation's package."""
    from bench_builder.program_bench import TASK_ROOT

    package = TASK_ROOT / load(name)["task_id"] / "video_agent"
    if not (package / "input-manifest.json").is_file():
        return None
    return {"name": "footage", "command": sys.executable,
            "args": [str(ROOT / "bench_builder" / "video_agent_tools.py"), "--input-dir", str(package / "input"),
                     "--overview-dir", str(package / "overview"), "--samples-dir", str(package / "samples"),
                     "--analysis-dir", str(package / "analysis")], "env": {}}


def build_servers(name: str) -> list[dict[str, Any]]:
    """The tool servers of this recreation's build, or [] before there is one."""
    run = (load(name).get("build") or {}).get("run")
    file = Path(run) / "agent" / SERVERS_FILE if run else None
    if not file or not file.is_file():
        return []
    return list(json.loads(file.read_text(encoding="utf-8")).get("mcpServers") or [])


def servers(name: str) -> list[dict[str, Any]]:
    """The build's servers once it is prepared (they hold the footage as the builder sees it), else the footage's."""
    built = build_servers(name)
    if built and not load(name).get("creation"):
        return built
    footage = footage_server(name)
    if footage and built:
        built = [server for server in built if server.get("name") != "video_reference"]
    return ([footage] if footage else []) + built


def _environment(server: dict[str, Any]) -> dict[str, str]:
    given = server.get("env") or {}
    pairs = given.items() if isinstance(given, dict) else ((e.get("name"), e.get("value")) for e in given)
    return {**os.environ, **{str(k): str(v) for k, v in pairs if k}}


def _graphics(name: str) -> None:
    """Replays draw as the build's preparation found this machine draws: on the graphics card, or in software."""
    backend = (load(name).get("build") or {}).get("gl_backend")
    if backend:
        os.environ.setdefault("GBB_GL_BACKEND", backend)


async def _with(server: dict[str, Any], work):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    parameters = StdioServerParameters(command=server["command"], args=[str(a) for a in server.get("args") or []],
                                       env=_environment(server), cwd=str(ROOT))
    with open(os.devnull, "w") as quiet:                                   # the server's own log lines
        async with stdio_client(parameters, errlog=quiet) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await work(session)


def _started(server: dict[str, Any], work):
    """``work`` on the server, or None when the server does not start (a workspace whose files were cleared away)."""
    try:
        return asyncio.run(_with(server, work))
    except BaseException as exc:  # noqa: BLE001 - the client raises grouped errors when the process ends at once
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"the tool server {server['name']} did not start; its tools are left out", file=sys.stderr, flush=True)
        return None


def _value(result: Any) -> Any:
    """A tool's answer as plain data: its structured content, else its text read as JSON, else the text."""
    structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    text = "\n".join(getattr(part, "text", "") for part in getattr(result, "content", None) or [] if getattr(part, "text", ""))
    if getattr(result, "is_error", None) or getattr(result, "isError", None):
        return {"error": text or structured}
    if isinstance(structured, dict):
        return structured["result"] if set(structured) == {"result"} else structured
    try:
        return json.loads(text)
    except ValueError:
        return text


def catalogue(name: str) -> dict[str, dict[str, Any]]:
    """Every tool of the recreation: ``{tool: {"server", "about", "arguments"}}``."""
    async def listing(session):
        return (await session.list_tools()).tools

    tools: dict[str, dict[str, Any]] = {}
    for server in servers(name):
        for tool in _started(server, listing) or ():
            schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
            properties = schema.get("properties") or {}
            entry = {"server": server["name"], "about": " ".join((tool.description or "").split("\n\n")[0].split()),
                     "arguments": {key: (value.get("type") or "any") + ("" if key in (schema.get("required") or []) else "?")
                                   for key, value in properties.items()}}
            tools[tool.name if tool.name not in tools else f"{server['name']}.{tool.name}"] = entry
    return tools


def call(name: str, tool: str, arguments: dict[str, Any]) -> Any:
    """One tool call. ``tool`` is a tool's name, or ``server.tool`` where two servers share a name."""
    wanted_server, _, wanted = tool.rpartition(".")

    async def find(session):
        return [t.name for t in (await session.list_tools()).tools]

    async def run(session):
        answer = _value(await session.call_tool(wanted, arguments))
        collect = POLL.get(wanted)
        while collect and isinstance(answer, dict) and answer.get("status") == "running" and answer.get("replay_id"):
            print(f"still running ({answer['replay_id']}); waiting", file=sys.stderr, flush=True)
            answer = _value(await session.call_tool(collect, {"replay_id": answer["replay_id"]}))
        return answer

    holders = [s for s in servers(name) if (not wanted_server or s["name"] == wanted_server)
               and wanted in (_started(s, find) or ())]
    if not holders:
        raise SystemExit(f"no tool {tool} here; `python -m recreate tool {name}` lists them")
    if len(holders) > 1:
        raise SystemExit(f"{wanted} is a tool of {', '.join(s['name'] for s in holders)}: write SERVER.{wanted}")
    return asyncio.run(_with(holders[0], run))


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    name, rest = argv[0], argv[1:]
    _graphics(name)
    try:
        arguments = json.loads(rest[1]) if len(rest) > 1 else {}
    except ValueError as exc:
        raise SystemExit(f"the arguments are one JSON object: {exc}")
    if not isinstance(arguments, dict):
        raise SystemExit("the arguments are one JSON object")
    bridge = os.environ.get("RECREATE_CREATION_TOOL_BRIDGE")
    if bridge:
        from recreate.creation.bridge import call_bridge

        answer = call_bridge(bridge, name, rest[0] if rest else None, arguments)
    elif rest:
        answer = call(name, rest[0], arguments)
    else:
        answer = catalogue(name)
        if not answer:
            raise SystemExit(f"{name} has no tools yet: prepare its footage first")
    emit(answer) if not isinstance(answer, str) else print(answer)
    return 1 if isinstance(answer, dict) and set(answer) == {"error"} else 0
