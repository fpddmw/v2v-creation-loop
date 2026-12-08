"""Core Workspace Python API: runtime SDK installation, trace compilation, git snapshots, delivery, and doctor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import urllib.request
from typing import Any, Mapping, Sequence

from v2v.contracts import ActionTrace, atomic_write_json, read_json
from v2v.internal.ffmpeg import clip_info
from v2v.internal.gl_backend import search_gpu
from v2v.internal import glb as _glb
from v2v.internal.key_events import (
    FALLBACK_DEG_PER_MODEL_UNIT,
    KEYS,
    MOUSE_DEG_PER_PX,
    inferred_mouse_trace,
    key_event,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = REPO_ROOT / "runtime"
LIBRARY_ROOT = REPO_ROOT / "library"
DEFAULT_PBR_CACHE = REPO_ROOT / "runs" / "asset-library" / "pbr-library"
DEFAULT_KIT_CACHE = REPO_ROOT / "runs" / "asset-library" / "kits"
STARTER_HTML = "<!doctype html><html><body><canvas></canvas></body></html>\n"
GENERATED_EXCLUDES = (
    "creation_routes.json",
    "verification/",
    "verification-snapshots/",
    "*.pyc",
    "__pycache__/",
)
_USER_AGENT = "v2v-render-kit"
_REVISION = re.compile(r"REVISION\s*=\s*['\"](\d+)")


@dataclass
class WorkspaceReport:
    game_dir: Path
    engine: str
    kit_dir: Path | None
    three_revision: str
    addons_revision: str
    materials: list[str] = field(default_factory=list)
    environments: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    style_pack: str | None = None
    kit_assets: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_dir": str(self.game_dir),
            "engine": self.engine,
            "kit_dir": str(self.kit_dir) if self.kit_dir else None,
            "three_revision": self.three_revision,
            "addons_revision": self.addons_revision,
            "materials": self.materials,
            "environments": self.environments,
            "missing_count": len(self.missing),
            **({"style_pack": self.style_pack, "kit_assets": self.kit_assets} if self.style_pack else {}),
            "notes": self.notes,
        }


def cache_root() -> Path:
    override = os.environ.get("V2V_PBR_CACHE") or os.environ.get("GAMEDEVBENCH_PBR_CACHE")
    return Path(override).expanduser() if override else DEFAULT_PBR_CACHE


def kit_cache_root() -> Path:
    override = os.environ.get("V2V_KIT_CACHE")
    return Path(override).expanduser() if override else DEFAULT_KIT_CACHE


def load_style_pack(style: str) -> dict[str, Any]:
    """Load shared Style Pack metadata (`STYLE.md`, `prompt.json`, `render-preset.json`) and curated assets."""
    sdir = LIBRARY_ROOT / "styles" / style
    if not sdir.is_dir():
        raise ValueError(f"Unknown style pack {style!r}: expected {sdir}")
    style_md = sdir / "STYLE.md"
    prompt_file = sdir / "prompt.json"
    preset_file = sdir / "render-preset.json"
    for req in (style_md, prompt_file, preset_file):
        if not req.is_file():
            raise FileNotFoundError(f"Style pack {style!r} missing {req.name}")
    catalog_path = LIBRARY_ROOT / "assets" / "catalog.json"
    catalog = read_json(catalog_path) if catalog_path.is_file() else {"assets": []}
    assets = [
        dict(entry)
        for entry in catalog.get("assets") or []
        if style in (entry.get("styles") or [])
    ]
    refs_dir = sdir / "references"
    references = sorted(str(p) for p in refs_dir.glob("*") if p.is_file()) if refs_dir.is_dir() else []
    return {
        "style_id": style,
        "style_dir": str(sdir),
        "style_md_path": str(style_md),
        "prompt": read_json(prompt_file),
        "render_preset": read_json(preset_file),
        "references": references,
        "assets": assets,
    }


def _three_library_path() -> Path:
    return RUNTIME_ROOT / "threejs" / "library.json"


def _load_library() -> dict[str, Any]:
    return json.loads(_three_library_path().read_text(encoding="utf-8"))


def _library_files(library: dict[str, Any]) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for entry in library["materials"].values():
        files.update(entry["files"])
    for entry in library["environments"].values():
        files[entry["hdr"]] = {key: entry[key] for key in ("url", "sha256", "bytes")}
    return files


def _sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str) -> bytes:
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        return response.read()


def fetch_pbr(cache: Path | str | None = None, *, download: Callable[[str], bytes] = _download) -> dict[str, list[str]]:
    """Fetch pinned CC0 PBR textures & HDRIs into local cache when missing or hash-mismatched."""
    root = Path(cache).expanduser() if cache else cache_root()
    library = _load_library()
    fetched, failed = [], []
    for relative, info in _library_files(library).items():
        target = root / relative
        if target.is_file() and _sha256_bytes(target) == info["sha256"]:
            continue
        try:
            data = download(info["url"])
        except OSError as exc:
            failed.append(f"{relative}: {exc}")
            continue
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            failed.append(f"{relative}: checksum mismatch")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        fetched.append(relative)
    return {"fetched": fetched, "failed": failed}


def fetch_kit(
    pack: str = "kaykit-dungeon",
    *,
    cache: Path | str | None = None,
    asset_ids: Sequence[str] | None = None,
    download: Callable[[str], bytes] = _download,
) -> dict[str, Any]:
    """Fetch pinned CC0 3D kit GLBs into local cache when missing or hash-mismatched."""
    catalog_path = LIBRARY_ROOT / "assets" / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Missing asset catalog: {catalog_path}")
    catalog = read_json(catalog_path)
    wanted = set(asset_ids) if asset_ids is not None else None
    root = (Path(cache).expanduser() if cache else kit_cache_root()) / pack
    root.mkdir(parents=True, exist_ok=True)
    fetched: list[str] = []
    cached: list[str] = []
    failed: list[str] = []
    for entry in catalog.get("assets") or []:
        if entry.get("pack") != pack:
            continue
        aid = str(entry["id"])
        if wanted is not None and aid not in wanted:
            continue
        target = root / f"{aid}.glb"
        expected_sha = str(entry.get("sha256") or "")
        if target.is_file() and target.stat().st_size > 0 and (not expected_sha or _sha256_bytes(target) == expected_sha):
            cached.append(aid)
            continue
        try:
            data = download(str(entry["url"]))
        except OSError as exc:
            failed.append(f"{aid}: {exc}")
            continue
        if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
            failed.append(f"{aid}: checksum mismatch")
            continue
        target.write_bytes(data)
        fetched.append(aid)
    return {"pack": pack, "cache_dir": str(root), "fetched": fetched, "cached": cached, "failed": failed}


def _three_revision(path: Path) -> str:
    try:
        match = _REVISION.search(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return ""
    return match.group(1) if match else ""


def init(
    game_dir: Path | str,
    *,
    engine: str = "threejs",
    from_game: Path | str | None = None,
    pbr_cache: Path | str | None = None,
    allow_fetch: bool = False,
    style: str | None = None,
    kit_cache: Path | str | None = None,
) -> WorkspaceReport:
    """Initialize or inherit a standalone playable workspace and install its Engine Runtime SDK."""
    if engine != "threejs":
        raise ValueError(f"Engine runtime not implemented yet: {engine!r} (supported: 'threejs')")
    target = Path(game_dir).resolve()
    notes: list[str] = []

    if from_game is not None:
        source = Path(from_game).resolve(strict=True)
        if source != target:
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(
                source,
                target,
                symlinks=False,
                ignore=shutil.ignore_patterns(".git", "verification", "verification-snapshots", "node_modules", ".DS_Store", "__pycache__"),
            )
            notes.append(f"Inherited workspace from {source}")
    target.mkdir(parents=True, exist_ok=True)
    if not (target / "index.html").is_file():
        (target / "index.html").write_text(STARTER_HTML, encoding="utf-8")

    # Install Three.js core + addons cleanly into lib/
    three_src = RUNTIME_ROOT / "threejs" / "three"
    lib_dir = target / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("LICENSE", "three.core.js", "three.module.js"):
        src_file = three_src / fname
        if src_file.is_file():
            shutil.copy2(src_file, lib_dir / fname)
    addons_src = three_src / "addons"
    if addons_src.is_dir():
        addons_dst = lib_dir / "addons"
        if addons_dst.exists():
            shutil.rmtree(addons_dst)
        shutil.copytree(addons_src, addons_dst, symlinks=False)

    # Install render-kit + spatial.js + jsm into lib/render-kit/
    kit_src = RUNTIME_ROOT / "threejs" / "kit"
    kit_dir = lib_dir / "render-kit"
    if kit_dir.is_symlink():
        raise ValueError("lib/render-kit must not be a symlink")
    if kit_dir.exists():
        shutil.rmtree(kit_dir)
    shutil.copytree(kit_src, kit_dir, symlinks=False)
    (kit_dir / "three.js").write_text(
        "// Generated by v2v.workspace.init: shares one three.module.js instance with the game.\n"
        "export * from '../three.module.js';\n",
        encoding="utf-8",
    )

    revision = _three_revision(lib_dir / "three.core.js") or _three_revision(lib_dir / "three.module.js")
    addons_revision = json.loads((kit_dir / "jsm" / "VERSION.json").read_text(encoding="utf-8"))["three"]
    if revision and not addons_revision.startswith(f"0.{revision}."):
        notes.append(f"three.js is r{revision} while addons match {addons_revision}")

    # Install CC0 PBR assets from local cache (preserve candidate custom entries)
    library = _load_library()
    root = Path(pbr_cache).expanduser() if pbr_cache else cache_root()
    if allow_fetch:
        fetch_pbr(root)
    assets_dir = target / "assets"
    available: set[str] = set()
    missing: list[str] = []
    for relative, info in _library_files(library).items():
        cached_file = root / relative
        dst_file = assets_dir / relative
        if dst_file.is_file() and _sha256_bytes(dst_file) == info["sha256"]:
            available.add(relative)
        elif cached_file.is_file() and _sha256_bytes(cached_file) == info["sha256"]:
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_file, dst_file)
            available.add(relative)
        else:
            missing.append(relative)

    materials = {
        name: {"use": entry["use"], "maps": entry["maps"]}
        for name, entry in library["materials"].items()
        if all(path in available for path in entry["maps"].values())
    }
    environments = {
        name: {"use": entry["use"], "hdr": entry["hdr"]}
        for name, entry in library["environments"].items()
        if entry["hdr"] in available
    }
    manifest = assets_dir / "pbr" / "library.json"
    existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    custom = False
    for category, entries in (("materials", materials), ("environments", environments)):
        for name, entry in existing.get(category, {}).items():
            if name not in library[category]:
                entries[name] = entry
                custom = True
    if custom:
        for category, entries in (("materials", materials), ("environments", environments)):
            for name in library[category]:
                if name in entries:
                    entries[name]["license"] = library["license"]
    (assets_dir / "pbr").mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        manifest,
        {
            "schema": library["schema"],
            "source": library["source"],
            "license": "See per-entry licenses" if custom else library["license"],
            "materials": materials,
            "environments": environments,
        },
    )

    installed_kit_assets: list[str] = []
    if style is not None:
        pack_info = load_style_pack(style)
        preset = pack_info["render_preset"]
        look_target = target / "look.json"
        if not look_target.is_file() and isinstance(preset.get("look"), Mapping):
            atomic_write_json(look_target, preset["look"])
        kit_pack_name = str(preset.get("kit_pack") or "")
        if kit_pack_name:
            if allow_fetch:
                fetch_kit(kit_pack_name, cache=kit_cache)
            kit_root = (Path(kit_cache).expanduser() if kit_cache else kit_cache_root()) / kit_pack_name
            kit_dst = assets_dir / "kit"
            kit_dst.mkdir(parents=True, exist_ok=True)
            catalog_items = []
            for entry in pack_info["assets"]:
                if entry.get("pack") != kit_pack_name:
                    continue
                aid = str(entry["id"])
                src_glb = kit_root / f"{aid}.glb"
                dst_glb = kit_dst / f"{aid}.glb"
                expected_sha = str(entry.get("sha256") or "")
                if src_glb.is_file() and src_glb.stat().st_size > 0 and (
                    not expected_sha or _sha256_bytes(src_glb) == expected_sha
                ):
                    shutil.copy2(src_glb, dst_glb)
                    installed_kit_assets.append(aid)
                    catalog_items.append(
                        {
                            "id": aid,
                            "category": entry.get("category"),
                            "path": f"./assets/kit/{aid}.glb",
                            "bounds_m": entry.get("bounds_m"),
                            "movable_nodes": entry.get("movable_nodes", []),
                            "tags": entry.get("tags", []),
                        }
                    )
            atomic_write_json(
                kit_dst / "catalog.json",
                {"schema_version": "v2v.workspace_kit.v1", "style": style, "pack": kit_pack_name, "assets": catalog_items},
            )
            if not installed_kit_assets:
                notes.append(f"Style pack {style!r} cached GLBs not found in {kit_root}")

    return WorkspaceReport(
        game_dir=target,
        engine=engine,
        kit_dir=kit_dir,
        three_revision=revision,
        addons_revision=addons_revision,
        materials=sorted(set(materials) & library["materials"].keys()),
        environments=sorted(set(environments) & library["environments"].keys()),
        missing=missing,
        style_pack=style,
        kit_assets=sorted(installed_kit_assets),
        notes=notes,
    )


def compile_trace(
    actions_path: Path | str,
    video_path: Path | str,
    *,
    motion: Mapping[str, Any] | None = None,
    session_dir: Path | str | None = None,
    origin: str = "matrix-game",
    title: str = "",
) -> ActionTrace:
    """Translate an `actions.json` schedule + video/motion into an `ActionTrace` (and optional GameGym session)."""
    actions = read_json(actions_path)
    info = clip_info(video_path)
    fps = float(info["fps"])
    duration = float(info["duration"])
    events: list[dict[str, Any]] = []
    limit = min(len(actions["keyboard"]), round(duration * fps))
    keyboard, mouse = actions["keyboard"][:limit], actions["mouse"][:limit]

    held: set[str] = set()
    for frame, row in enumerate([*keyboard, [0] * len(KEYS)]):
        pressed = {key for key, value in zip(KEYS, row) if value}
        for key in KEYS:
            if (key in held) != (key in pressed):
                event = key_event("key_press" if key in pressed else "key_release", key)
                events.append({"time_ns": round(frame * 1e9 / fps), **event})
        held = pressed

    spans: list[tuple[float, float]] = []
    start: int | None = None
    for frame, row in enumerate([*mouse, [0, 0]]):
        if any(row) and start is None:
            start = frame
        if not any(row) and start is not None:
            spans.append((start / fps, frame / fps))
            start = None

    basis: list[dict[str, Any]] = []
    pointer_locked = False
    motion_samples = (motion or {}).get("samples", [])
    sample_fps = float((motion or {}).get("sample_fps", 6))

    for left, right in spans:
        confident = [(t, yaw, pitch) for t, yaw, pitch, usable in motion_samples if usable and left <= t < right]
        if len(confident) >= max(1, round((right - left) * sample_fps / 2)):
            basis.append({"start": left, "end": right, "source": "measured"})
            sample_rows = [{"t": t, "pan": yaw / 60, "tilt": pitch / 60, "confidence": 1} for t, yaw, pitch in confident]
            traced = inferred_mouse_trace(
                {"controls": {}, "mouse_deg_per_px": MOUSE_DEG_PER_PX, "control": [{"start": left, "end": right, "camera": "mouse"}]},
                {"rows": sample_rows, "fps": sample_fps},
                60.0,
            )
            for item in traced:
                if item.get("event") == "pointer_lock":
                    if pointer_locked:
                        continue
                    pointer_locked = True
                events.append(item)
        else:
            basis.append({"start": left, "end": right, "source": "estimated_from_conditioning"})
            if not pointer_locked:
                events.append({"time_ns": round(left * 1e9), "event": "pointer_lock", "locked": True})
                pointer_locked = True
            scale = FALLBACK_DEG_PER_MODEL_UNIT / MOUSE_DEG_PER_PX
            carry_x = carry_y = 0.0
            for frame in range(round(left * fps), round(right * fps)):
                pitch, yaw = mouse[frame]
                carry_x += yaw * scale
                carry_y += -pitch * scale
                dx, dy = round(carry_x), round(carry_y)
                if dx or dy:
                    carry_x -= dx
                    carry_y -= dy
                    events.append(
                        {
                            "time_ns": round(frame * 1e9 / fps),
                            "event": "mouse_move",
                            "dx": dx,
                            "dy": dy,
                            "buttons": 0,
                            "button_mask": 0,
                            "pointer_locked": True,
                        }
                    )

    events.sort(key=lambda row: (row["time_ns"], 0 if row["event"] == "pointer_lock" else 1))
    for seq, event in enumerate(events):
        event["seq"] = seq

    trace = ActionTrace(
        events=events,
        fps=fps,
        duration_seconds=duration,
        mouse_deg_per_px=MOUSE_DEG_PER_PX,
        mouse_calibration=basis,
        origin=origin,
        width=int(info["width"]),
        height=int(info["height"]),
        audio=bool(info["audio"]),
    )
    if session_dir is not None:
        trace.to_gamegym_session(video_path, session_dir, title=title)
    return trace


def _git(game: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(game), *args], text=True, stderr=subprocess.STDOUT).strip()


def snapshot(game_dir: Path | str, *, round_id: int = 0, message: str | None = None) -> str:
    """Create an idempotent git snapshot of accepted standalone game state."""
    game = Path(game_dir).resolve(strict=True)
    if not (game / ".git").exists():
        _git(game, "init", "-b", "main")
        _git(game, "config", "user.name", "V2V Creation")
        _git(game, "config", "user.email", "v2v@local")
    exclude = game / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    existing = exclude.read_text(encoding="utf-8") if exclude.is_file() else ""
    existing_lines = [line for line in existing.splitlines() if line.strip()]
    updated = list(existing_lines)
    for pattern in GENERATED_EXCLUDES:
        if pattern not in existing_lines:
            updated.append(pattern)
    if updated != existing_lines or not existing:
        exclude.write_text("\n".join(updated) + "\n", encoding="utf-8")

    _git(game, "add", "-A")
    commit_msg = message or f"Accept round {round_id:03d}"
    if _git(game, "status", "--porcelain"):
        _git(game, "commit", "-m", commit_msg)
    return _git(game, "rev-parse", "HEAD")


def deliver(game_dir: Path | str, out_dir: Path | str, *, extra_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Package a self-contained static web game for delivery (excluding verification/VCS artifacts)."""
    source = Path(game_dir).resolve(strict=True)
    if not (source / "index.html").is_file():
        raise ValueError(f"Cannot deliver {source}: index.html is missing")
    target = Path(out_dir).resolve()
    game_out = target / "game"
    if game_out.exists():
        shutil.rmtree(game_out)
    shutil.copytree(
        source,
        game_out,
        symlinks=False,
        ignore=shutil.ignore_patterns(".git", "verification", "verification-snapshots", "node_modules", ".DS_Store", "__pycache__", "creation_routes.json"),
    )
    file_count = sum(1 for p in game_out.rglob("*") if p.is_file())
    manifest = {
        "schema_version": "v2v.delivery.v1",
        "source_dir": str(source),
        "game_dir": str(game_out),
        "file_count": file_count,
        **(dict(extra_metadata) if extra_metadata else {}),
    }
    atomic_write_json(target / "delivery.json", manifest)
    return manifest


def normalize_glb(
    source: Path | str,
    target: Path | str | None = None,
    *,
    kind: str = "prop",
    forward: str = "none",
    pivot: str = "base",
    expected_size_m: Mapping[str, Any] | None = None,
    preview: Path | str | None = None,
) -> dict[str, Any]:
    """Normalize GLB scale, pivot, and orientation (-Z forward, +Y up)."""
    src = Path(source).resolve(strict=True)
    dst = Path(target).resolve() if target else src
    info = _glb.analyze(
        src,
        kind=kind,
        forward=forward,
        pivot=pivot,
        expected_size_m=expected_size_m or {},
        preview=Path(preview) if preview else None,
    )
    _glb.write_normalized(src, dst, info)
    return {**info, "source": str(src), "target": str(dst)}


def doctor() -> dict[str, Any]:
    """Check runtime readiness (ffmpeg, playwright, gamegym, GPU WebGL, PBR cache)."""
    info: dict[str, Any] = {"repo_root": str(REPO_ROOT), "pbr_cache": str(cache_root()), "pbr_cached_files": 0}
    if cache_root().is_dir():
        info["pbr_cached_files"] = sum(1 for p in cache_root().rglob("*") if p.is_file())
    try:
        from v2v.internal.ffmpeg import ffmpeg_exe

        info["ffmpeg"] = ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        info["ffmpeg_error"] = str(exc)
    try:
        import gamegym  # noqa: F401

        info["gamegym"] = True
    except Exception as exc:  # noqa: BLE001
        info["gamegym_error"] = str(exc)
    try:
        info["webgl"] = search_gpu()
    except Exception as exc:  # noqa: BLE001
        info["webgl_error"] = str(exc)
    info["runtime_threejs"] = (RUNTIME_ROOT / "threejs" / "three" / "three.module.js").is_file()
    info["runtime_kit"] = (RUNTIME_ROOT / "threejs" / "kit" / "render-kit.js").is_file()
    return info
