"""Optional 3D asset generation provider SDK (Tripo3D API v3)."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid

from v2v.internal.process import exclusive_file_lock

BASE_URL = os.environ.get("V2V_TRIPO_BASE_URL", os.environ.get("GBB_TRIPO_BASE_URL", "https://openapi.tripo3d.ai/v3")).rstrip("/")
KEY_FILE = Path(os.environ.get("V2V_TRIPO_ENV", os.environ.get("GBB_TRIPO_ENV", "~/.config/gamedevbench/tripo.env"))).expanduser()
DEFAULT_BUDGET_CREDITS = 3000

SERIES = {"h3.1": "v3.1-20260211", "h3.0": "v3.0-20250812", "p1": "P1-20260311", "p2": "P2-20260801"}
RIG_MODEL = "v3.0-20260909"
IMAGE_MODEL = "seedream_v4"
RIG_PRESETS = ("idle", "walk", "run", "dive", "climb", "jump", "slash", "shoot", "hurt", "fall", "turn")
EXTREME_TEXTURE_SIZE = 4096
TEXTURE_TIERS = ("none", "standard", "detailed", "extreme")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_TERMINAL_OK = "success"
_PENDING = {"queued", "running"}
OUT_OF_CREDITS = 2010
CREDIT_ATTEMPTS = 3
CREDIT_RETRY_SECONDS = 10


class TripoError(ValueError):
    """Expected Tripo provider failure."""


class TripoCreditsExhausted(TripoError):
    """Tripo refused a request because the account is out of credits."""


def load_api_key() -> str:
    key = os.environ.get("TRIPO_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        for line in KEY_FILE.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "TRIPO_API_KEY":
                key = value.strip().strip("'\"")
    return key


def tripo_configured() -> bool:
    return load_api_key().startswith("tsk_")


def generation_cost(
    series: str, mode: str, texture: str, *, geometry_detailed: bool = False, smart_low_poly: bool = False
) -> int:
    tier = TEXTURE_TIERS.index(texture)
    if series.startswith("h"):
        base = (10, 20, 30, 40)[tier] + (10 if mode != "text" else 0)
    elif series == "p1":
        base = (30, 40, 50, 60)[tier] + (10 if mode != "text" else 0)
    else:
        base = (100, 110, 120, 130)[tier]
    return base + (20 if geometry_detailed else 0) + (10 if smart_low_poly else 0)


@runtime_checkable
class Asset3DProvider(Protocol):
    name: str

    def balance(self) -> dict[str, Any]: ...
    def concept_image(self, name: str, prompt: str, reference_image_path: str = "", template: str = "t_pose") -> dict[str, Any]: ...
    def generate_model(self, name: str, prompt: str = "", image_path: str = "", image_task_id: str = "", **kwargs: Any) -> dict[str, Any]: ...
    def wait(self, task_ids: list[str], timeout_seconds: int = 90) -> dict[str, Any]: ...
    def assets_list(self) -> dict[str, Any]: ...


class TripoClient:
    def __init__(self, api_key: str, base_url: str = BASE_URL, *, opener: Callable = urlopen) -> None:
        if not api_key.startswith("tsk_"):
            raise TripoError("Tripo is not configured on this host")
        self._key = api_key
        self.base_url = base_url
        self._open = opener

    def _request(self, method: str, path: str, **options: Any) -> dict[str, Any]:
        for _ in range(CREDIT_ATTEMPTS - 1):
            try:
                return self._send(method, path, **options)
            except TripoCreditsExhausted:
                time.sleep(CREDIT_RETRY_SECONDS)
        return self._send(method, path, **options)

    def _send(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        multipart: tuple[str, bytes, str] | None = None,
        retry_limits: bool = False,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json"}
        data = None
        if multipart is not None:
            filename, payload_bytes, content_type = multipart
            boundary = uuid.uuid4().hex
            data = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8") + payload_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        elif body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        for attempt in range(6):
            try:
                with self._open(Request(self.base_url + path, data=data, method=method, headers=headers), timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except HTTPError as exc:
                text = exc.read().decode("utf-8", "replace")
                try:
                    payload = json.loads(text)
                except ValueError:
                    payload = {"message": text[:300]}
                code = payload.get("code") if isinstance(payload, dict) else None
                if exc.code == 429 and (retry_limits or code in {1007, 2000}) and attempt < 5:
                    delay = float(exc.headers.get("Retry-After") or 2**attempt)
                    time.sleep(min(delay, 32))
                    continue
                if exc.code >= 500 and method == "GET" and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise _refusal(exc.code, payload) from None
            except URLError as exc:
                if method == "GET" and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise TripoError(f"Tripo request failed: {exc.reason}") from None
        if not isinstance(payload, dict) or payload.get("code") not in (0, None):
            raise _refusal(200, payload)
        return payload.get("data") if isinstance(payload.get("data"), dict) else payload

    def balance(self) -> dict[str, Any]:
        return self._request("GET", "/account/balance")

    def upload_image(self, path: Path) -> str:
        content_type = mimetypes.guess_type(path.name)[0] or "image/png"
        data = self._request("POST", "/files", multipart=(path.name, path.read_bytes(), content_type))
        token = data.get("file_token")
        if not isinstance(token, str):
            raise TripoError("Tripo upload returned no file token")
        return token

    def create(self, endpoint: str, body: dict[str, Any]) -> str:
        data = self._request("POST", endpoint, body=body)
        task_id = data.get("task_id")
        if not isinstance(task_id, str):
            raise TripoError("Tripo returned no task id")
        return task_id

    def tasks(self, task_ids: list[str]) -> dict[str, dict[str, Any]]:
        data = self._request("POST", "/tasks/list", body={"task_ids": task_ids}, retry_limits=True)
        tasks = data.get("tasks") or {}
        if isinstance(tasks, list):
            tasks = {item.get("task_id"): item for item in tasks if isinstance(item, dict)}
        return {key: value for key, value in tasks.items() if isinstance(value, dict)}

    def download(self, url: str, destination: Path) -> int:
        with self._open(Request(url, headers={"User-Agent": "v2v-tripo/1"}), timeout=180) as response:
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_suffix(destination.suffix + ".part")
            with tmp.open("wb") as output:
                shutil.copyfileobj(response, output)
        tmp.replace(destination)
        return destination.stat().st_size


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise TripoError("name must be 1-64 chars of a-z, 0-9, '_' or '-'")


def _refusal(status: int, payload: Any) -> TripoError:
    out_of_credits = isinstance(payload, dict) and payload.get("code") == OUT_OF_CREDITS
    if not isinstance(payload, dict):
        msg = f"Tripo HTTP {status}"
    else:
        parts = [f"Tripo error {payload.get('code', status)}", str(payload.get("message") or "").strip()]
        if payload.get("suggestion"):
            parts.append(f"({payload['suggestion']})")
        msg = " ".join(part for part in parts if part)
    return (TripoCreditsExhausted if out_of_credits else TripoError)(msg)


def _output_urls(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found += _output_urls(item, key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += _output_urls(item, f"{prefix}_{index}")
    elif isinstance(value, str) and value.startswith(("https://", "http://")):
        found.append((prefix or "file", value))
    return found


def optimize_glb(source: Path, texture_size: int = 1024) -> dict[str, Any]:
    if texture_size not in {512, 1024, 2048, EXTREME_TEXTURE_SIZE}:
        raise TripoError("texture_size must be 512, 1024, 2048 or 4096")
    target = source.with_name(source.stem + ".web.glb")
    skinned = b'"skins"' in source.read_bytes()[: 4 * 1024 * 1024]
    npx = shutil.which("npx") or shutil.which("npx.cmd")
    if npx is None:
        raise TripoError("glTF optimize needs Node.js: npx is not on PATH")
    command = [
        npx, "-y", "@gltf-transform/cli@4.5.1", "optimize", str(source), str(target),
        "--compress", "quantize", "--texture-compress", "webp", "--texture-size", str(texture_size),
    ]
    if skinned:
        command += ["--simplify", "false", "--flatten", "false", "--join", "false", "--instance", "false", "--palette", "false"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
    if completed.returncode != 0 or not target.is_file():
        raise TripoError("glTF optimize failed: " + (completed.stderr or completed.stdout)[-600:])
    return {
        "output": target,
        "input_bytes": source.stat().st_size,
        "output_bytes": target.stat().st_size,
        "skinned": skinned,
    }


class Tripo3DProvider:
    """Ledger-tracked Tripo3D asset generation scoped to a game directory and ledger file."""

    name = "tripo3d"

    def __init__(
        self,
        game_dir: Path | str,
        *,
        ledger_path: Path | str | None = None,
        client: TripoClient | None = None,
        budget_credits: int | None = None,
        quality_profile: str = "manifest",
    ) -> None:
        self.game_dir = Path(game_dir).resolve()
        self.assets = self.game_dir / "assets" / "tripo"
        self.ledger_path = Path(ledger_path).resolve() if ledger_path else (self.game_dir / ".tripo-ledger.json")
        env_budget = os.environ.get("V2V_TRIPO_BUDGET_CREDITS") or os.environ.get("GBB_TRIPO_BUDGET_CREDITS")
        self.budget = int(budget_credits if budget_credits is not None else (env_budget or DEFAULT_BUDGET_CREDITS))
        self.quality_profile = quality_profile
        self._client = client
        self._ledger_lock = self.ledger_path.with_suffix(".lock")

    @property
    def client(self) -> TripoClient:
        if self._client is None:
            self._client = TripoClient(load_api_key())
        return self._client

    def _ledger(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {"budget_credits": self.budget, "tasks": {}}

    def _save(self, ledger: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    @staticmethod
    def _task_cost(task: dict[str, Any]) -> float:
        if task["status"] == _TERMINAL_OK:
            actual = task.get("credits_consumed")
            return float(task["estimate"] if actual is None else actual)
        return float(task["estimate"]) if task["status"] in _PENDING else 0.0

    def _committed(self, ledger: dict[str, Any]) -> float:
        return sum(self._task_cost(task) for task in ledger["tasks"].values())

    def _start(
        self,
        *,
        name: str,
        kind: str,
        endpoint: str,
        body: dict[str, Any],
        estimate: int,
        label: str = "",
        reuse_key: str = "",
    ) -> dict[str, Any]:
        _check_name(name)
        with exclusive_file_lock(self._ledger_lock):
            ledger = self._ledger()
            if reuse_key:
                for task_id, task in ledger["tasks"].items():
                    if task.get("reuse_key") == reuse_key and task["status"] in _PENDING | {_TERMINAL_OK}:
                        return {"task_id": task_id, "name": name, "kind": kind, "reused": True, "estimated_credits": 0}
            committed = self._committed(ledger)
            if committed + estimate > self.budget:
                raise TripoError(f"Budget exceeded: {committed:.0f}/{self.budget} credits committed; {kind} needs ~{estimate}.")
            task_id = self.client.create(endpoint, body)
            ledger["tasks"][task_id] = {
                "name": name,
                "kind": kind,
                "label": label,
                "endpoint": endpoint,
                "request": body,
                "estimate": estimate,
                "status": "queued",
                "files": [],
                "created_at": time.time(),
                **({"reuse_key": reuse_key} if reuse_key else {}),
            }
            self._save(ledger)
        return {"task_id": task_id, "name": name, "kind": kind, "estimated_credits": estimate}

    def _image_file(self, image_path: str) -> Path:
        raw = Path(image_path)
        path = (self.game_dir / raw if not raw.is_absolute() else raw).resolve()
        if not path.is_relative_to(self.game_dir):
            raise TripoError("image_path must reside inside game_dir")
        if path.suffix.casefold() not in _IMAGE_SUFFIXES or not path.is_file():
            raise TripoError("image_path must be an existing PNG, JPEG or WebP file")
        if path.stat().st_size > 20 * 1024 * 1024:
            raise TripoError("image_path must be at most 20 MB")
        return path

    def balance(self) -> dict[str, Any]:
        with exclusive_file_lock(self._ledger_lock):
            ledger = self._ledger()
        account = self.client.balance()
        return {
            "account_balance": account.get("balance"),
            "account_frozen": account.get("frozen"),
            "run_budget_credits": self.budget,
            "run_committed_credits": round(self._committed(ledger), 2),
            "run_tasks": len(ledger["tasks"]),
        }

    def concept_image(
        self, name: str, prompt: str, reference_image_path: str = "", template: str = "t_pose"
    ) -> dict[str, Any]:
        _check_name(name)
        if template not in {"", "t_pose", "character_completion", "3d_enhance", "variants", "figure"}:
            raise TripoError("template must be t_pose, character_completion, 3d_enhance, variants, figure or empty")
        body: dict[str, Any] = {"prompt": prompt.strip()}
        if template:
            body["template"] = template
        if reference_image_path:
            body |= {"input": self.client.upload_image(self._image_file(reference_image_path)), "model": "seedream_v5"}
            endpoint = "/generation/image-to-image"
        else:
            body["model"] = IMAGE_MODEL
            endpoint = "/generation/text-to-image"
        return self._start(name=name, kind="concept_image", endpoint=endpoint, body=body, estimate=5)

    def generate_model(
        self,
        name: str,
        prompt: str = "",
        image_path: str = "",
        image_task_id: str = "",
        series: str = "h3.1",
        face_limit: int = 20000,
        texture_quality: str = "standard",
        smart_low_poly: bool = False,
        negative_prompt: str = "",
        model_seed: int | None = None,
        texture_seed: int | None = None,
    ) -> dict[str, Any]:
        if series not in SERIES:
            raise TripoError("series must be one of: " + ", ".join(SERIES))
        if texture_quality not in TEXTURE_TIERS:
            raise TripoError("texture_quality must be one of: " + ", ".join(TEXTURE_TIERS))
        if self.quality_profile == "extreme":
            texture_quality = "extreme"
        _check_name(name)
        sources = [bool(prompt.strip()), bool(image_path), bool(image_task_id)]
        if sum(sources) != 1:
            raise TripoError("Provide exactly one of prompt, image_path, or image_task_id")
        if not 500 <= int(face_limit) <= 200000:
            raise TripoError("face_limit must be between 500 and 200000")
        textured = texture_quality != "none"
        body: dict[str, Any] = {
            "model": SERIES[series],
            "face_limit": int(face_limit),
            "texture": textured,
            "pbr": textured,
            "auto_size": True,
        }
        if textured:
            body["texture_quality"] = texture_quality
        if smart_low_poly:
            if not series.startswith("h") or int(face_limit) > 20000:
                raise TripoError("smart_low_poly requires h3.1/h3.0 with face_limit <= 20000")
            body["smart_low_poly"] = True
        if model_seed is not None:
            body["model_seed"] = int(model_seed)
        if texture_seed is not None:
            body["texture_seed"] = int(texture_seed)
        if image_path or image_task_id:
            mode = "image"
            body["input"] = image_task_id.strip() or self.client.upload_image(self._image_file(image_path))
            endpoint = "/generation/image-to-model"
        else:
            mode = "text"
            body["prompt"] = prompt.strip()[:1024]
            if negative_prompt.strip():
                body["negative_prompt"] = negative_prompt.strip()[:255]
            endpoint = "/generation/text-to-model"
        estimate = generation_cost(series, mode, texture_quality, smart_low_poly=smart_low_poly)
        return self._start(name=name, kind="model", endpoint=endpoint, body=body, estimate=estimate)

    def retexture_model(
        self, name: str, model_task_id: str, texture_quality: str = "standard", reference_image_path: str = ""
    ) -> dict[str, Any]:
        _check_name(name)
        if not model_task_id.strip() or texture_quality not in ("standard", "detailed", "extreme"):
            raise TripoError("Provide model_task_id and standard/detailed/extreme texture_quality")
        tier = "extreme" if self.quality_profile == "extreme" else texture_quality
        body: dict[str, Any] = {"input": model_task_id.strip(), "model": SERIES["h3.0"], "texture_quality": tier, "pbr": True}
        identity: dict[str, Any] = {**body, "name": name}
        if reference_image_path:
            guide = self._image_file(reference_image_path)
            identity["guide_sha256"] = hashlib.sha256(guide.read_bytes()).hexdigest()
            body["texture_prompt"] = {"image": self.client.upload_image(guide)}
        reuse_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        return self._start(
            name=name,
            kind="retexture",
            endpoint="/models/texture",
            body=body,
            estimate={"standard": 10, "detailed": 20, "extreme": 30}[tier],
            reuse_key=reuse_key,
        )

    def rig_check(self, model_task_id: str) -> dict[str, Any]:
        task_id = self.client.create("/animations/rig-check", {"input": model_task_id})
        with exclusive_file_lock(self._ledger_lock):
            ledger = self._ledger()
            source = ledger["tasks"].get(model_task_id, {})
            ledger["tasks"][task_id] = {
                "name": source.get("name", "rig-check"),
                "kind": "rig_check",
                "label": "",
                "endpoint": "/animations/rig-check",
                "request": {"input": model_task_id},
                "estimate": 0,
                "status": "queued",
                "files": [],
                "created_at": time.time(),
            }
            self._save(ledger)
        return {"task_id": task_id, "estimated_credits": 0}

    def rig(self, name: str, model_task_id: str, rig_type: str = "biped") -> dict[str, Any]:
        body = {"input": model_task_id, "model": RIG_MODEL, "rig_type": rig_type, "spec": "mixamo", "out_format": "glb"}
        return self._start(name=name, kind="rig", endpoint="/animations/rig", body=body, estimate=25)

    def animate(self, name: str, rig_task_id: str, animation: str, in_place: bool = False) -> dict[str, Any]:
        preset = animation.removeprefix("preset:")
        if preset not in RIG_PRESETS:
            raise TripoError("animation must be one of: " + ", ".join(RIG_PRESETS))
        body = {
            "input": rig_task_id,
            "animation": f"preset:{preset}",
            "out_format": "glb",
            "export_with_geometry": False,
            "animate_in_place": bool(in_place),
        }
        return self._start(name=name, kind="animation", endpoint="/animations/retarget", body=body, estimate=10, label=preset)

    def wait(self, task_ids: list[str], timeout_seconds: int = 90) -> dict[str, Any]:
        ids = list(dict.fromkeys(str(item) for item in task_ids))
        if not ids or len(ids) > 50:
            raise TripoError("Provide 1 to 50 task_ids")
        deadline = time.monotonic() + max(5, min(int(timeout_seconds), 240))
        results: dict[str, dict[str, Any]] = {}
        while True:
            remote = self.client.tasks(ids)
            with exclusive_file_lock(self._ledger_lock):
                ledger = self._ledger()
                for task_id in ids:
                    info = remote.get(task_id)
                    entry = ledger["tasks"].get(task_id)
                    if info is None:
                        results[task_id] = {"status": "not_found"}
                        continue
                    status = str(info.get("status") or "unknown")
                    result: dict[str, Any] = {"status": status, "progress": info.get("progress")}
                    if entry is not None:
                        entry["status"] = status if status in _PENDING | {_TERMINAL_OK} else "failed"
                        if status == _TERMINAL_OK and not entry["files"]:
                            entry["credits_consumed"] = info.get("credits_consumed")
                            entry["output"] = {
                                k: v
                                for k, v in (info.get("output") or {}).items()
                                if not isinstance(v, str) or not v.startswith("http")
                            }
                            entry["files"] = self._download(task_id, entry, info.get("output") or {})
                        result |= {
                            "name": entry["name"],
                            "kind": entry["kind"],
                            "files": entry["files"],
                            "credits_consumed": entry.get("credits_consumed"),
                        }
                    if status == _TERMINAL_OK:
                        result["output"] = {
                            k: v
                            for k, v in (info.get("output") or {}).items()
                            if not isinstance(v, str) or not v.startswith("http")
                        }
                    elif status not in _PENDING:
                        result["error"] = " ".join(str(info.get(key) or "") for key in ("error_code", "error_message")).strip()
                    results[task_id] = result
                self._save(ledger)
            if all(item["status"] not in _PENDING for item in results.values()) or time.monotonic() >= deadline:
                break
            time.sleep(3)
        pending = [task_id for task_id, item in results.items() if item["status"] in _PENDING]
        return {"tasks": results, "pending": pending}

    def _download(self, task_id: str, entry: dict[str, Any], output: dict[str, Any]) -> list[str]:
        folder = self.assets / entry["name"]
        if entry["kind"] == "retexture":
            if not re.fullmatch(r"[A-Za-z0-9_-]+", task_id):
                raise TripoError("Invalid task id")
            folder = folder / "textures" / task_id
        files: list[str] = []
        urls = _output_urls(output)
        model_count = sum(key.startswith("model") for key, _url in urls)
        for key, url in urls:
            suffix = Path(urlsplit(url).path).suffix.casefold() or ".bin"
            if key.startswith("model"):
                stem = entry["kind"] if entry["kind"] != "animation" else f"anim-{entry['label']}"
                if model_count > 1:
                    stem += "-" + key.replace("model_urls_", "").replace("model_url", "0")
            else:
                stem = f"{entry['kind']}-{key.replace('_url', '').replace('_', '-')}"
                if entry["kind"] == "animation":
                    stem += f"-{entry['label']}"
            destination = folder / f"{stem}{suffix}"
            self.client.download(url, destination)
            files.append(destination.relative_to(self.game_dir).as_posix())
        (folder / f"{entry['kind']}{'-' + entry['label'] if entry['label'] else ''}.task.json").write_text(
            json.dumps({"task_id": task_id, "request": entry["request"], "files": files}, indent=2) + "\n",
            encoding="utf-8",
        )
        return files

    def optimize(self, path: str, texture_size: int = 1024) -> dict[str, Any]:
        source = (self.game_dir / path).resolve()
        if not source.is_relative_to(self.game_dir) or source.suffix.casefold() != ".glb" or not source.is_file():
            raise TripoError("path must be a .glb file inside game_dir")
        if self.quality_profile == "extreme":
            texture_size = EXTREME_TEXTURE_SIZE
        result = optimize_glb(source, texture_size)
        return {
            "input": path,
            "output": result["output"].relative_to(self.game_dir).as_posix(),
            "input_bytes": result["input_bytes"],
            "output_bytes": result["output_bytes"],
            "skinned": result["skinned"],
        }

    def assets_list(self) -> dict[str, Any]:
        with exclusive_file_lock(self._ledger_lock):
            ledger = self._ledger()
        rows = [
            {
                "task_id": task_id,
                "name": task["name"],
                "kind": task["kind"],
                "label": task["label"],
                "status": task["status"],
                "files": task["files"],
                **({"texture_quality": task["request"].get("texture_quality", "none")} if task["kind"] == "model" else {}),
            }
            for task_id, task in ledger["tasks"].items()
        ]
        return {
            "tasks": rows,
            "run_committed_credits": round(self._committed(ledger), 2),
            "run_budget_credits": self.budget,
        }
