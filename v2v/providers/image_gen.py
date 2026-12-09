"""Cold-start and reference image generation provider SDK."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import shutil
from typing import Any, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from v2v.contracts.base import atomic_write_json, sha256_file

ANCHOR_SIZE = (640, 352)


@dataclass
class ImageResult:
    imagined_path: Path
    anchor_path: Path
    provider: str
    model: str
    anchor_sha256: str
    request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ImageGenProvider(Protocol):
    name: str

    def preflight(self) -> dict[str, Any]:
        """Validate credentials/inputs for this image generation provider."""
        ...

    def generate(self, prompt: str, out_dir: Path, *, size: str = "1536x1024") -> ImageResult:
        """Generate a landscape image and produce the cropped Matrix-Game `anchor.png` (640x352)."""
        ...


def _read_api_key_file(path: str | Path) -> str:
    """Load an API key from a raw text file or JSON credential file (`OPENAI_API_KEY` / `api_key`)."""
    raw = Path(path).expanduser().resolve(strict=True).read_text(encoding="utf-8").strip()
    if raw.startswith("{"):
        payload = json.loads(raw)
        if isinstance(payload, dict):
            raw = str(payload.get("OPENAI_API_KEY") or payload.get("api_key") or "").strip()
        else:
            raw = ""
    if not raw:
        raise RuntimeError(f"API key file {path} does not contain a non-empty OPENAI_API_KEY")
    return raw


class OpenAIImageProvider:
    name = "openai"

    def __init__(
        self,
        *,
        model: str = "gpt-image-1.5",
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_file: str | Path | None = None,
    ) -> None:
        self.model = model
        resolved_base = base_url or os.environ.get("V2V_IMAGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        self.base_url = (resolved_base or "https://api.openai.com/v1").rstrip("/")
        self._api_key = api_key
        env_key_file = os.environ.get("V2V_IMAGE_API_KEY_FILE", "").strip()
        self._api_key_file = api_key_file or (env_key_file or None)

    @property
    def api_key(self) -> str:
        if self._api_key:
            return self._api_key
        if self._api_key_file:
            return _read_api_key_file(self._api_key_file)
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set V2V_IMAGE_API_KEY_FILE or OPENAI_API_KEY for OpenAI image generation")
        return key

    def preflight(self) -> dict[str, Any]:
        _ = self.api_key
        return {"ok": True, "provider": self.name, "model": self.model, "base_url": self.base_url}

    def generate(self, prompt: str, out_dir: Path, *, size: str = "1536x1024") -> ImageResult:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        settings = {"model": self.model, "prompt": prompt, "size": size, "quality": "medium", "n": 1}
        atomic_write_json(out_dir / "image_request.json", settings)
        request = Request(
            f"{self.base_url}/images/generations",
            data=json.dumps(settings).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=300) as response:
                request_id = response.headers.get("x-request-id")
                payload = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Image inference failed with HTTP {exc.code}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach the image generation endpoint: {exc.reason}") from exc

        raw = base64.b64decode(payload["data"][0]["b64_json"], validate=True)
        imagined = out_dir / "imagined.png"
        anchor = out_dir / "anchor.png"
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            rgb.save(imagined)
            ImageOps.fit(rgb, ANCHOR_SIZE).save(anchor)
        digest = sha256_file(anchor)
        atomic_write_json(
            out_dir / "image_result.json",
            {"model": self.model, "provider": self.name, "request_id": request_id, "anchor_sha256": digest},
        )
        return ImageResult(
            imagined_path=imagined,
            anchor_path=anchor,
            provider=self.name,
            model=self.model,
            anchor_sha256=digest,
            request_id=request_id,
        )


class LocalImageProvider:
    """Wrap an existing local PNG/JPEG as the Matrix-Game anchor without remote inference."""

    name = "local"

    def __init__(self, source_image: Path | str) -> None:
        self.source_image = Path(source_image).resolve(strict=True)

    def preflight(self) -> dict[str, Any]:
        return {"ok": self.source_image.is_file(), "provider": self.name, "source_image": str(self.source_image)}

    def generate(self, prompt: str, out_dir: Path, *, size: str = "1536x1024") -> ImageResult:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        imagined = out_dir / "imagined.png"
        anchor = out_dir / "anchor.png"
        with Image.open(self.source_image) as image:
            rgb = image.convert("RGB")
            rgb.save(imagined)
            ImageOps.fit(rgb, ANCHOR_SIZE).save(anchor)
        digest = sha256_file(anchor)
        atomic_write_json(
            out_dir / "image_result.json",
            {"model": "local-image", "provider": self.name, "source": str(self.source_image), "anchor_sha256": digest},
        )
        return ImageResult(
            imagined_path=imagined,
            anchor_path=anchor,
            provider=self.name,
            model="local-image",
            anchor_sha256=digest,
        )
