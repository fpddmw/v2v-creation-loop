"""Shared contract base helpers, atomic JSON I/O, and schema validation."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar, Mapping, TypeVar

T = TypeVar("T", bound="ContractModel")


class ContractError(ValueError):
    """Raised when a versioned data contract is missing required fields or fails validation."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path | str, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)
    return target


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ContractModel:
    """Base mixin for versioned v2v data contracts."""

    SCHEMA_VERSION: ClassVar[str] = ""

    def validate_schema(self) -> None:
        if getattr(self, "schema_version", None) != self.SCHEMA_VERSION:
            raise ContractError(
                f"Expected schema_version {self.SCHEMA_VERSION!r}, got {getattr(self, 'schema_version', None)!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        if not is_dataclass(self):
            raise TypeError(f"{type(self).__name__} must be a dataclass")
        data = asdict(self)
        data["schema_version"] = self.SCHEMA_VERSION
        return data

    def save(self, path: Path | str) -> Path:
        self.validate_schema()
        return atomic_write_json(path, self.to_dict())

    @classmethod
    def check_schema(cls, data: Mapping[str, Any]) -> None:
        if not isinstance(data, Mapping):
            raise ContractError(f"{cls.__name__} expects a JSON object")
        version = data.get("schema_version")
        if version != cls.SCHEMA_VERSION:
            raise ContractError(
                f"{cls.__name__} expected schema_version {cls.SCHEMA_VERSION!r}, got {version!r}"
            )

    @classmethod
    def from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
        cls.check_schema(data)
        raise NotImplementedError

    @classmethod
    def load(cls: type[T], path: Path | str) -> T:
        return cls.from_dict(read_json(path))
