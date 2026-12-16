"""Настройки сервиса из переменных окружения (образец — .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    releases_dir: Path
    model_version: str | None  # закрепить версию вручную; пусто — брать current.json
    log_path: Path
    log_level: str
    max_body_bytes: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            releases_dir=Path(os.getenv("RELEASES_DIR", ROOT / "releases")),
            model_version=os.getenv("MODEL_VERSION") or None,
            log_path=Path(os.getenv("REQUEST_LOG_PATH", ROOT / "logs" / "requests.jsonl")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            max_body_bytes=int(os.getenv("MAX_BODY_BYTES", "4096")),
        )
