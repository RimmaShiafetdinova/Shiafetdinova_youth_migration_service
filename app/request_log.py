"""Структурированный журнал запросов: одна JSON-строка на запрос.

В журнал НЕ пишутся баллы и подпись города: только размер входа и его короткий хеш,
чтобы можно было найти повторы, не храня содержимое.
"""

from __future__ import annotations

import json
import logging
import logging.config
from datetime import datetime, timezone
from pathlib import Path


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "payload", None) or {"message": record.getMessage()}
        return json.dumps(
            {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "level": record.levelname, **payload},
            ensure_ascii=False,
        )


def setup_logging(log_path: Path, level: str = "INFO") -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {"()": JsonLineFormatter},
            "console": {"format": "%(asctime)s %(name)s %(levelname)s %(message)s"},
        },
        "handlers": {
            "requests_file": {"class": "logging.FileHandler", "filename": str(log_path), "formatter": "json", "encoding": "utf-8"},
            "console": {"class": "logging.StreamHandler", "formatter": "console"},
        },
        "loggers": {
            "service.requests": {"handlers": ["requests_file"], "level": level, "propagate": False},
            "service": {"handlers": ["console"], "level": level, "propagate": False},
        },
    })
    return logging.getLogger("service.requests")
