"""Реестр выпусков на диске: releases/<version>/ и releases/current.json.

current.json хранит текущую версию и историю выпусков, по ней сервис
выбирает модель, а rollback переключает версию назад.
"""

from __future__ import annotations

from pathlib import Path

from pipeline.common import RELEASES, read_json, write_json

STATE = "current.json"


def state(releases: Path = RELEASES) -> dict:
    path = releases / STATE
    return read_json(path) if path.exists() else {"current": None, "history": []}


def current_metrics(releases: Path = RELEASES) -> dict | None:
    cur = state(releases)["current"]
    if not cur:
        return None
    path = releases / cur / "metrics.json"
    return read_json(path) if path.exists() else None


def set_current(version: str, reason: str, releases: Path = RELEASES) -> dict:
    from datetime import datetime, timezone

    st = state(releases)
    if not (releases / version / "model.joblib").exists():
        raise FileNotFoundError(f"Выпуска {version} нет в {releases}")
    st["history"].append({
        "version": version,
        "previous": st["current"],
        "reason": reason,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    st["current"] = version
    write_json(releases / STATE, st)
    return st
