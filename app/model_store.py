"""Загрузка выпущенной модели: адаптер между сервисом и releases/."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib

from ymig.predict import predict_one
from ymig.schemas import CityScores


class ModelNotAvailable(RuntimeError):
    pass


@dataclass
class LoadedModel:
    estimator: object
    meta: dict
    release: dict
    metrics: dict

    @property
    def version(self) -> str:
        return self.meta["model_version"]

    def predict(self, scores: CityScores) -> dict:
        return predict_one(self.estimator, self.meta, scores)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_release(releases_dir: Path, pinned: str | None = None) -> LoadedModel:
    version = pinned or _read(releases_dir / "current.json").get("current")
    if not version:
        raise ModelNotAvailable(f"Нет выпущенной версии в {releases_dir}: запустите pipeline")
    folder = releases_dir / version
    if not (folder / "model.joblib").exists():
        raise ModelNotAvailable(f"Выпуск {version} не найден в {releases_dir}")
    # Загружаем только собственные выпуски из releases/, созданные шагом publish
    return LoadedModel(
        estimator=joblib.load(folder / "model.joblib"),
        meta=_read(folder / "meta.json"),
        release=_read(folder / "release.json"),
        metrics=_read(folder / "metrics.json"),
    )
