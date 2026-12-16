"""Тестовые фикстуры: маленький выпуск модели во временной папке, без MLflow и сети."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings
from ymig.data import add_label
from ymig.features import FEATURE_SETS, build_features
from ymig.modeling import build_estimator, feature_importance
from ymig.synthetic import generate_cities

VALID = {
    "housing": 40, "work": 38, "finance": 42, "health": 55, "education": 60, "transport": 50,
    "urban": 52, "ecology": 58, "safety": 60, "social": 50, "leisure": 45, "family": 50,
}


def make_release(root: Path, version: str = "test-v1", feature_set: str = "directions_gap_v2") -> Path:
    df = add_label(generate_cities(n=150, seed=1))
    model = build_estimator("logreg", {"C": 1.0}, seed=1).fit(build_features(df, feature_set), df["label"])
    folder = root / version
    folder.mkdir(parents=True)
    joblib.dump(model, folder / "model.joblib")
    meta = {
        "model_version": version, "model_type": "logreg", "feature_set": feature_set,
        "feature_importance": feature_importance(model, FEATURE_SETS[feature_set]),
        "train_means": build_features(df, "directions_v1").mean().to_dict(),
        "data_version": "test", "data_source": {"kind": "synthetic"}, "git_commit": "test", "mlflow_run_id": "none",
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps({"test_macro_f1": 0.9}), encoding="utf-8")
    (root / "current.json").write_text(json.dumps({"current": version, "history": []}), encoding="utf-8")
    return folder


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    releases = tmp_path / "releases"
    make_release(releases)
    return Settings(releases_dir=releases, model_version=None, log_path=tmp_path / "requests.jsonl",
                    log_level="INFO", max_body_bytes=4096)


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def valid_payload() -> dict:
    return dict(VALID)
