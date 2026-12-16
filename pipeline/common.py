"""Общие пути, загрузка конфигов, атомарная запись и настройка MLflow."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import yaml

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "artifacts" / "models"
RELEASES = Path(os.getenv("RELEASES_DIR", ROOT / "releases"))
EVAL_FILE = ROOT / "eval" / "eval_cases_v1.jsonl"
GATE_CONFIG = ROOT / "configs" / "gate.yaml"

EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "youth-migration")
REGISTERED_MODEL = os.getenv("MLFLOW_REGISTERED_MODEL", "youth-migration-classifier")


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: dict) -> None:
    """Пишет JSON атомарно: при сбое старый файл остается целым."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def replace_dir(tmp_dir: Path, target: Path) -> None:
    """Подменяет папку целиком: читатель видит либо старую, либо новую версию."""
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = target.with_name(target.name + ".old")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    tmp_dir.rename(target)
    if backup.exists():
        shutil.rmtree(backup)


def model_dir(model_version: str) -> Path:
    return MODELS / model_version


def setup_mlflow():
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def resolve_version(args) -> str:
    """--model-version или --model-config -> версия модели."""
    if getattr(args, "model_version", None):
        return args.model_version
    return load_yaml(args.model_config)["model_version"]
