"""Шаг train: обучает модель по конфигу и открывает MLflow run.

Вход:  data/processed/*, configs/models/<name>.yaml.
Выход: artifacts/models/<model_version>/{model.joblib, meta.json}.
Каждый запуск — новый MLflow run; run_id записывается в meta.json,
дальше evaluate/validate/publish пишут в тот же run.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pipeline.common import MODELS, PROCESSED, load_yaml, model_dir, read_json, replace_dir, setup_mlflow, write_json
from ymig.features import FEATURE_SETS, build_features
from ymig.lineage import command_line, git_commit, package_versions
from ymig.modeling import build_estimator, feature_importance


def run(model_config: str | Path) -> dict:
    cfg = load_yaml(model_config)
    manifest = read_json(PROCESSED / "manifest.json")
    train = pd.read_csv(PROCESSED / "train.csv")

    X = build_features(train, cfg["feature_set"])
    y = train["label"].copy()
    noise = (cfg.get("fault_injection") or {}).get("train_label_noise", 0.0)
    if noise:
        # Только для сценария деградации: портим долю меток, как при сломанной склейке данных
        rng = np.random.default_rng(cfg["seed"])
        broken = rng.random(len(y)) < noise
        y[broken] = rng.choice(sorted(y.unique()), size=int(broken.sum()))
        print(f"train: FAULT INJECTION — заменено {int(broken.sum())} меток из {len(y)}")
    estimator = build_estimator(cfg["model_type"], cfg.get("params"), seed=cfg["seed"])
    estimator.fit(X, y)

    mlflow = setup_mlflow()
    run_name = f"{cfg['model_version']}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    with mlflow.start_run(run_name=run_name) as active:
        run_id = active.info.run_id
        mlflow.log_params({
            "model_type": cfg["model_type"],
            "feature_set": cfg["feature_set"],
            "n_features": len(FEATURE_SETS[cfg["feature_set"]]),
            "seed": cfg["seed"],
            "fault_train_label_noise": noise,
            **{f"param.{k}": v for k, v in (cfg.get("params") or {}).items()},
        })
        mlflow.set_tags({
            "model_version": cfg["model_version"],
            "role": cfg.get("role", "candidate"),
            "git_commit": git_commit(),
            "data_version": manifest["data_version"],
            "data_source": manifest["source"]["kind"],
            "eval_version": "eval_cases_v1",
            "airflow_run_id": os.getenv("AIRFLOW_RUN_ID", "manual"),
            "command": command_line(),
            **{f"env.{k}": v for k, v in package_versions().items()},
        })
        mlflow.log_artifact(str(model_config), artifact_path="config")

    meta = {
        "model_version": cfg["model_version"],
        "role": cfg.get("role", "candidate"),
        "model_type": cfg["model_type"],
        "feature_set": cfg["feature_set"],
        "features": FEATURE_SETS[cfg["feature_set"]],
        "params": cfg.get("params") or {},
        "seed": cfg["seed"],
        "fault_injection": cfg.get("fault_injection") or {},
        "description": cfg.get("description", ""),
        "classes": list(estimator.classes_),
        "feature_importance": feature_importance(estimator, FEATURE_SETS[cfg["feature_set"]]),
        "train_means": build_features(train, "directions_v1").mean().round(2).to_dict(),
        "data_version": manifest["data_version"],
        "data_sha256": manifest["data_sha256"],
        "data_source": manifest["source"],
        "git_commit": git_commit(),
        "environment": package_versions(),
        "mlflow_run_id": run_id,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=MODELS, prefix=".train-"))
    try:
        joblib.dump(estimator, tmp / "model.joblib")
        write_json(tmp / "meta.json", meta)
        replace_dir(tmp, model_dir(cfg["model_version"]))
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"train: {cfg['model_version']} ({cfg['model_type']}, {cfg['feature_set']}) run_id={run_id}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-config", required=True)
    run(p.parse_args().model_config)


if __name__ == "__main__":
    main()
