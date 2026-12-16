"""Шаг publish: выпускает версию только после пройденного gate.

Вход:  artifacts/models/<v>/ с gate_result.json (passed=true для тех же metrics.json).
Выход: releases/<v>/ (неизменяемая копия), releases/current.json,
       версия в MLflow Model Registry с алиасом champion.
Повтор для уже выпущенной версии ничего не ломает: копия не перезаписывается.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from pipeline.common import resolve_version, REGISTERED_MODEL, RELEASES, model_dir, read_json, setup_mlflow, write_json
from pipeline.releases import set_current, state
from ymig.data import file_sha256

FILES = ["model.joblib", "meta.json", "metrics.json", "gate_result.json", "confusion_matrix.png"]


class PublishBlocked(RuntimeError):
    pass


def run(model_version: str) -> dict:
    src = model_dir(model_version)
    gate_path = src / "gate_result.json"
    if not gate_path.exists():
        raise PublishBlocked("Нет gate_result.json: сначала запустите validate")
    gate = read_json(gate_path)
    if not gate["passed"]:
        raise PublishBlocked(f"Quality gate не пройден для {model_version}: выпуск запрещен")
    if gate["metrics_sha256"] != file_sha256(src / "metrics.json"):
        raise PublishBlocked("metrics.json изменился после validate: запустите validate заново")

    target = RELEASES / model_version
    if target.exists():
        if file_sha256(target / "model.joblib") != file_sha256(src / "model.joblib"):
            raise PublishBlocked(
                f"Выпуск {model_version} уже существует с другой моделью. Выпуски неизменяемы: "
                "поднимите model_version в конфиге."
            )
        print(f"publish: {model_version} уже выпущена, копию не трогаю")
    else:
        RELEASES.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=RELEASES, prefix=".publish-"))
        for name in FILES:
            shutil.copy2(src / name, tmp / name)
        tmp.rename(target)

    meta = read_json(target / "meta.json")
    release_info_path = target / "release.json"
    if release_info_path.exists():
        info = read_json(release_info_path)
    else:
        mlflow = setup_mlflow()
        from mlflow import MlflowClient

        registered = mlflow.register_model(f"runs:/{meta['mlflow_run_id']}/model", REGISTERED_MODEL)
        client = MlflowClient()
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", registered.version)
        client.set_model_version_tag(REGISTERED_MODEL, registered.version, "model_version", model_version)
        client.set_model_version_tag(REGISTERED_MODEL, registered.version, "data_version", meta["data_version"])
        info = {
            "model_version": model_version,
            "registered_model": REGISTERED_MODEL,
            "registry_version": registered.version,
            "mlflow_run_id": meta["mlflow_run_id"],
            "model_sha256": file_sha256(target / "model.joblib"),
        }
        write_json(release_info_path, info)

    if state()["current"] != model_version:
        set_current(model_version, reason="publish after passed quality gate")
    print(f"publish: current={model_version} registry={info['registered_model']} v{info['registry_version']} (alias champion)")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--model-version")
    g.add_argument("--model-config", help="путь к конфигу модели; версия берется из него")
    try:
        run(resolve_version(p.parse_args()))
    except PublishBlocked as e:
        print(f"publish: BLOCKED — {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
