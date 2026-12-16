"""Выгрузка запусков MLflow и Model Registry в artifacts/mlflow_report.md.

    python scripts/mlflow_report.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import EXPERIMENT, REGISTERED_MODEL, setup_mlflow  # noqa: E402


def main() -> None:
    mlflow = setup_mlflow()
    from mlflow import MlflowClient

    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time ASC"])
    cols = {
        "run_id": "run_id", "tags.model_version": "model_version", "tags.role": "role",
        "params.model_type": "model_type", "params.feature_set": "feature_set",
        "metrics.test_macro_f1": "test_macro_f1", "metrics.eval_accuracy": "eval_accuracy",
        "tags.gate": "gate", "tags.data_version": "data_version", "tags.git_commit": "git_commit",
        "tags.airflow_run_id": "airflow_run_id",
    }
    table = runs[[c for c in cols if c in runs.columns]].rename(columns=cols)
    table["run_id"] = table["run_id"].str[:12]

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
    aliases = {v: a for a, v in client.get_registered_model(REGISTERED_MODEL).aliases.items()} if versions else {}

    lines = [
        "# MLflow: эксперимент и реестр", "",
        f"Tracking URI: `{os.getenv('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db')}`, эксперимент `{EXPERIMENT}`.", "",
        "## Запуски", "", table.to_markdown(index=False), "",
        f"## Model Registry: `{REGISTERED_MODEL}`", "",
        "| Версия реестра | model_version | run_id | Алиас |", "| --- | --- | --- | --- |",
    ]
    for v in sorted(versions, key=lambda x: int(x.version)):
        lines.append(f"| {v.version} | {v.tags.get('model_version', '')} | {v.run_id[:12]} | {aliases.get(v.version, '')} |")
    out = ROOT / "artifacts" / "mlflow_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
