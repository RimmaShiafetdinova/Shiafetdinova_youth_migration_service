"""Шаг validate: quality gate по configs/gate.yaml.

Вход:  artifacts/models/<v>/metrics.json, метрики текущего выпуска (releases/current.json).
Выход: artifacts/models/<v>/gate_result.json; код возврата 1, если выпуск заблокирован.
"""

from __future__ import annotations

import argparse
import sys

from pipeline.common import resolve_version, GATE_CONFIG, load_yaml, model_dir, read_json, setup_mlflow, write_json
from pipeline.releases import current_metrics, state
from ymig.data import file_sha256
from ymig.gate import check_gate


def run(model_version: str) -> dict:
    out = model_dir(model_version)
    metrics = read_json(out / "metrics.json")
    meta = read_json(out / "meta.json")
    rules = load_yaml(GATE_CONFIG)
    champion = state()["current"]
    result = check_gate(metrics, rules, current_metrics())

    gate = {
        **result.to_dict(),
        "model_version": model_version,
        "compared_with": champion,
        "metrics_sha256": file_sha256(out / "metrics.json"),
        "gate_config_sha256": file_sha256(GATE_CONFIG),
        "mlflow_run_id": meta["mlflow_run_id"],
    }
    write_json(out / "gate_result.json", gate)

    mlflow = setup_mlflow()
    with mlflow.start_run(run_id=meta["mlflow_run_id"]):
        mlflow.set_tags({"gate": "passed" if result.passed else "blocked", "gate_compared_with": str(champion)})
        mlflow.log_artifact(str(out / "gate_result.json"), artifact_path="evaluation")

    status = "PASSED" if result.passed else "BLOCKED"
    print(f"validate: {model_version} quality gate {status}")
    for c in result.checks:
        print(f"  [{'ok' if c['passed'] else 'FAIL'}] {c['rule']} -> {c['value']}")
    return gate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--model-version")
    g.add_argument("--model-config", help="путь к конфигу модели; версия берется из него")
    gate = run(resolve_version(p.parse_args()))
    sys.exit(0 if gate["passed"] else 1)


if __name__ == "__main__":
    main()
