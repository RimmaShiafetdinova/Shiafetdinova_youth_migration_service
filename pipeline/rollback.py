"""Откат: переключает current.json и алиас champion на предыдущую или указанную версию.

После отката перезапустите сервис (или контейнер) и повторите smoke-test:
    python -m pipeline.rollback            # на предыдущую версию
    python -m pipeline.rollback --to candidate-v2
"""

from __future__ import annotations

import argparse

from pipeline.common import REGISTERED_MODEL, RELEASES, read_json, setup_mlflow
from pipeline.releases import set_current, state


def previous_version() -> str:
    st = state()
    for entry in reversed(st["history"]):
        if entry["version"] == st["current"] and entry["previous"]:
            return entry["previous"]
    raise SystemExit("Нет предыдущей версии для отката")


def run(to: str | None = None) -> dict:
    target = to or previous_version()
    st = set_current(target, reason=f"rollback from {state()['current']}")

    info_path = RELEASES / target / "release.json"
    if info_path.exists():
        info = read_json(info_path)
        setup_mlflow()
        from mlflow import MlflowClient

        MlflowClient().set_registered_model_alias(REGISTERED_MODEL, "champion", info["registry_version"])
        print(f"rollback: алиас champion -> {REGISTERED_MODEL} v{info['registry_version']}")
    print(f"rollback: current={st['current']}. Перезапустите сервис и выполните smoke-test.")
    return st


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--to", default=None, help="версия для возврата; по умолчанию предыдущая")
    run(p.parse_args().to)


if __name__ == "__main__":
    main()
