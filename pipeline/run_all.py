"""Весь pipeline одной командой: prepare -> train -> evaluate -> validate -> publish.

    python -m pipeline.run_all --model-config configs/models/candidate_lr.yaml

Если gate не пройден, publish не выполняется и команда завершается с кодом 1.
"""

from __future__ import annotations

import argparse
import sys

from pipeline import evaluate, prepare, publish, train, validate
from pipeline.common import ROOT, load_yaml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-config", default=str(ROOT / "configs" / "data.yaml"))
    p.add_argument("--model-config", required=True)
    p.add_argument("--no-publish", action="store_true", help="только оценка и gate, без выпуска")
    args = p.parse_args()

    version = load_yaml(args.model_config)["model_version"]
    prepare.run(args.data_config)
    train.run(args.model_config)
    evaluate.run(version)
    gate = validate.run(version)
    if not gate["passed"]:
        print(f"run_all: {version} заблокирована quality gate, publish пропущен")
        sys.exit(1)
    if not args.no_publish:
        publish.run(version)


if __name__ == "__main__":
    main()
