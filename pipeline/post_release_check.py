"""Пострелизная проверка качества на поздно пришедших метках.

Метки миграции молодежи приходят с задержкой (статистика за год публикуется позже),
поэтому качество выпущенной версии проверяется на новой партии городов, когда метки
появились. Предыдущая выпущенная версия оценивается на той же партии для сравнения.

Вход:  releases/current.json и история выпусков; партия с метками:
       data/raw/delayed_labels.csv, если есть, иначе синтетический «следующий год».
Выход: artifacts/monitoring/post_release_<version>.json; код 1 = рекомендован откат.

    python -m pipeline.post_release_check
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from pipeline.common import RELEASES, ROOT, load_yaml, read_json, write_json
from pipeline.releases import state
from ymig.data import add_label, frame_sha256, validate_frame
from ymig.features import build_features
from ymig.synthetic import generate_next_year

DELAYED = ROOT / "data" / "raw" / "delayed_labels.csv"


def load_batch() -> tuple[pd.DataFrame, str]:
    if DELAYED.exists():
        return add_label(validate_frame(pd.read_csv(DELAYED))), "real"
    return add_label(generate_next_year()), "synthetic-next-year"


def previous_release(current: str) -> str | None:
    """Последняя выпущенная версия до текущей (не считая откатов на текущую)."""
    for entry in reversed(state()["history"]):
        if entry["version"] == current and entry["previous"] and entry["previous"] != current:
            return entry["previous"]
    return None


def score(version: str, batch: pd.DataFrame) -> tuple[float, pd.Series]:
    meta = read_json(RELEASES / version / "meta.json")
    pred = joblib.load(RELEASES / version / "model.joblib").predict(build_features(batch, meta["feature_set"]))
    return round(f1_score(batch["label"], pred, average="macro"), 4), pd.Series(pred, index=batch.index)


def run() -> dict:
    rules = load_yaml(ROOT / "configs" / "monitoring.yaml")["post_release"]
    version = state()["current"]
    if not version:
        raise SystemExit("Нет выпущенной версии")
    at_release = read_json(RELEASES / version / "metrics.json")["test_macro_f1"]

    batch, kind = load_batch()
    f1, pred = score(version, batch)
    drop = round(at_release - f1, 4)
    vuz = (batch["education"] - batch["work"]) > 10

    prev = previous_release(version)
    prev_f1 = score(prev, batch)[0] if prev else None

    reasons = []
    if f1 < rules["min_macro_f1"]:
        reasons.append(f"macro-F1 {f1} < {rules['min_macro_f1']}")
    if drop > rules["max_drop_vs_release"]:
        reasons.append(f"падение {drop} относительно выпуска > {rules['max_drop_vs_release']}")
    if prev_f1 is not None and prev_f1 - f1 > rules["max_gap_vs_previous"]:
        reasons.append(f"предыдущая версия {prev} лучше на {round(prev_f1 - f1, 4)} > {rules['max_gap_vs_previous']}")

    result = {
        "version": version,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch_kind": kind,
        "batch_rows": len(batch),
        "batch_sha256": frame_sha256(batch)[:12],
        "share_edu_above_work_10": round(float(vuz.mean()), 3),
        "macro_f1_at_release": at_release,
        "macro_f1_delayed": f1,
        "drop_vs_release": drop,
        "macro_f1_vuz_towns": round(f1_score(batch.loc[vuz, "label"], pred[vuz], average="macro"), 4),
        "previous_version": prev,
        "previous_macro_f1_delayed": prev_f1,
        "decision": "rollback" if reasons else "keep",
        "rollback_to": prev if reasons else None,
        "reasons": reasons,
        "rules": rules,
    }
    write_json(ROOT / "artifacts" / "monitoring" / f"post_release_{version}.json", result)

    print(f"post_release_check: {version} macro-F1 на поздних метках {f1} (при выпуске {at_release}); "
          f"доля городов-вузов {result['share_edu_above_work_10']}")
    if prev:
        print(f"  предыдущая версия {prev} на той же партии: {prev_f1}")
    print(f"  решение: {result['decision'].upper()}")
    for r in reasons:
        print(f"  причина: {r}")
    if reasons and prev:
        print(f"  команда отката: python -m pipeline.rollback --to {prev}")
    return result


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.exit(1 if run()["decision"] == "rollback" else 0)


if __name__ == "__main__":
    main()
