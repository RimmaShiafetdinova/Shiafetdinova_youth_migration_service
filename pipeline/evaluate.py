"""Шаг evaluate: метрики на отложенной выборке и на версионированном eval-наборе.

Вход:  artifacts/models/<v>/model.joblib, data/processed/test.csv, eval/eval_cases_v1.jsonl.
Выход: artifacts/models/<v>/{metrics.json, eval_predictions.csv, errors.csv, confusion_matrix.png}.
Все метрики и артефакты пишутся в MLflow run, открытый шагом train.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from pipeline.common import resolve_version, EVAL_FILE, PROCESSED, model_dir, read_json, setup_mlflow, write_json  # noqa: E402
from ymig.data import file_sha256  # noqa: E402
from ymig.features import CLASSES, build_features  # noqa: E402
from ymig.predict import predict_one  # noqa: E402
from ymig.schemas import CityScores  # noqa: E402


def load_eval(path: Path = EVAL_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_eval_set(estimator, meta: dict, cases: list[dict]) -> pd.DataFrame:
    rows = []
    for case in cases:
        try:
            scores = CityScores.model_validate(case["input"])
        except ValidationError as e:
            predicted, detail = "reject", e.errors()[0]["msg"]
        else:
            predicted, detail = predict_one(estimator, meta, scores)["predicted_class"], ""
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "expected": case["expected"],
            "predicted": predicted,
            "correct": predicted == case["expected"],
            "detail": detail,
            "note": case.get("note", ""),
        })
    return pd.DataFrame(rows)


def run(model_version: str) -> dict:
    out = model_dir(model_version)
    meta = read_json(out / "meta.json")
    estimator = joblib.load(out / "model.joblib")
    test = pd.read_csv(PROCESSED / "test.csv")

    y_true = test["label"]
    y_pred = estimator.predict(build_features(test, meta["feature_set"]))
    report = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)

    eval_df = run_eval_set(estimator, meta, load_eval())
    valid = eval_df[eval_df["expected"] != "reject"]
    invalid = eval_df[eval_df["expected"] == "reject"]

    metrics = {
        "test_macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
        **{f"test_f1_{c}": round(report[c]["f1-score"], 4) for c in CLASSES},
        "eval_accuracy": round(float(valid["correct"].mean()), 4),
        "eval_borderline_accuracy": round(float(valid[valid["category"] == "borderline"]["correct"].mean()), 4),
        "eval_invalid_rejected_share": round(float(invalid["correct"].mean()), 4),
        "eval_cases": len(eval_df),
    }

    # Ошибки на тесте: для разбора в отчете
    errors = test.loc[y_true != y_pred, ["city", "cluster", "youth_net_migration", "label"]].copy()
    errors["predicted"] = y_pred[y_true != y_pred]
    errors.to_csv(out / "errors.csv", index=False)
    eval_df.to_csv(out / "eval_predictions.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_version}: macro-F1 {metrics['test_macro_f1']}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    eval_meta = {"eval_file": EVAL_FILE.name, "eval_sha256": file_sha256(EVAL_FILE)}
    write_json(out / "metrics.json", {**metrics, **eval_meta})

    mlflow = setup_mlflow()
    with mlflow.start_run(run_id=meta["mlflow_run_id"]):
        import mlflow.sklearn
        from mlflow.models import infer_signature

        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.set_tags({"eval_sha256": eval_meta["eval_sha256"][:12]})
        for name in ["metrics.json", "errors.csv", "eval_predictions.csv", "confusion_matrix.png", "meta.json"]:
            mlflow.log_artifact(str(out / name), artifact_path="evaluation")
        X_example = build_features(test.head(3), meta["feature_set"])
        mlflow.sklearn.log_model(
            estimator,
            name="model",
            signature=infer_signature(X_example, estimator.predict(X_example)),
            input_example=X_example,
            # Модель обучена в этом же запуске, поэтому доверяем ровно одному типу —
            # хранилищу узлов деревьев sklearn. Остальные типы skops проверяет как обычно.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    print(
        f"evaluate: {model_version} test_macro_f1={metrics['test_macro_f1']} "
        f"eval_accuracy={metrics['eval_accuracy']} invalid_rejected={metrics['eval_invalid_rejected_share']}"
    )
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--model-version")
    g.add_argument("--model-config", help="путь к конфигу модели; версия берется из него")
    run(resolve_version(p.parse_args()))


if __name__ == "__main__":
    main()
