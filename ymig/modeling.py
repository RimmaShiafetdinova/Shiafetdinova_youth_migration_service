"""Построение модели из конфига. Список моделей ограничен намеренно."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_estimator(model_type: str, params: dict, seed: int):
    params = dict(params or {})
    if model_type == "logreg":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed, **params)),
        ])
    if model_type == "gboost":
        return GradientBoostingClassifier(random_state=seed, **params)
    if model_type == "dummy":
        return DummyClassifier(**params)
    raise ValueError(f"Неизвестный model_type: {model_type}")


def feature_importance(estimator, feature_names: list[str]) -> dict[str, float]:
    """Нормированная важность признаков для объяснения ответа сервиса."""
    import numpy as np

    if isinstance(estimator, Pipeline):
        clf = estimator.named_steps["clf"]
        raw = np.abs(clf.coef_).mean(axis=0)
    elif hasattr(estimator, "feature_importances_"):
        raw = estimator.feature_importances_
    else:
        raw = np.ones(len(feature_names))
    total = float(np.sum(raw)) or 1.0
    return {f: round(float(v) / total, 4) for f, v in zip(feature_names, raw)}
