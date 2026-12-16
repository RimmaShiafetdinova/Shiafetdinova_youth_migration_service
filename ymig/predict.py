"""Инференс одной записи: используется сервисом и шагом evaluate одинаково."""

from __future__ import annotations

import pandas as pd

from ymig.features import CLASS_NAMES_RU, DIRECTION_KEYS, DIRECTIONS, build_features
from ymig.schemas import CityScores


def predict_one(estimator, meta: dict, scores: CityScores, top_k: int = 3) -> dict:
    row = pd.DataFrame([scores.model_dump(include=set(DIRECTION_KEYS))])[DIRECTION_KEYS]
    X = build_features(row, meta["feature_set"])
    proba = estimator.predict_proba(X)[0]
    classes = list(estimator.classes_)
    best = classes[int(proba.argmax())]

    # Объяснение: важные для модели направления, где город ниже среднего по обучающей выборке
    importance = meta.get("feature_importance", {})
    means = meta.get("train_means", {})
    drag = []
    for key in DIRECTION_KEYS:
        gap = means.get(key, 50.0) - row.iloc[0][key]
        weight = importance.get(key, 0.0)
        if gap > 0 and weight > 0:
            drag.append((weight * gap, key, round(float(gap), 1)))
    drag.sort(reverse=True)

    return {
        "predicted_class": best,
        "predicted_label_ru": CLASS_NAMES_RU[best],
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        "weak_directions": [
            {"direction": key, "name": DIRECTIONS[key], "below_average_by": gap}
            for _, key, gap in drag[:top_k]
        ],
    }
