"""Признаки: 12 направлений Индекса качества жизни ВЭБ.РФ и версии наборов признаков.

Версия набора признаков — аналог «версии промпта» для ML-варианта проекта:
она фиксируется в конфиге, в метаданных модели, в MLflow и в ответе сервиса.
"""

from __future__ import annotations

import pandas as pd

# Ключ колонки -> название направления в Индексе качества жизни ВЭБ.РФ
DIRECTIONS: dict[str, str] = {
    "housing": "Жилье",
    "work": "Работа и свое дело",
    "finance": "Финансовое благополучие",
    "health": "Здоровье",
    "education": "Образование и развитие",
    "transport": "Транспорт",
    "urban": "Благоустройство",
    "ecology": "Экология",
    "safety": "Безопасность",
    "social": "Социальная защита",
    "leisure": "Спорт, культура и досуг",
    "family": "Семья (народосбережение)",
}
DIRECTION_KEYS: list[str] = list(DIRECTIONS)

CLASSES: list[str] = ["outflow", "stable", "inflow"]
CLASS_NAMES_RU: dict[str, str] = {
    "outflow": "отток молодежи",
    "stable": "баланс",
    "inflow": "приток молодежи",
}

# Версии наборов признаков. Меняете состав — заводите новую версию, старую не правите.
FEATURE_SETS: dict[str, list[str]] = {
    # baseline: один итоговый балл, как в обычном рейтинге «место города»
    "total_only_v1": ["total_index"],
    # все 12 направлений без преобразований
    "directions_v1": DIRECTION_KEYS,
    # 12 направлений + разрыв «образование есть, работы нет» (гипотеза H3 из ВКР)
    "directions_gap_v2": DIRECTION_KEYS + ["edu_work_gap"],
}


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет производные признаки. Не меняет исходный DataFrame."""
    out = df.copy()
    out["total_index"] = out[DIRECTION_KEYS].mean(axis=1)
    # Положительный разрыв: образование выше работы. Отрицательный не важен для гипотезы.
    out["edu_work_gap"] = (out["education"] - out["work"]).clip(lower=0)
    return out


def build_features(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Неизвестный набор признаков: {feature_set}. Есть: {list(FEATURE_SETS)}")
    return add_derived(df)[FEATURE_SETS[feature_set]]
