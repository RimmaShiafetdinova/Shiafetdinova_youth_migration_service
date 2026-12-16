"""Синтетические города со структурой Индекса качества жизни ВЭБ.РФ.

ВАЖНО: это учебные данные, а не реальные значения Индекса. Баллы направлений
и миграция молодежи порождаются известным правилом ниже, поэтому модель на них
восстанавливает это правило. Правило заложено так, чтобы проверять гипотезы ВКР:
- H1: работа, финансы и жилье весят больше, чем комфорт среды;
- H3: «образование есть, работы нет» дополнительно выталкивает молодежь.

Реальные данные подключаются через data/raw/cities.csv (см. ymig/data.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ymig.features import DIRECTION_KEYS

# Вклад направления в сальдо миграции молодежи, на 1 балл отклонения от 50
WEIGHTS: dict[str, float] = {
    "housing": 0.30,
    "work": 0.34,
    "finance": 0.28,
    "health": 0.04,
    "education": 0.10,
    "transport": 0.05,
    "urban": 0.06,
    "ecology": 0.03,
    "safety": 0.03,
    "social": 0.02,
    "leisure": 0.08,
    "family": 0.02,
}
GAP_THRESHOLD = 10.0  # education - work, после которого включается «выталкивание»
GAP_PENALTY = 0.45  # на 1 балл разрыва сверх порога
CLASS_BOUND = 5.0  # |сальдо| <= границы -> «баланс»

# Типы городов: средний уровень баллов и разброс
CLUSTERS = {
    "крупный центр": (62.0, 7.0, 0.15),
    "средний город": (52.0, 8.0, 0.45),
    "малый город": (45.0, 9.0, 0.40),
}


def true_migration(df: pd.DataFrame) -> pd.Series:
    """Сальдо миграции молодежи без шума, условно на 1000 молодых жителей."""
    m = sum(WEIGHTS[k] * (df[k] - 50.0) for k in DIRECTION_KEYS)
    gap = (df["education"] - df["work"] - GAP_THRESHOLD).clip(lower=0)
    return m - GAP_PENALTY * gap


def to_class(migration: pd.Series | np.ndarray) -> np.ndarray:
    m = np.asarray(migration, dtype=float)
    return np.where(m < -CLASS_BOUND, "outflow", np.where(m > CLASS_BOUND, "inflow", "stable"))


def generate_cities(n: int = 270, seed: int = 42, noise_sd: float = 1.5, vuz_share: float = 0.18) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(CLUSTERS)
    probs = np.array([CLUSTERS[c][2] for c in names])
    cluster = rng.choice(names, size=n, p=probs / probs.sum())

    rows = []
    for i, c in enumerate(cluster):
        mean, sd, _ = CLUSTERS[c]
        city_level = rng.normal(mean, sd * 0.6)  # общий уровень города
        scores = rng.normal(city_level, sd, size=len(DIRECTION_KEYS))
        row = {k: float(np.clip(v, 0, 100)) for k, v in zip(DIRECTION_KEYS, scores)}
        # Город-вуз: высокое образование при слабом рынке труда
        if rng.random() < vuz_share:
            row["education"] = float(np.clip(row["education"] + rng.uniform(10, 25), 0, 100))
            row["work"] = float(np.clip(row["work"] - rng.uniform(5, 15), 0, 100))
        row.update(city=f"Город {i + 1:03d}", cluster=c)
        rows.append(row)

    df = pd.DataFrame(rows)[["city", "cluster", *DIRECTION_KEYS]].round(1)
    df["youth_net_migration"] = (true_migration(df) + rng.normal(0, noise_sd, n)).round(2)
    return df


def generate_next_year(n: int = 300, seed: int = 2027, vuz_share: float = 0.75) -> pd.DataFrame:
    """«Следующий год» с поздно пришедшими метками миграции.

    Сдвиг состава: городов-вузов (образование высокое, работы мало) больше,
    чем в обучающих данных. Правило миграции то же самое — меняется только
    распределение входов. Так проверяется, держит ли модель гипотезу H3.
    """
    df = generate_cities(n=n, seed=seed, vuz_share=vuz_share)
    df["city"] = [f"Город N{i + 1:03d}" for i in range(n)]
    return df
