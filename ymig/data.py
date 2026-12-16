"""Источник данных: реальная выгрузка, если она есть, иначе синтетика."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ymig.features import DIRECTION_KEYS
from ymig.synthetic import CLASS_BOUND, generate_cities, to_class

TARGET = "youth_net_migration"
REQUIRED = ["city", *DIRECTION_KEYS, TARGET]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_sha256(df: pd.DataFrame) -> str:
    """Хеш содержимого таблицы, не зависящий от формата файла."""
    payload = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.sha256(payload).hexdigest()


def load_source(raw_path: str | Path, n: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Возвращает таблицу городов и описание источника для lineage."""
    raw_path = Path(raw_path)
    if raw_path.exists():
        df = pd.read_csv(raw_path)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"В {raw_path} не хватает колонок: {missing}")
        source = {"kind": "real", "path": str(raw_path), "file_sha256": file_sha256(raw_path)}
    else:
        df = generate_cities(n=n, seed=seed)
        source = {"kind": "synthetic", "generator": "ymig.synthetic.generate_cities", "n": n, "seed": seed}
    return df, source


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Отбрасывает строки с пропусками и баллами вне 0–100, сообщает сколько."""
    bad = df[DIRECTION_KEYS].isna().any(axis=1) | ~df[DIRECTION_KEYS].apply(lambda s: s.between(0, 100)).all(axis=1)
    bad |= df[TARGET].isna()
    if bad.all():
        raise ValueError("После проверки не осталось ни одной строки")
    return df.loc[~bad].reset_index(drop=True)


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["label"] = to_class(out[TARGET])
    return out


__all__ = ["CLASS_BOUND", "TARGET", "add_label", "file_sha256", "frame_sha256", "load_source", "validate_frame"]
