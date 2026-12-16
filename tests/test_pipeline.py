"""Шаги данных: воспроизводимость prepare и признаки."""

from __future__ import annotations

import pandas as pd

from ymig.data import add_label, frame_sha256, validate_frame
from ymig.features import FEATURE_SETS, build_features
from ymig.synthetic import generate_cities, to_class


def test_synthetic_is_deterministic():
    assert frame_sha256(generate_cities(50, seed=3)) == frame_sha256(generate_cities(50, seed=3))
    assert frame_sha256(generate_cities(50, seed=3)) != frame_sha256(generate_cities(50, seed=4))


def test_validate_frame_drops_bad_rows():
    df = generate_cities(20, seed=1)
    df.loc[0, "work"] = 140
    df.loc[1, "housing"] = None
    assert len(validate_frame(df)) == 18


def test_class_bounds():
    assert list(to_class(pd.Series([-10, -5, 0, 5, 10]))) == ["outflow", "stable", "stable", "stable", "inflow"]


def test_feature_sets_shapes():
    df = add_label(generate_cities(10, seed=1))
    for name, cols in FEATURE_SETS.items():
        X = build_features(df, name)
        assert list(X.columns) == cols
        assert not X.isna().any().any()
    assert (build_features(df, "directions_gap_v2")["edu_work_gap"] >= 0).all()
