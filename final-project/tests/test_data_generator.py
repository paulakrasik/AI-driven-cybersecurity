"""Unit tests for synthetic data reproducibility, schema validity, and zero data leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, META_COLUMNS
from src.data_generator import generate_all_splits, verify_no_leakage


def test_deterministic_generation() -> None:
    splits_a = generate_all_splits(seed=42)
    splits_b = generate_all_splits(seed=42)
    assert list(splits_a.keys()) == list(splits_b.keys())
    for name in splits_a:
        pd.testing.assert_frame_equal(splits_a[name], splits_b[name])


def test_different_seeds_produce_distinct_features() -> None:
    splits_a = generate_all_splits(seed=42)
    splits_b = generate_all_splits(seed=101)
    assert not np.allclose(
        splits_a["train"]["requests_per_min"].to_numpy(),
        splits_b["train"]["requests_per_min"].to_numpy(),
    )


def test_schema_and_finite_values() -> None:
    splits = generate_all_splits(seed=42)
    expected_cols = META_COLUMNS + FEATURE_COLUMNS
    for name, df in splits.items():
        assert list(df.columns) == expected_cols, f"Unexpected columns in {name}"
        assert df[FEATURE_COLUMNS].notna().all().all()
        assert np.all(np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)))
        assert set(df["label"].unique()).issubset({0, 1})


def test_zero_scenario_and_entity_leakage() -> None:
    splits = generate_all_splits(seed=42)
    verify_no_leakage(splits)


def test_leakage_guard_catches_overlap() -> None:
    splits = generate_all_splits(seed=42)
    leaked = dict(splits)
    leaked["test_in_dist"] = splits["test_in_dist"].copy()
    leaked["test_in_dist"].loc[0, "drop_id"] = splits["train"].loc[0, "drop_id"]
    with pytest.raises(AssertionError, match="Data leakage detected"):
        verify_no_leakage(leaked)


def test_ood_split_contains_unseen_stealth_variant() -> None:
    splits = generate_all_splits(seed=42)
    assert "stealth_scalper_ood" not in set(splits["train"]["sub_population"])
    assert "stealth_scalper_ood" not in set(splits["calibration"]["sub_population"])
    assert "stealth_scalper_ood" in set(splits["test_ood_drop"]["sub_population"])
