"""Unit tests for feature preprocessing, model interfaces, calibration, and leakage safety."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generator import generate_all_splits
from src.features import LeakageSafePreprocessor
from src.models import (
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
    calibrate_threshold_for_fpr,
    evaluate_predictions,
)


def test_preprocessor_rejects_nan_and_unfitted() -> None:
    splits = generate_all_splits(seed=42)
    prep = LeakageSafePreprocessor()
    with pytest.raises(RuntimeError):
        prep.transform(splits["test_in_dist"])

    prep.fit(splits["train"])
    bad = splits["test_in_dist"].copy()
    bad.loc[0, "requests_per_min"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        prep.transform(bad)


def test_models_output_bounded_scores_and_meet_calibration_budget() -> None:
    splits = generate_all_splits(seed=42)
    train_df = splits["train"]
    cal_df = splits["calibration"]
    test_df = splits["test_in_dist"]
    cal_y = cal_df["label"].to_numpy(dtype=int)

    for model in (
        RuleBasedBotDetector(),
        IsolationForestDetector(random_state=42),
        RandomForestDetector(random_state=42),
    ):
        model.fit(train_df)
        cal_scores = model.score(cal_df)
        test_scores = model.score(test_df)

        assert np.all((cal_scores >= 0.0) & (cal_scores <= 1.0))
        assert np.all((test_scores >= 0.0) & (test_scores <= 1.0))

        for budget in (0.02, 0.05):
            thresh = calibrate_threshold_for_fpr(cal_scores, cal_y, target_fpr=budget)
            cal_metrics = evaluate_predictions(cal_scores, cal_df, thresh)
            # Calibration human FPR must respect the chosen budget (within 1-sample tie tolerance)
            assert cal_metrics["fpr_human_overall"] <= budget + 0.005


def test_isolation_forest_trains_only_on_humans() -> None:
    splits = generate_all_splits(seed=42)
    only_bots = splits["train"].loc[splits["train"]["label"] == 1].reset_index(drop=True)
    with pytest.raises(ValueError, match="requires human"):
        IsolationForestDetector(random_state=42).fit(only_bots)
