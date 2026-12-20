"""Automated tests for M4 Autoencoder detector and 3-round adversarial arms race."""

from __future__ import annotations

import numpy as np
import pytest

from src.adversarial import (
    BotParameterProfile,
    compute_drop_win_probability,
    estimate_profile_cost,
    optimize_evasive_profile,
    run_arms_race,
    sample_bot_sessions,
)
from src.data_generator import generate_all_splits
from src.models import AutoencoderDetector, RandomForestDetector, calibrate_threshold_for_fpr, evaluate_predictions


def test_autoencoder_trains_on_humans_only_and_is_deterministic() -> None:
    splits = generate_all_splits(seed=42)
    only_bots = splits["train"].loc[splits["train"]["label"] == 1].reset_index(drop=True)
    with pytest.raises(ValueError, match="requires human"):
        AutoencoderDetector(random_state=42).fit(only_bots)

    ae1 = AutoencoderDetector(random_state=42).fit(splits["train"])
    ae2 = AutoencoderDetector(random_state=42).fit(splits["train"])
    s1 = ae1.score(splits["test_in_dist"])
    s2 = ae2.score(splits["test_in_dist"])

    assert np.all((s1 >= 0.0) & (s1 <= 1.0))
    assert np.allclose(s1, s2)

    cal_s = ae1.score(splits["calibration"])
    cal_y = splits["calibration"]["label"].to_numpy(dtype=int)
    thresh = calibrate_threshold_for_fpr(cal_s, cal_y, 0.05)
    m = evaluate_predictions(cal_s, splits["calibration"], thresh)
    assert m["fpr_human_overall"] <= 0.055


def test_economic_cost_and_sellout_utility_direction() -> None:
    base = BotParameterProfile()
    cheap_tweak = BotParameterProfile(rpm_mean=15.0, inter_cv_mean=0.65, entropy_mean=1.95)
    expensive_proxy = BotParameterProfile(accts_per_ip_extra=0.7, header_anom_alpha=1.6)
    assert estimate_profile_cost(expensive_proxy) > estimate_profile_cost(cheap_tweak) > estimate_profile_cost(base)

    fast_bots = sample_bot_sessions(BotParameterProfile(checkout_log_mean=1.6), 80, "d_fast", "t", "s", seed=1)
    slow_bots = sample_bot_sessions(BotParameterProfile(checkout_log_mean=2.7), 80, "d_slow", "t", "s", seed=1)
    assert float(np.mean(compute_drop_win_probability(fast_bots))) > float(np.mean(compute_drop_win_probability(slow_bots)))


def test_optimizer_respects_cost_budget() -> None:
    splits = generate_all_splits(seed=42)
    rf = RandomForestDetector(random_state=42).fit(splits["train"])
    cal_y = splits["calibration"]["label"].to_numpy(dtype=int)
    thresh = calibrate_threshold_for_fpr(rf.score(splits["calibration"]), cal_y, 0.05)

    budget = 1.2
    best_profile, stats = optimize_evasive_profile(
        target_detector=rf,
        target_threshold=thresh,
        base_profile=BotParameterProfile(),
        cost_budget=budget,
        round_idx=1,
        seed=99,
        n_candidates=20,
        probe_size=40,
    )
    assert estimate_profile_cost(best_profile) <= budget + 1e-9
    assert stats["cost_budget"] == budget


def test_three_round_arms_race_end_to_end_and_disjoint_ids() -> None:
    splits = generate_all_splits(seed=42)
    race = run_arms_race(splits=splits, seed=42, fpr_budget=0.05)
    arms_df = race["arms_race_df"]
    feat_df = race["feature_analysis_df"]

    assert set(arms_df["round"].unique()) == {0, 1, 2, 3}
    assert set(arms_df["model"].unique()) == {"rule_baseline", "isolation_forest", "autoencoder", "random_forest"}
    assert len(feat_df) == 11

    # Verify disjoint drop_ids across all adversarial rounds and original splits
    seen_drops = set(splits["train"]["drop_id"]).union(splits["calibration"]["drop_id"])
    for r in (1, 2, 3):
        r_drops = set(race["bots_by_round"][r]["drop_id"])
        assert seen_drops.isdisjoint(r_drops)
        seen_drops.update(r_drops)

    # Human FPR must stay bounded (no degenerate threshold collapse)
    assert (arms_df["human_fpr"] <= 0.12).all()
