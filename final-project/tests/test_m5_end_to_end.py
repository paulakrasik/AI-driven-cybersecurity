"""Automated tests for M5: Independent holdout isolation, OOD calibration, SHAP additivity, and oversight."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.calibration import (
    calibrate_threshold_conformal_ucb,
    calibrate_threshold_standard,
    calibrate_threshold_subgroup_aware,
    compare_calibration_strategies,
    compute_ece,
    fit_probability_calibrator,
)
from src.config import DEFAULT_SEED, INDEPENDENT_HOLDOUT_SEED, RESULTS_DIR
from src.data_generator import (
    generate_all_splits,
    generate_independent_holdout_splits,
    verify_no_leakage,
)
from src.models import (
    AutoencoderDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
)
from src.run_m5_end_to_end import verify_error_handling
from src.xai import compute_ae_feature_mse, compute_rf_shap_values


def test_independent_holdout_zero_leakage_with_all_base_splits() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    holdout = generate_independent_holdout_splits(seed=INDEPENDENT_HOLDOUT_SEED)
    combined = {**base, **holdout}
    verify_no_leakage(combined)
    assert set(holdout["test_holdout_id"]["drop_id"]) == {"drop_11", "drop_12"}
    assert set(holdout["test_holdout_ood"]["drop_id"]) == {"drop_13", "drop_14"}


def test_subgroup_and_conformal_calibration_reduce_ood_fpr() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    holdout = generate_independent_holdout_splits(seed=INDEPENDENT_HOLDOUT_SEED)
    train_df, cal_df = base["train"], base["calibration"]

    rf = RandomForestDetector(random_state=DEFAULT_SEED).fit(train_df)
    ae = AutoencoderDetector(random_state=DEFAULT_SEED).fit(train_df)

    scores_by_split = {
        "calibration": {"random_forest": rf.score(cal_df), "autoencoder": ae.score(cal_df)},
        "test_holdout_ood": {
            "random_forest": rf.score(holdout["test_holdout_ood"]),
            "autoencoder": ae.score(holdout["test_holdout_ood"]),
        },
    }
    comp = compare_calibration_strategies(
        cal_df=cal_df,
        eval_splits={"test_holdout_ood": holdout["test_holdout_ood"]},
        scores_by_split=scores_by_split,
        target_fpr=0.05,
        subgroup_fpr_cap=0.075,
    ).set_index("strategy")

    std_fpr = float(comp.loc["rf_standard_quantile", "fpr_human_overall"])
    conf_fpr = float(comp.loc["rf_split_conformal_ucb", "fpr_human_overall"])
    sub_fpr = float(comp.loc["rf_subgroup_aware", "fpr_human_overall"])
    hyb_fpr = float(comp.loc["hybrid_rf_ae_subgroup", "fpr_human_overall"])

    assert conf_fpr <= std_fpr
    assert sub_fpr < std_fpr
    assert hyb_fpr < std_fpr


def test_probability_calibration_and_ece_bounds() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    rf = RandomForestDetector(random_state=DEFAULT_SEED).fit(base["train"])
    cal_s = rf.score(base["calibration"])
    cal_y = base["calibration"]["label"].to_numpy(dtype=int)

    iso_fn = fit_probability_calibrator(cal_s, cal_y, method="isotonic")
    platt_fn = fit_probability_calibrator(cal_s, cal_y, method="platt")
    test_s = rf.score(base["test_in_dist"])
    for p in (iso_fn(test_s), platt_fn(test_s)):
        assert np.all((p >= 0.0) & (p <= 1.0))
        assert 0.0 <= compute_ece(base["test_in_dist"]["label"].to_numpy(int), p) <= 1.0


def test_treeshap_additivity_and_autoencoder_mse_decomposition() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    rf = RandomForestDetector(random_state=DEFAULT_SEED).fit(base["train"])
    ae = AutoencoderDetector(random_state=DEFAULT_SEED).fit(base["train"])

    sample_df = base["test_in_dist"].head(40)
    shap_vals, base_val = compute_rf_shap_values(rf, sample_df)
    rf_scores = rf.score(sample_df)

    # Exact TreeSHAP additivity: base_value + sum(shap_i) == model probability
    reconstructed = base_val + np.sum(shap_vals, axis=1)
    assert np.allclose(reconstructed, rf_scores, atol=1e-4)

    # Exact Autoencoder per-feature MSE decomposition
    feat_mse = compute_ae_feature_mse(ae, sample_df)
    total_mse = ae.reconstruction_error(sample_df)
    assert np.allclose(np.mean(feat_mse, axis=1), total_mse, atol=1e-6)


def test_error_handling_checks_all_pass() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    checks = verify_error_handling(base["train"])
    assert len(checks) == 5
    assert all(c["status"] == "handled_cleanly" for c in checks)


def test_m5_human_oversight_artifacts_cover_all_quadrants() -> None:
    casebook_path = RESULTS_DIR / "m5_human_oversight_casebook.json"
    audit_path = RESULTS_DIR / "m5_human_decisions_audit.jsonl"
    if not casebook_path.exists():
        pytest.skip("Run `python -m src.run_m5_end_to_end` first to materialize M5 artifacts.")

    data = json.loads(casebook_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    quadrants = {c["confusion_quadrant_offline_audit"] for c in cases}
    assert quadrants == {"TP", "TN", "FP", "FN"}
    assert all(c["rai_governance"]["autonomous_ban_permitted"] is False for c in cases)

    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").strip().splitlines()]
    assert len(lines) == len(cases)
    assert all("timestamp_utc" in rec and "telemetry_sha256_16" in rec for rec in lines)


def test_dependencies_are_strictly_pinned() -> None:
    project_root = RESULTS_DIR.parent
    req_path = project_root / "requirements.txt"
    lock_path = project_root / "requirements-lock.txt"
    assert req_path.exists() and lock_path.exists()

    req_lines = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(req_lines) >= 10
    for line in req_lines:
        assert "==" in line, f"Dependency not strictly pinned with '==': {line}"
        assert ">=" not in line and "~=" not in line


def test_markdown_reports_reconcile_with_csv_artifacts() -> None:
    """Verify key numbers reported in M3, M4, M5 docs and README match actual CSV outputs."""
    import pandas as pd

    project_root = RESULTS_DIR.parent
    m3_doc = (project_root / "docs" / "M3_Working_Baseline.md").read_text(encoding="utf-8")
    m4_doc = (project_root / "docs" / "M4_AI_Integration.md").read_text(encoding="utf-8")
    m5_doc = (project_root / "docs" / "M5_End_to_End_Integration.md").read_text(encoding="utf-8")
    readme = (project_root / "README.md").read_text(encoding="utf-8")

    # 1. Reconcile M3 baseline_summary.csv (seed 42, 5% budget)
    m3_df = pd.read_csv(RESULTS_DIR / "baseline_summary.csv")
    m3_sub = m3_df[(m3_df["fpr_budget"] == 0.05) & (m3_df["split"].isin(["test_in_dist", "test_ood_drop"]))]
    for _, row in m3_sub.iterrows():
        for col in ("precision", "recall_all_bots", "f1", "fpr_human_overall", "fpr_anxious_refresher", "fpr_shared_nat_mobile"):
            val = f"{float(row[col]):.4f}"
            assert val in m3_doc, f"M3 doc missing {row['split']} {row['model']} {col}={val}"

    # 2. Reconcile M4 four-model comparison & overfitting audit
    m4_df = pd.read_csv(RESULTS_DIR / "m4_four_model_comparison.csv")
    m4_sub = m4_df[(m4_df["fpr_budget"] == 0.05) & (m4_df["split"].isin(["test_in_dist", "test_ood_drop"]))]
    for _, row in m4_sub.iterrows():
        for col in ("precision", "recall_all_bots", "f1", "fpr_human_overall", "fpr_anxious_refresher", "fpr_shared_nat_mobile"):
            val = f"{float(row[col]):.4f}"
            assert val in m4_doc, f"M4 doc missing {row['split']} {row['model']} {col}={val}"
            assert val in readme, f"README missing {row['split']} {row['model']} {col}={val}"

    # 3. Reconcile M5 calibration comparison, probability calibration & global SHAP
    cal_df = pd.read_csv(RESULTS_DIR / "m5_calibration_comparison.csv")
    for _, row in cal_df.iterrows():
        for col in ("precision", "recall_all_bots", "f1", "fpr_human_overall", "fpr_anxious_refresher", "fpr_shared_nat_mobile"):
            val = f"{float(row[col]):.4f}"
            assert val in m5_doc, f"M5 doc missing {row['split']} {row['strategy']} {col}={val}"

    prob_df = pd.read_csv(RESULTS_DIR / "m5_probability_calibration.csv")
    for _, row in prob_df.iterrows():
        for col in ("brier_raw", "brier_calibrated", "ece_raw", "ece_calibrated"):
            val = f"{float(row[col]):.4f}"
            assert val in m5_doc, f"M5 doc missing prob cal {row['model']} {row['calibrator']} {row['split']} {col}={val}"

    shap_df = pd.read_csv(RESULTS_DIR / "m5_shap_global_importance.csv")
    for _, row in shap_df.iterrows():
        val = f"{float(row['mean_abs_shap_holdout_ood']):.4f}"
        assert val in m5_doc, f"M5 doc missing SHAP {row['feature']}={val}"

