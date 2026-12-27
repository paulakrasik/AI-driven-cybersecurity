"""Automated tests for M6: 7-scenario normal/abnormal stress suite, strict calibration bound,
blind human review isolation, framework coverage audit, CPU latency, and M6 CSV reconciliation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.calibration import calibrate_threshold_strict_fpr
from src.config import (
    DEFAULT_SEED,
    INDEPENDENT_HOLDOUT_SEED,
    INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    RESULTS_DIR,
)
from src.data_generator import (
    generate_all_splits,
    generate_independent_holdout_splits,
    verify_no_leakage,
)
from src.evaluation import (
    M6_STRESS_SEED,
    audit_framework_coverage,
    benchmark_cpu_latency,
    generate_m6_stress_scenarios,
)
from src.models import (
    AutoencoderDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
)


def test_m6_zero_leakage_across_all_24_launch_drops() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    holdout = generate_independent_holdout_splits(
        seed=INDEPENDENT_HOLDOUT_SEED,
        split_specs=INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    )
    scenarios = generate_m6_stress_scenarios(holdout, seed=M6_STRESS_SEED)
    all_splits = {
        "train": base["train"],
        "calibration": base["calibration"],
        "test_in_dist": base["test_in_dist"],
        "test_ood_drop": base["test_ood_drop"],
        **scenarios,
    }
    verify_no_leakage(all_splits)
    all_drops = set().union(*(set(df["drop_id"]) for df in all_splits.values()))
    assert len(all_drops) == 24


def test_strict_calibration_bound_never_exceeds_budget() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    train_df, cal_df = base["train"], base["calibration"]
    cal_h_mask = cal_df["label"].to_numpy(dtype=int) == 0

    models = [
        RuleBasedBotDetector().fit(train_df),
        IsolationForestDetector(random_state=DEFAULT_SEED).fit(train_df),
        AutoencoderDetector(random_state=DEFAULT_SEED).fit(train_df),
        RandomForestDetector(random_state=DEFAULT_SEED).fit(train_df),
    ]
    for m in models:
        cal_s = m.score(cal_df)
        for budget in (0.02, 0.05):
            th = calibrate_threshold_strict_fpr(cal_s, cal_df, target_fpr=budget)
            realized = float(np.mean(cal_s[cal_h_mask] >= th))
            assert realized <= budget, f"{m.name} exceeded strict bound {budget}: {realized}"


def test_m6_calibrated_policy_lowers_human_challenge_fp_and_10to1_cost() -> None:
    triage_path = RESULTS_DIR / "m6_triage_and_asymmetric_cost.csv"
    if not triage_path.exists():
        pytest.skip("Run `python -m src.run_m6_evaluation` first.")
    df = pd.read_csv(triage_path)
    std = df[df["policy"] == "m3_standard_policy"].set_index("scenario")
    cal = df[df["policy"] == "m5_calibrated_policy"].set_index("scenario")
    assert len(std) == 7 and len(cal) == 7

    for sc in std.index:
        assert float(cal.loc[sc, "human_challenge_fp_rate"]) < float(std.loc[sc, "human_challenge_fp_rate"])
        assert float(cal.loc[sc, "cost_per_1k_10to1"]) < float(std.loc[sc, "cost_per_1k_10to1"])
        assert float(cal.loc[sc, "alerts_per_1k_review"]) < float(std.loc[sc, "alerts_per_1k_review"])


def test_m6_blind_analyst_review_queue_withholds_all_ground_truth() -> None:
    blind_path = RESULTS_DIR / "m6_blind_analyst_review_queue.json"
    audit_jsonl = RESULTS_DIR / "m6_human_decisions_audit.jsonl"
    if not blind_path.exists():
        pytest.skip("Run `python -m src.run_m6_evaluation` first.")

    blind_cases = json.loads(blind_path.read_text(encoding="utf-8"))
    assert len(blind_cases) == 4
    forbidden_keys = {"label", "ground_truth_label", "population", "sub_population", "ground_truth_offline_audit"}
    for case in blind_cases:
        serialized_keys = set(case.keys())
        assert serialized_keys.isdisjoint(forbidden_keys)
        assert case["rai_governance"]["autonomous_ban_permitted"] is False
        assert "post_decision_offline_audit" not in case

    audit_lines = [json.loads(line) for line in audit_jsonl.read_text(encoding="utf-8").strip().splitlines()]
    assert len(audit_lines) == 4
    assert all(rec["autonomous_ban_permitted"] is False for rec in audit_lines)
    assert all("timestamp_utc" in rec and "telemetry_sha256_16" in rec for rec in audit_lines)


def test_m6_framework_audit_never_forces_attack_on_casual_humans_or_stealth_scalpers() -> None:
    fw_path = RESULTS_DIR / "m6_framework_coverage_audit.csv"
    if not fw_path.exists():
        pytest.skip("Run `python -m src.run_m6_evaluation` first.")
    fw = pd.read_csv(fw_path).set_index("scenario")
    assert (fw["attack_any_rate_casual_humans"] == 0.0).all()
    assert float(fw.loc["S5_residential_proxy_stealth", "attack_any_rate_bots"]) == 0.0
    assert float(fw.loc["S7_slow_drip_low_and_slow", "attack_any_rate_bots"]) == 0.0
    assert float(fw.loc["S6_credential_stuffing_burst", "attack_t1110_rate_bots"]) > 0.75


def test_m6_cpu_latency_benchmark_produces_valid_measurements() -> None:
    base = generate_all_splits(seed=DEFAULT_SEED)
    train_df = base["train"]
    models = {
        "rule_baseline": RuleBasedBotDetector().fit(train_df),
        "random_forest": RandomForestDetector(random_state=DEFAULT_SEED).fit(train_df),
    }
    lat_df = benchmark_cpu_latency(models, base["test_in_dist"], n_runs=3)
    assert len(lat_df) == 3  # 2 models + selective TreeSHAP
    assert (lat_df["p50_ms"] > 0.0).all()
    assert (lat_df["throughput_sessions_per_sec"] > 0.0).all()


def test_m6_report_reconciles_with_all_m6_csv_artifacts() -> None:
    project_root = RESULTS_DIR.parent
    m6_doc = (project_root / "docs" / "M6_Testing_and_Evaluation.md").read_text(encoding="utf-8")

    # 1. Strict calibration audit
    strict_df = pd.read_csv(RESULTS_DIR / "m6_strict_calibration_audit.csv")
    rf_strict = strict_df[strict_df["model"] == "random_forest"]
    for _, row in rf_strict.iterrows():
        for col in ("cal_human_fpr", "holdout_id_f1", "holdout_ood_f1", "holdout_ood_fpr"):
            val = f"{float(row[col]):.4f}"
            assert val in m6_doc, f"M6 doc missing strict cal RF {row['calibration_mode']} {col}={val}"

    # 2. 7-scenario stress matrix (RF policies)
    sc_df = pd.read_csv(RESULTS_DIR / "m6_scenario_stress_matrix.csv")
    sc_sub = sc_df[sc_df["detector_policy"].isin(["rf_standard_5pct", "rf_conformal_ucb", "rf_subgroup_aware"])]
    for _, row in sc_sub.iterrows():
        for col in ("precision", "recall_all_bots", "f1", "fpr_human_overall"):
            val = f"{float(row[col]):.4f}"
            assert val in m6_doc, f"M6 doc missing {row['scenario']} {row['detector_policy']} {col}={val}"

    # 3. Triage & asymmetric cost
    triage_df = pd.read_csv(RESULTS_DIR / "m6_triage_and_asymmetric_cost.csv")
    for _, row in triage_df.iterrows():
        for col in ("human_challenge_fp_rate", "bot_contained_rate", "effective_bot_win_rate"):
            val = f"{float(row[col]):.4f}"
            assert val in m6_doc, f"M6 doc missing triage {row['scenario']} {row['policy']} {col}={val}"
        for col in ("cost_per_1k_5to1", "cost_per_1k_10to1"):
            val = f"{float(row[col]):.2f}"
            assert val in m6_doc, f"M6 doc missing cost {row['scenario']} {row['policy']} {col}={val}"

    # 4. Framework coverage & measured CPU latency
    fw_df = pd.read_csv(RESULTS_DIR / "m6_framework_coverage_audit.csv")
    for _, row in fw_df.iterrows():
        for col in ("attack_any_rate_bots", "attack_t1110_rate_bots", "attack_any_rate_humans"):
            val = f"{float(row[col]):.4f}"
            assert val in m6_doc, f"M6 doc missing framework {row['scenario']} {col}={val}"

    lat_df = pd.read_csv(RESULTS_DIR / "m6_cpu_latency_benchmark.csv")
    for _, row in lat_df.iterrows():
        val = f"{float(row['p50_ms']):.3f}"
        assert val in m6_doc, f"M6 doc missing latency {row['component']} p50={val}"
