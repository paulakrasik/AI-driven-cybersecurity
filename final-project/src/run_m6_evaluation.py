"""End-to-end M6 Testing & Evaluation runner.

Executes:
  1. Generates base splits (seed=42), M5 holdouts (seed=2027), and M6 abnormal stress
     scenarios (seed=2028) covering 7 normal & abnormal launch regimes (drop_01..drop_24)
     with strict zero-leakage verification across all 24 drops.
  2. Audits M3 inclusive quantile vs M6 strict-bound calibration (verifying realized
     calibration FPR <= 2.0% and <= 5.0% strictly under `>=`).
  3. Evaluates all 4 models + M5 calibrated strategies across all 7 scenarios.
  4. Computes 95% non-parametric bootstrap confidence intervals (B=500).
  5. Evaluates 3-tier RAI operational triage (Standard vs Calibrated Policy) including
     analyst queue load, human challenge FP harm, bot containment, effective bot win rate,
     and asymmetric e-commerce cost (1:1, 5:1, 10:1 FP:FN ratios).
  6. Audits empirical MITRE ATT&CK / ATLAS / OWASP OAT coverage across all 7 scenarios.
  7. Runs a measured local CPU latency & throughput benchmark across 1,000-session batches.
  8. Generates a strictly label-blind analyst review queue + separate post-decision audit
     key & SHA-256 JSONL audit log, plus 4 publication-grade M6 diagnostic figures.

Usage:
  python -m src.run_m6_evaluation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import (
    calibrate_threshold_conformal_ucb,
    calibrate_threshold_standard,
    calibrate_threshold_subgroup_aware,
    compute_hybrid_rf_ae_score,
)
from src.config import (
    DEFAULT_SEED,
    FIGURES_DIR,
    INDEPENDENT_HOLDOUT_SEED,
    INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    RESULTS_DIR,
)
from src.data_generator import generate_all_splits, generate_independent_holdout_splits, verify_no_leakage
from src.evaluation import (
    M6_STRESS_SEED,
    VERIFIED_TAXONOMY_IDS,
    audit_framework_coverage,
    audit_strict_vs_inclusive_calibration,
    benchmark_cpu_latency,
    build_m6_blind_oversight_bundle,
    compute_bootstrap_confidence_intervals,
    compute_oversight_stress_metrics,
    evaluate_three_tier_triage_and_cost,
    generate_m6_stress_scenarios,
)
from src.models import (
    AutoencoderDetector,
    BaseBotDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
    evaluate_predictions,
)

SCENARIO_SHORT_LABELS: Dict[str, str] = {
    "S1_normal_id_holdout": "S1: Normal\nID Holdout",
    "S2_benign_flash_surge": "S2: Benign\nFlash Surge",
    "S3_ood_flash_drop": "S3: OOD\nFlash Drop",
    "S4_extreme_bot_flood": "S4: Extreme\nBot Flood",
    "S5_residential_proxy_stealth": "S5: Resid.\nProxy Stealth",
    "S6_credential_stuffing_burst": "S6: Cred.\nStuffing",
    "S7_slow_drip_low_and_slow": "S7: Slow-Drip\nMimicry",
}


def plot_scenario_stress_matrix(scenario_df: pd.DataFrame, output_path: Path) -> None:
    """Plot F1, Bot Recall, and Human FPR across all 7 normal & abnormal scenarios."""
    scenarios = list(SCENARIO_SHORT_LABELS.keys())
    x_labels = [SCENARIO_SHORT_LABELS[s] for s in scenarios]
    model_specs = [
        ("rule_baseline", "Rule Baseline", "#718096"),
        ("isolation_forest", "Isolation Forest", "#DD6B20"),
        ("autoencoder", "Autoencoder", "#805AD5"),
        ("rf_standard_5pct", "RF Standard (5%)", "#3182CE"),
        ("rf_conformal_ucb", "RF Conformal UCB", "#2B6CB0"),
        ("rf_subgroup_aware", "RF Subgroup-Aware", "#2F855A"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13.6, 10.6), dpi=160, sharex=True)
    x = np.arange(len(scenarios))
    w = 0.13

    panels = [
        ("f1", "F1 Score Across Normal & Abnormal Scenarios", (0.0, 1.08), None),
        ("recall_all_bots", "Bot Recall Across Normal & Abnormal Scenarios", (0.0, 1.08), None),
        ("fpr_human_overall", "Realized Human False Positive Rate (FPR) Across Scenarios", (0.0, 0.25), 0.05),
    ]

    for ax, (metric, title, ylim, ref_line) in zip(axes, panels):
        for i, (m_key, m_label, color) in enumerate(model_specs):
            offset = (i - (len(model_specs) - 1) / 2.0) * w
            vals = [
                float(scenario_df[(scenario_df["scenario"] == sc) & (scenario_df["detector_policy"] == m_key)][metric].iloc[0])
                for sc in scenarios
            ]
            ax.bar(x + offset, vals, w, label=m_label, color=color, alpha=0.90)
        if ref_line is not None:
            ax.axhline(ref_line, color="#C53030", linestyle="--", lw=1.3, label="5% FPR Reference")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)

    # Single shared legend above panels (prevents any overlap with S6/S7 tall bars)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=7, fontsize=8.0, frameon=True)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(x_labels, fontsize=8.5)
    fig.suptitle("M6 Comprehensive Evaluation Matrix: 7 Normal & Abnormal Launch-Queue Scenarios (drop_11–drop_24)", fontsize=11.8, fontweight="bold", y=0.992)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_triage_and_asymmetric_cost(triage_df: pd.DataFrame, output_path: Path) -> None:
    """Compare Standard vs Calibrated 3-tier RAI triage: Human Challenge FP, Asymmetric Cost & Bot Win Rate."""
    scenarios = list(SCENARIO_SHORT_LABELS.keys())
    x_labels = [SCENARIO_SHORT_LABELS[s] for s in scenarios]
    x = np.arange(len(scenarios))
    w = 0.36

    std = triage_df[triage_df["policy"] == "m3_standard_policy"].set_index("scenario")
    cal = triage_df[triage_df["policy"] == "m5_calibrated_policy"].set_index("scenario")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)

    # Panel 1: Human Challenge FP Rate
    ax = axes[0]
    v_std = [float(std.loc[s, "human_challenge_fp_rate"]) for s in scenarios]
    v_cal = [float(cal.loc[s, "human_challenge_fp_rate"]) for s in scenarios]
    ax.bar(x - w / 2, v_std, w, label="M3/M4 Standard Policy", color="#E53E3E", alpha=0.85)
    ax.bar(x + w / 2, v_cal, w, label="M5/M6 Calibrated Policy", color="#2F855A", alpha=0.90)
    ax.set_title("Human Challenge FP Rate (Lower = Better)", fontsize=9.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.2)
    ax.set_ylim(0, max(max(v_std), 0.08) * 1.25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6)

    # Panel 2: Asymmetric Cost per 1,000 Sessions (5:1 FP:FN Penalty)
    ax2 = axes[1]
    c_std = [float(std.loc[s, "cost_per_1k_5to1"]) for s in scenarios]
    c_cal = [float(cal.loc[s, "cost_per_1k_5to1"]) for s in scenarios]
    ax2.bar(x - w / 2, c_std, w, label="M3/M4 Standard Policy", color="#DD6B20", alpha=0.85)
    ax2.bar(x + w / 2, c_cal, w, label="M5/M6 Calibrated Policy", color="#2B6CB0", alpha=0.90)
    ax2.set_title("Asymmetric Cost / 1k Sessions (5:1 FP:FN)", fontsize=9.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=7.2)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.6)

    # Panel 3: Effective Bot Win Rate vs Unmitigated Speed Win Prob
    ax3 = axes[2]
    speed = [float(cal.loc[s, "bot_mean_speed_win_prob"]) for s in scenarios]
    ewin = [float(cal.loc[s, "effective_bot_win_rate"]) for s in scenarios]
    ax3.bar(x - w / 2, speed, w, label="Unmitigated Bot Speed Win Prob", color="#A0AEC0", alpha=0.90)
    ax3.bar(x + w / 2, ewin, w, label="Effective Win Rate (Calibrated Policy)", color="#805AD5", alpha=0.90)
    ax3.set_title("Bot Sellout-Win Containment (incl. S7 Slow-Drip)", fontsize=9.8, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels, fontsize=7.2)
    ax3.set_ylim(0, 0.85)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=7.4)

    fig.suptitle("M6 Operational Triage Evaluation: Human Harm, Asymmetric Cost & Economic Bot Containment", fontsize=11.4, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_framework_coverage_gap(fw_df: pd.DataFrame, output_path: Path) -> None:
    """Visualize empirical MITRE ATT&CK vs OWASP OAT coverage across all 7 scenarios."""
    scenarios = list(SCENARIO_SHORT_LABELS.keys())
    x_labels = [SCENARIO_SHORT_LABELS[s] for s in scenarios]
    sub = fw_df.set_index("scenario")
    x = np.arange(len(scenarios))
    w = 0.25

    fig, ax = plt.subplots(figsize=(12.8, 4.8), dpi=160)
    atk_bots = [float(sub.loc[s, "attack_any_rate_bots"]) for s in scenarios]
    atk_hum = [float(sub.loc[s, "attack_any_rate_humans"]) for s in scenarios]
    oat_bots = [float(sub.loc[s, "owasp_oat_core_coverage_bots"]) for s in scenarios]

    b1 = ax.bar(x - w, oat_bots, w, label="OWASP OAT Core (OAT-005 / OAT-021) — Bots", color="#2F855A", alpha=0.90)
    b2 = ax.bar(x, atk_bots, w, label="MITRE ATT&CK (T1110.004 / T1119) — Bots", color="#2B6CB0", alpha=0.90)
    b3 = ax.bar(x + w, atk_hum, w, label="MITRE ATT&CK Trigger Rate — Humans (FP Risk)", color="#E53E3E", alpha=0.85)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.4)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Fraction of Sessions Covered / Triggered")
    ax.set_title("M6 Empirical Framework Coverage Audit: Why ATT&CK Cannot Be Forced onto Stealth Scalping", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_cpu_latency_benchmark(lat_df: pd.DataFrame, output_path: Path) -> None:
    """Plot measured local CPU latency (p50 & p95 ms) and throughput across detectors & selective TreeSHAP."""
    label_map = {
        "rule_baseline": "Rule Baseline\n(1,000 sess)",
        "isolation_forest": "Isolation Forest\n(1,000 sess)",
        "autoencoder": "Autoencoder\n(1,000 sess)",
        "random_forest": "Random Forest\n(1,000 sess)",
        "treeshap_selective_10pct": "TreeSHAP Selective\n(100 triage sess)",
    }
    labels = [label_map.get(c, c) for c in lat_df["component"]]
    x = np.arange(len(labels))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), dpi=160)

    # Panel 1: p50 vs p95 latency (ms)
    ax = axes[0]
    p50 = lat_df["p50_ms"].to_numpy(float)
    p95 = lat_df["p95_ms"].to_numpy(float)
    b1 = ax.bar(x - w / 2, p50, w, label="Median (p50) ms", color="#2B6CB0", alpha=0.90)
    b2 = ax.bar(x + w / 2, p95, w, label="Tail (p95) ms", color="#DD6B20", alpha=0.90)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(p95) * 0.02, f"{h:.1f}ms", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Measured Wall-Clock Latency (ms)")
    ax.set_title("Measured CPU Batch Latency (p50 vs. p95)", fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, max(p95) * 1.22)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2)

    # Panel 2: Throughput (sessions/sec, log scale)
    ax2 = axes[1]
    tput = lat_df["throughput_sessions_per_sec"].to_numpy(float)
    bars = ax2.bar(x, tput, 0.52, color="#2F855A", alpha=0.88)
    ax2.set_yscale("log")
    for bar, val in zip(bars, tput):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:,.0f}/s", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Measured Throughput (sessions/sec, log scale)")
    ax2.set_title("Measured Local CPU Throughput (No GPU Required)", fontsize=10.2, fontweight="bold")
    ax2.set_ylim(100, max(tput) * 3.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("M6 Measured Local CPU Performance Benchmark (Python 3.12.16 — Single-Threaded)", fontsize=11.4, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate all splits and assert ZERO leakage across all 24 launch drops (drop_01..drop_24)
    base_splits = generate_all_splits(seed=DEFAULT_SEED)
    holdout_splits = generate_independent_holdout_splits(
        seed=INDEPENDENT_HOLDOUT_SEED,
        split_specs=INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    )
    scenarios = generate_m6_stress_scenarios(holdout_splits, seed=M6_STRESS_SEED)

    # Verify strict zero leakage across train, calibration, M3/M4 test splits, and all 7 M6 scenarios
    all_24_drop_splits = {
        "train": base_splits["train"],
        "calibration": base_splits["calibration"],
        "test_in_dist": base_splits["test_in_dist"],
        "test_ood_drop": base_splits["test_ood_drop"],
        **scenarios,
    }
    verify_no_leakage(all_24_drop_splits)

    train_df = base_splits["train"]
    cal_df = base_splits["calibration"]

    # 2. Fit all 4 detectors strictly on train.csv (seed 42)
    rule_m = RuleBasedBotDetector().fit(train_df)
    if_m = IsolationForestDetector(random_state=DEFAULT_SEED).fit(train_df)
    ae_m = AutoencoderDetector(random_state=DEFAULT_SEED).fit(train_df)
    rf_m = RandomForestDetector(random_state=DEFAULT_SEED).fit(train_df)
    models_list: List[BaseBotDetector] = [rule_m, if_m, ae_m, rf_m]
    models_dict: Dict[str, BaseBotDetector] = {m.name: m for m in models_list}

    # 3. Audit M3 inclusive quantile vs M6 strict bound on calibration.csv & independent holdouts
    strict_cal_df = audit_strict_vs_inclusive_calibration(
        models=models_list,
        cal_df=cal_df,
        holdout_id_df=holdout_splits["test_holdout_id"],
        holdout_ood_df=holdout_splits["test_holdout_ood"],
    )
    strict_cal_df.to_csv(RESULTS_DIR / "m6_strict_calibration_audit.csv", index=False)

    # 4. Calibrate decision thresholds strictly on calibration.csv
    cal_scores = {m.name: m.score(cal_df) for m in models_list}
    cal_hybrid = compute_hybrid_rf_ae_score(cal_scores["random_forest"], cal_scores["autoencoder"], rf_weight=0.70)

    th_5pct = {m.name: calibrate_threshold_standard(cal_scores[m.name], cal_df, 0.05) for m in models_list}
    th_rf_2pct = calibrate_threshold_standard(cal_scores["random_forest"], cal_df, 0.02)
    th_rf_conformal = calibrate_threshold_conformal_ucb(cal_scores["random_forest"], cal_df, 0.05, delta=0.05)
    th_rf_subgroup, _ = calibrate_threshold_subgroup_aware(cal_scores["random_forest"], cal_df, subgroup_fpr_cap=0.075)
    th_hyb_subgroup, _ = calibrate_threshold_subgroup_aware(cal_hybrid, cal_df, subgroup_fpr_cap=0.075)

    # Score all 7 normal & abnormal scenarios
    scores_by_scenario: Dict[str, Dict[str, np.ndarray]] = {}
    for sc_name, sc_df in scenarios.items():
        s_map = {m.name: m.score(sc_df) for m in models_list}
        s_map["hybrid_rf_ae"] = compute_hybrid_rf_ae_score(s_map["random_forest"], s_map["autoencoder"], rf_weight=0.70)
        scores_by_scenario[sc_name] = s_map

    # 5. Full 7-scenario x 7-detector/policy stress matrix
    matrix_rows: List[Dict[str, object]] = []
    detector_policies = [
        ("rule_baseline", "rule_baseline", th_5pct["rule_baseline"]),
        ("isolation_forest", "isolation_forest", th_5pct["isolation_forest"]),
        ("autoencoder", "autoencoder", th_5pct["autoencoder"]),
        ("rf_standard_5pct", "random_forest", th_5pct["random_forest"]),
        ("rf_conformal_ucb", "random_forest", th_rf_conformal),
        ("rf_subgroup_aware", "random_forest", th_rf_subgroup),
        ("hybrid_rf_ae_subgroup", "hybrid_rf_ae", th_hyb_subgroup),
    ]
    for sc_name, sc_df in scenarios.items():
        for pol_name, score_key, th in detector_policies:
            ev = evaluate_predictions(scores_by_scenario[sc_name][score_key], sc_df, th)
            matrix_rows.append({"scenario": sc_name, "detector_policy": pol_name, **ev})
    scenario_matrix_df = pd.DataFrame(matrix_rows)
    scenario_matrix_df.to_csv(RESULTS_DIR / "m6_scenario_stress_matrix.csv", index=False)

    # 6. 95% Bootstrap confidence intervals (B=500) on RF Conformal UCB & RF Subgroup-Aware
    rf_only_scores = {sc: scores_by_scenario[sc]["random_forest"] for sc in scenarios}
    ci_conf = compute_bootstrap_confidence_intervals(
        scenarios, rf_only_scores, th_rf_conformal, "rf_conformal_ucb", n_bootstrap=500, seed=M6_STRESS_SEED
    )
    ci_sub = compute_bootstrap_confidence_intervals(
        scenarios, rf_only_scores, th_rf_subgroup, "rf_subgroup_aware", n_bootstrap=500, seed=M6_STRESS_SEED + 1
    )
    ci_df = pd.concat([ci_conf, ci_sub], ignore_index=True)
    ci_df.to_csv(RESULTS_DIR / "m6_bootstrap_confidence_intervals.csv", index=False)

    # 7. Operational 3-tier RAI triage & asymmetric cost comparison (Standard vs Calibrated Policy)
    triage_rows: List[Dict[str, object]] = []
    for sc_name, sc_df in scenarios.items():
        rf_s = scores_by_scenario[sc_name]["random_forest"]
        triage_rows.append(
            evaluate_three_tier_triage_and_cost(
                sc_name, sc_df, rf_s, tau_low=th_5pct["random_forest"], tau_high=th_rf_2pct, policy_name="m3_standard_policy"
            )
        )
        triage_rows.append(
            evaluate_three_tier_triage_and_cost(
                sc_name, sc_df, rf_s, tau_low=th_rf_conformal, tau_high=th_rf_subgroup, policy_name="m5_calibrated_policy"
            )
        )
    triage_df = pd.DataFrame(triage_rows)
    triage_df.to_csv(RESULTS_DIR / "m6_triage_and_asymmetric_cost.csv", index=False)

    # 8. Evidence-based MITRE ATT&CK / ATLAS / OWASP OAT coverage audit + verified taxonomy registry
    fw_df = audit_framework_coverage(scenarios)
    fw_df.to_csv(RESULTS_DIR / "m6_framework_coverage_audit.csv", index=False)
    (RESULTS_DIR / "m6_verified_taxonomy_registry.json").write_text(
        json.dumps(VERIFIED_TAXONOMY_IDS, indent=2), encoding="utf-8"
    )

    # 9. Measured local CPU latency & throughput benchmark
    lat_df = benchmark_cpu_latency(models_dict, holdout_splits["test_holdout_id"], n_runs=20)
    lat_df.to_csv(RESULTS_DIR / "m6_cpu_latency_benchmark.csv", index=False)

    # 10. Scenario-level oversight stress metrics + label-blind review queue + separate post-decision audit
    oversight_stress_df = compute_oversight_stress_metrics(
        scenarios=scenarios,
        scores_by_scenario=scores_by_scenario,
        thresholds_5pct=th_5pct,
        tau_low_cal=th_rf_conformal,
        tau_high_cal=th_rf_subgroup,
    )
    oversight_stress_df.to_csv(RESULTS_DIR / "m6_oversight_stress_metrics.csv", index=False)

    blind_queue, audit_cases = build_m6_blind_oversight_bundle(
        scenarios=scenarios,
        scores_by_scenario=scores_by_scenario,
        rf_model=rf_m,
        ae_model=ae_m,
        tau_low=th_rf_conformal,
        tau_high=th_rf_subgroup,
        audit_jsonl_path=RESULTS_DIR / "m6_human_decisions_audit.jsonl",
    )
    (RESULTS_DIR / "m6_blind_analyst_review_queue.json").write_text(
        json.dumps(blind_queue, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "m6_human_oversight_stress_audit.json").write_text(
        json.dumps(audit_cases, indent=2), encoding="utf-8"
    )

    # 11. Generate all 4 M6 diagnostic figures
    plot_scenario_stress_matrix(scenario_matrix_df, FIGURES_DIR / "m6_scenario_stress_matrix.png")
    plot_triage_and_asymmetric_cost(triage_df, FIGURES_DIR / "m6_triage_and_asymmetric_cost.png")
    plot_framework_coverage_gap(fw_df, FIGURES_DIR / "m6_framework_coverage_gap.png")
    plot_cpu_latency_benchmark(lat_df, FIGURES_DIR / "m6_latency_and_throughput.png")

    print("M6 Testing & Evaluation pipeline completed successfully (24 disjoint drops verified).")
    print("\n--- Strict vs Inclusive Calibration Audit (Random Forest) ---")
    print(strict_cal_df[strict_cal_df["model"] == "random_forest"].to_string(index=False))

    print("\n--- 7-Scenario Stress Matrix (RF Conformal UCB vs Subgroup-Aware) ---")
    view = scenario_matrix_df[scenario_matrix_df["detector_policy"].isin(["rf_standard_5pct", "rf_conformal_ucb", "rf_subgroup_aware"])][
        ["scenario", "detector_policy", "precision", "recall_all_bots", "f1", "fpr_human_overall", "fpr_anxious_refresher", "fpr_shared_nat_mobile"]
    ]
    print(view.to_string(index=False))

    print("\n--- Operational 3-Tier Triage & Asymmetric Cost ---")
    print(
        triage_df[
            [
                "scenario",
                "policy",
                "human_challenge_fp_rate",
                "bot_contained_rate",
                "effective_bot_win_rate",
                "cost_per_1k_5to1",
                "cost_per_1k_10to1",
            ]
        ].to_string(index=False)
    )

    print("\n--- Empirical Framework Coverage Audit ---")
    print(fw_df.to_string(index=False))

    print("\n--- Measured Local CPU Latency & Throughput ---")
    print(lat_df.to_string(index=False))


if __name__ == "__main__":
    main()
