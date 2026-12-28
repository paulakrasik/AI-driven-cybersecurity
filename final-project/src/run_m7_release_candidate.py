"""End-to-end Milestone 7 (M7) Release Candidate runner (`v1.0.0-rc1`).

Executes:
  1. Loads frozen base (seed=42), holdout (seed=2027), and M6 stress scenarios (seed=2028)
     covering 24 disjoint launch drops (drop_01..drop_24) with zero-leakage check.
  2. Fits all 4 models strictly on train.csv and calibrates strictly on calibration.csv.
  3. Builds the explicit Policy-Selection Trade-Off Matrix (M5 feedback: explicit Recall
     delta vs. Human FPR reduction and asymmetric cost across 1:1, 5:1, 10:1 ratios).
  4. Builds the expanded 24-case strictly scenario-blind & hint-free oversight packet
     (M6 feedback: 12 humans / 12 bots across all 7 scenarios, opaque RC1-CASE-001..024
     IDs, automated leak-freedom guard, blind telemetry-only review, sealed audit key,
     and unblinded outcome summary).
  5. Generates 2 crisp M7 figures:
     - results/figures/m7_policy_recall_fpr_tradeoff.png
     - results/figures/m7_blind_oversight_audit.png
  6. Executes the clean-environment deterministic replay & dependency-pin check
     (`results/m7_reproducibility_check.json`) and writes the SHA-256 release manifest
     (`results/m7_release_manifest.json`).

Usage:
  python -m src.run_m7_release_candidate
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import (
    calibrate_threshold_conformal_ucb,
    calibrate_threshold_strict_fpr,
    calibrate_threshold_subgroup_aware,
)
from src.config import (
    DEFAULT_SEED,
    FIGURES_DIR,
    INDEPENDENT_HOLDOUT_SEED,
    INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from src.data_generator import (
    generate_all_splits,
    generate_independent_holdout_splits,
    verify_no_leakage,
)
from src.evaluation import M6_STRESS_SEED, generate_m6_stress_scenarios
from src.models import (
    AutoencoderDetector,
    BaseBotDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
)
from src.release_candidate import (
    build_m7_manual_review_record,
    build_m7_policy_tradeoff_matrix,
    build_m7_scenario_blind_oversight,
    build_release_artifact_manifest,
    run_clean_reproducibility_check,
    write_m7_reproduction_log,
)


def plot_policy_tradeoff(policy_df: pd.DataFrame, output_path: Path) -> None:
    """Plot explicit Recall vs. Human Challenge FPR trade-off and Asymmetric Cost comparison."""
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=180, constrained_layout=True)

    pol_meta = [
        ("rf_standard_strict_5pct", "RF Std Strict 5%", "#718096", "o"),
        ("rf_conformal_ucb", "RF Conformal UCB", "#3182CE", "s"),
        ("rf_subgroup_aware", "RF Subgroup-Aware", "#DD6B20", "^"),
        ("hybrid_rf_ae_subgroup", "Hybrid RF+AE Subg.", "#805AD5", "D"),
        ("two_tier_calibrated_policy", "3-Tier Calibrated (Rec.)", "#2F855A", "*"),
    ]

    # Panel A: Pareto trade-off on S3 OOD Flash Drop (explicit FPR vs Bot Containment Recall)
    ax = axes[0]
    s3 = policy_df[policy_df["scenario"] == "S3_ood_flash_drop"].set_index("policy")
    for pid, label, col, mk in pol_meta:
        row = s3.loc[pid]
        fpr = float(row["human_challenge_fp_rate"]) * 100.0
        rec = float(row["recall_contained_at_tau_low"]) * 100.0
        ms = 14 if mk == "*" else 9
        ax.scatter(fpr, rec, color=col, marker=mk, s=ms * 14, zorder=4, label=label, edgecolors="white", linewidths=0.7)
        dx, dy = (0.35, 1.8)
        if pid == "rf_standard_strict_5pct":
            dx, dy = (-3.2, -4.6)
        elif pid == "rf_conformal_ucb":
            dx, dy = (0.35, -3.5)
        elif pid == "two_tier_calibrated_policy":
            dx, dy = (0.45, 2.2)
        elif pid == "rf_subgroup_aware":
            dx, dy = (0.45, 1.4)
        elif pid == "hybrid_rf_ae_subgroup":
            dx, dy = (0.45, -4.2)
        delta_val = float(row["recall_delta_vs_std_pp"])
        delta_txt = "baseline" if abs(delta_val) < 1e-6 else f"{delta_val:+.1f} pp"
        ax.annotate(
            f"{label}\nFPR {fpr:.2f}% | Rec {rec:.1f}% ({delta_txt})",
            xy=(fpr, rec),
            xytext=(fpr + dx, rec + dy),
            fontsize=7.6,
            color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
        )

    ax.axvline(5.0, color="#C53030", linestyle="--", lw=1.2, label="5% Human Challenge FPR Target")
    ax.set_title("A. Explicit Recall vs. Human Challenge FPR Trade-Off (S3 OOD Drop)", fontweight="bold")
    ax.set_xlabel("Realized Human Challenge FPR (%) — Lower is Better")
    ax.set_ylabel("Bot Containment Recall at tau_low (%) — Higher is Better")
    ax.set_xlim(0.5, 11.2)
    ax.set_ylim(47.0, 86.0)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel B: Expected Asymmetric Cost per 1,000 sessions across key regimes at 5:1 and 10:1
    ax = axes[1]
    sc_list = [
        ("S1_normal_id_holdout", "S1: ID\nHoldout"),
        ("S2_benign_flash_surge", "S2: Benign\nSurge"),
        ("S3_ood_flash_drop", "S3: OOD\nDrop"),
        ("S4_extreme_bot_flood", "S4: Bot\nFlood"),
        ("S6_credential_stuffing_burst", "S6: Cred.\nStuffing"),
    ]
    x = np.arange(len(sc_list))
    bar_policies = [
        ("rf_standard_strict_5pct", "RF Std Strict 5%", "#718096"),
        ("rf_conformal_ucb", "RF Conformal UCB", "#3182CE"),
        ("rf_subgroup_aware", "RF Subgroup-Aware", "#DD6B20"),
        ("two_tier_calibrated_policy", "3-Tier Calibrated (Rec.)", "#2F855A"),
    ]
    w = 0.19
    for idx, (pid, lbl, col) in enumerate(bar_policies):
        vals = [
            float(policy_df[(policy_df["scenario"] == sc) & (policy_df["policy"] == pid)]["cost_per_1k_10to1"].iloc[0])
            for sc, _ in sc_list
        ]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, alpha=0.92)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sc_list], fontsize=8.4)
    ax.set_ylabel("Expected Asymmetric Cost / 1,000 Sessions (10:1 FP:FN)")
    ax.set_title("B. Asymmetric Cost Across Regimes (10:1 FP:FN)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle("M7 Policy-Selection Trade-Off Analysis: Explicit Recall Cost vs. Customer-Harm Protection", fontsize=11.5, fontweight="bold")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_blind_oversight_audit(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Visualize the 24-case strictly scenario-blind human oversight results after offline unblinding."""
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=180, constrained_layout=True)

    # Panel A: Blind decision distribution by unblinded ground truth (Humans vs Bots)
    ax = axes[0]
    decisions = ["approve", "request_more_evidence", "reject", "escalate", "defer"]
    dec_labels = ["Approve\nChallenge", "Request More\nEvidence", "Reject\nAlert", "Escalate\n(Offline)", "Defer\n(Monitor)"]
    humans = summary_df[summary_df["unblinded_label"] == 0]
    bots = summary_df[summary_df["unblinded_label"] == 1]

    h_counts = [int((humans["blind_human_decision"] == d).sum()) for d in decisions]
    b_counts = [int((bots["blind_human_decision"] == d).sum()) for d in decisions]
    x = np.arange(len(decisions))
    w = 0.36
    b1 = ax.bar(x - w / 2, h_counts, w, label="Unblinded Humans (n=12)", color="#3182CE", alpha=0.90)
    b2 = ax.bar(x + w / 2, b_counts, w, label="Unblinded Bots (n=12)", color="#E53E3E", alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(dec_labels, fontsize=8.2)
    ax.set_ylabel("Number of Blind Cases (N = 24)")
    ax.set_ylim(0, max(max(h_counts), max(b_counts)) + 1.8)
    ax.set_title("A. Blind Decisions vs. Post-Review Ground Truth (Zero Scenario Cues)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Panel B: Blind outcomes grouped by RAI Tier (ALLOW / HUMAN_REVIEW / RECOMMEND_CHALLENGE)
    ax = axes[1]
    tiers = ["ALLOW", "HUMAN_REVIEW", "RECOMMEND_CHALLENGE"]
    tier_labels = ["ALLOW\n(Audit Sample)", "HUMAN_REVIEW\n(Borderline)", "RECOMMEND_\nCHALLENGE"]
    outcome_specs = [
        ("human_protected_no_challenge", "Human Protected (No Challenge)", "#2F855A"),
        ("human_escalated_offline_only", "Human Escalated (Offline Only)", "#38B2AC"),
        ("human_challenged_fp", "Human Wrongly Challenged (FP)", "#DD6B20"),
        ("bot_challenged_or_escalated", "Bot Challenged / Escalated", "#2B6CB0"),
        ("bot_held_for_evidence", "Bot Held (More Evidence)", "#805AD5"),
        ("bot_missed_under_blind_telemetry", "Bot Missed (Stealth / Mimicry)", "#C53030"),
    ]
    bottom = np.zeros(len(tiers))
    tx = np.arange(len(tiers))
    for out_key, lbl, col in outcome_specs:
        vals = np.array([int(((summary_df["rai_tier"] == t) & (summary_df["unblinded_outcome"] == out_key)).sum()) for t in tiers])
        if vals.sum() > 0:
            ax.bar(tx, vals, 0.52, bottom=bottom, label=lbl, color=col, alpha=0.90)
            for i, v in enumerate(vals):
                if v > 0:
                    ax.text(tx[i], bottom[i] + v / 2.0, f"{int(v)}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            bottom += vals
    ax.set_xticks(tx)
    ax.set_xticklabels(tier_labels, fontsize=8.4)
    ax.set_ylabel("Cases Reviewed per RAI Tier")
    ax.set_ylim(0, max(bottom) + 5.2)
    ax.set_title("B. Post-Unblinding Audit Outcomes by Governance Tier", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)

    fig.suptitle("M7 Expanded 24-Case Strictly Scenario-Blind Oversight Audit (Solo-Author Protocol Validation)", fontsize=11.2, fontweight="bold")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    print("[M7] Generating/verifying all 24 disjoint launch drops (seed=42, 2027, 2028)...")
    base_splits = generate_all_splits(seed=DEFAULT_SEED)
    holdout_splits = generate_independent_holdout_splits(
        seed=INDEPENDENT_HOLDOUT_SEED,
        split_specs=INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    )
    scenarios = generate_m6_stress_scenarios(holdout_splits, seed=M6_STRESS_SEED)
    verify_no_leakage({**base_splits, **scenarios})

    train_df = base_splits["train"]
    cal_df = base_splits["calibration"]

    print("[M7] Fitting 4 models strictly on train.csv and scoring calibration + 7 scenarios...")
    models: Dict[str, BaseBotDetector] = {
        "rule_baseline": RuleBasedBotDetector().fit(train_df),
        "isolation_forest": IsolationForestDetector(random_state=DEFAULT_SEED).fit(train_df),
        "autoencoder": AutoencoderDetector(random_state=DEFAULT_SEED).fit(train_df),
        "random_forest": RandomForestDetector(random_state=DEFAULT_SEED).fit(train_df),
    }
    cal_scores = {name: m.score(cal_df) for name, m in models.items()}
    strict_5pct = {name: calibrate_threshold_strict_fpr(s, cal_df, target_fpr=0.05) for name, s in cal_scores.items()}
    tau_low = calibrate_threshold_conformal_ucb(cal_scores["random_forest"], cal_df, target_fpr=0.05)
    tau_high, _ = calibrate_threshold_subgroup_aware(cal_scores["random_forest"], cal_df, subgroup_fpr_cap=0.075)

    scores_by_scenario: Dict[str, Dict[str, np.ndarray]] = {
        sc_name: {m_name: m.score(sc_df) for m_name, m in models.items()}
        for sc_name, sc_df in scenarios.items()
    }

    print("[M7] Building explicit Policy-Selection Trade-Off Matrix...")
    policy_df = build_m7_policy_tradeoff_matrix(scenarios, scores_by_scenario, cal_df, cal_scores)
    policy_df.to_csv(RESULTS_DIR / "m7_policy_tradeoff_matrix.csv", index=False)

    print("[M7] Building 24-case strictly scenario-blind & hint-free oversight audit...")
    blind_packets, sealed_key, blind_summary_df = build_m7_scenario_blind_oversight(
        scenarios=scenarios,
        scores_by_scenario=scores_by_scenario,
        rf_model=models["random_forest"],
        ae_model=models["autoencoder"],
        tau_low=tau_low,
        tau_high=tau_high,
        strict_thresholds_5pct=strict_5pct,
        audit_jsonl_path=RESULTS_DIR / "m7_blind_decisions_log.jsonl",
    )
    (RESULTS_DIR / "m7_blind_review_packet.json").write_text(
        json.dumps(blind_packets, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "m7_blind_audit_key.json").write_text(
        json.dumps(sealed_key, indent=2), encoding="utf-8"
    )
    blind_summary_df.to_csv(RESULTS_DIR / "m7_blind_oversight_summary.csv", index=False)

    print("[M7] Recording explicit 8-case Solo-Author Manual Walkthrough (distinct from N=24 deterministic protocol)...")
    decision_logs = [
        json.loads(line)
        for line in (RESULTS_DIR / "m7_blind_decisions_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    manual_record = build_m7_manual_review_record(blind_packets, decision_logs, sealed_key)
    (RESULTS_DIR / "m7_human_manual_review_record.json").write_text(
        json.dumps(manual_record, indent=2), encoding="utf-8"
    )

    print("[M7] Generating M7 figures...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_policy_tradeoff(policy_df, FIGURES_DIR / "m7_policy_recall_fpr_tradeoff.png")
    plot_blind_oversight_audit(blind_summary_df, FIGURES_DIR / "m7_blind_oversight_audit.png")

    print("[M7] Running clean-environment deterministic data & 4-model retraining replay check...")
    repro = run_clean_reproducibility_check(PROJECT_ROOT)
    (RESULTS_DIR / "m7_reproducibility_check.json").write_text(
        json.dumps(repro, indent=2), encoding="utf-8"
    )

    print("[M7] Building SHA-256 release artifact manifest & reproduction log...")
    manifest = build_release_artifact_manifest(PROJECT_ROOT)
    (RESULTS_DIR / "m7_release_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_m7_reproduction_log(
        repro=repro,
        manifest=manifest,
        pytest_summary="Pending final post-build pytest run (updated after report/slides/notebook freeze)",
        output_path=RESULTS_DIR / "m7_reproduction_log.txt",
    )

    # Print concise summary for verification
    print("\n=== M7 POLICY TRADE-OFF SUMMARY (S3 OOD FLASH DROP) ===")
    s3_view = policy_df[policy_df["scenario"] == "S3_ood_flash_drop"][
        ["policy", "human_challenge_fp_rate", "challenge_fpr_reduction_vs_std_pp", "recall_contained_at_tau_low", "recall_delta_vs_std_pp", "cost_per_1k_5to1", "cost_per_1k_10to1"]
    ]
    print(s3_view.to_string(index=False))

    print("\n=== M7 24-CASE SCENARIO-BLIND OVERSIGHT SUMMARY ===")
    print(blind_summary_df.groupby(["unblinded_label", "blind_human_decision"]).size().to_string())
    print("\nOutcomes:")
    print(blind_summary_df["unblinded_outcome"].value_counts().to_string())
    print(
        f"\nClean data replay: {repro['all_clean_data_replays_match']} | "
        f"4-model retrain replay: {repro['all_model_retraining_replays_match']} (exact_zero_delta={repro['all_model_retraining_exact_zero_delta']}) | "
        f"Pinned deps: {repro['all_pinned_dependencies_match']} | Manifest artifacts: {manifest['artifact_count']}"
    )


if __name__ == "__main__":
    main()
