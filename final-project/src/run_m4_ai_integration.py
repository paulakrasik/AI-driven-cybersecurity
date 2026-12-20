"""End-to-end M4 AI Integration runner: Autoencoder + 3-Round Adversarial Arms Race.

Executes:
  1. 4-model comparison (Rule Baseline, Isolation Forest, Autoencoder, Random Forest)
     under matched 2% and 5% human FPR budgets on ID and OOD splits (Seed 42 + 5-seed suite)
  2. 3-round isolated adversarial arms race (Attacker adaptation under sellout & proxy
     constraints -> Pre-hardening transferability -> Governed RF hardening -> Post-hardening)
  3. Per-feature spoofability quantification (Round 0 vs. Round 3 univariate AUC & z-shift)
  4. Saves CSV/JSON artifacts and 3 diagnostic figures to results/

Usage:
  python -m src.run_m4_ai_integration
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

from src.adversarial import run_arms_race
from src.config import DEFAULT_SEED, FIGURES_DIR, FPR_BUDGETS, MULTI_SEEDS, RESULTS_DIR
from src.data_generator import generate_all_splits
from src.models import (
    AutoencoderDetector,
    BaseBotDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
    calibrate_threshold_for_fpr,
    evaluate_predictions,
)


def _build_four_models(seed: int) -> List[BaseBotDetector]:
    return [
        RuleBasedBotDetector(),
        IsolationForestDetector(random_state=seed),
        AutoencoderDetector(random_state=seed),
        RandomForestDetector(random_state=seed),
    ]


def evaluate_four_models_for_seed(seed: int) -> tuple[Dict[str, pd.DataFrame], List[Dict[str, object]]]:
    splits = generate_all_splits(seed=seed)
    train_df = splits["train"]
    cal_df = splits["calibration"]
    test_id_df = splits["test_in_dist"]
    test_ood_df = splits["test_ood_drop"]
    cal_y = cal_df["label"].to_numpy(dtype=int)

    rows: List[Dict[str, object]] = []
    for model in _build_four_models(seed=seed):
        model.fit(train_df)
        cal_scores = model.score(cal_df)
        train_scores = model.score(train_df)
        id_scores = model.score(test_id_df)
        ood_scores = model.score(test_ood_df)

        for budget in FPR_BUDGETS:
            thresh = calibrate_threshold_for_fpr(cal_scores, cal_y, target_fpr=budget)
            for split_name, df_s, sc in (
                ("train", train_df, train_scores),
                ("calibration", cal_df, cal_scores),
                ("test_in_dist", test_id_df, id_scores),
                ("test_ood_drop", test_ood_df, ood_scores),
            ):
                m = evaluate_predictions(sc, df_s, thresh)
                rows.append(
                    {
                        "seed": seed,
                        "model": model.name,
                        "fpr_budget": budget,
                        "split": split_name,
                        **m,
                    }
                )
    return splits, rows


def plot_four_model_comparison(df_42: pd.DataFrame, output_path: Path) -> None:
    """Compare all 4 models (incl. Autoencoder) on ID vs OOD at the 5% FPR budget."""
    sub = df_42[(df_42["fpr_budget"] == 0.05) & (df_42["split"].isin(["test_in_dist", "test_ood_drop"]))]
    models = ["rule_baseline", "isolation_forest", "autoencoder", "random_forest"]
    labels = ["Rule\nBaseline", "Isolation\nForest", "Autoencoder\n(Unsup. DL)", "Random\nForest"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    panels = [
        ("recall_all_bots", "All-Bot Recall (@5% Cal FPR)", (0, 1.10)),
        ("recall_evasive_bots", "Evasive-Bot Recall (@5% Cal FPR)", (0, 1.10)),
        ("fpr_human_overall", "Realized Human FPR (Target ≤ 5%)", (0, 0.20)),
    ]

    x = np.arange(len(models))
    width = 0.35
    for ax, (col, title, ylim) in zip(axes, panels):
        id_vals = [float(sub[(sub["model"] == m) & (sub["split"] == "test_in_dist")][col].iloc[0]) for m in models]
        ood_vals = [float(sub[(sub["model"] == m) & (sub["split"] == "test_ood_drop")][col].iloc[0]) for m in models]

        b1 = ax.bar(x - width / 2, id_vals, width, label="Test In-Distribution", color="#2B6CB0")
        b2 = ax.bar(x + width / 2, ood_vals, width, label="Test Unseen OOD", color="#DD6B20")
        if col == "fpr_human_overall":
            ax.axhline(0.05, color="#C53030", linestyle="--", lw=1.3, label="5% FPR Target")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + ylim[1] * 0.02,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="lower right", fontsize=8)
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("M4 Four-Model Comparison: Including Unsupervised Neural Autoencoder (Seed 42)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_arms_race_trajectory(arms_df: pd.DataFrame, output_path: Path) -> None:
    """Plot detector recall across arms-race rounds (sawtooth evasion/hardening) & stealth vs drop-win."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel 1: RF sawtooth (pre-hardening vs post-hardening) + static/unsupervised transferability
    ax = axes[0]
    rounds = [0, 1, 2, 3]

    # Build sawtooth x-axis for RF: R0, R1-pre, R1-post, R2-pre, R2-post, R3-pre, R3-post
    rf_r0 = float(arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == 0)]["recall_adaptive_bots"].iloc[0])
    saw_x = [0.0]
    saw_y = [rf_r0]
    for r in (1, 2, 3):
        pre = float(arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == r) & (arms_df["phase"] == "pre_hardening")]["recall_adaptive_bots"].iloc[0])
        post = float(arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == r) & (arms_df["phase"] == "post_hardening")]["recall_adaptive_bots"].iloc[0])
        saw_x.extend([r - 0.12, r + 0.12])
        saw_y.extend([pre, post])

    ax.plot(saw_x, saw_y, marker="o", linewidth=2.3, color="#2B6CB0", label="Random Forest (Pre -> Post Hardening)")

    for m_name, label, color, style in (
        ("autoencoder", "Autoencoder (Unsup., Static)", "#805AD5", "--"),
        ("isolation_forest", "Isolation Forest (Unsup., Static)", "#2F855A", "-."),
        ("rule_baseline", "Rule Baseline (Static)", "#718096", ":"),
    ):
        ys = []
        for r in rounds:
            phase = "baseline" if r == 0 else "pre_hardening"
            ys.append(float(arms_df[(arms_df["model"] == m_name) & (arms_df["round"] == r) & (arms_df["phase"] == phase)]["recall_adaptive_bots"].iloc[0]))
        ax.plot(rounds, ys, marker="s", linewidth=1.7, linestyle=style, color=color, label=label)

    ax.set_title("Arms Race: Detector Recall Across Adaptation Rounds", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Adversarial Round (with Pre/Post Hardening Steps for RF)")
    ax.set_ylabel("Recall on Adaptive Evasive Bots (@5% Cal FPR)")
    ax.set_xticks(rounds)
    ax.set_xticklabels(["R0\n(Baseline)", "R1\n(Easy Spoof)", "R2\n(Stealth+FP)", "R3\n(Proxy+Stealth)"])
    ax.set_ylim(-0.02, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel 2: Stealth vs Drop-Win Trade-off against deployed RF (Pre-Hardening vs Post-Hardening)
    ax2 = axes[1]
    pre_evasion = [1.0 - rf_r0]
    pre_eff_win = [float(arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == 0)]["bot_effective_win_rate"].iloc[0])]
    post_eff_win = [pre_eff_win[0]]
    speed_win = [float(arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == 0)]["bot_speed_win_prob"].iloc[0])]

    for r in (1, 2, 3):
        pre_row = arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == r) & (arms_df["phase"] == "pre_hardening")].iloc[0]
        post_row = arms_df[(arms_df["model"] == "random_forest") & (arms_df["round"] == r) & (arms_df["phase"] == "post_hardening")].iloc[0]
        pre_evasion.append(float(pre_row["evasion_success_rate"]))
        pre_eff_win.append(float(pre_row["bot_effective_win_rate"]))
        post_eff_win.append(float(post_row["bot_effective_win_rate"]))
        speed_win.append(float(pre_row["bot_speed_win_prob"]))

    ax2.plot(rounds, pre_evasion, marker="o", lw=2.0, color="#C53030", label="Pre-Hardening Evasion Rate (1 - Recall)")
    ax2.plot(rounds, speed_win, marker="^", lw=1.8, linestyle="--", color="#B7791F", label="Bot Speed Win Prob (Sellout Constraint)")
    ax2.plot(rounds, pre_eff_win, marker="s", lw=2.0, color="#DD6B20", label="Effective Bot Win Rate (Pre-Hardening)")
    ax2.plot(rounds, post_eff_win, marker="D", lw=2.0, color="#2F855A", label="Effective Bot Win Rate (Post-Hardening)")

    ax2.set_title("Stealth vs. Sellout Utility Trade-Off (vs. Random Forest)", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("Adversarial Round")
    ax2.set_ylabel("Rate / Probability")
    ax2.set_xticks(rounds)
    ax2.set_xticklabels(["R0", "R1", "R2", "R3"])
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("M4 Multi-Round Adversarial Arms Race (Isolated Simulation, Seed 42, 5% Human FPR Budget)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_spoofability(feat_df: pd.DataFrame, output_path: Path) -> None:
    """Horizontal bar chart comparing Round 0 vs Round 3 univariate AUC per feature."""
    df_sorted = feat_df.sort_values("univariate_auc_round3", ascending=True)
    y = np.arange(len(df_sorted))
    h = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=160)
    ax.barh(y + h / 2, df_sorted["univariate_auc_round0"], h, label="Round 0 (Baseline Evasive Bot)", color="#90CDF4", edgecolor="#2B6CB0")
    ax.barh(y - h / 2, df_sorted["univariate_auc_round3"], h, label="Round 3 (Adapted Stealth Bot)", color="#ED8936", edgecolor="#9C4221")
    ax.axvline(0.50, color="#4A5568", linestyle=":", lw=1.2, label="Random Chance (AUC = 0.50)")
    ax.axvline(0.65, color="#C53030", linestyle="--", lw=1.1, label="Resilience Reference (0.65)")

    for idx, row in enumerate(df_sorted.itertuples()):
        ax.text(row.univariate_auc_round3 + 0.008, idx - h / 2, f"{row.univariate_auc_round3:.2f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.feature}  [{r.prior_spoofability}]" for r in df_sorted.itertuples()], fontsize=8.8)
    ax.set_xlabel("Univariate Separability vs. Humans (Direction-Invariant ROC-AUC)")
    ax.set_xlim(0.45, 1.03)
    ax.set_title("Empirical Feature Spoofability: Signal Retained After 3 Adversarial Rounds (Seed 42)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Four-model comparison (Seed 42 + 5-seed suite)
    splits_42, rows_42 = evaluate_four_models_for_seed(seed=DEFAULT_SEED)
    df_42 = pd.DataFrame(rows_42)
    df_42.to_csv(RESULTS_DIR / "m4_four_model_comparison.csv", index=False)

    # Save explicit Train vs Cal vs Test ID vs Test OOD overfitting audit (Seed 42, 5% budget)
    audit_rows = []
    sub5 = df_42[df_42["fpr_budget"] == 0.05]
    for m_name in ("rule_baseline", "isolation_forest", "autoencoder", "random_forest"):
        m_sub = sub5[sub5["model"] == m_name].set_index("split")
        audit_rows.append(
            {
                "model": m_name,
                "train_roc_auc": float(m_sub.loc["train", "roc_auc"]),
                "cal_roc_auc": float(m_sub.loc["calibration", "roc_auc"]),
                "test_id_roc_auc": float(m_sub.loc["test_in_dist", "roc_auc"]),
                "test_ood_roc_auc": float(m_sub.loc["test_ood_drop", "roc_auc"]),
                "auc_gap_train_vs_id": round(float(m_sub.loc["train", "roc_auc"] - m_sub.loc["test_in_dist", "roc_auc"]), 4),
                "train_f1": float(m_sub.loc["train", "f1"]),
                "test_id_f1": float(m_sub.loc["test_in_dist", "f1"]),
                "test_ood_f1": float(m_sub.loc["test_ood_drop", "f1"]),
                "f1_gap_train_vs_id": round(float(m_sub.loc["train", "f1"] - m_sub.loc["test_in_dist", "f1"]), 4),
                "train_human_fpr": float(m_sub.loc["train", "fpr_human_overall"]),
                "test_id_human_fpr": float(m_sub.loc["test_in_dist", "fpr_human_overall"]),
                "test_ood_human_fpr": float(m_sub.loc["test_ood_drop", "fpr_human_overall"]),
            }
        )
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(RESULTS_DIR / "m4_overfitting_audit.csv", index=False)

    all_rows = list(rows_42)
    for s in MULTI_SEEDS:
        if s == DEFAULT_SEED:
            continue
        _, r_s = evaluate_four_models_for_seed(seed=s)
        all_rows.extend(r_s)

    multi_df = pd.DataFrame(all_rows)
    agg_cols = [
        "precision",
        "recall_all_bots",
        "recall_evasive_bots",
        "f1",
        "roc_auc",
        "pr_auc",
        "fpr_human_overall",
        "fpr_anxious_refresher",
        "fpr_shared_nat_mobile",
    ]
    grouped = multi_df.groupby(["split", "fpr_budget", "model"], as_index=False)[agg_cols].agg(["mean", "std"])
    grouped.columns = ["_".join([c for c in col if c]).rstrip("_") for col in grouped.columns.values]
    grouped.to_csv(RESULTS_DIR / "m4_multi_seed_summary.csv", index=False)

    # 2. Three-round isolated adversarial arms race
    race = run_arms_race(splits=splits_42, seed=DEFAULT_SEED, fpr_budget=0.05)
    arms_df: pd.DataFrame = race["arms_race_df"]
    feat_df: pd.DataFrame = race["feature_analysis_df"]

    arms_df.to_csv(RESULTS_DIR / "m4_arms_race_metrics.csv", index=False)
    feat_df.to_csv(RESULTS_DIR / "m4_feature_spoofability.csv", index=False)
    (RESULTS_DIR / "m4_adversarial_profiles.json").write_text(
        json.dumps(race["profiles_log"], indent=2),
        encoding="utf-8",
    )

    # 3. Figures
    plot_four_model_comparison(df_42, FIGURES_DIR / "m4_four_model_comparison.png")
    plot_arms_race_trajectory(arms_df, FIGURES_DIR / "m4_arms_race_trajectory.png")
    plot_feature_spoofability(feat_df, FIGURES_DIR / "m4_feature_spoofability.png")

    print("M4 AI Integration pipeline completed successfully.")
    print("\n--- 4-Model Comparison (Seed 42, 5% Calibrated Human FPR) ---")
    v4 = df_42[(df_42["fpr_budget"] == 0.05) & (df_42["split"].isin(["test_in_dist", "test_ood_drop"]))][
        ["split", "model", "precision", "recall_all_bots", "recall_evasive_bots", "f1", "fpr_human_overall"]
    ]
    print(v4.to_string(index=False))

    print("\n--- 3-Round Adversarial Arms Race (Random Forest Pre vs Post Hardening) ---")
    v_rf = arms_df[arms_df["model"] == "random_forest"][
        ["round", "phase", "recall_adaptive_bots", "evasion_success_rate", "human_fpr", "bot_speed_win_prob", "bot_effective_win_rate"]
    ]
    print(v_rf.to_string(index=False))

    print("\n--- Feature Spoofability Ranking (Round 0 vs Round 3 AUC) ---")
    print(feat_df[["feature", "prior_spoofability", "univariate_auc_round0", "univariate_auc_round3", "empirical_resilience"]].to_string(index=False))


if __name__ == "__main__":
    main()
