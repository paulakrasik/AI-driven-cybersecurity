"""End-to-end M3 reproducible baseline runner.

Executes:
  1. Deterministic synthetic dataset generation & leakage checks (saved to data/)
  2. Training of Rule Baseline, Isolation Forest, and Random Forest on Train split only
  3. Threshold calibration on Calibration split only (2% and 5% human FPR budgets)
  4. Evaluation on Calibration, In-Distribution Test, and Unseen OOD Test splits
  5. 5-seed stability benchmark across seeds (42, 101, 202, 303, 404)
  6. Meta-AI analyst review queue generation (borderline, FP, TP, and missed FN cases)
  7. Generation of architecture diagram and diagnostic figures (saved to results/figures/)

Usage:
  python -m src.run_baseline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DEFAULT_SEED,
    FIGURES_DIR,
    FPR_BUDGETS,
    MULTI_SEEDS,
    RESULTS_DIR,
)
from src.data_generator import generate_all_splits, save_splits
from src.governance import build_meta_ai_review_queue, compute_human_baseline_stats, route_session_rai
from src.models import (
    BaseBotDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
    calibrate_threshold_for_fpr,
    evaluate_predictions,
)


def _build_models(seed: int) -> List[BaseBotDetector]:
    return [
        RuleBasedBotDetector(),
        IsolationForestDetector(random_state=seed),
        RandomForestDetector(random_state=seed),
    ]


def run_single_seed(seed: int, save_dataset: bool = False) -> Dict[str, object]:
    """Run the full train -> calibrate -> evaluate pipeline for one random seed."""
    splits = generate_all_splits(seed=seed)
    manifest = None
    if save_dataset:
        manifest = save_splits(splits, output_dir=DATA_DIR, seed=seed)

    train_df = splits["train"]
    cal_df = splits["calibration"]
    test_id_df = splits["test_in_dist"]
    test_ood_df = splits["test_ood_drop"]

    cal_labels = cal_df["label"].to_numpy(dtype=int)

    models = _build_models(seed=seed)
    metrics_rows: List[Dict[str, object]] = []
    scores_by_split: Dict[str, Dict[str, np.ndarray]] = {
        "calibration": {},
        "test_in_dist": {},
        "test_ood_drop": {},
    }
    thresholds_by_budget: Dict[float, Dict[str, float]] = {b: {} for b in FPR_BUDGETS}

    for model in models:
        model.fit(train_df)
        for split_name, split_df in (
            ("calibration", cal_df),
            ("test_in_dist", test_id_df),
            ("test_ood_drop", test_ood_df),
        ):
            scores_by_split[split_name][model.name] = model.score(split_df)

        for budget in FPR_BUDGETS:
            thresh = calibrate_threshold_for_fpr(
                scores_by_split["calibration"][model.name],
                cal_labels,
                target_fpr=budget,
            )
            thresholds_by_budget[budget][model.name] = thresh

            for split_name, split_df in (
                ("calibration", cal_df),
                ("test_in_dist", test_id_df),
                ("test_ood_drop", test_ood_df),
            ):
                m = evaluate_predictions(scores_by_split[split_name][model.name], split_df, thresh)
                metrics_rows.append(
                    {
                        "seed": seed,
                        "model": model.name,
                        "fpr_budget": budget,
                        "split": split_name,
                        **m,
                    }
                )

    return {
        "seed": seed,
        "splits": splits,
        "manifest": manifest,
        "metrics_rows": metrics_rows,
        "scores_by_split": scores_by_split,
        "thresholds_by_budget": thresholds_by_budget,
    }


def plot_architecture_diagram(output_path: Path) -> None:
    """Render a clean architectural schematic PNG for M2/M3 documentation."""
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=180)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(
        6.0,
        6.25,
        "Launch-Queue Behavioral Bot Defense & Adversarial ML Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#12263A",
    )
    ax.text(
        6.0,
        5.90,
        "Isolated Synthetic Pipeline  |  Scenario-Level Splits  |  Equal-FPR Calibration  |  RAI & Meta-AI Human Oversight",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#4A5D73",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, color: str, edge: str) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=color,
            edgecolor=edge,
            linewidth=1.5,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#102030")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.8, color="#24384D")

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#34495E", lw=1.4),
        )

    # Top row: Data -> Splits -> Features
    draw_box(0.4, 4.35, 3.2, 1.15, "1. Synthetic Queue Simulator", "Humans (incl. Anxious & NAT)\nSimple Bots + Evasive Bots\nFixed Seeds (Local Only)", "#E8F1F8", "#2B6CB0")
    draw_box(4.4, 4.35, 3.2, 1.15, "2. Disjoint Scenario Splits", "Train (Drops 1-4) | Cal (5-6)\nTest ID (7-8) | Test OOD (9-10)\nZero Entity / Drop Leakage", "#EBF8FF", "#2C7A7B")
    draw_box(8.4, 4.35, 3.2, 1.15, "3. Feature & Scaling Layer", "11 Behavioral & Network Features\nStandardScaler Fit on Train Only\nSchema & Finite-Value Checks", "#EDF2F7", "#4A5568")

    arrow(3.68, 4.92, 4.32, 4.92)
    arrow(7.68, 4.92, 8.32, 4.92)

    # Middle row: Models -> Calibration -> RAI Router
    draw_box(0.4, 2.45, 3.5, 1.25, "4. Multi-Model Detection", "Rule Baseline | Isolation Forest (Humans)\nRandom Forest (Supervised)\nAutoencoder [M4]", "#F0FFF4", "#2F855A")
    draw_box(4.55, 2.45, 3.1, 1.25, "5. Calibration Engine", "Calibration Split ONLY\nEqual Human FPR Budgets\n2% Strict & 5% Standard", "#FEFCBF", "#B7791F")
    draw_box(8.25, 2.45, 3.35, 1.25, "6. RAI 3-Tier Triage Router", "ALLOW | HUMAN_REVIEW | CHALLENGE\nNo Autonomous Permanent Bans\nBorderline Gray-Zone Protection", "#FFF5F5", "#C53030")

    arrow(10.0, 4.27, 10.0, 3.95)
    ax.plot([2.15, 10.0], [3.95, 3.95], color="#34495E", lw=1.4)
    arrow(2.15, 3.95, 2.15, 3.78)
    arrow(3.98, 3.08, 4.47, 3.08)
    arrow(7.73, 3.08, 8.17, 3.08)

    # Bottom row: XAI -> Meta-AI Human Decision -> Arms Race
    draw_box(0.4, 0.55, 3.5, 1.25, "7. XAI & CTI Evidence", "M3: Z-Score Deviations | M5: SHAP\nInspect TP, TN, FP & FN Cases\nATT&CK / ATLAS + Gap Analysis", "#FAF5FF", "#6B46C1")
    draw_box(4.55, 0.55, 3.4, 1.25, "8. Meta-AI & Human Analyst", "Correlated-Source & Uncertainty Flags\nMissed-Event (FN) Audit Sampling\napprove | reject | escalate | req | defer", "#E6FFFA", "#285E61")
    draw_box(8.55, 0.55, 3.05, 1.25, "9. Adversarial Arms Race", "M4-M5: >= 3 Adaptation Rounds\nBot Tunes Spoofable Features\nUnder Sellout & Proxy Budget", "#FFF5EB", "#C05621")

    arrow(9.92, 2.37, 9.92, 2.08)
    ax.plot([2.15, 9.92], [2.08, 2.08], color="#34495E", lw=1.4)
    arrow(2.15, 2.08, 2.15, 1.88)
    arrow(3.98, 1.18, 4.47, 1.18)
    arrow(8.03, 1.18, 8.47, 1.18)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot All-Bot Recall, Evasive-Bot Recall, and Realized Human FPR on ID vs OOD splits (5% budget)."""
    sub = summary_df[(summary_df["fpr_budget"] == 0.05) & (summary_df["split"].isin(["test_in_dist", "test_ood_drop"]))]
    models = ["rule_baseline", "isolation_forest", "random_forest"]
    labels = ["Rule Baseline", "Isolation Forest\n(Unsupervised)", "Random Forest\n(Supervised)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)
    metrics_info = [
        ("recall_all_bots", "All-Bot Recall (@5% Cal FPR)", (0, 1.08)),
        ("recall_evasive_bots", "Evasive-Bot Recall (@5% Cal FPR)", (0, 1.08)),
        ("fpr_human_overall", "Realized Human FPR (Target ≤ 5%)", (0, 0.22)),
    ]

    x = np.arange(len(models))
    width = 0.34

    for ax, (col, title, ylim) in zip(axes, metrics_info):
        id_vals = [float(sub[(sub["model"] == m) & (sub["split"] == "test_in_dist")][col].iloc[0]) for m in models]
        ood_vals = [float(sub[(sub["model"] == m) & (sub["split"] == "test_ood_drop")][col].iloc[0]) for m in models]

        b1 = ax.bar(x - width / 2, id_vals, width, label="Test In-Distribution", color="#2B6CB0")
        b2 = ax.bar(x + width / 2, ood_vals, width, label="Test Unseen OOD", color="#DD6B20")

        if col == "fpr_human_overall":
            ax.axhline(0.05, color="#C53030", linestyle="--", linewidth=1.3, label="5% FPR Target")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + ylim[1] * 0.02,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="lower right", fontsize=8)
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("M3 Baseline Performance: In-Distribution vs. Unseen OOD Launch Scenarios (Seed 42)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(
    test_id_df: pd.DataFrame,
    scores_id: Dict[str, np.ndarray],
    thresholds_5: Dict[str, float],
    thresholds_2: Dict[str, float],
    output_path: Path,
) -> None:
    """Plot risk score distributions by sub-population showing human FP traps & evasive bot overlap."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=160, sharey=False)
    model_titles = [
        ("rule_baseline", "Rule Baseline"),
        ("isolation_forest", "Isolation Forest (Unsupervised)"),
        ("random_forest", "Random Forest (Supervised)"),
    ]
    groups = [
        ("casual_buyer", "Human: Casual", "#2F855A"),
        ("anxious_refresher", "Human: Anxious (FP Trap)", "#38B2AC"),
        ("shared_nat_mobile", "Human: Shared NAT (FP Trap)", "#4299E1"),
        ("stealth_scalper", "Bot: Evasive", "#DD6B20"),
        ("naive_scalper", "Bot: Simple", "#C53030"),
    ]

    for ax, (m_name, title) in zip(axes, model_titles):
        scores = scores_id[m_name]
        for sub_pop, label, color in groups:
            mask = test_id_df["sub_population"].to_numpy() == sub_pop
            ax.hist(scores[mask], bins=24, range=(0, 1), density=True, alpha=0.45, label=label, color=color)
        ax.axvline(thresholds_5[m_name], color="#B7791F", linestyle="--", lw=1.4, label="5% FPR (Review)")
        ax.axvline(thresholds_2[m_name], color="#742A2A", linestyle="-.", lw=1.4, label="2% FPR (Challenge)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Bot Risk Score [0, 1]")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.2)

    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)
    fig.suptitle("Risk Score Overlap Across Sub-Populations — Test In-Distribution (Seed 42)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(train_df: pd.DataFrame, output_path: Path) -> None:
    """Plot 4 key features comparing spoofable vs. harder-to-spoof behavioral signals."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=160)
    features_to_plot = [
        ("requests_per_min", "Requests / Min (Easy to Spoof — Anxious Human Overlap)"),
        ("inter_req_cv", "Inter-Request CV / Jitter (Easy-Medium to Spoof)"),
        ("checkout_fill_sec", "Checkout Fill Time [sec] (Medium — Sellout Constrained)"),
        ("accounts_per_ip", "Accounts per IP (Hard/Costly — Shared NAT Overlap)"),
    ]
    groups = [
        ("casual_buyer", "Human: Casual", "#2F855A"),
        ("anxious_refresher", "Human: Anxious", "#38B2AC"),
        ("shared_nat_mobile", "Human: Shared NAT", "#4299E1"),
        ("stealth_scalper", "Bot: Evasive", "#DD6B20"),
        ("naive_scalper", "Bot: Simple", "#C53030"),
    ]

    for ax, (feat, title) in zip(axes.flat, features_to_plot):
        for sub_pop, label, color in groups:
            vals = train_df.loc[train_df["sub_population"] == sub_pop, feat].to_numpy(dtype=float)
            ax.hist(vals, bins=25, density=True, alpha=0.42, label=label, color=color)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.grid(alpha=0.2)

    axes[0, 0].legend(fontsize=7.8, loc="upper right")
    fig.suptitle("Synthetic Feature Distributions Showing Deliberate Human-Bot Overlap (Train Split)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Primary frozen run (seed=42)
    primary = run_single_seed(seed=DEFAULT_SEED, save_dataset=True)
    summary_df = pd.DataFrame(primary["metrics_rows"])
    summary_df.to_csv(RESULTS_DIR / "baseline_summary.csv", index=False)

    # 2. Multi-seed stability benchmark (5 seeds)
    all_seed_rows: List[Dict[str, object]] = list(primary["metrics_rows"])
    for s in MULTI_SEEDS:
        if s == DEFAULT_SEED:
            continue
        res = run_single_seed(seed=s, save_dataset=False)
        all_seed_rows.extend(res["metrics_rows"])

    multi_df = pd.DataFrame(all_seed_rows)
    multi_df.to_csv(RESULTS_DIR / "multi_seed_metrics.csv", index=False)

    # Compute Mean ± Std across the 5 seeds
    agg_cols = [
        "precision",
        "recall_all_bots",
        "recall_simple_bots",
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
    grouped.to_csv(RESULTS_DIR / "multi_seed_summary.csv", index=False)

    # 3. Sample predictions CSV (In-Distribution Test split with RAI tier routing)
    test_id_df = primary["splits"]["test_in_dist"].copy()
    scores_id = primary["scores_by_split"]["test_in_dist"]
    thresh_5 = primary["thresholds_by_budget"][0.05]
    thresh_2 = primary["thresholds_by_budget"][0.02]

    for m_name, s_arr in scores_id.items():
        test_id_df[f"score_{m_name}"] = np.round(s_arr, 4)
        test_id_df[f"pred_{m_name}_5pct"] = (s_arr >= thresh_5[m_name]).astype(int)

    test_id_df["rai_tier_rf"] = [
        route_session_rai(float(s), thresh_5["random_forest"], thresh_2["random_forest"]).tier
        for s in scores_id["random_forest"]
    ]
    sample_preds = pd.concat(
        [
            test_id_df[test_id_df["rai_tier_rf"] == "HUMAN_REVIEW"].head(10),
            test_id_df[(test_id_df["label"] == 0) & (test_id_df["pred_random_forest_5pct"] == 1)].head(5),
            test_id_df[(test_id_df["label"] == 1) & (test_id_df["pred_random_forest_5pct"] == 0)].head(5),
            test_id_df[test_id_df["rai_tier_rf"] == "RECOMMEND_CHALLENGE"].head(10),
            test_id_df[test_id_df["rai_tier_rf"] == "ALLOW"].head(10),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["session_id"])
    sample_preds.to_csv(RESULTS_DIR / "sample_predictions.csv", index=False)

    # 4. Meta-AI Human Review Queue (ID + OOD: borderline, FP, TP, and missed FN cases)
    human_stats = compute_human_baseline_stats(primary["splits"]["train"])
    review_queue_id = build_meta_ai_review_queue(
        eval_df=primary["splits"]["test_in_dist"],
        scores_by_model=scores_id,
        thresholds_low=thresh_5,
        thresholds_high=thresh_2,
        human_stats=human_stats,
        primary_model="random_forest",
    )
    review_queue_ood = build_meta_ai_review_queue(
        eval_df=primary["splits"]["test_ood_drop"],
        scores_by_model=primary["scores_by_split"]["test_ood_drop"],
        thresholds_low=thresh_5,
        thresholds_high=thresh_2,
        human_stats=human_stats,
        primary_model="random_forest",
    )
    review_queue = review_queue_id + review_queue_ood
    (RESULTS_DIR / "sample_review_queue.json").write_text(
        json.dumps(review_queue, indent=2),
        encoding="utf-8",
    )

    # 5. Structured JSON summary
    metrics_payload = {
        "primary_seed": DEFAULT_SEED,
        "multi_seeds": list(MULTI_SEEDS),
        "fpr_budgets": list(FPR_BUDGETS),
        "calibrated_thresholds_seed42": {
            str(b): {k: round(v, 6) for k, v in d.items()}
            for b, d in primary["thresholds_by_budget"].items()
        },
        "primary_metrics": primary["metrics_rows"],
    }
    (RESULTS_DIR / "baseline_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    # 6. Figures
    plot_architecture_diagram(FIGURES_DIR / "architecture_diagram.png")
    plot_model_comparison(summary_df, FIGURES_DIR / "model_comparison_fpr_budget.png")
    plot_score_distributions(
        primary["splits"]["test_in_dist"],
        scores_id,
        thresh_5,
        thresh_2,
        FIGURES_DIR / "score_distributions.png",
    )
    plot_feature_distributions(primary["splits"]["train"], FIGURES_DIR / "feature_distributions.png")

    print("M3 Baseline Pipeline completed successfully.")
    print(f"Saved datasets to: {DATA_DIR}")
    print(f"Saved metrics, review queue, and figures to: {RESULTS_DIR}")
    print("\n--- Key Test Results (Seed 42, Calibrated at 5% Human FPR Budget) ---")
    view = summary_df[
        (summary_df["fpr_budget"] == 0.05) & (summary_df["split"].isin(["test_in_dist", "test_ood_drop"]))
    ][
        [
            "split",
            "model",
            "precision",
            "recall_all_bots",
            "recall_simple_bots",
            "recall_evasive_bots",
            "f1",
            "fpr_human_overall",
            "fpr_anxious_refresher",
            "fpr_shared_nat_mobile",
        ]
    ]
    print(view.to_string(index=False))


if __name__ == "__main__":
    main()
