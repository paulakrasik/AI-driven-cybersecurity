"""End-to-end M5 pipeline: Improved OOD Calibration, Independent Holdout, SHAP XAI & Human Oversight.

Executes:
  1. Loads/generates frozen base splits (seed=42, drop_01..drop_10) and brand-new locked-box
     independent holdout splits (seed=2027, drop_11..drop_14); asserts zero leakage across all 14 drops.
  2. Fits all 4 models (Rule Baseline, Isolation Forest, Autoencoder, Regularized Random Forest) on train.csv.
  3. Compares threshold calibration strategies (Standard Quantile, Split Conformal UCB,
     Subgroup-Aware Worst-Case, Hybrid RF+AE Subgroup) fit STRICTLY on calibration.csv.
  4. Evaluates probability calibration (Isotonic & Platt: Brier score & ECE) on independent holdouts.
  5. Computes exact TreeSHAP attributions (RF) and per-feature MSE attributions (Autoencoder)
     on the independent holdouts; builds the 8-case Meta-AI Human Oversight Casebook (TP, TN, FP, FN)
     and writes a timestamped JSONL audit trail.
  6. Generates 3 M5 figures and verifies graceful error handling on malformed inputs.

Usage:
  python -m src.run_m5_end_to_end
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import (
    calibrate_threshold_subgroup_aware,
    compare_calibration_strategies,
    compute_hybrid_rf_ae_score,
    evaluate_probability_calibration,
    fit_probability_calibrator,
)
from src.config import (
    DATA_DIR,
    DEFAULT_SEED,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    INDEPENDENT_HOLDOUT_SEED,
    INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    RESULTS_DIR,
)
from src.data_generator import (
    generate_all_splits,
    generate_independent_holdout_splits,
    verify_no_leakage,
)
from src.features import LeakageSafePreprocessor
from src.governance import validate_human_decision
from src.models import (
    AutoencoderDetector,
    BaseBotDetector,
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
    calibrate_threshold_for_fpr,
    evaluate_predictions,
)
from src.xai import (
    build_m5_human_oversight_casebook,
    compute_ae_feature_mse,
    compute_rf_shap_values,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_independent_holdout(holdout_splits: Dict[str, pd.DataFrame], output_dir: Path = DATA_DIR) -> Dict[str, object]:
    """Freeze independent holdout CSVs (drop_11..drop_14) with SHA-256 manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, object] = {"seed": INDEPENDENT_HOLDOUT_SEED, "files": {}}
    for split_name, df in holdout_splits.items():
        csv_path = output_dir / f"{split_name}.csv"
        df.to_csv(csv_path, index=False)
        manifest["files"][f"{split_name}.csv"] = {
            "rows": int(len(df)),
            "human_rows": int((df["label"] == 0).sum()),
            "bot_rows": int((df["label"] == 1).sum()),
            "drop_ids": sorted(df["drop_id"].unique().tolist()),
            "sub_populations": {
                str(k): int(v) for k, v in df["sub_population"].value_counts().sort_index().items()
            },
            "sha256": _sha256_file(csv_path),
        }
    (output_dir / "holdout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_error_handling(train_df: pd.DataFrame) -> List[Dict[str, str]]:
    """Run controlled negative-input error-handling checks for M5 reliability demonstration."""
    prep = LeakageSafePreprocessor().fit(train_df)
    checks: List[Dict[str, str]] = []

    # 1. Missing required column
    try:
        prep.transform(train_df.drop(columns=["checkout_fill_sec"]).head(5))
        raise AssertionError("Expected ValueError on missing column")
    except ValueError as exc:
        checks.append({"check": "missing_feature_column", "status": "handled_cleanly", "error": str(exc)})

    # 2. NaN feature value
    bad_nan = train_df.head(5).copy()
    bad_nan.loc[bad_nan.index[0], "requests_per_min"] = np.nan
    try:
        prep.transform(bad_nan)
        raise AssertionError("Expected ValueError on NaN feature")
    except ValueError as exc:
        checks.append({"check": "nan_feature_value", "status": "handled_cleanly", "error": str(exc)})

    # 3. Infinite feature value
    bad_inf = train_df.head(5).copy()
    bad_inf.loc[bad_inf.index[0], "accounts_per_ip"] = np.inf
    try:
        prep.transform(bad_inf)
        raise AssertionError("Expected ValueError on infinite feature")
    except ValueError as exc:
        checks.append({"check": "infinite_feature_value", "status": "handled_cleanly", "error": str(exc)})

    # 4. Unauthorized/invalid human decision label
    try:
        validate_human_decision("auto_ban_permanently", "Automated block without review.")
        raise AssertionError("Expected ValueError on invalid decision")
    except ValueError as exc:
        checks.append({"check": "invalid_governance_decision", "status": "handled_cleanly", "error": str(exc)})

    # 5. Insufficient analyst justification
    try:
        validate_human_decision("approve", "bot")
        raise AssertionError("Expected ValueError on empty/short justification")
    except ValueError as exc:
        checks.append({"check": "short_analyst_justification", "status": "handled_cleanly", "error": str(exc)})

    return checks


def plot_ood_calibration_improvement(cal_comp_df: pd.DataFrame, output_path: Path) -> None:
    """Visualize OOD Human FPR reduction and recall trade-off on locked-box test_holdout_ood."""
    sub = cal_comp_df[cal_comp_df["split"] == "test_holdout_ood"].copy()
    strategies = [
        ("rf_standard_quantile", "RF\nStandard\n(M3/M4)"),
        ("rf_split_conformal_ucb", "RF\nConformal\nUCB"),
        ("rf_subgroup_aware", "RF\nSubgroup\nAware"),
        ("hybrid_rf_ae_subgroup", "Hybrid\nRF+AE\nSubgroup"),
        ("autoencoder_standard", "Autoenc.\nStandard\n(Static)"),
    ]
    labels = [lbl for _, lbl in strategies]
    keys = [k for k, _ in strategies]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    x = np.arange(len(keys))

    # Panel 1: Overall & Subgroup Human FPRs
    ax = axes[0]
    w = 0.25
    ov = [float(sub[sub["strategy"] == k]["fpr_human_overall"].iloc[0]) for k in keys]
    anx = [float(sub[sub["strategy"] == k]["fpr_anxious_refresher"].iloc[0]) for k in keys]
    nat = [float(sub[sub["strategy"] == k]["fpr_shared_nat_mobile"].iloc[0]) for k in keys]

    ax.bar(x - w, ov, w, label="Overall Human FPR", color="#2B6CB0")
    ax.bar(x, anx, w, label="Anxious Human FPR", color="#DD6B20")
    ax.bar(x + w, nat, w, label="Shared NAT FPR", color="#38B2AC")
    ax.axhline(0.05, color="#C53030", linestyle="--", lw=1.3, label="5% FPR Target")
    for idx, val in enumerate(ov):
        ax.text(idx - w, val + 0.005, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_title("Locked-Box OOD Human FPR by Subgroup", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 0.24)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel 2: Recall (All Bots vs Evasive Bots)
    ax2 = axes[1]
    w2 = 0.34
    rec_all = [float(sub[sub["strategy"] == k]["recall_all_bots"].iloc[0]) for k in keys]
    rec_ev = [float(sub[sub["strategy"] == k]["recall_evasive_bots"].iloc[0]) for k in keys]
    b1 = ax2.bar(x - w2 / 2, rec_all, w2, label="Recall (All Bots)", color="#2F855A")
    b2 = ax2.bar(x + w2 / 2, rec_ev, w2, label="Recall (OOD Evasive)", color="#805AD5")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_title("Locked-Box OOD Detection Recall", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, 1.08)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8)

    # Panel 3: Precision vs F1
    ax3 = axes[2]
    prec = [float(sub[sub["strategy"] == k]["precision"].iloc[0]) for k in keys]
    f1s = [float(sub[sub["strategy"] == k]["f1"].iloc[0]) for k in keys]
    b3 = ax3.bar(x - w2 / 2, prec, w2, label="Precision", color="#3182CE")
    b4 = ax3.bar(x + w2 / 2, f1s, w2, label="F1 Score", color="#D69E2E")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax3.set_title("Locked-Box OOD Precision & F1", fontsize=10, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.6)
    ax3.set_ylim(0, 1.08)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("M5 Improved OOD Calibration on Brand-New Independent Holdout (drop_13–drop_14, Seed 2027)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_global_summary(shap_ood: np.ndarray, holdout_ood_df: pd.DataFrame, output_path: Path) -> None:
    """Plot global Mean |SHAP| and class-separated mean signed SHAP on test_holdout_ood."""
    abs_mean = np.mean(np.abs(shap_ood), axis=0)
    y = holdout_ood_df["label"].to_numpy(dtype=int)
    hum_mean = np.mean(shap_ood[y == 0], axis=0)
    bot_mean = np.mean(shap_ood[y == 1], axis=0)

    order = np.argsort(abs_mean)
    feats = [FEATURE_COLUMNS[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160, sharey=True)
    y_pos = np.arange(len(feats))

    axes[0].barh(y_pos, abs_mean[order], color="#2B6CB0", alpha=0.88)
    for i, val in enumerate(abs_mean[order]):
        axes[0].text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(feats, fontsize=9)
    axes[0].set_xlabel("Mean |SHAP Value| (Impact on Bot Score)")
    axes[0].set_title("Global Feature Importance (TreeSHAP)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlim(0, float(np.max(abs_mean)) * 1.18)
    axes[0].grid(axis="x", alpha=0.25)

    h = 0.36
    axes[1].barh(y_pos + h / 2, bot_mean[order], h, label="True Bots (mean SHAP)", color="#C53030", alpha=0.85)
    axes[1].barh(y_pos - h / 2, hum_mean[order], h, label="True Humans (mean SHAP)", color="#2F855A", alpha=0.85)
    axes[1].axvline(0.0, color="#2D3748", lw=1.1)
    axes[1].set_xlabel("Mean Signed SHAP Value (+ Bot / − Human)")
    axes[1].set_title("Directional Feature Contribution (Humans vs. Bots)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("M5 Global TreeSHAP Explanation — Random Forest on Locked-Box OOD Holdout (drop_13–drop_14)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_four_quadrant_cases(casebook: List[Dict[str, object]], output_path: Path) -> None:
    """Render 2x2 local SHAP bar plots for TP, TN, FP (Human Trap), and FN (Missed Bot)."""
    picked = {}
    preferred_category = {
        "TP": "true_positive_bot",
        "TN": "true_negative_human",
        "FP": "false_positive_anxious_human",
        "FN": "false_negative_missed_bot",
    }
    for q, pref_cat in preferred_category.items():
        for c in casebook:
            if c["confusion_quadrant_offline_audit"] == q and c["audit_category"] == pref_cat:
                picked[q] = c
                break
        if q not in picked:
            for c in casebook:
                if c["confusion_quadrant_offline_audit"] == q:
                    picked[q] = c
                    break

    quadrants = [
        ("TP", "True Positive — Caught Bot"),
        ("TN", "True Negative — Allowed Human"),
        ("FP", "False Positive — Misclassified Human (FP Trap)"),
        ("FN", "False Negative — Missed Evasive Bot (Evasion)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2), dpi=160)

    for ax, (q, title) in zip(axes.flat, quadrants):
        case = picked.get(q)
        if case is None:
            ax.axis("off")
            continue
        xai = case["xai_local_explanation"]
        items = list(xai["top_pushing_toward_bot"]) + list(xai["top_pushing_toward_human"])
        # Deduplicate and sort by absolute impact
        seen = {}
        for it in items:
            seen[it["feature"]] = it
        top_items = sorted(seen.values(), key=lambda x: abs(x["rf_shap_value"]))[-7:]

        names = [f"{it['feature']}={it['observed_value']:.2f}" for it in top_items]
        vals = [it["rf_shap_value"] for it in top_items]
        colors = ["#C53030" if v > 0 else "#2F855A" for v in vals]

        y_pos = np.arange(len(names))
        ax.barh(y_pos, vals, color=colors, alpha=0.88)
        ax.axvline(0.0, color="#2D3748", lw=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.3)
        ax.set_xlabel("SHAP Contribution (+ Bot / − Human)")
        gt = case["ground_truth_offline_audit"]["sub_population"]
        rf_s = case["model_scores"]["random_forest"]
        dec = case["meta_ai_human_oversight"]["human_decision"]
        ax.set_title(
            f"{title}\n{case['session_id']} ({gt}) | RF={rf_s:.3f} | Human: {dec}",
            fontsize=9.3,
            fontweight="bold",
        )
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle("M5 Local TreeSHAP Explanations Across All Four Outcomes (TP, TN, FP, FN — Independent Holdout)", fontsize=11.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load/generate frozen base splits + brand-new locked-box independent holdout splits
    base_splits = generate_all_splits(seed=DEFAULT_SEED)
    holdout_splits = generate_independent_holdout_splits(
        seed=INDEPENDENT_HOLDOUT_SEED,
        split_specs=INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    )
    # Strict leakage check across ALL 14 drops (drop_01..drop_14)
    all_splits = {**base_splits, **holdout_splits}
    verify_no_leakage(all_splits)
    save_independent_holdout(holdout_splits, output_dir=DATA_DIR)

    train_df = base_splits["train"]
    cal_df = base_splits["calibration"]
    cal_y = cal_df["label"].to_numpy(dtype=int)

    # 2. Fit all 4 detectors strictly on train.csv
    rule_m = RuleBasedBotDetector().fit(train_df)
    if_m = IsolationForestDetector(random_state=DEFAULT_SEED).fit(train_df)
    ae_m = AutoencoderDetector(random_state=DEFAULT_SEED).fit(train_df)
    rf_m = RandomForestDetector(random_state=DEFAULT_SEED).fit(train_df)
    models: List[BaseBotDetector] = [rule_m, if_m, ae_m, rf_m]

    eval_split_names = ("calibration", "test_ood_drop", "test_holdout_id", "test_holdout_ood")
    scores_by_split: Dict[str, Dict[str, np.ndarray]] = {}
    for sp in eval_split_names:
        scores_by_split[sp] = {m.name: m.score(all_splits[sp]) for m in models}

    # 3. Evaluate all 4 models on brand-new independent holdouts (standard 5% & 2% FPR budgets)
    holdout_rows = []
    for m in models:
        cal_s = scores_by_split["calibration"][m.name]
        for budget in (0.02, 0.05):
            th = calibrate_threshold_for_fpr(cal_s, cal_y, target_fpr=budget)
            for sp in ("test_holdout_id", "test_holdout_ood"):
                ev = evaluate_predictions(scores_by_split[sp][m.name], all_splits[sp], th)
                holdout_rows.append({"model": m.name, "fpr_budget": budget, "split": sp, **ev})
    holdout_metrics_df = pd.DataFrame(holdout_rows)
    holdout_metrics_df.to_csv(RESULTS_DIR / "m5_independent_holdout_metrics.csv", index=False)

    # 4. Compare improved OOD threshold calibration strategies (fit STRICTLY on calibration.csv)
    eval_splits_map = {sp: all_splits[sp] for sp in ("test_ood_drop", "test_holdout_id", "test_holdout_ood")}
    cal_comp_df = compare_calibration_strategies(
        cal_df=cal_df,
        eval_splits=eval_splits_map,
        scores_by_split=scores_by_split,
        target_fpr=0.05,
        subgroup_fpr_cap=0.075,
    )
    cal_comp_df.to_csv(RESULTS_DIR / "m5_calibration_comparison.csv", index=False)

    # 5. Probability calibration (Isotonic & Platt fit STRICTLY on calibration.csv)
    prob_rows = []
    for m_name in ("random_forest", "autoencoder"):
        for method in ("isotonic", "platt"):
            cal_fn = fit_probability_calibrator(scores_by_split["calibration"][m_name], cal_y, method=method)
            for sp in ("test_holdout_id", "test_holdout_ood"):
                raw_s = scores_by_split[sp][m_name]
                cal_p = cal_fn(raw_s)
                y_s = all_splits[sp]["label"].to_numpy(dtype=int)
                prob_rows.append(
                    {
                        "model": m_name,
                        "calibrator": method,
                        "split": sp,
                        **evaluate_probability_calibration(raw_s, cal_p, y_s),
                    }
                )
    prob_df = pd.DataFrame(prob_rows)
    prob_df.to_csv(RESULTS_DIR / "m5_probability_calibration.csv", index=False)

    # 6. TreeSHAP + Autoencoder per-feature MSE on locked-box independent holdouts
    shap_id, base_val = compute_rf_shap_values(rf_m, holdout_splits["test_holdout_id"])
    shap_ood, _ = compute_rf_shap_values(rf_m, holdout_splits["test_holdout_ood"])
    ae_mse_id = compute_ae_feature_mse(ae_m, holdout_splits["test_holdout_id"])
    ae_mse_ood = compute_ae_feature_mse(ae_m, holdout_splits["test_holdout_ood"])

    # Global SHAP importance table (ID vs OOD holdout)
    global_shap_rows = []
    y_ood = holdout_splits["test_holdout_ood"]["label"].to_numpy(dtype=int)
    for idx, feat in enumerate(FEATURE_COLUMNS):
        global_shap_rows.append(
            {
                "feature": feat,
                "mean_abs_shap_holdout_id": round(float(np.mean(np.abs(shap_id[:, idx]))), 4),
                "mean_abs_shap_holdout_ood": round(float(np.mean(np.abs(shap_ood[:, idx]))), 4),
                "mean_signed_shap_ood_humans": round(float(np.mean(shap_ood[y_ood == 0, idx])), 4),
                "mean_signed_shap_ood_bots": round(float(np.mean(shap_ood[y_ood == 1, idx])), 4),
                "mean_ae_mse_ood_humans": round(float(np.mean(ae_mse_ood[y_ood == 0, idx])), 4),
                "mean_ae_mse_ood_bots": round(float(np.mean(ae_mse_ood[y_ood == 1, idx])), 4),
            }
        )
    global_shap_df = pd.DataFrame(global_shap_rows).sort_values("mean_abs_shap_holdout_ood", ascending=False)
    global_shap_df.to_csv(RESULTS_DIR / "m5_shap_global_importance.csv", index=False)

    # 7. Build 8-case XAI + Meta-AI Human Oversight Casebook using subgroup-aware thresholds
    tau_low_sub, sub_thresh_detail = calibrate_threshold_subgroup_aware(
        scores_by_split["calibration"]["random_forest"], cal_df, subgroup_fpr_cap=0.075
    )
    tau_high_strict = calibrate_threshold_for_fpr(scores_by_split["calibration"]["random_forest"], cal_y, 0.02)
    # Ensure tau_low <= tau_high cleanly
    tau_low = min(tau_low_sub, tau_high_strict)
    tau_high = max(tau_low_sub, tau_high_strict)

    audit_jsonl_path = RESULTS_DIR / "m5_human_decisions_audit.jsonl"
    casebook = build_m5_human_oversight_casebook(
        holdout_id_df=holdout_splits["test_holdout_id"],
        holdout_ood_df=holdout_splits["test_holdout_ood"],
        scores_id=scores_by_split["test_holdout_id"],
        scores_ood=scores_by_split["test_holdout_ood"],
        shap_id=shap_id,
        shap_ood=shap_ood,
        base_value=base_val,
        ae_mse_id=ae_mse_id,
        ae_mse_ood=ae_mse_ood,
        tau_low=tau_low,
        tau_high=tau_high,
        audit_jsonl_path=audit_jsonl_path,
    )
    (RESULTS_DIR / "m5_human_oversight_casebook.json").write_text(
        json.dumps(
            {
                "rf_base_value": round(base_val, 4),
                "subgroup_calibrated_tau_low": round(tau_low, 6),
                "strict_2pct_tau_high": round(tau_high, 6),
                "per_subgroup_calibration_thresholds": {k: round(v, 6) for k, v in sub_thresh_detail.items()},
                "cases": casebook,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 8. Controlled error-handling verification log
    err_checks = verify_error_handling(train_df)
    (RESULTS_DIR / "m5_error_handling_checks.json").write_text(json.dumps(err_checks, indent=2), encoding="utf-8")

    # 9. Generate M5 diagnostic figures
    plot_ood_calibration_improvement(cal_comp_df, FIGURES_DIR / "m5_ood_calibration_improvement.png")
    plot_shap_global_summary(shap_ood, holdout_splits["test_holdout_ood"], FIGURES_DIR / "m5_shap_global_summary.png")
    plot_shap_four_quadrant_cases(casebook, FIGURES_DIR / "m5_shap_cases_tp_fp_fn.png")

    print("M5 End-to-End Integration pipeline completed successfully.")
    print("\n--- Calibration Strategy Comparison on Brand-New Locked-Box Holdouts ---")
    view = cal_comp_df[cal_comp_df["split"].isin(["test_holdout_id", "test_holdout_ood"])][
        [
            "split",
            "strategy",
            "threshold",
            "precision",
            "recall_all_bots",
            "recall_evasive_bots",
            "f1",
            "fpr_human_overall",
            "fpr_anxious_refresher",
            "fpr_shared_nat_mobile",
        ]
    ]
    print(view.to_string(index=False))

    print("\n--- Probability Calibration (Brier & ECE) ---")
    print(prob_df.to_string(index=False))

    print("\n--- Global SHAP Importance (Top 6 on Locked-Box OOD Holdout) ---")
    print(global_shap_df.head(6).to_string(index=False))

    print(f"\nHuman Oversight Casebook: {len(casebook)} audited cases written to {audit_jsonl_path}")


if __name__ == "__main__":
    main()
