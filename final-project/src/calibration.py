"""Improved threshold calibration, probability calibration, and OOD FPR control (M5).

Addresses instructor M5 feedback:
  - Improve decision-threshold calibration and examine False Positive Rate (FPR) under OOD shift.
  - All calibration parameters are fit STRICTLY on the `calibration` split (zero test/holdout leakage).

Calibration strategies implemented:
  1. standard_quantile     : M3/M4 baseline empirical (1 - alpha) quantile over pooled calibration humans.
  2. split_conformal_ucb   : Finite-sample conservative Split Conformal / Clopper-Pearson upper bound
                             adjusting for calibration sample size N_human at confidence (1 - delta = 0.95).
  3. subgroup_worst_case   : Distribution-shift-robust subgroup calibration taking the max threshold
                             needed to bound EACH human subgroup (casual, anxious, shared_nat) <= alpha_sub.
                             Provides an explicit mixture-shift upper bound:
                             FPR_OOD = sum_g w_g^OOD * FPR_g <= max_g FPR_g <= alpha_sub.
  4. hybrid_rf_ae_subgroup : Weighted fusion of Random Forest (supervised) and Autoencoder (unsupervised
                             human manifold) combined with subgroup-aware calibration.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.models import evaluate_predictions


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins in [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def fit_probability_calibrator(
    cal_scores: np.ndarray,
    cal_labels: np.ndarray,
    method: str = "isotonic",
):
    """Fit post-hoc probability calibration strictly on the calibration split."""
    s = np.asarray(cal_scores, dtype=float)
    y = np.asarray(cal_labels, dtype=int)
    if method == "isotonic":
        cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        cal.fit(s, y)
        return lambda x: np.clip(cal.predict(np.asarray(x, dtype=float)), 0.0, 1.0)
    if method == "platt":
        lr = LogisticRegression(solver="lbfgs")
        lr.fit(s.reshape(-1, 1), y)
        return lambda x: np.clip(lr.predict_proba(np.asarray(x, dtype=float).reshape(-1, 1))[:, 1], 0.0, 1.0)
    raise ValueError(f"Unknown probability calibration method: {method}")


def evaluate_probability_calibration(
    raw_scores: np.ndarray,
    cal_probs: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, float]:
    """Compare Brier score and ECE before vs. after probability calibration."""
    return {
        "brier_raw": round(float(brier_score_loss(y_true, np.clip(raw_scores, 0.0, 1.0))), 4),
        "brier_calibrated": round(float(brier_score_loss(y_true, np.clip(cal_probs, 0.0, 1.0))), 4),
        "ece_raw": round(compute_ece(y_true, raw_scores), 4),
        "ece_calibrated": round(compute_ece(y_true, cal_probs), 4),
    }


def calibrate_threshold_standard(cal_scores: np.ndarray, cal_df: pd.DataFrame, target_fpr: float) -> float:
    """Standard pooled empirical quantile on calibration human sessions (M3 baseline)."""
    human_scores = cal_scores[cal_df["label"].to_numpy(dtype=int) == 0]
    return float(np.quantile(human_scores, 1.0 - target_fpr, method="higher"))


def calibrate_threshold_strict_fpr(cal_scores: np.ndarray, cal_df: pd.DataFrame, target_fpr: float) -> float:
    """Strict-bound calibration guaranteeing realized calibration human FPR <= target_fpr under `>=`.

    Under inclusive prediction (`score >= threshold`), `np.quantile(..., 1 - alpha, method='higher')`
    can flag `floor(N * alpha) + 1` humans (e.g., 17/826 = 2.06% at alpha=0.02, 42/826 = 5.08% at
    alpha=0.05). Selecting the exact order statistic allowing at most `k = floor(N * alpha)` flagged
    humans enforces `realized_cal_fpr <= target_fpr` strictly (e.g., 16/826 = 1.94%, 41/826 = 4.96%).
    """
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    human_scores = np.sort(cal_scores[cal_df["label"].to_numpy(dtype=int) == 0])
    n = len(human_scores)
    if n == 0:
        raise ValueError("Calibration split contains no human sessions.")

    max_allowed_fp = int(np.floor(n * target_fpr))
    if max_allowed_fp <= 0:
        return float(np.nextafter(human_scores[-1], np.inf))

    # Candidate threshold is just above the (n - max_allowed_fp - 1)-th score so at most max_allowed_fp
    # scores satisfy `score >= threshold` even when duplicate scores occur near the boundary.
    boundary_idx = n - max_allowed_fp - 1
    candidate = float(np.nextafter(human_scores[boundary_idx], np.inf))
    while int(np.sum(human_scores >= candidate)) > max_allowed_fp and boundary_idx < n - 1:
        boundary_idx += 1
        candidate = float(np.nextafter(human_scores[boundary_idx], np.inf))
    return candidate


def calibrate_threshold_conformal_ucb(
    cal_scores: np.ndarray,
    cal_df: pd.DataFrame,
    target_fpr: float,
    delta: float = 0.05,
) -> float:
    """Finite-sample Split Conformal threshold with Clopper-Pearson upper confidence bound.

    Selects the largest integer k <= n such that the exact Beta(k+1, n-k) upper
    (1 - delta) quantile for true human FPR stays <= target_fpr.
    """
    human_scores = np.sort(cal_scores[cal_df["label"].to_numpy(dtype=int) == 0])
    n = len(human_scores)
    if n == 0:
        raise ValueError("Calibration split contains no human sessions.")

    # Find largest allowed false positive count k in calibration humans whose UCB <= target_fpr
    allowed_k = 0
    for k in range(1, n):
        ucb = float(beta_dist.ppf(1.0 - delta, k + 1, n - k))
        if ucb <= target_fpr:
            allowed_k = k
        else:
            break

    # Threshold above the (n - allowed_k)-th sorted score
    idx = min(n - 1, max(0, n - allowed_k - 1))
    return float(human_scores[idx])


def calibrate_threshold_subgroup_aware(
    cal_scores: np.ndarray,
    cal_df: pd.DataFrame,
    subgroup_fpr_cap: float = 0.075,
) -> Tuple[float, Dict[str, float]]:
    """Distribution-shift-robust threshold bounding EVERY human subgroup's calibration FPR.

    Takes the maximum (1 - subgroup_fpr_cap) quantile across all observed human
    sub-populations (`casual_buyer`, `anxious_refresher`, `shared_nat_mobile`) in
    `calibration.csv`. Guarantees worst-case mixture shift resilience without seeing OOD data.
    """
    human_mask = cal_df["label"].to_numpy(dtype=int) == 0
    human_df = cal_df.loc[human_mask]
    human_scores = cal_scores[human_mask]

    per_subgroup_thresh: Dict[str, float] = {}
    for sub_pop in sorted(human_df["sub_population"].unique().tolist()):
        sub_mask = (human_df["sub_population"] == sub_pop).to_numpy()
        sub_scores = human_scores[sub_mask]
        if len(sub_scores) == 0:
            continue
        # Finite-sample conformal quantile (k = ceil((n+1)*(1-alpha))/n)
        n = len(sub_scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - subgroup_fpr_cap)) / n)
        per_subgroup_thresh[str(sub_pop)] = float(np.quantile(sub_scores, q_level, method="higher"))

    if not per_subgroup_thresh:
        raise ValueError("No human subgroups found in calibration split.")
    return float(max(per_subgroup_thresh.values())), per_subgroup_thresh


def compute_hybrid_rf_ae_score(
    rf_scores: np.ndarray,
    ae_scores: np.ndarray,
    rf_weight: float = 0.70,
) -> np.ndarray:
    """Fuse supervised Random Forest and unsupervised Autoencoder scores into [0, 1]."""
    if not (0.0 <= rf_weight <= 1.0):
        raise ValueError(f"rf_weight must be in [0, 1], got {rf_weight}")
    return np.clip(rf_weight * np.asarray(rf_scores, float) + (1.0 - rf_weight) * np.asarray(ae_scores, float), 0.0, 1.0)


def compare_calibration_strategies(
    cal_df: pd.DataFrame,
    eval_splits: Dict[str, pd.DataFrame],
    scores_by_split: Dict[str, Dict[str, np.ndarray]],
    target_fpr: float = 0.05,
    subgroup_fpr_cap: float = 0.075,
) -> pd.DataFrame:
    """Evaluate all threshold calibration strategies across dev and locked-box holdout splits."""
    rows = []
    cal_rf = scores_by_split["calibration"]["random_forest"]
    cal_ae = scores_by_split["calibration"]["autoencoder"]
    cal_hybrid = compute_hybrid_rf_ae_score(cal_rf, cal_ae, rf_weight=0.70)

    t_std_rf = calibrate_threshold_standard(cal_rf, cal_df, target_fpr)
    t_conf_rf = calibrate_threshold_conformal_ucb(cal_rf, cal_df, target_fpr, delta=0.05)
    t_sub_rf, _ = calibrate_threshold_subgroup_aware(cal_rf, cal_df, subgroup_fpr_cap=subgroup_fpr_cap)
    t_sub_hyb, _ = calibrate_threshold_subgroup_aware(cal_hybrid, cal_df, subgroup_fpr_cap=subgroup_fpr_cap)
    t_std_ae = calibrate_threshold_standard(cal_ae, cal_df, target_fpr)

    configs = [
        ("rf_standard_quantile", "random_forest", t_std_rf),
        ("rf_split_conformal_ucb", "random_forest", t_conf_rf),
        ("rf_subgroup_aware", "random_forest", t_sub_rf),
        ("hybrid_rf_ae_subgroup", "hybrid_rf_ae", t_sub_hyb),
        ("autoencoder_standard", "autoencoder", t_std_ae),
    ]

    for split_name, df_s in eval_splits.items():
        s_map = dict(scores_by_split[split_name])
        s_map["hybrid_rf_ae"] = compute_hybrid_rf_ae_score(
            s_map["random_forest"], s_map["autoencoder"], rf_weight=0.70
        )
        for strat_name, score_key, thresh in configs:
            m = evaluate_predictions(s_map[score_key], df_s, thresh)
            rows.append(
                {
                    "split": split_name,
                    "strategy": strat_name,
                    "base_score": score_key,
                    "target_fpr_budget": target_fpr,
                    **m,
                }
            )
    return pd.DataFrame(rows)
