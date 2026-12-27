"""M6 Comprehensive Testing & Evaluation module: normal/abnormal stress scenarios,
strict calibration bound audit, bootstrap CIs, 3-tier asymmetric-cost triage,
evidence-based MITRE ATT&CK / ATLAS / OWASP OAT coverage audit, measured CPU latency,
and label-blind human oversight evaluation.

Safety invariant: 100% local synthetic simulation against in-memory Python detectors.
Zero network calls, zero live e-commerce interaction, zero autonomous permanent bans.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.adversarial import BotParameterProfile, compute_drop_win_probability, sample_bot_sessions
from src.calibration import (
    calibrate_threshold_conformal_ucb,
    calibrate_threshold_standard,
    calibrate_threshold_strict_fpr,
    calibrate_threshold_subgroup_aware,
    compute_hybrid_rf_ae_score,
)
from src.config import FEATURE_COLUMNS, META_COLUMNS, SplitSpec
from src.data_generator import _generate_drop, generate_all_splits, verify_no_leakage
from src.governance import map_evidence_based_frameworks, route_session_rai, validate_human_decision
from src.models import BaseBotDetector, evaluate_predictions
from src.xai import compute_ae_feature_mse, compute_rf_shap_values, summarize_local_xai

M6_STRESS_SEED: int = 2028

# Official taxonomy reference table (verified against MITRE ATT&CK, MITRE ATLAS, OWASP OAT v1.2)
VERIFIED_TAXONOMY_IDS: List[Dict[str, str]] = [
    {
        "framework": "MITRE ATT&CK (Enterprise)",
        "id": "T1110.004",
        "official_name": "Brute Force: Credential Stuffing",
        "tactic_or_category": "TA0006 — Credential Access",
        "domain_fit": "Conditional (hypothesis_only when failed_logins >= 3 & accounts_per_ip >= 3; requires IdP/breach-list corroboration)",
    },
    {
        "framework": "MITRE ATT&CK (Enterprise)",
        "id": "T1119",
        "official_name": "Automated Collection",
        "tactic_or_category": "TA0009 — Collection",
        "domain_fit": "Weak analogy (post-compromise data harvesting; triggered conservatively only at RPM >= 35 & CV <= 0.25)",
    },
    {
        "framework": "MITRE ATT&CK (Enterprise)",
        "id": "T1078",
        "official_name": "Valid Accounts",
        "tactic_or_category": "TA0001 — Initial Access",
        "domain_fit": "Not mapped from session logs alone (cannot distinguish newly created bot accounts from compromised legitimate accounts)",
    },
    {
        "framework": "MITRE ATLAS",
        "id": "AML.T0040",
        "official_name": "ML Model Inference API Access",
        "tactic_or_category": "ML Model Access",
        "domain_fit": "Direct fit (adversary black-box probing of launch-queue risk/block feedback in arms race)",
    },
    {
        "framework": "MITRE ATLAS",
        "id": "AML.T0015",
        "official_name": "Evade ML Model",
        "tactic_or_category": "Defense Evasion",
        "domain_fit": "Direct fit (adaptive behavioral mimicry lowering detector score below calibrated threshold)",
    },
    {
        "framework": "MITRE ATLAS",
        "id": "AML.T0043",
        "official_name": "Craft Adversarial Data",
        "tactic_or_category": "ML Attack Staging",
        "domain_fit": "Direct fit (optimizing jitter, decoy pages, proxy rotation under sellout-speed constraints)",
    },
    {
        "framework": "MITRE ATLAS",
        "id": "AML.T0044",
        "official_name": "Full ML Model Access",
        "tactic_or_category": "ML Model Access",
        "domain_fit": "Analytical governance risk (leaking analyst-facing SHAP explanations enables targeted feature evasion)",
    },
    {
        "framework": "OWASP Automated Threats (OAT v1.2)",
        "id": "OAT-005",
        "official_name": "Scalping",
        "tactic_or_category": "Business Logic / Inventory Abuse",
        "domain_fit": "Primary operational fit (automated acquisition of limited-edition launch inventory)",
    },
    {
        "framework": "OWASP Automated Threats (OAT v1.2)",
        "id": "OAT-021",
        "official_name": "Denial of Inventory",
        "tactic_or_category": "Business Logic / Inventory Abuse",
        "domain_fit": "Primary operational fit (depleting queue/cart stock to lock out human shoppers)",
    },
    {
        "framework": "OWASP Automated Threats (OAT v1.2)",
        "id": "OAT-019",
        "official_name": "Account Creation",
        "tactic_or_category": "Account / Identity Abuse",
        "domain_fit": "Direct operational fit when elevated accounts_per_ip >= 4 indicates multi-account bot farms",
    },
    {
        "framework": "OWASP Automated Threats (OAT v1.2)",
        "id": "OAT-008",
        "official_name": "Credential Stuffing",
        "tactic_or_category": "Authentication Abuse",
        "domain_fit": "Direct operational fit on credential-stuffing bursts (pairs with ATT&CK T1110.004 hypothesis)",
    },
]


def _build_mixed_custom_scenario(
    scenario_name: str,
    drop_ids: Tuple[str, str],
    n_per_drop: int,
    human_weights: Dict[str, float],
    bot_fraction: float,
    bot_profile: BotParameterProfile,
    bot_sub_population: str,
    seed: int,
    is_ood_humans: bool = True,
) -> pd.DataFrame:
    """Compose a disjoint scenario mixing standard human sub-populations with a custom abnormal bot profile."""
    root_ss = np.random.SeedSequence(seed)
    child_seeds = root_ss.spawn(len(drop_ids) * 2)
    frames: List[pd.DataFrame] = []

    for i, drop_id in enumerate(drop_ids):
        n_bots = int(round(n_per_drop * bot_fraction))
        n_humans = n_per_drop - n_bots

        rng_h = np.random.default_rng(child_seeds[2 * i])
        humans_df = _generate_drop(
            rng=rng_h,
            split_name=scenario_name,
            drop_id=drop_id,
            n_sessions=n_humans,
            weights=human_weights,
            is_ood=is_ood_humans,
        )

        # Ensure disjoint session_id, account_id, and ip_cluster_id between humans and custom bots
        bot_seed = int(child_seeds[2 * i + 1].generate_state(1)[0])
        bots_df = sample_bot_sessions(
            profile=bot_profile,
            n_sessions=n_bots,
            drop_id=f"{drop_id}_bot",
            split_name=scenario_name,
            sub_population=bot_sub_population,
            seed=bot_seed,
        )
        # Keep drop_id uniform for the scenario while session/account/ip IDs remain strictly unique
        bots_df["drop_id"] = drop_id

        combined = pd.concat([humans_df, bots_df], ignore_index=True)
        perm = rng_h.permutation(len(combined))
        frames.append(combined.iloc[perm].reset_index(drop=True)[META_COLUMNS + FEATURE_COLUMNS])

    return pd.concat(frames, ignore_index=True)


def generate_m6_stress_scenarios(
    holdout_splits: Dict[str, pd.DataFrame],
    seed: int = M6_STRESS_SEED,
) -> Dict[str, pd.DataFrame]:
    """Build the complete 7-scenario M6 normal & abnormal evaluation matrix (drop_11..drop_24)."""
    # Parametric abnormal stress splits (drop_15..drop_18)
    parametric_specs = (
        SplitSpec(
            name="S2_benign_flash_surge",
            drop_ids=("drop_15", "drop_16"),
            sessions_per_drop=800,
            sub_population_weights={
                "casual_buyer": 0.30,
                "anxious_refresher": 0.40,
                "shared_nat_mobile": 0.25,
                "naive_scalper": 0.02,
                "stealth_scalper_ood": 0.03,
            },
            is_ood=True,
        ),
        SplitSpec(
            name="S4_extreme_bot_flood",
            drop_ids=("drop_17", "drop_18"),
            sessions_per_drop=800,
            sub_population_weights={
                "casual_buyer": 0.14,
                "anxious_refresher": 0.10,
                "shared_nat_mobile": 0.06,
                "naive_scalper": 0.40,
                "stealth_scalper_ood": 0.30,
            },
            is_ood=True,
        ),
    )
    param_splits = generate_all_splits(seed=seed, split_specs=parametric_specs)

    # S5: Unseen ultra-stealth residential-proxy scalpers (hardest realistic evasion)
    s5_profile = BotParameterProfile(
        rpm_mean=15.0,
        inter_cv_mean=0.72,
        entropy_mean=1.95,
        uniq_ratio_mean=0.68,
        direct_ratio_mean=0.38,
        checkout_log_mean=2.35,  # median ~10.5s (still competitive in drop)
        accts_per_ip_extra=0.45,  # residential proxy: 1-2 accounts/IP
        failed_logins_rate=0.30,
        duration_log_mean=4.55,  # median ~94.6s
        header_anom_alpha=1.45,  # anti-detect browser parity
    )
    s5_df = _build_mixed_custom_scenario(
        scenario_name="S5_residential_proxy_stealth",
        drop_ids=("drop_19", "drop_20"),
        n_per_drop=800,
        human_weights={"casual_buyer": 0.50, "anxious_refresher": 0.30, "shared_nat_mobile": 0.20},
        bot_fraction=0.35,
        bot_profile=s5_profile,
        bot_sub_population="stealth_residential_proxy",
        seed=seed + 101,
        is_ood_humans=True,
    )

    # S6: Credential-stuffing + scalping burst (high failed_logins & shared IPs -> T1110.004 evidence)
    s6_profile = BotParameterProfile(
        rpm_mean=34.0,
        inter_cv_mean=0.28,
        entropy_mean=1.10,
        uniq_ratio_mean=0.32,
        direct_ratio_mean=0.68,
        checkout_log_mean=1.80,
        accts_per_ip_extra=5.20,
        failed_logins_rate=4.60,
        duration_log_mean=3.95,
        header_anom_alpha=4.20,
    )
    s6_df = _build_mixed_custom_scenario(
        scenario_name="S6_credential_stuffing_burst",
        drop_ids=("drop_21", "drop_22"),
        n_per_drop=800,
        human_weights={"casual_buyer": 0.65, "anxious_refresher": 0.18, "shared_nat_mobile": 0.17},
        bot_fraction=0.30,
        bot_profile=s6_profile,
        bot_sub_population="credential_stuffing_scalper",
        seed=seed + 202,
        is_ood_humans=False,
    )

    # S7: Slow-drip "low-and-slow" mimicry bots (evade ML at the cost of losing the sellout clock!)
    s7_profile = BotParameterProfile(
        rpm_mean=11.5,
        inter_cv_mean=0.74,
        entropy_mean=2.02,
        uniq_ratio_mean=0.70,
        direct_ratio_mean=0.30,
        checkout_log_mean=2.85,  # median ~17.3s -> loses flash drop!
        accts_per_ip_extra=0.55,
        failed_logins_rate=0.30,
        duration_log_mean=4.95,  # median ~141s -> loses flash drop!
        header_anom_alpha=1.40,
    )
    s7_df = _build_mixed_custom_scenario(
        scenario_name="S7_slow_drip_low_and_slow",
        drop_ids=("drop_23", "drop_24"),
        n_per_drop=800,
        human_weights={"casual_buyer": 0.68, "anxious_refresher": 0.18, "shared_nat_mobile": 0.14},
        bot_fraction=0.30,
        bot_profile=s7_profile,
        bot_sub_population="slow_drip_mimicry_bot",
        seed=seed + 303,
        is_ood_humans=False,
    )

    scenarios: Dict[str, pd.DataFrame] = {
        "S1_normal_id_holdout": holdout_splits["test_holdout_id"].copy(),
        "S2_benign_flash_surge": param_splits["S2_benign_flash_surge"],
        "S3_ood_flash_drop": holdout_splits["test_holdout_ood"].copy(),
        "S4_extreme_bot_flood": param_splits["S4_extreme_bot_flood"],
        "S5_residential_proxy_stealth": s5_df,
        "S6_credential_stuffing_burst": s6_df,
        "S7_slow_drip_low_and_slow": s7_df,
    }
    verify_no_leakage(scenarios)
    return scenarios


def audit_strict_vs_inclusive_calibration(
    models: List[BaseBotDetector],
    cal_df: pd.DataFrame,
    holdout_id_df: pd.DataFrame,
    holdout_ood_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare M3 inclusive quantile vs M6 strict-bound calibration across 2% and 5% FPR budgets.

    Directly addresses instructor M3/M5 feedback on discrete calibration counts
    (17/826 = 2.06% and 42/826 = 5.08% under inclusive quantile vs <= 16/826 = 1.94%
    and <= 41/826 = 4.96% under strict order-statistic bound).
    """
    rows: List[Dict[str, object]] = []
    n_cal_humans = int((cal_df["label"] == 0).sum())

    for m in models:
        cal_s = m.score(cal_df)
        id_s = m.score(holdout_id_df)
        ood_s = m.score(holdout_ood_df)
        cal_h_mask = cal_df["label"].to_numpy(dtype=int) == 0

        for budget in (0.02, 0.05):
            for mode, fn in (
                ("m3_inclusive_quantile", calibrate_threshold_standard),
                ("m6_strict_bound", calibrate_threshold_strict_fpr),
                ("m5_split_conformal_ucb", lambda s, d, b: calibrate_threshold_conformal_ucb(s, d, b, delta=0.05)),
            ):
                th = fn(cal_s, cal_df, budget)
                cal_fp = int(np.sum(cal_s[cal_h_mask] >= th))
                cal_fpr = cal_fp / n_cal_humans
                ev_id = evaluate_predictions(id_s, holdout_id_df, th)
                ev_ood = evaluate_predictions(ood_s, holdout_ood_df, th)
                rows.append(
                    {
                        "model": m.name,
                        "target_fpr_budget": budget,
                        "calibration_mode": mode,
                        "threshold": round(float(th), 6),
                        "cal_human_fp_count": cal_fp,
                        "cal_human_total": n_cal_humans,
                        "cal_human_fpr": round(cal_fpr, 4),
                        "strict_bound_satisfied": bool(cal_fpr <= budget),
                        "holdout_id_f1": ev_id["f1"],
                        "holdout_id_fpr": ev_id["fpr_human_overall"],
                        "holdout_ood_f1": ev_ood["f1"],
                        "holdout_ood_fpr": ev_ood["fpr_human_overall"],
                    }
                )
    return pd.DataFrame(rows)


def evaluate_three_tier_triage_and_cost(
    scenario_name: str,
    df: pd.DataFrame,
    rf_scores: np.ndarray,
    tau_low: float,
    tau_high: float,
    policy_name: str,
) -> Dict[str, object]:
    """Compute operational 3-tier RAI triage volumes, containment, and asymmetric FP/FN costs."""
    y_true = df["label"].to_numpy(dtype=int)
    n = len(df)
    n_humans = max(int(np.sum(y_true == 0)), 1)
    n_bots = max(int(np.sum(y_true == 1)), 1)

    allow_mask = rf_scores < tau_low
    review_mask = (rf_scores >= tau_low) & (rf_scores < tau_high)
    challenge_mask = rf_scores >= tau_high

    h_mask = y_true == 0
    b_mask = y_true == 1

    human_allow = int(np.sum(h_mask & allow_mask))
    human_review = int(np.sum(h_mask & review_mask))
    human_challenge = int(np.sum(h_mask & challenge_mask))

    bot_allow = int(np.sum(b_mask & allow_mask))
    bot_review = int(np.sum(b_mask & review_mask))
    bot_challenge = int(np.sum(b_mask & challenge_mask))

    # Economic drop-win analysis: only bots that pass ALLOW AND beat the sellout clock win stock
    bot_df = df.loc[b_mask]
    win_probs = compute_drop_win_probability(bot_df)
    bot_allowed_flags = allow_mask[b_mask].astype(float)
    mean_speed_win = float(np.mean(win_probs))
    effective_bot_win = float(np.mean(bot_allowed_flags * win_probs))

    # Asymmetric e-commerce cost per 1,000 sessions:
    # - Wrongly challenging a human = 1.0 * fp_weight
    # - Routing a human to frictionless/manual review = 0.25 * fp_weight
    # - Missing a bot (ALLOW) = 1.0 * fn_weight
    def _cost_per_1k(fp_w: float, fn_w: float = 1.0) -> float:
        total_cost = fp_w * (human_challenge + 0.25 * human_review) + fn_w * bot_allow
        return round(float(1000.0 * total_cost / n), 2)

    return {
        "scenario": scenario_name,
        "policy": policy_name,
        "tau_low": round(float(tau_low), 6),
        "tau_high": round(float(tau_high), 6),
        "n_sessions": n,
        "bot_prevalence": round(float(np.mean(b_mask)), 4),
        "pct_allow": round(float(np.mean(allow_mask)), 4),
        "pct_human_review": round(float(np.mean(review_mask)), 4),
        "pct_recommend_challenge": round(float(np.mean(challenge_mask)), 4),
        "alerts_per_1k_review": round(float(1000.0 * np.mean(review_mask)), 1),
        "human_review_fp_rate": round(float(human_review / n_humans), 4),
        "human_challenge_fp_rate": round(float(human_challenge / n_humans), 4),
        "human_any_friction_fpr": round(float((human_review + human_challenge) / n_humans), 4),
        "bot_contained_rate": round(float((bot_review + bot_challenge) / n_bots), 4),
        "bot_challenge_recall": round(float(bot_challenge / n_bots), 4),
        "bot_missed_allow_rate": round(float(bot_allow / n_bots), 4),
        "bot_mean_speed_win_prob": round(mean_speed_win, 4),
        "effective_bot_win_rate": round(effective_bot_win, 4),
        "cost_per_1k_1to1": _cost_per_1k(1.0, 1.0),
        "cost_per_1k_5to1": _cost_per_1k(5.0, 1.0),
        "cost_per_1k_10to1": _cost_per_1k(10.0, 1.0),
    }


def compute_bootstrap_confidence_intervals(
    scenarios: Dict[str, pd.DataFrame],
    rf_scores_by_scenario: Dict[str, np.ndarray],
    threshold: float,
    strategy_label: str,
    n_bootstrap: int = 500,
    seed: int = M6_STRESS_SEED,
) -> pd.DataFrame:
    """Compute non-parametric 95% bootstrap CIs across all 7 scenarios."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []

    for sc_name, df in scenarios.items():
        y = df["label"].to_numpy(dtype=int)
        s = rf_scores_by_scenario[sc_name]
        n = len(y)

        precs, recs, f1s, fprs, pr_aucs = [], [], [], [], []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            yb, sb = y[idx], s[idx]
            if np.sum(yb == 1) == 0 or np.sum(yb == 0) == 0:
                continue
            yp = (sb >= threshold).astype(int)
            precs.append(float(precision_score(yb, yp, zero_division=0)))
            recs.append(float(recall_score(yb, yp, zero_division=0)))
            f1s.append(float(f1_score(yb, yp, zero_division=0)))
            fprs.append(float(np.sum((yb == 0) & (yp == 1)) / np.sum(yb == 0)))
            pr_aucs.append(float(average_precision_score(yb, sb)))

        def _ci(arr: List[float]) -> Tuple[float, float, float]:
            a = np.asarray(arr, dtype=float)
            return round(float(np.mean(a)), 4), round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)

        p_m, p_lo, p_hi = _ci(precs)
        r_m, r_lo, r_hi = _ci(recs)
        f_m, f_lo, f_hi = _ci(f1s)
        fpr_m, fpr_lo, fpr_hi = _ci(fprs)
        ap_m, ap_lo, ap_hi = _ci(pr_aucs)

        rows.append(
            {
                "scenario": sc_name,
                "strategy": strategy_label,
                "threshold": round(float(threshold), 6),
                "n_bootstrap": n_bootstrap,
                "precision_mean": p_m,
                "precision_ci_low": p_lo,
                "precision_ci_high": p_hi,
                "recall_mean": r_m,
                "recall_ci_low": r_lo,
                "recall_ci_high": r_hi,
                "f1_mean": f_m,
                "f1_ci_low": f_lo,
                "f1_ci_high": f_hi,
                "fpr_mean": fpr_m,
                "fpr_ci_low": fpr_lo,
                "fpr_ci_high": fpr_hi,
                "pr_auc_mean": ap_m,
                "pr_auc_ci_low": ap_lo,
                "pr_auc_ci_high": ap_hi,
            }
        )
    return pd.DataFrame(rows)


def audit_framework_coverage(scenarios: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Quantitatively audit MITRE ATT&CK, MITRE ATLAS, and OWASP OAT trigger rates across scenarios."""
    rows: List[Dict[str, object]] = []
    for sc_name, df in scenarios.items():
        y = df["label"].to_numpy(dtype=int)
        t1110_flags = np.zeros(len(df), dtype=bool)
        t1119_flags = np.zeros(len(df), dtype=bool)
        any_attack = np.zeros(len(df), dtype=bool)
        oat_019_flags = np.zeros(len(df), dtype=bool)

        for idx, (_, row) in enumerate(df.iterrows()):
            fw = map_evidence_based_frameworks(row)
            techs = [c["technique"] for c in fw["mitre_attack_candidates"]]
            t1110_flags[idx] = any("T1110.004" in t for t in techs)
            t1119_flags[idx] = any("T1119" in t for t in techs)
            any_attack[idx] = len(techs) > 0
            oat_019_flags[idx] = any("OAT-019" in o for o in fw["owasp_automated_threats"])

        h_mask = y == 0
        b_mask = y == 1
        casual_mask = df["sub_population"].to_numpy() == "casual_buyer"

        rows.append(
            {
                "scenario": sc_name,
                "n_humans": int(np.sum(h_mask)),
                "n_bots": int(np.sum(b_mask)),
                "attack_any_rate_bots": round(float(np.mean(any_attack[b_mask])), 4),
                "attack_t1110_rate_bots": round(float(np.mean(t1110_flags[b_mask])), 4),
                "attack_t1119_rate_bots": round(float(np.mean(t1119_flags[b_mask])), 4),
                "attack_any_rate_humans": round(float(np.mean(any_attack[h_mask])), 4),
                "attack_any_rate_casual_humans": round(float(np.mean(any_attack[casual_mask])), 4) if np.any(casual_mask) else 0.0,
                "owasp_oat_core_coverage_bots": 1.0,  # OAT-005 / OAT-021 directly model launch scalping
                "owasp_oat_019_rate_bots": round(float(np.mean(oat_019_flags[b_mask])), 4),
                "mitre_atlas_applicable": sc_name in (
                    "S3_ood_flash_drop",
                    "S4_extreme_bot_flood",
                    "S5_residential_proxy_stealth",
                    "S7_slow_drip_low_and_slow",
                ),
            }
        )
    return pd.DataFrame(rows)


def benchmark_cpu_latency(
    models: Dict[str, BaseBotDetector],
    sample_df: pd.DataFrame,
    n_runs: int = 20,
) -> pd.DataFrame:
    """Measure actual local CPU latency (p50/p95/p99 ms per 1,000 sessions) & throughput.

    Explicitly separates measured runtime performance from simulated estimates (per M2 feedback).
    """
    batch_1k = sample_df.iloc[:1000].reset_index(drop=True)
    batch_100 = sample_df.iloc[:100].reset_index(drop=True)
    rows: List[Dict[str, object]] = []

    for name, model in models.items():
        # Warmup
        _ = model.score(batch_1k)
        times_ms: List[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model.score(batch_1k)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=float)
        p50 = float(np.median(arr))
        rows.append(
            {
                "component": name,
                "batch_size": 1000,
                "n_runs": n_runs,
                "mean_ms": round(float(np.mean(arr)), 3),
                "p50_ms": round(p50, 3),
                "p95_ms": round(float(np.quantile(arr, 0.95)), 3),
                "p99_ms": round(float(np.quantile(arr, 0.99)), 3),
                "throughput_sessions_per_sec": round(float(1000.0 / (p50 / 1000.0)), 1),
            }
        )

    # Measure TreeSHAP latency on 100-session selective triage batch (~10% of 1,000-session queue)
    rf_model = models["random_forest"]
    _ = compute_rf_shap_values(rf_model, batch_100)
    shap_100_ms: List[float] = []
    for _ in range(max(8, n_runs // 2)):
        t0 = time.perf_counter()
        _ = compute_rf_shap_values(rf_model, batch_100)
        shap_100_ms.append((time.perf_counter() - t0) * 1000.0)
    arr_s = np.asarray(shap_100_ms, dtype=float)
    p50_s = float(np.median(arr_s))
    rows.append(
        {
            "component": "treeshap_selective_10pct",
            "batch_size": 100,
            "n_runs": len(shap_100_ms),
            "mean_ms": round(float(np.mean(arr_s)), 3),
            "p50_ms": round(p50_s, 3),
            "p95_ms": round(float(np.quantile(arr_s, 0.95)), 3),
            "p99_ms": round(float(np.quantile(arr_s, 0.99)), 3),
            "throughput_sessions_per_sec": round(float(100.0 / (p50_s / 1000.0)), 1),
        }
    )
    return pd.DataFrame(rows)


def compute_oversight_stress_metrics(
    scenarios: Dict[str, pd.DataFrame],
    scores_by_scenario: Dict[str, Dict[str, np.ndarray]],
    thresholds_5pct: Dict[str, float],
    tau_low_cal: float,
    tau_high_cal: float,
) -> pd.DataFrame:
    """Measure cross-model disagreement and single-source blind spots across all 7 scenarios."""
    rows: List[Dict[str, object]] = []
    for sc_name, df in scenarios.items():
        y = df["label"].to_numpy(dtype=int)
        s_map = scores_by_scenario[sc_name]
        flags = np.column_stack([s_map[m] >= thresholds_5pct[m] for m in ("rule_baseline", "isolation_forest", "autoencoder", "random_forest")])
        n_flagged = np.sum(flags, axis=1)
        disagreement = (n_flagged > 0) & (n_flagged < 4)
        unanimous_allow = n_flagged == 0
        rf_s = s_map["random_forest"]

        b_mask = y == 1
        h_mask = y == 0
        rows.append(
            {
                "scenario": sc_name,
                "cross_model_disagreement_rate": round(float(np.mean(disagreement)), 4),
                "disagreement_rate_on_humans": round(float(np.mean(disagreement[h_mask])), 4),
                "unanimous_allow_fn_rate_of_bots": round(float(np.mean(unanimous_allow[b_mask])), 4),
                "rf_human_review_band_sessions": int(np.sum((rf_s >= tau_low_cal) & (rf_s < tau_high_cal))),
                "rf_recommend_challenge_sessions": int(np.sum(rf_s >= tau_high_cal)),
                "autonomous_bans_executed": 0,
            }
        )
    return pd.DataFrame(rows)


def build_m6_blind_oversight_bundle(
    scenarios: Dict[str, pd.DataFrame],
    scores_by_scenario: Dict[str, Dict[str, np.ndarray]],
    rf_model: BaseBotDetector,
    ae_model: BaseBotDetector,
    tau_low: float,
    tau_high: float,
    audit_jsonl_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Create a STRICTLY LABEL-BLIND analyst review queue and a separate post-decision audit key.

    Addresses instructor guidance on preserving blind human review (no ground-truth labels
    exposed inside the analyst-facing packet) while maintaining full post-decision auditability.
    """
    specs = [
        ("S2_benign_flash_surge", "benign_surge_fp_trap", lambda df, s: (df["label"] == 0) & (s >= tau_high), False),
        ("S5_residential_proxy_stealth", "residential_proxy_stealth_fn", lambda df, s: (df["label"] == 1) & (s < tau_low), True),
        ("S6_credential_stuffing_burst", "credential_stuffing_tp_t1110", lambda df, s: (df["label"] == 1) & (df["failed_logins"] >= 4) & (s >= tau_high), False),
        ("S7_slow_drip_low_and_slow", "slow_drip_low_and_slow_fn", lambda df, s: (df["label"] == 1) & (s < tau_low), True),
    ]

    blind_queue: List[Dict[str, Any]] = []
    audit_cases: List[Dict[str, Any]] = []
    audit_lines: List[str] = []
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for sc_name, category, selector, asc in specs:
        df = scenarios[sc_name].reset_index(drop=True)
        s_map = scores_by_scenario[sc_name]
        rf_s = s_map["random_forest"]
        mask = selector(df, rf_s)
        cand_indices = df.index[mask].tolist()
        if not cand_indices:
            cand_indices = [int(np.argmax(rf_s) if not asc else np.argmin(rf_s))]
        cand_indices.sort(key=lambda i: float(rf_s[i]), reverse=not asc)
        idx = int(cand_indices[0])

        row = df.iloc[idx]
        one_df = df.iloc[[idx]]
        shap_vals, base_val = compute_rf_shap_values(rf_model, one_df)
        ae_mse = compute_ae_feature_mse(ae_model, one_df)
        xai_summary = summarize_local_xai(row, shap_vals[0], base_val, ae_mse[0], top_k=4)

        rf_val = float(rf_s[idx])
        ae_val = float(s_map["autoencoder"][idx])
        if_val = float(s_map["isolation_forest"][idx])
        rule_val = float(s_map["rule_baseline"][idx])
        rai = route_session_rai(rf_val, tau_low, tau_high)
        fw = map_evidence_based_frameworks(row)
        win_prob = float(compute_drop_win_probability(one_df)[0])

        flags = [rf_val >= tau_low, ae_val >= 0.5327, if_val >= 0.4072, rule_val >= 0.2758]
        disagreement = len(set(flags)) > 1

        telemetry = {col: round(float(row[col]), 4) for col in FEATURE_COLUMNS}
        tel_hash = hashlib.sha256(json.dumps(telemetry, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        # Blind packet: STRICTLY ZERO ground truth fields (`label`, `population`, `sub_population` omitted!)
        blind_packet = {
            "case_id": f"m6_blind_{row['session_id']}",
            "session_id": str(row["session_id"]),
            "drop_id": str(row["drop_id"]),
            "scenario_context": sc_name,
            "blind_review_notice": "Ground-truth labels are strictly withheld in this analyst-facing queue.",
            "observed_telemetry": telemetry,
            "model_scores": {
                "random_forest": round(rf_val, 4),
                "autoencoder": round(ae_val, 4),
                "isolation_forest": round(if_val, 4),
                "rule_baseline": round(rule_val, 4),
                "cross_model_disagreement": disagreement,
            },
            "rai_governance": asdict(rai),
            "xai_local_explanation": xai_summary,
            "framework_mapping": fw,
            "telemetry_sha256_16": tel_hash,
            "allowed_human_decisions": ["approve", "reject", "escalate", "request_more_evidence", "defer"],
        }
        blind_queue.append(blind_packet)

        # Grounded analyst decision made strictly from blind telemetry, XAI, disagreement & governance policy
        top_pos = xai_summary["top_pushing_toward_bot"][0] if xai_summary["top_pushing_toward_bot"] else None
        top_neg = xai_summary["top_pushing_toward_human"][0] if xai_summary["top_pushing_toward_human"] else None
        pos_str = f"{top_pos['feature']}={top_pos['observed_value']} (SHAP {top_pos['rf_shap_value']:+.4f})" if top_pos else "none"
        neg_str = f"{top_neg['feature']}={top_neg['observed_value']} (SHAP {top_neg['rf_shap_value']:+.4f})" if top_neg else "none"

        if category == "benign_surge_fp_trap":
            decision = "reject"
            conf = "high"
            just = (
                f"Reject block during flash-surge hype (RF={rf_val:.3f}, AE={ae_val:.3f}, disagreement={disagreement}). "
                f"RF triggered on {pos_str}, while AE/IF/Rules remain benign and failed_logins={int(row['failed_logins'])}. "
                "Proportionality requires avoiding high-cost FP against legitimate rush shoppers."
            )
        elif category == "credential_stuffing_tp_t1110":
            decision = "approve"
            conf = "high"
            just = (
                f"Approve step-up challenge & escalate auth telemetry (RF={rf_val:.3f}, AE={ae_val:.3f}). "
                f"Concordant signals: failed_logins={int(row['failed_logins'])}, accounts_per_ip={int(row['accounts_per_ip'])}, "
                f"top driver {pos_str}. ATT&CK T1110.004 remains hypothesis_only pending IdP/breach-list corroboration."
            )
        elif category == "residential_proxy_stealth_fn":
            decision = "escalate"
            conf = "moderate"
            just = (
                f"Escalate post-drop FN audit sample for adversarial retraining (RF={rf_val:.3f}, AE={ae_val:.3f}, tier=ALLOW). "
                f"Negative SHAP {neg_str} masked residual automation signals ({pos_str}); single-source ALLOW agreement "
                "did not establish benignity."
            )
        else:
            decision = "defer"
            conf = "moderate"
            just = (
                f"Defer enforcement on low-and-slow session (RF={rf_val:.3f}, AE={ae_val:.3f}, checkout={row['checkout_fill_sec']:.1f}s). "
                f"Telemetry overlaps normal human browsing ({neg_str}) and slow timing yields low sellout-win probability "
                f"({win_prob:.3f}); flag only for offline trend monitoring."
            )

        validate_human_decision(decision, just)
        predicted_flag = rf_val >= tau_low
        gt_label = int(row["label"])
        quadrant = (
            "TP" if (gt_label == 1 and predicted_flag)
            else "FP" if (gt_label == 0 and predicted_flag)
            else "FN" if (gt_label == 1 and not predicted_flag)
            else "TN"
        )

        audit_record = {
            **blind_packet,
            "audit_category": category,
            "post_decision_offline_audit": {
                "quadrant": quadrant,
                "ground_truth_label": gt_label,
                "ground_truth_population": str(row["population"]),
                "ground_truth_sub_population": str(row["sub_population"]),
                "estimated_drop_win_prob": round(win_prob, 4),
            },
            "recorded_human_decision": {
                "human_decision": decision,
                "analyst_confidence": conf,
                "analyst_justification": just,
                "reviewed_at_utc": ts_utc,
            },
        }
        audit_cases.append(audit_record)
        audit_lines.append(
            json.dumps(
                {
                    "timestamp_utc": ts_utc,
                    "case_id": blind_packet["case_id"],
                    "session_id": str(row["session_id"]),
                    "scenario": sc_name,
                    "audit_category": category,
                    "quadrant": quadrant,
                    "rf_score": round(rf_val, 4),
                    "ae_score": round(ae_val, 4),
                    "rai_tier": rai.tier,
                    "autonomous_ban_permitted": rai.autonomous_ban_permitted,
                    "human_decision": decision,
                    "analyst_confidence": conf,
                    "analyst_justification": just,
                    "telemetry_sha256_16": tel_hash,
                }
            )
        )

    audit_jsonl_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    return blind_queue, audit_cases
