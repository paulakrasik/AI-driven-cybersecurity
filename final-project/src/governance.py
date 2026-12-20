"""Responsible AI (RAI) triage routing and Meta-AI human-review packet generation.

Aligned with Course Lecture 5 & Lab 2a (Decision Sovereignty):
- No autonomous permanent account bans.
- Borderline scores route to HUMAN_REVIEW.
- Every review packet separates observed telemetry from model inference, warns about
  correlated single-source model agreement, states evidence-based ATT&CK/ATLAS/OAT tags
  without over-claiming, and includes missed-event (FN) audit samples.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, GOVERNED_DECISIONS


@dataclass(frozen=True)
class RAIRoutingDecision:
    tier: str  # ALLOW | HUMAN_REVIEW | RECOMMEND_CHALLENGE
    autonomous_ban_permitted: bool
    human_approval_required: bool
    policy_note: str


def route_session_rai(score: float, tau_low: float, tau_high: float) -> RAIRoutingDecision:
    """Deterministic 3-tier RAI router based on calibrated human FPR thresholds."""
    if tau_low > tau_high:
        raise ValueError(f"Expected tau_low <= tau_high, got {tau_low} > {tau_high}")

    if score < tau_low:
        return RAIRoutingDecision(
            tier="ALLOW",
            autonomous_ban_permitted=False,
            human_approval_required=False,
            policy_note="Below 5% human-FPR review threshold; allow queue progression (eligible for random FN audit).",
        )
    if score < tau_high:
        return RAIRoutingDecision(
            tier="HUMAN_REVIEW",
            autonomous_ban_permitted=False,
            human_approval_required=True,
            policy_note=(
                "Borderline score between 5% and 2% human-FPR thresholds. "
                "Do NOT auto-block; route to analyst review to avoid false positives on legitimate buyers."
            ),
        )
    return RAIRoutingDecision(
        tier="RECOMMEND_CHALLENGE",
        autonomous_ban_permitted=False,
        human_approval_required=True,
        policy_note=(
            "High-risk score (>= 2% human-FPR threshold). Recommend reversible step-up verification; "
            "permanent account restriction requires human analyst authorization."
        ),
    )


def map_evidence_based_frameworks(row: pd.Series) -> Dict[str, Any]:
    """Return conservative, evidence-grounded ATT&CK / ATLAS / OWASP OAT annotations."""
    attack_candidates: List[Dict[str, str]] = []
    if float(row["failed_logins"]) >= 3 and float(row["accounts_per_ip"]) >= 3:
        attack_candidates.append(
            {
                "technique": "T1110.004 (Credential Stuffing)",
                "tactic": "TA0006 Credential Access",
                "status": "hypothesis_only",
                "basis": (
                    f"Observed failed_logins={int(row['failed_logins'])} and "
                    f"accounts_per_ip={int(row['accounts_per_ip'])}. Could also be campus/mobile NAT typos; "
                    "requires IdP/breach-list corroboration."
                ),
            }
        )
    if float(row["requests_per_min"]) >= 35.0 and float(row["inter_req_cv"]) <= 0.25:
        attack_candidates.append(
            {
                "technique": "T1119 (Automated Collection)",
                "tactic": "TA0009 Collection",
                "status": "weak_analogy",
                "basis": (
                    f"Observed requests_per_min={row['requests_per_min']:.1f} with low timing jitter "
                    f"(inter_req_cv={row['inter_req_cv']:.2f}). Enterprise ATT&CK primarily models "
                    "post-compromise data collection rather than storefront scalping."
                ),
            }
        )

    owasp_oat = ["OAT-005 (Scalping)", "OAT-021 (Denial of Inventory)"]
    if float(row["accounts_per_ip"]) >= 4:
        owasp_oat.append("OAT-019 (Account Creation / Multi-Account Abuse)")

    return {
        "mitre_attack_candidates": attack_candidates,
        "mitre_attack_gap_note": (
            "No forced ATT&CK mapping applied if behavior is purely storefront queue automation. "
            "OWASP Automated Threats (OAT) is the better-fitting operational taxonomy for scalping."
        ),
        "mitre_atlas_context": "AML.T0015 / AML.T0043 (Evade ML Model via behavioral mimicry — evaluated in arms race)",
        "owasp_automated_threats": owasp_oat,
    }


def compute_human_baseline_stats(train_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute mean and std of training human sessions for transparent z-score deviations."""
    humans = train_df.loc[train_df["label"] == 0, FEATURE_COLUMNS]
    stats: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        mean = float(humans[col].mean())
        std = float(humans[col].std(ddof=1))
        stats[col] = {"mean": mean, "std": max(std, 1e-6)}
    return stats


def top_feature_deviations(
    row: pd.Series,
    human_stats: Dict[str, Dict[str, float]],
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    """Return top-k largest absolute z-score deviations from human training baseline."""
    devs = []
    for col in FEATURE_COLUMNS:
        val = float(row[col])
        mean = human_stats[col]["mean"]
        std = human_stats[col]["std"]
        z = (val - mean) / std
        devs.append(
            {
                "feature": col,
                "observed_value": round(val, 4),
                "train_human_mean": round(mean, 4),
                "z_score_vs_human": round(float(z), 2),
            }
        )
    devs.sort(key=lambda x: abs(x["z_score_vs_human"]), reverse=True)
    return devs[:top_k]


def build_meta_ai_review_queue(
    eval_df: pd.DataFrame,
    scores_by_model: Dict[str, np.ndarray],
    thresholds_low: Dict[str, float],
    thresholds_high: Dict[str, float],
    human_stats: Dict[str, Dict[str, float]],
    primary_model: str = "random_forest",
) -> List[Dict[str, Any]]:
    """Construct a structured analyst review sample covering borderline, FP, TP, and missed FN cases."""
    primary_scores = scores_by_model[primary_model]
    tau_low = thresholds_low[primary_model]
    tau_high = thresholds_high[primary_model]

    df = eval_df.copy().reset_index(drop=True)
    df["_primary_score"] = primary_scores

    selected_indices: List[tuple[int, str]] = []

    # 1. Borderline cases (HUMAN_REVIEW band)
    borderline = df[(df["_primary_score"] >= tau_low) & (df["_primary_score"] < tau_high)]
    for idx in borderline.head(2).index.tolist():
        selected_indices.append((int(idx), "borderline_human_review"))

    # 2. High-risk False Positive (legitimate human flagged >= tau_low)
    fps = df[(df["label"] == 0) & (df["_primary_score"] >= tau_low)].sort_values("_primary_score", ascending=False)
    for idx in fps.head(2).index.tolist():
        if int(idx) not in [i for i, _ in selected_indices]:
            selected_indices.append((int(idx), "false_positive_human_trap"))

    # 3. Missed-event audit sample (False Negative: evasive bot scored < tau_low)
    fns = df[(df["label"] == 1) & (df["_primary_score"] < tau_low)].sort_values("_primary_score", ascending=True)
    for idx in fns.head(2).index.tolist():
        if int(idx) not in [i for i, _ in selected_indices]:
            selected_indices.append((int(idx), "missed_event_fn_audit"))

    # 4. High-confidence True Positive
    tps = df[(df["label"] == 1) & (df["_primary_score"] >= tau_high)].sort_values("_primary_score", ascending=False)
    for idx in tps.head(2).index.tolist():
        if int(idx) not in [i for i, _ in selected_indices]:
            selected_indices.append((int(idx), "high_risk_true_positive"))

    cases: List[Dict[str, Any]] = []
    for idx, sample_reason in selected_indices:
        row = df.iloc[idx]
        p_score = float(primary_scores[idx])
        rai = route_session_rai(p_score, tau_low, tau_high)

        model_votes = {}
        flags_at_5pct = []
        for m_name, m_scores in scores_by_model.items():
            s = float(m_scores[idx])
            flagged = bool(s >= thresholds_low[m_name])
            flags_at_5pct.append(flagged)
            model_votes[m_name] = {
                "score": round(s, 4),
                "flagged_at_5pct_fpr_threshold": flagged,
            }

        disagreement = len(set(flags_at_5pct)) > 1
        uncertainty_notes = [
            "Single-source warning: All models read the same session telemetry; cross-model agreement is correlated, not independent corroboration.",
            "Model risk scores are NOT calibrated probabilities of maliciousness.",
        ]
        if disagreement:
            uncertainty_notes.append("Active model disagreement detected — inspect raw features before acting.")
        if rai.tier == "HUMAN_REVIEW":
            uncertainty_notes.append("Score falls inside the borderline gray band; high risk of false positive on anxious/NAT human buyers.")

        cases.append(
            {
                "case_id": f"case_{row['session_id']}",
                "session_id": str(row["session_id"]),
                "drop_id": str(row["drop_id"]),
                "split": str(row["split"]),
                "audit_sample_category": sample_reason,
                "ground_truth_for_offline_audit_only": {
                    "population": str(row["population"]),
                    "sub_population": str(row["sub_population"]),
                    "label": int(row["label"]),
                },
                "observed_telemetry": {col: float(row[col]) for col in FEATURE_COLUMNS},
                "model_assessments": model_votes,
                "cross_model_disagreement": disagreement,
                "rai_governance": asdict(rai),
                "xai_m3_feature_deviations": top_feature_deviations(row, human_stats, top_k=4),
                "framework_mapping": map_evidence_based_frameworks(row),
                "meta_ai_review": {
                    "uncertainty_flags": uncertainty_notes,
                    "missing_independent_corroboration": [
                        "Device attestation / browser challenge history",
                        "Payment instrument uniqueness across accounts",
                        "Historical account age and prior legitimate purchases",
                    ],
                    "allowed_human_decisions": list(GOVERNED_DECISIONS),
                    "human_decision": "pending_analyst_review",
                    "analyst_justification": "",
                },
            }
        )
    return cases


def validate_human_decision(decision: str, justification: str) -> Dict[str, str]:
    """Validate that an analyst's recorded decision complies with Decision Sovereignty rules."""
    if decision not in GOVERNED_DECISIONS:
        raise ValueError(f"Invalid decision '{decision}'. Must be one of {GOVERNED_DECISIONS}.")
    clean_just = justification.strip()
    if len(clean_just) < 15:
        raise ValueError("Justification must cite observed evidence and uncertainty (>= 15 chars).")
    return {"decision": decision, "justification": clean_just}
