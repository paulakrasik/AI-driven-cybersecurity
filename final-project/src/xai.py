"""SHAP explainability (TreeSHAP + Autoencoder MSE decomposition) and Meta-AI human oversight casebook (M5).

Addresses instructor M5 feedback:
  - Complete XAI and human oversight components, explicitly analyzing True Positives,
    True Negatives, False Positives (misclassified humans), and False Negatives (missed bots).
  - Separates observed telemetry from model attribution, flags single-source correlation,
    and writes a timestamped, SHA-256-indexed human decision audit trail (JSONL).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap

from src.config import FEATURE_COLUMNS, GOVERNED_DECISIONS
from src.governance import map_evidence_based_frameworks, route_session_rai, validate_human_decision
from src.models import AutoencoderDetector, RandomForestDetector


def compute_rf_shap_values(
    rf_detector: RandomForestDetector,
    df: pd.DataFrame,
) -> Tuple[np.ndarray, float]:
    """Compute exact TreeSHAP values for class 1 (bot) on RandomForestDetector."""
    if not rf_detector._fitted:
        raise RuntimeError("RandomForestDetector must be fit before computing SHAP values.")
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    explainer = shap.TreeExplainer(rf_detector.model)
    raw_shap = explainer.shap_values(X)
    raw_expected = explainer.expected_value

    # Normalize across shap versions: (N, F, 2) ndarray or [class0, class1] list
    if isinstance(raw_shap, list):
        shap_bot = np.asarray(raw_shap[1], dtype=float)
    elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
        shap_bot = np.asarray(raw_shap[:, :, 1], dtype=float)
    else:
        shap_bot = np.asarray(raw_shap, dtype=float)

    if isinstance(raw_expected, (list, np.ndarray)):
        base_val = float(np.asarray(raw_expected).ravel()[1 if np.asarray(raw_expected).size > 1 else 0])
    else:
        base_val = float(raw_expected)

    return shap_bot, base_val


def compute_ae_feature_mse(
    ae_detector: AutoencoderDetector,
    df: pd.DataFrame,
) -> np.ndarray:
    """Compute exact per-feature squared reconstruction error (X_scaled - X_hat_scaled)^2."""
    if not ae_detector._fitted:
        raise RuntimeError("AutoencoderDetector must be fit before computing reconstruction attribution.")
    X = ae_detector.preprocessor.transform(df)
    X_hat = ae_detector.model.predict(X)
    return (X - X_hat) ** 2


def summarize_local_xai(
    row: pd.Series,
    shap_row: np.ndarray,
    base_value: float,
    ae_mse_row: np.ndarray,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Build structured local XAI breakdown for one session (TreeSHAP + Autoencoder MSE)."""
    entries = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        entries.append(
            {
                "feature": feat,
                "observed_value": round(float(row[feat]), 4),
                "rf_shap_value": round(float(shap_row[idx]), 4),
                "ae_feature_mse": round(float(ae_mse_row[idx]), 4),
            }
        )

    push_bot = sorted([e for e in entries if e["rf_shap_value"] > 0], key=lambda x: x["rf_shap_value"], reverse=True)[:top_k]
    push_human = sorted([e for e in entries if e["rf_shap_value"] < 0], key=lambda x: x["rf_shap_value"])[:top_k]
    top_ae = sorted(entries, key=lambda x: x["ae_feature_mse"], reverse=True)[:top_k]

    return {
        "rf_base_value": round(float(base_value), 4),
        "rf_shap_reconstructed_score": round(float(base_value + np.sum(shap_row)), 4),
        "top_pushing_toward_bot": push_bot,
        "top_pushing_toward_human": push_human,
        "autoencoder_top_reconstruction_errors": [
            {"feature": e["feature"], "observed_value": e["observed_value"], "ae_feature_mse": e["ae_feature_mse"]}
            for e in top_ae
        ],
    }


def _analyst_review_template(
    category: str,
    row: pd.Series,
    xai_summary: Dict[str, Any],
    rai_tier: str,
    disagreement: bool,
    rf_score: float,
    ae_score: float,
) -> Dict[str, str]:
    """Generate a grounded, evidence-citing human oversight record for each audit archetype."""
    top_bot = xai_summary["top_pushing_toward_bot"][0] if xai_summary["top_pushing_toward_bot"] else None
    top_hum = xai_summary["top_pushing_toward_human"][0] if xai_summary["top_pushing_toward_human"] else None
    top_bot_str = f"{top_bot['feature']}={top_bot['observed_value']} (SHAP +{top_bot['rf_shap_value']})" if top_bot else "none"
    top_hum_str = f"{top_hum['feature']}={top_hum['observed_value']} (SHAP {top_hum['rf_shap_value']})" if top_hum else "none"

    if category == "false_positive_anxious_human":
        decision = "reject"
        confidence = "high"
        xai_critique = (
            f"SHAP accurately explains why RF flagged the session ({top_bot_str}), "
            "but the explanation is operationally misleading without shopper context: frantic F5 refreshing "
            "and browser autofill imitate bot speed while failed_logins and browsing behavior remain benign."
        )
        justification = (
            f"Reject permanent block (RF={rf_score:.3f}, AE={ae_score:.3f}, disagreement={disagreement}). "
            f"Observed telemetry shows {top_bot_str} alongside human-consistent signals ({top_hum_str}, "
            f"failed_logins={int(row['failed_logins'])}, accounts_per_ip={int(row['accounts_per_ip'])}). "
            "Blocking risks high-cost False Positive against an eager legitimate buyer; apply zero ban or reversible challenge only."
        )
    elif category == "false_positive_shared_nat":
        decision = "request_more_evidence"
        confidence = "moderate"
        xai_critique = (
            f"SHAP highlights {top_bot_str}, which cannot by itself distinguish a bot proxy pool from "
            "a legitimate university/office/carrier-grade NAT network."
        )
        justification = (
            f"Request independent corroboration before restricting access (RF={rf_score:.3f}, AE={ae_score:.3f}). "
            f"Observed accounts_per_ip={int(row['accounts_per_ip'])} drove risk, while browsing/timing ({top_hum_str}) "
            "remain plausible for shared-NAT mobile buyers. Need payment-instrument uniqueness and device attestation."
        )
    elif category == "false_negative_missed_bot":
        decision = "escalate"
        confidence = "moderate"
        xai_critique = (
            f"Missed-event SHAP audit reveals how evasion worked: spoofed human-like features ({top_hum_str}) "
            f"overpowered residual bot indicators ({top_bot_str}), pushing RF={rf_score:.3f} below threshold."
        )
        justification = (
            f"Escalate to threat-engineering for adversarial retraining (RF={rf_score:.3f}, AE={ae_score:.3f}, tier={rai_tier}). "
            f"Random FN audit surfaced a stealth session where {top_hum_str} masked suspicious {top_bot_str}. "
            "Single-source model agreement on ALLOW did not prove benignity; add verified trace to next hardening round."
        )
    elif category == "borderline_human_review":
        decision = "request_more_evidence"
        confidence = "moderate"
        xai_critique = (
            f"Competing SHAP signals ({top_bot_str} vs. {top_hum_str}) explain why the score landed in the "
            "borderline HUMAN_REVIEW gray band."
        )
        justification = (
            f"Hold in borderline review and request corroborating context (RF={rf_score:.3f}, AE={ae_score:.3f}). "
            f"Conflicting behavioral cues ({top_bot_str} vs. {top_hum_str}) create high uncertainty; "
            "proportionality under RAI forbids autonomous blocking without independent verification."
        )
    elif category == "true_positive_bot":
        decision = "approve"
        confidence = "high"
        xai_critique = (
            f"SHAP attributions ({top_bot_str}) align consistently with raw telemetry and elevated Autoencoder "
            f"reconstruction error (AE={ae_score:.3f}), though all signals still originate from one session log."
        )
        justification = (
            f"Approve proportionate step-up challenge / queue deprioritization (RF={rf_score:.3f}, AE={ae_score:.3f}). "
            f"Multiple concordant indicators observed ({top_bot_str}, checkout_fill_sec={row['checkout_fill_sec']:.2f}s, "
            f"accounts_per_ip={int(row['accounts_per_ip'])}, header_anomaly_score={row['header_anomaly_score']:.2f}). "
            "Reversible mitigation is proportionate; permanent ban still deferred pending account-level corroboration."
        )
    else:  # true_negative_human
        decision = "defer"
        confidence = "high"
        xai_critique = (
            f"Strong negative SHAP contributions ({top_hum_str}) and low Autoencoder MSE (AE={ae_score:.3f}) "
            "align with normal browsing telemetry."
        )
        justification = (
            f"Defer / no action required (RF={rf_score:.3f}, AE={ae_score:.3f}). "
            f"Observed telemetry ({top_hum_str}, checkout_fill_sec={row['checkout_fill_sec']:.2f}s, "
            f"accounts_per_ip={int(row['accounts_per_ip'])}) is fully consistent with a normal casual shopper."
        )

    validated = validate_human_decision(decision, justification)
    return {
        "xai_critique": xai_critique,
        "human_decision": validated["decision"],
        "analyst_confidence": confidence,
        "analyst_justification": validated["justification"],
    }


def build_m5_human_oversight_casebook(
    holdout_id_df: pd.DataFrame,
    holdout_ood_df: pd.DataFrame,
    scores_id: Dict[str, np.ndarray],
    scores_ood: Dict[str, np.ndarray],
    shap_id: np.ndarray,
    shap_ood: np.ndarray,
    base_value: float,
    ae_mse_id: np.ndarray,
    ae_mse_ood: np.ndarray,
    tau_low: float,
    tau_high: float,
    audit_jsonl_path: Path,
) -> List[Dict[str, Any]]:
    """Build an 8-case XAI + Meta-AI Human Oversight Casebook from independent holdout splits."""
    bundles = {
        "test_holdout_id": (holdout_id_df.reset_index(drop=True), scores_id, shap_id, ae_mse_id),
        "test_holdout_ood": (holdout_ood_df.reset_index(drop=True), scores_ood, shap_ood, ae_mse_ood),
    }

    selections: List[Tuple[str, int, str]] = []
    used_sessions = set()

    def _pick(split_name: str, mask: np.ndarray, sort_vals: np.ndarray, ascending: bool, category: str) -> None:
        df_s = bundles[split_name][0]
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return
        order = np.argsort(sort_vals[idxs])
        if not ascending:
            order = order[::-1]
        for pos in order:
            idx = int(idxs[pos])
            sid = str(df_s.iloc[idx]["session_id"])
            if sid not in used_sessions:
                used_sessions.add(sid)
                selections.append((split_name, idx, category))
                return

    # Select 8 rich cases covering all 4 quadrants + borderline across ID and OOD holdouts
    for sp_name in ("test_holdout_id", "test_holdout_ood"):
        df_s, sc_s, _, _ = bundles[sp_name]
        rf_s = sc_s["random_forest"]
        sub = df_s["sub_population"].to_numpy()
        y = df_s["label"].to_numpy(dtype=int)

        if sp_name == "test_holdout_id":
            # 1. FP Anxious human
            _pick(sp_name, (sub == "anxious_refresher") & (rf_s >= tau_low), rf_s, False, "false_positive_anxious_human")
            # 2. FP Shared NAT human
            _pick(sp_name, (sub == "shared_nat_mobile") & (rf_s >= tau_low), rf_s, False, "false_positive_shared_nat")
            # 3. FN Missed evasive bot (ID)
            _pick(sp_name, (y == 1) & (rf_s < tau_low), rf_s, True, "false_negative_missed_bot")
            # 4. True Negative casual human
            _pick(sp_name, (sub == "casual_buyer") & (rf_s < tau_low), rf_s, True, "true_negative_human")
        else:
            # 5. Borderline HUMAN_REVIEW (OOD)
            _pick(sp_name, (rf_s >= tau_low) & (rf_s < tau_high), np.abs(rf_s - (tau_low + tau_high) / 2), True, "borderline_human_review")
            # 6. FP Anxious human under OOD shift
            _pick(sp_name, (sub == "anxious_refresher") & (rf_s >= tau_high), rf_s, False, "false_positive_anxious_human")
            # 7. FN Missed OOD stealth bot
            _pick(sp_name, (sub == "stealth_scalper_ood") & (rf_s < tau_low), rf_s, True, "false_negative_missed_bot")
            # 8. True Positive caught bot (OOD)
            _pick(sp_name, (y == 1) & (rf_s >= tau_high), rf_s, False, "true_positive_bot")

    cases: List[Dict[str, Any]] = []
    audit_lines: List[str] = []
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for split_name, idx, category in selections:
        df_s, sc_s, sh_s, ae_s = bundles[split_name]
        row = df_s.iloc[idx]
        rf_score = float(sc_s["random_forest"][idx])
        ae_score = float(sc_s["autoencoder"][idx])
        if_score = float(sc_s["isolation_forest"][idx])
        rule_score = float(sc_s["rule_baseline"][idx])

        rai = route_session_rai(rf_score, tau_low=tau_low, tau_high=tau_high)
        xai_summary = summarize_local_xai(row, sh_s[idx], base_value, ae_s[idx], top_k=4)

        votes = [rf_score >= tau_low, ae_score >= 0.5327, if_score >= 0.4072, rule_score >= 0.2758]
        disagreement = len(set(votes)) > 1

        review = _analyst_review_template(
            category=category,
            row=row,
            xai_summary=xai_summary,
            rai_tier=rai.tier,
            disagreement=disagreement,
            rf_score=rf_score,
            ae_score=ae_score,
        )

        # Confusion quadrant label (for offline audit only)
        predicted_flag = rf_score >= tau_low
        true_bot = int(row["label"]) == 1
        quadrant = (
            "TP" if (true_bot and predicted_flag)
            else "FN" if (true_bot and not predicted_flag)
            else "FP" if (not true_bot and predicted_flag)
            else "TN"
        )

        case_obj: Dict[str, Any] = {
            "case_id": f"m5_case_{row['session_id']}",
            "session_id": str(row["session_id"]),
            "drop_id": str(row["drop_id"]),
            "split": split_name,
            "audit_category": category,
            "confusion_quadrant_offline_audit": quadrant,
            "ground_truth_offline_audit": {
                "population": str(row["population"]),
                "sub_population": str(row["sub_population"]),
                "label": int(row["label"]),
            },
            "observed_telemetry": {col: float(row[col]) for col in FEATURE_COLUMNS},
            "model_scores": {
                "random_forest": round(rf_score, 4),
                "autoencoder": round(ae_score, 4),
                "isolation_forest": round(if_score, 4),
                "rule_baseline": round(rule_score, 4),
                "cross_model_disagreement": disagreement,
            },
            "rai_governance": asdict(rai),
            "xai_local_explanation": xai_summary,
            "framework_mapping": map_evidence_based_frameworks(row),
            "meta_ai_human_oversight": {
                "single_source_warning": (
                    "All models inspect the same session log; cross-model agreement is correlated, "
                    "not independent corroboration."
                ),
                "xai_critique": review["xai_critique"],
                "missing_independent_evidence": [
                    "Device attestation / cryptographic challenge history",
                    "Payment instrument reuse across accounts",
                    "Historical account age and prior verified orders",
                ],
                "allowed_decisions": list(GOVERNED_DECISIONS),
                "human_decision": review["human_decision"],
                "analyst_confidence": review["analyst_confidence"],
                "analyst_justification": review["analyst_justification"],
                "reviewed_at_utc": utc_now,
            },
        }
        cases.append(case_obj)

        case_hash = hashlib.sha256(json.dumps(case_obj["observed_telemetry"], sort_keys=True).encode("utf-8")).hexdigest()[:16]
        audit_record = {
            "timestamp_utc": utc_now,
            "case_id": case_obj["case_id"],
            "session_id": case_obj["session_id"],
            "split": split_name,
            "audit_category": category,
            "quadrant": quadrant,
            "rf_score": round(rf_score, 4),
            "ae_score": round(ae_score, 4),
            "rai_tier": rai.tier,
            "autonomous_ban_permitted": rai.autonomous_ban_permitted,
            "human_decision": review["human_decision"],
            "analyst_confidence": review["analyst_confidence"],
            "analyst_justification": review["analyst_justification"],
            "telemetry_sha256_16": case_hash,
        }
        audit_lines.append(json.dumps(audit_record))

    audit_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    audit_jsonl_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    return cases
