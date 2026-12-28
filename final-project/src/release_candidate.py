"""Milestone 7 (M7) Release Candidate verification, policy trade-off analysis,
and expanded strictly scenario-blind human oversight protocol.

Directly resolves instructor feedback from M5 and M6:
  1. M5 note: Makes the recall vs. human-FPR trade-off explicit when selecting a
     calibration policy across operating regimes (1:1, 5:1, and 10:1 FP:FN costs).
  2. M6 note: Expands the blind analyst review packet from 4 to 24 stratified cases
     across all 7 normal/abnormal scenarios and strips ALL scenario context, drop IDs,
     raw session IDs, and hint tokens, enforcing leak-freedom via automated regex and
     schema guards before any blind review decision is recorded.
  3. M7 deliverable: Executes an independent clean-environment deterministic replay
     check (verifying byte-level/parsed equality with data manifests and exact pinned
     package versions) and computes a SHA-256 release integrity manifest.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from src.calibration import (
    calibrate_threshold_conformal_ucb,
    calibrate_threshold_strict_fpr,
    calibrate_threshold_subgroup_aware,
    compute_hybrid_rf_ae_score,
)
from src.config import (
    DATA_DIR,
    DEFAULT_SEED,
    FEATURE_COLUMNS,
    INDEPENDENT_HOLDOUT_SEED,
    INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from src.data_generator import (
    generate_all_splits,
    generate_independent_holdout_splits,
    save_splits,
    verify_no_leakage,
)
from src.evaluation import (
    M6_STRESS_SEED,
    compute_drop_win_probability,
    generate_m6_stress_scenarios,
)
from src.governance import map_evidence_based_frameworks, route_session_rai, validate_human_decision
from src.models import BaseBotDetector, evaluate_predictions
from src.xai import compute_ae_feature_mse, compute_rf_shap_values, summarize_local_xai


M7_BLIND_SHUFFLE_SEED = 202707

# Strict allow/deny guards ensuring ZERO scenario, drop, or ground-truth cues leak into blind packets.
FORBIDDEN_BLIND_KEYS = {
    "label",
    "ground_truth_label",
    "population",
    "sub_population",
    "ground_truth_population",
    "ground_truth_sub_population",
    "scenario",
    "scenario_id",
    "scenario_context",
    "drop_id",
    "session_id",
    "audit_category",
    "quadrant",
    "estimated_drop_win_prob",
    "post_decision_offline_audit",
    "ground_truth_offline_audit",
}

FORBIDDEN_BLIND_TOKEN_PATTERNS = [
    r"\bdrop_\d+\b",
    r"\bs[1-7]_[a-z_]+\b",
    r"residential_proxy",
    r"benign_flash_surge",
    r"ood_flash_drop",
    r"extreme_bot_flood",
    r"credential_stuffing_burst",
    r"slow_drip_low_and_slow",
    r"anxious_refresher",
    r"shared_nat_mobile",
    r"casual_buyer",
    r"simple_bot",
    r"evasive_bot",
    r"stealth_scalper",
    r"_bot_sess_",
    r"ground_truth",
    r"post_decision",
]


def _iter_all_keys(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _iter_all_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_all_keys(item)


def assert_blind_packet_leak_free(blind_packets: List[Dict[str, Any]]) -> None:
    """Fail-closed guard verifying that blind analyst packets contain ZERO label/scenario hints."""
    for pkt in blind_packets:
        keys = set(_iter_all_keys(pkt))
        leaked_keys = keys.intersection(FORBIDDEN_BLIND_KEYS)
        if leaked_keys:
            raise ValueError(f"Blind packet {pkt.get('case_id')} leaked forbidden keys: {sorted(leaked_keys)}")
        if pkt.get("rai_governance", {}).get("autonomous_ban_permitted") is not False:
            raise ValueError(f"Blind packet {pkt.get('case_id')} violated zero-autonomous-ban policy.")

        serialized = json.dumps(pkt, sort_keys=True)
        for pat in FORBIDDEN_BLIND_TOKEN_PATTERNS:
            m = re.search(pat, serialized, flags=re.IGNORECASE)
            if m:
                raise ValueError(
                    f"Blind packet {pkt.get('case_id')} leaked forbidden cue token '{m.group(0)}' (pattern {pat})."
                )


def _sanitize_xai_for_blind_review(xai_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Keep strictly numeric local feature attributions without scenario/label strings."""
    return {
        "rf_base_value": xai_summary["rf_base_value"],
        "rf_shap_reconstructed_score": xai_summary["rf_shap_reconstructed_score"],
        "top_positive_risk_drivers": [
            {
                "feature": d["feature"],
                "observed_value": d["observed_value"],
                "rf_shap_value": d["rf_shap_value"],
            }
            for d in xai_summary["top_pushing_toward_bot"]
        ],
        "top_negative_risk_drivers": [
            {
                "feature": d["feature"],
                "observed_value": d["observed_value"],
                "rf_shap_value": d["rf_shap_value"],
            }
            for d in xai_summary["top_pushing_toward_human"]
        ],
        "top_ae_reconstruction_errors": xai_summary["autoencoder_top_reconstruction_errors"],
    }


def _sanitize_framework_for_blind_review(fw: Dict[str, Any]) -> Dict[str, Any]:
    """Expose only deterministic session-level evidence flags without cueing labels."""
    attack_ids = [
        str(item.get("technique_id", item.get("id", "")))
        for item in fw.get("mitre_attack_candidates", [])
        if item.get("technique_id") or item.get("id")
    ]
    oat_ids = [str(s).split(" ")[0] for s in fw.get("owasp_automated_threats", [])]
    return {
        "attack_hypothesis_ids": attack_ids,
        "owasp_oat_candidate_ids": oat_ids,
        "corroboration_status": "single_session_telemetry_only",
        "external_idp_or_payment_corroboration": False,
    }


def review_blind_packet_strictly(blind_packet: Dict[str, Any]) -> Dict[str, Any]:
    """Blind analyst decision protocol operating STRICTLY on an anonymized review packet.

    This function receives ONLY `blind_packet` (zero access to ground-truth labels,
    scenario IDs, drop IDs, or sealed audit keys). Decisions reflect transparent SOC
    triage heuristics grounded in cross-model agreement, local SHAP/AE explanations,
    failed-login/IP-sharing telemetry, and proportionality under high FP costs.
    """
    tel = blind_packet["observed_telemetry"]
    scores = blind_packet["model_scores"]
    rai = blind_packet["rai_governance"]
    xai = blind_packet["xai_local_explanation"]
    fw = blind_packet["framework_evidence"]

    rf_s = float(scores["random_forest"])
    ae_s = float(scores["autoencoder"])
    if_s = float(scores["isolation_forest"])
    rule_s = float(scores["rule_baseline"])
    n_flag = int(scores["models_flagging_count"])
    disagreement = bool(scores["cross_model_disagreement"])
    tier = str(rai["tier"])

    failed_logins = int(round(tel["failed_logins"]))
    accts_ip = int(round(tel["accounts_per_ip"]))
    checkout_sec = float(tel["checkout_fill_sec"])
    cv = float(tel["inter_req_cv"])
    rpm = float(tel["requests_per_min"])
    direct_checkout = float(tel["direct_checkout_ratio"])
    path_ent = float(tel["page_seq_entropy"])

    top_pos = xai["top_positive_risk_drivers"][0] if xai["top_positive_risk_drivers"] else None
    top_neg = xai["top_negative_risk_drivers"][0] if xai["top_negative_risk_drivers"] else None
    pos_txt = f"{top_pos['feature']}={top_pos['observed_value']} (SHAP {top_pos['rf_shap_value']:+.4f})" if top_pos else "none"
    neg_txt = f"{top_neg['feature']}={top_neg['observed_value']} (SHAP {top_neg['rf_shap_value']:+.4f})" if top_neg else "none"

    if tier == "RECOMMEND_CHALLENGE":
        # Concordant multi-detector alert or strong auth/infrastructure abuse -> approve step-up challenge
        if (n_flag >= 3 and (failed_logins >= 2 or checkout_sec < 7.5 or direct_checkout >= 0.45 or cv <= 0.30)) or (
            n_flag == 4 and accts_ip >= 4
        ):
            decision = "approve"
            confidence = "high" if n_flag == 4 else "moderate"
            evidence_suff = "sufficient_for_reversible_challenge"
            meta_challenge = (
                "Confirmed multi-detector concordance beyond single RF score; reversible step-up challenge only "
                "(zero permanent ban); ATT&CK hypotheses remain unconfirmed pending IdP corroboration."
            )
            uncertainty = (
                "Single-session telemetry cannot distinguish compromised credentials from bot-created accounts."
                if fw["attack_hypothesis_ids"]
                else "Residual risk of extreme power-user overlap; mitigated by reversible step-up verification."
            )
            rationale = (
                f"Approve reversible step-up challenge (RF={rf_s:.3f}, AE={ae_s:.3f}, {n_flag}/4 models flagged). "
                f"Concordant risk indicators: checkout={checkout_sec:.2f}s, accts/IP={accts_ip}, failed_logins={failed_logins}, "
                f"top SHAP driver {pos_txt}."
            )
        elif disagreement and failed_logins == 0 and ae_s < 0.50 and (checkout_sec >= 8.5 or path_ent >= 1.25):
            # High RF score contradicted by benign AE/IF and zero auth failures -> likely rush/NAT FP
            decision = "reject"
            confidence = "moderate"
            evidence_suff = "insufficient_for_challenge_high_fp_risk"
            meta_challenge = (
                "Challenged RF RECOMMEND_CHALLENGE because unsupervised AE remained low and failed_logins=0 "
                "with plausible human checkout/navigation entropy."
            )
            uncertainty = "Shared-IP or impatient-human telemetry overlaps moderate-stealth automation; monitor passively."
            rationale = (
                f"Reject step-up challenge due to cross-model disagreement (RF={rf_s:.3f} vs AE={ae_s:.3f}, IF={if_s:.3f}, "
                f"Rule={rule_s:.3f}). Zero failed logins, checkout={checkout_sec:.2f}s, path_entropy={path_ent:.2f}; "
                f"top RF trigger {pos_txt} is insufficient alone under 5:1–10:1 FP harm ratio."
            )
        else:
            decision = "request_more_evidence"
            confidence = "low"
            evidence_suff = "ambiguous_requires_external_corroboration"
            meta_challenge = (
                "Withheld challenge approval pending independent device attestation, TLS/JA4 fingerprint, "
                "or account-age corroboration because detectors conflict."
            )
            uncertainty = f"Mixed telemetry: {pos_txt} conflicts with {neg_txt}."
            rationale = (
                f"Request additional evidence before challenging (RF={rf_s:.3f}, AE={ae_s:.3f}, {n_flag}/4 flagged). "
                f"Conflicting drivers ({pos_txt} vs {neg_txt}) prevent confident separation from legitimate high-velocity shoppers."
            )

    elif tier == "HUMAN_REVIEW":
        if n_flag >= 3 and (failed_logins >= 2 or (accts_ip >= 5 and checkout_sec < 9.0)):
            decision = "approve"
            confidence = "moderate"
            evidence_suff = "sufficient_for_reversible_challenge"
            meta_challenge = "Upgraded borderline HUMAN_REVIEW to reversible challenge based on >=3 concordant detectors."
            uncertainty = "Borderline RF confidence; step-up challenge preserves human recovery path."
            rationale = (
                f"Approve reversible challenge on borderline review case (RF={rf_s:.3f}, AE={ae_s:.3f}, {n_flag}/4 flagged). "
                f"Multiple hard-to-spoof signals align (accts/IP={accts_ip}, failed_logins={failed_logins}, checkout={checkout_sec:.2f}s; {pos_txt})."
            )
        elif failed_logins == 0 and ae_s < 0.40 and if_s < 0.40 and checkout_sec >= 10.0:
            decision = "reject"
            confidence = "moderate"
            evidence_suff = "benign_corroboration_stronger"
            meta_challenge = "Rejected borderline RF alert after verifying low AE/IF scores and human-paced checkout."
            uncertainty = "Could still be slow-paced evasive automation; retain passive session log."
            rationale = (
                f"Reject borderline alert (RF={rf_s:.3f}, AE={ae_s:.3f}, IF={if_s:.3f}). "
                f"Checkout={checkout_sec:.2f}s, failed_logins=0, negative SHAP {neg_txt} outweighs {pos_txt}."
            )
        else:
            decision = "request_more_evidence"
            confidence = "low"
            evidence_suff = "ambiguous_requires_external_corroboration"
            meta_challenge = "Maintained human hold: single-session features sit directly in the human/evasive-bot overlap zone."
            uncertainty = f"Borderline score (RF={rf_s:.3f}) with {n_flag}/4 detectors flagged; need payment/device graph check."
            rationale = (
                f"Request more evidence on borderline session (RF={rf_s:.3f}, AE={ae_s:.3f}, {n_flag}/4 flagged). "
                f"Observed accts/IP={accts_ip}, checkout={checkout_sec:.2f}s, RPM={rpm:.1f}; telemetry overlaps anxious shoppers and evasive bots."
            )

    else:  # ALLOW tier (sampled for missed-event / FN audit or baseline verification)
        # Check whether subtle residual automation cues warrant offline escalation despite ALLOW
        subtle_flags = (
            (checkout_sec < 9.5 and cv < 0.42)
            or (direct_checkout >= 0.40 and path_ent < 1.50)
            or (ae_s >= 0.50 or if_s >= 0.40)
            or (accts_ip >= 3 and checkout_sec < 10.5)
        )
        if subtle_flags:
            decision = "escalate"
            confidence = "low"
            evidence_suff = "weak_residual_signal_for_offline_audit"
            meta_challenge = (
                "Challenged unanimous/RF ALLOW decision during audit because subtle residual indicators "
                "suggest potential evasive automation below threshold."
            )
            uncertainty = (
                "Low detector confidence; escalating only for offline threat-hunting/retraining, not live user friction."
            )
            rationale = (
                f"Escalate ALLOW-tier audit session for offline investigation (RF={rf_s:.3f}, AE={ae_s:.3f}, IF={if_s:.3f}). "
                f"Residual cues (checkout={checkout_sec:.2f}s, CV={cv:.2f}, direct_checkout={direct_checkout:.2f}, {pos_txt}) "
                f"were offset by {neg_txt}."
            )
        else:
            decision = "defer"
            confidence = "moderate"
            evidence_suff = "no_actionable_anomaly_in_session_log"
            meta_challenge = (
                "Verified ALLOW consistency; explicitly note that session-only telemetry cannot rule out "
                "slow-drip or residential-proxy mimicry without out-of-band signals."
            )
            uncertainty = "Unanimous ALLOW over 11 session features does not prove benignity against slow human-mimic bots."
            rationale = (
                f"Defer enforcement on ALLOW-tier session (RF={rf_s:.3f}, AE={ae_s:.3f}, {n_flag}/4 flagged). "
                f"Telemetry (RPM={rpm:.1f}, checkout={checkout_sec:.2f}s, accts/IP={accts_ip}, failed_logins={failed_logins}) "
                f"is indistinguishable from normal buyer behavior ({neg_txt})."
            )

    validate_human_decision(decision, rationale)
    return {
        "case_id": blind_packet["case_id"],
        "rai_tier": tier,
        "autonomous_ban_permitted": False,
        "human_decision": decision,
        "analyst_confidence": confidence,
        "evidence_sufficiency": evidence_suff,
        "meta_ai_challenge_check": meta_challenge,
        "uncertainty_note": uncertainty,
        "analyst_justification": rationale,
        "telemetry_sha256_16": blind_packet["telemetry_sha256_16"],
    }


def build_m7_scenario_blind_oversight(
    scenarios: Dict[str, pd.DataFrame],
    scores_by_scenario: Dict[str, Dict[str, np.ndarray]],
    rf_model: BaseBotDetector,
    ae_model: BaseBotDetector,
    tau_low: float,
    tau_high: float,
    strict_thresholds_5pct: Dict[str, float],
    audit_jsonl_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], pd.DataFrame]:
    """Build 24-case strictly scenario-blind & hint-free oversight packets (12 human / 12 bot)
    across all 7 scenarios, enforce leak-freedom, execute blind review, then unblind offline."""
    # Stratified 24-case sampling blueprint: exactly 12 humans & 12 bots spanning all 7 scenarios
    # and all 4 confusion quadrants (TP, FP, TN, FN) plus borderline HUMAN_REVIEW cases.
    selection_specs: List[Tuple[str, str, Any, bool]] = [
        # --- 12 HUMAN CASES ---
        ("S1_normal_id_holdout", "TN_clean_human", lambda df, s: (df["label"] == 0) & (s < 0.15), True),
        ("S1_normal_id_holdout", "FP_borderline_id_human", lambda df, s: (df["label"] == 0) & (s >= tau_low) & (s < tau_high), False),
        ("S2_benign_flash_surge", "FP_high_surge_anxious", lambda df, s: (df["label"] == 0) & (df["sub_population"] == "anxious_refresher") & (s >= tau_high), False),
        ("S2_benign_flash_surge", "FP_high_surge_nat", lambda df, s: (df["label"] == 0) & (df["sub_population"] == "shared_nat_mobile") & (s >= tau_high), False),
        ("S2_benign_flash_surge", "FP_review_surge_human", lambda df, s: (df["label"] == 0) & (s >= tau_low) & (s < tau_high), False),
        ("S2_benign_flash_surge", "TN_surge_human", lambda df, s: (df["label"] == 0) & (s < 0.20), True),
        ("S3_ood_flash_drop", "FP_high_ood_human", lambda df, s: (df["label"] == 0) & (s >= tau_high), False),
        ("S3_ood_flash_drop", "FP_review_ood_human", lambda df, s: (df["label"] == 0) & (s >= tau_low) & (s < tau_high), False),
        ("S4_extreme_bot_flood", "FP_flood_human", lambda df, s: (df["label"] == 0) & (s >= tau_high), False),
        ("S5_residential_proxy_stealth", "TN_s5_human", lambda df, s: (df["label"] == 0) & (s < 0.25), True),
        ("S6_credential_stuffing_burst", "FP_s6_human", lambda df, s: (df["label"] == 0) & (s >= tau_low), False),
        ("S7_slow_drip_low_and_slow", "TN_s7_human", lambda df, s: (df["label"] == 0) & (s < 0.20), True),
        # --- 12 BOT CASES ---
        ("S1_normal_id_holdout", "TP_id_bot_high", lambda df, s: (df["label"] == 1) & (s >= tau_high), False),
        ("S1_normal_id_holdout", "TP_id_bot_borderline", lambda df, s: (df["label"] == 1) & (s >= tau_low) & (s < tau_high), False),
        ("S2_benign_flash_surge", "TP_s2_rare_bot", lambda df, s: (df["label"] == 1) & (s >= tau_high), False),
        ("S3_ood_flash_drop", "TP_ood_bot_high", lambda df, s: (df["label"] == 1) & (s >= tau_high), False),
        ("S3_ood_flash_drop", "TP_ood_bot_review", lambda df, s: (df["label"] == 1) & (s >= tau_low) & (s < tau_high), False),
        ("S3_ood_flash_drop", "FN_ood_bot_missed", lambda df, s: (df["label"] == 1) & (s < tau_low), True),
        ("S4_extreme_bot_flood", "TP_flood_bot", lambda df, s: (df["label"] == 1) & (s >= tau_high), False),
        ("S4_extreme_bot_flood", "FN_flood_bot_missed", lambda df, s: (df["label"] == 1) & (s < tau_low), True),
        ("S5_residential_proxy_stealth", "FN_s5_stealth_missed_1", lambda df, s: (df["label"] == 1) & (s < tau_low), True),
        ("S5_residential_proxy_stealth", "FN_s5_stealth_missed_2", lambda df, s: (df["label"] == 1) & (s < tau_low) & (df["checkout_fill_sec"] < 10.5), False),
        ("S6_credential_stuffing_burst", "TP_s6_cred_stuffing", lambda df, s: (df["label"] == 1) & (df["failed_logins"] >= 4) & (s >= tau_high), False),
        ("S7_slow_drip_low_and_slow", "FN_s7_slow_drip", lambda df, s: (df["label"] == 1) & (s < tau_low), True),
    ]

    used_session_ids: set[str] = set()
    raw_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for sc_name, stratum_tag, selector, asc in selection_specs:
        df = scenarios[sc_name].reset_index(drop=True)
        s_map = scores_by_scenario[sc_name]
        rf_s = s_map["random_forest"]
        mask = selector(df, rf_s)
        cand = [i for i in df.index[mask].tolist() if str(df.loc[i, "session_id"]) not in used_session_ids]
        if not cand:
            # Fallback within same label if narrow sub-filter exhausted
            target_lbl = 0 if stratum_tag.startswith(("TN", "FP")) else 1
            cand = [i for i in df.index[df["label"] == target_lbl].tolist() if str(df.loc[i, "session_id"]) not in used_session_ids]
        cand.sort(key=lambda i: float(rf_s[i]), reverse=not asc)
        idx = int(cand[0])
        row = df.iloc[idx]
        used_session_ids.add(str(row["session_id"]))

        one_df = df.iloc[[idx]]
        shap_vals, base_val = compute_rf_shap_values(rf_model, one_df)
        ae_mse = compute_ae_feature_mse(ae_model, one_df)
        xai_full = summarize_local_xai(row, shap_vals[0], base_val, ae_mse[0], top_k=4)

        rf_val = float(rf_s[idx])
        ae_val = float(s_map["autoencoder"][idx])
        if_val = float(s_map["isolation_forest"][idx])
        rule_val = float(s_map["rule_baseline"][idx])
        rai = route_session_rai(rf_val, tau_low, tau_high)
        fw = map_evidence_based_frameworks(row)
        win_prob = float(compute_drop_win_probability(one_df)[0])

        flags = [
            rf_val >= tau_low,
            ae_val >= strict_thresholds_5pct["autoencoder"],
            if_val >= strict_thresholds_5pct["isolation_forest"],
            rule_val >= strict_thresholds_5pct["rule_baseline"],
        ]
        n_flag = int(sum(flags))
        disagreement = len(set(flags)) > 1

        telemetry = {col: round(float(row[col]), 4) for col in FEATURE_COLUMNS}
        tel_hash = hashlib.sha256(json.dumps(telemetry, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        predicted_flag = rf_val >= tau_low
        gt_label = int(row["label"])
        quadrant = (
            "TP" if (gt_label == 1 and predicted_flag)
            else "FP" if (gt_label == 0 and predicted_flag)
            else "FN" if (gt_label == 1 and not predicted_flag)
            else "TN"
        )

        # Build sanitized packet (case_id assigned after random permutation)
        pkt_payload = {
            "blinding_protocol": "strict_scenario_and_label_blind_v1",
            "blind_review_notice": (
                "All ground-truth labels, scenario names, drop identifiers, and raw session IDs "
                "have been stripped and stored in a separate sealed key."
            ),
            "observed_telemetry": telemetry,
            "model_scores": {
                "random_forest": round(rf_val, 4),
                "autoencoder": round(ae_val, 4),
                "isolation_forest": round(if_val, 4),
                "rule_baseline": round(rule_val, 4),
                "models_flagging_count": n_flag,
                "cross_model_disagreement": disagreement,
            },
            "rai_governance": asdict(rai),
            "xai_local_explanation": _sanitize_xai_for_blind_review(xai_full),
            "framework_evidence": _sanitize_framework_for_blind_review(fw),
            "telemetry_sha256_16": tel_hash,
            "allowed_human_decisions": ["approve", "reject", "escalate", "request_more_evidence", "defer"],
        }
        sealed_meta = {
            "session_id": str(row["session_id"]),
            "drop_id": str(row["drop_id"]),
            "scenario": sc_name,
            "sampling_stratum": stratum_tag,
            "detector_quadrant": quadrant,
            "ground_truth_label": gt_label,
            "ground_truth_population": str(row["population"]),
            "ground_truth_sub_population": str(row["sub_population"]),
            "estimated_drop_win_prob": round(win_prob, 4),
            "telemetry_sha256_16": tel_hash,
        }
        raw_items.append((pkt_payload, sealed_meta))

    # Deterministic shuffle so case order leaks ZERO scenario/label/tier pattern
    rng = np.random.default_rng(M7_BLIND_SHUFFLE_SEED)
    perm = rng.permutation(len(raw_items))

    blind_packets: List[Dict[str, Any]] = []
    sealed_key: List[Dict[str, Any]] = []
    for new_pos, old_idx in enumerate(perm, start=1):
        cid = f"RC1-CASE-{new_pos:03d}"
        pkt_payload, sealed_meta = raw_items[int(old_idx)]
        blind_packets.append({"case_id": cid, **pkt_payload})
        sealed_key.append({"case_id": cid, **sealed_meta})

    # Hard fail-closed leak check BEFORE any review runs
    assert_blind_packet_leak_free(blind_packets)

    # Execute strictly blind review on each anonymized packet
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    decision_records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for pkt, key_rec in zip(blind_packets, sealed_key):
        dec = review_blind_packet_strictly(pkt)
        dec["reviewed_at_utc"] = ts_utc
        decision_records.append(dec)

        # Post-unblinding evaluation (offline only)
        gt = int(key_rec["ground_truth_label"])
        d = dec["human_decision"]
        # Map blind decision to operational alignment:
        # - For humans (gt=0): reject/defer/request_more_evidence avoid wrongful challenge; approve = wrongful challenge.
        # - For bots (gt=1): approve/escalate catch or escalate automation; request_more_evidence = held pending check;
        #   reject/defer = missed bot under single-session telemetry.
        if gt == 0:
            outcome = "human_protected_no_challenge" if d in ("reject", "defer", "request_more_evidence") else (
                "human_escalated_offline_only" if d == "escalate" else "human_challenged_fp"
            )
        else:
            outcome = "bot_challenged_or_escalated" if d in ("approve", "escalate") else (
                "bot_held_for_evidence" if d == "request_more_evidence" else "bot_missed_under_blind_telemetry"
            )

        summary_rows.append(
            {
                "case_id": pkt["case_id"],
                "rai_tier": pkt["rai_governance"]["tier"],
                "rf_score": pkt["model_scores"]["random_forest"],
                "ae_score": pkt["model_scores"]["autoencoder"],
                "models_flagging_count": pkt["model_scores"]["models_flagging_count"],
                "cross_model_disagreement": pkt["model_scores"]["cross_model_disagreement"],
                "blind_human_decision": d,
                "analyst_confidence": dec["analyst_confidence"],
                "unblinded_scenario": key_rec["scenario"],
                "unblinded_quadrant": key_rec["detector_quadrant"],
                "unblinded_label": gt,
                "unblinded_sub_population": key_rec["ground_truth_sub_population"],
                "unblinded_outcome": outcome,
                "estimated_drop_win_prob": key_rec["estimated_drop_win_prob"],
            }
        )

    audit_jsonl_path.write_text(
        "\n".join(json.dumps(rec) for rec in decision_records) + "\n",
        encoding="utf-8",
    )
    return blind_packets, sealed_key, pd.DataFrame(summary_rows)


def build_m7_policy_tradeoff_matrix(
    scenarios: Dict[str, pd.DataFrame],
    scores_by_scenario: Dict[str, Dict[str, np.ndarray]],
    cal_df: pd.DataFrame,
    cal_scores: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Directly address M5 feedback: make the Recall vs. Human-FPR trade-off explicit
    across candidate policies, including exact Recall delta (pp), FPR reduction (pp),
    effective bot win rate, and expected asymmetric cost under 1:1, 5:1, and 10:1 ratios."""
    tau_std_5 = calibrate_threshold_strict_fpr(cal_scores["random_forest"], cal_df, target_fpr=0.05)
    tau_conformal = calibrate_threshold_conformal_ucb(cal_scores["random_forest"], cal_df, target_fpr=0.05)
    tau_subgroup, _ = calibrate_threshold_subgroup_aware(cal_scores["random_forest"], cal_df, subgroup_fpr_cap=0.075)
    cal_hyb = compute_hybrid_rf_ae_score(cal_scores["random_forest"], cal_scores["autoencoder"], rf_weight=0.70)
    tau_hybrid, _ = calibrate_threshold_subgroup_aware(cal_hyb, cal_df, subgroup_fpr_cap=0.075)

    policy_specs = [
        ("rf_standard_strict_5pct", "Single-tier baseline (strict <=5% cal FPR)", "random_forest", tau_std_5, tau_std_5),
        ("rf_conformal_ucb", "Split-conformal UCB (finite-sample 5% guard)", "random_forest", tau_conformal, tau_conformal),
        ("rf_subgroup_aware", "Subgroup-aware calibration (worst human group <=5%)", "random_forest", tau_subgroup, tau_subgroup),
        ("hybrid_rf_ae_subgroup", "Hybrid 0.70 RF + 0.30 AE (subgroup-aware <=5%)", "hybrid_rf_ae", tau_hybrid, tau_hybrid),
        ("two_tier_calibrated_policy", "Recommended 3-tier RAI (tau_low=Conformal, tau_high=Subgroup)", "random_forest", tau_conformal, tau_subgroup),
    ]

    target_scenarios = [
        "S1_normal_id_holdout",
        "S2_benign_flash_surge",
        "S3_ood_flash_drop",
        "S4_extreme_bot_flood",
        "S5_residential_proxy_stealth",
        "S6_credential_stuffing_burst",
    ]

    rows: List[Dict[str, Any]] = []
    for sc_name in target_scenarios:
        df = scenarios[sc_name]
        y = df["label"].to_numpy(dtype=int)
        h_mask = y == 0
        b_mask = y == 1
        win_probs = compute_drop_win_probability(df)
        n_total = len(df)

        # Baseline reference for exact pp deltas
        base_s = scores_by_scenario[sc_name]["random_forest"]
        base_m = evaluate_predictions(base_s, df, tau_std_5)
        base_recall = base_m["recall_all_bots"]
        base_fpr = base_m["fpr_human_overall"]

        for pol_id, pol_desc, score_key, t_low, t_high in policy_specs:
            if score_key == "hybrid_rf_ae":
                s = compute_hybrid_rf_ae_score(
                    scores_by_scenario[sc_name]["random_forest"],
                    scores_by_scenario[sc_name]["autoencoder"],
                    rf_weight=0.70,
                )
            else:
                s = scores_by_scenario[sc_name][score_key]

            # Containment metrics at t_low (any action: review or challenge) & challenge FP at t_high
            challenge = s >= t_high
            review = (s >= t_low) & (s < t_high)
            allow = s < t_low

            m_low = evaluate_predictions(s, df, t_low)
            human_challenge_fp_rate = float(np.mean(challenge[h_mask]))
            human_review_fp_rate = float(np.mean(review[h_mask]))
            bot_contained_rate = float(np.mean((challenge | review)[b_mask]))
            bot_direct_challenge_rate = float(np.mean(challenge[b_mask]))

            # Effective bot win rate: allowed bots win at win_prob; reviewed bots at 0.30*win_prob; challenged at 0.05*win_prob
            eff_win = (
                np.sum(win_probs[b_mask & allow])
                + 0.30 * np.sum(win_probs[b_mask & review])
                + 0.05 * np.sum(win_probs[b_mask & challenge])
            ) / max(1, int(np.sum(b_mask)))

            fp_ch = int(np.sum(challenge & h_mask))
            fp_rev = int(np.sum(review & h_mask))
            fn_allow = int(np.sum(allow & b_mask))
            fn_rev = int(np.sum(review & b_mask))

            def _cost(w_fp: float) -> float:
                total = w_fp * fp_ch + (0.25 * w_fp) * fp_rev + 1.0 * fn_allow + 0.30 * fn_rev
                return round(float(total / (n_total / 1000.0)), 2)

            rows.append(
                {
                    "scenario": sc_name,
                    "policy": pol_id,
                    "policy_description": pol_desc,
                    "tau_low": round(float(t_low), 6),
                    "tau_high": round(float(t_high), 6),
                    "precision_at_tau_low": round(float(m_low["precision"]), 4),
                    "recall_contained_at_tau_low": round(bot_contained_rate, 4),
                    "recall_challenge_at_tau_high": round(bot_direct_challenge_rate, 4),
                    "recall_evasive_at_tau_low": round(float(m_low["recall_evasive_bots"]), 4),
                    "recall_delta_vs_std_pp": round((bot_contained_rate - base_recall) * 100.0, 2),
                    "challenge_recall_delta_vs_std_pp": round((bot_direct_challenge_rate - base_recall) * 100.0, 2),
                    "f1_at_tau_low": round(float(m_low["f1"]), 4),
                    "human_challenge_fp_rate": round(human_challenge_fp_rate, 4),
                    "human_review_fp_rate": round(human_review_fp_rate, 4),
                    "challenge_fpr_reduction_vs_std_pp": round((base_fpr - human_challenge_fp_rate) * 100.0, 2),
                    "review_alerts_per_1k": round(float(np.sum(review) / (n_total / 1000.0)), 1),
                    "effective_bot_win_rate": round(float(eff_win), 4),
                    "cost_per_1k_1to1": _cost(1.0),
                    "cost_per_1k_5to1": _cost(5.0),
                    "cost_per_1k_10to1": _cost(10.0),
                }
            )

    return pd.DataFrame(rows)


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_lf_normalized(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def run_clean_reproducibility_check(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Verify exact pinned package versions and byte-level deterministic data regeneration
    in an isolated temporary directory against committed data manifests."""
    # 1. Verify pinned dependencies from requirements.txt
    req_path = project_root / "requirements.txt"
    pinned_checks: List[Dict[str, Any]] = []
    all_pins_match = True
    for raw in req_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg, expected_ver = [p.strip() for p in line.split("==", 1)]
        installed_ver = importlib.metadata.version(pkg)
        matched = installed_ver == expected_ver
        if not matched:
            all_pins_match = False
        pinned_checks.append({"package": pkg, "expected": expected_ver, "installed": installed_ver, "match": matched})

    # 2. Clean-directory deterministic replay of seed=42 base splits and seed=2027 holdout splits
    base_manifest = json.loads((DATA_DIR / "data_manifest.json").read_text(encoding="utf-8"))
    holdout_manifest = json.loads((DATA_DIR / "holdout_manifest.json").read_text(encoding="utf-8"))

    replay_checks: List[Dict[str, Any]] = []
    all_replays_match = True

    with tempfile.TemporaryDirectory(prefix="m7_clean_replay_") as tmp:
        tmp_dir = Path(tmp)
        regen_base = generate_all_splits(seed=DEFAULT_SEED)
        verify_no_leakage(regen_base)
        save_splits(regen_base, output_dir=tmp_dir, seed=DEFAULT_SEED)

        for split_name in ("train", "calibration", "test_in_dist", "test_ood_drop"):
            committed_csv = DATA_DIR / f"{split_name}.csv"
            replayed_csv = tmp_dir / f"{split_name}.csv"
            df_comm = pd.read_csv(committed_csv)
            df_rep = pd.read_csv(replayed_csv)
            parsed_equal = df_comm.equals(df_rep)
            lf_equal = _sha256_lf_normalized(committed_csv) == _sha256_lf_normalized(replayed_csv)
            manifest_match = _sha256_bytes(committed_csv) == base_manifest["files"][f"{split_name}.csv"]["sha256"]
            ok = bool(parsed_equal and lf_equal and manifest_match)
            if not ok:
                all_replays_match = False
            replay_checks.append(
                {
                    "split": split_name,
                    "seed": DEFAULT_SEED,
                    "rows": len(df_rep),
                    "parsed_dataframe_equal": parsed_equal,
                    "lf_normalized_sha256_equal": lf_equal,
                    "committed_matches_manifest": manifest_match,
                    "sha256_lf": _sha256_lf_normalized(replayed_csv)[:16],
                }
            )

        regen_holdout = generate_independent_holdout_splits(
            seed=INDEPENDENT_HOLDOUT_SEED,
            split_specs=INDEPENDENT_HOLDOUT_SPLIT_SPECS,
        )
        verify_no_leakage({**regen_base, **regen_holdout})
        holdout_tmp = tmp_dir / "holdout"
        save_splits(
            regen_holdout,
            output_dir=holdout_tmp,
            seed=INDEPENDENT_HOLDOUT_SEED,
            split_specs=INDEPENDENT_HOLDOUT_SPLIT_SPECS,
        )
        for split_name in ("test_holdout_id", "test_holdout_ood"):
            committed_csv = DATA_DIR / f"{split_name}.csv"
            replayed_csv = holdout_tmp / f"{split_name}.csv"
            df_comm = pd.read_csv(committed_csv)
            df_rep = pd.read_csv(replayed_csv)
            parsed_equal = df_comm.equals(df_rep)
            lf_equal = _sha256_lf_normalized(committed_csv) == _sha256_lf_normalized(replayed_csv)
            manifest_match = _sha256_bytes(committed_csv) == holdout_manifest["files"][f"{split_name}.csv"]["sha256"]
            ok = bool(parsed_equal and lf_equal and manifest_match)
            if not ok:
                all_replays_match = False
            replay_checks.append(
                {
                    "split": split_name,
                    "seed": INDEPENDENT_HOLDOUT_SEED,
                    "rows": len(df_rep),
                    "parsed_dataframe_equal": parsed_equal,
                    "lf_normalized_sha256_equal": lf_equal,
                    "committed_matches_manifest": manifest_match,
                    "sha256_lf": _sha256_lf_normalized(replayed_csv)[:16],
                }
            )

    # 3. Record git metadata (best-effort)
    git_sha = "unknown"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=True,
        )
        git_sha = res.stdout.strip()
    except Exception:
        pass

    return {
        "release_candidate_version": "v1.0.0-rc1",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_head_at_check": git_sha,
        "all_pinned_dependencies_match": all_pins_match,
        "all_clean_data_replays_match": all_replays_match,
        "pinned_dependencies": pinned_checks,
        "clean_data_replay": replay_checks,
    }


def build_release_artifact_manifest(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Compute a complete SHA-256 inventory of all frozen RC1 source, data, result, and report files."""
    tracked_globs = [
        "requirements.txt",
        "requirements-lock.txt",
        "pyproject.toml",
        "README.md",
        "RELEASE.md",
        "src/*.py",
        "tests/*.py",
        "data/*.csv",
        "data/*.json",
        "results/*.csv",
        "results/*.json",
        "results/*.jsonl",
        "docs/*.md",
        "report/*.md",
        "report/*.pdf",
    ]
    entries: List[Dict[str, Any]] = []
    seen: set[Path] = set()
    for pat in tracked_globs:
        for p in sorted(project_root.glob(pat)):
            if not p.is_file() or p in seen:
                continue
            # Exclude self-referential manifest file
            if p.name == "m7_release_manifest.json":
                continue
            seen.add(p)
            rel = p.relative_to(project_root).as_posix()
            entries.append(
                {
                    "path": rel,
                    "bytes": p.stat().st_size,
                    "sha256": _sha256_bytes(p),
                }
            )
    return {
        "release_candidate_version": "v1.0.0-rc1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_count": len(entries),
        "artifacts": entries,
    }
