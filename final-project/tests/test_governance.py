"""Unit tests for RAI governance routing, ATT&CK caution, and Meta-AI human review controls."""

from __future__ import annotations

import pytest

from src.data_generator import generate_all_splits
from src.governance import (
    build_meta_ai_review_queue,
    compute_human_baseline_stats,
    map_evidence_based_frameworks,
    route_session_rai,
    validate_human_decision,
)
from src.models import (
    IsolationForestDetector,
    RandomForestDetector,
    RuleBasedBotDetector,
    calibrate_threshold_for_fpr,
)


def test_rai_router_never_allows_autonomous_ban() -> None:
    low = route_session_rai(0.10, tau_low=0.40, tau_high=0.75)
    mid = route_session_rai(0.55, tau_low=0.40, tau_high=0.75)
    high = route_session_rai(0.95, tau_low=0.40, tau_high=0.75)

    assert low.tier == "ALLOW"
    assert mid.tier == "HUMAN_REVIEW"
    assert high.tier == "RECOMMEND_CHALLENGE"

    for decision in (low, mid, high):
        assert decision.autonomous_ban_permitted is False
    assert mid.human_approval_required is True
    assert high.human_approval_required is True


def test_attack_mapping_not_forced_on_normal_human() -> None:
    splits = generate_all_splits(seed=42)
    casual = splits["test_in_dist"].loc[splits["test_in_dist"]["sub_population"] == "casual_buyer"].iloc[0]
    casual_clean = casual.copy()
    casual_clean["failed_logins"] = 0
    casual_clean["requests_per_min"] = 8.0
    mapping = map_evidence_based_frameworks(casual_clean)
    assert mapping["mitre_attack_candidates"] == []
    assert "OAT-005 (Scalping)" in mapping["owasp_automated_threats"]


def test_review_queue_includes_missed_events_and_fp_cases() -> None:
    splits = generate_all_splits(seed=42)
    train_df, cal_df, test_df = splits["train"], splits["calibration"], splits["test_in_dist"]
    cal_y = cal_df["label"].to_numpy(dtype=int)

    scores = {}
    t_low = {}
    t_high = {}
    for m in (RuleBasedBotDetector(), IsolationForestDetector(random_state=42), RandomForestDetector(random_state=42)):
        m.fit(train_df)
        cal_s = m.score(cal_df)
        scores[m.name] = m.score(test_df)
        t_low[m.name] = calibrate_threshold_for_fpr(cal_s, cal_y, 0.05)
        t_high[m.name] = calibrate_threshold_for_fpr(cal_s, cal_y, 0.02)

    queue = build_meta_ai_review_queue(
        eval_df=test_df,
        scores_by_model=scores,
        thresholds_low=t_low,
        thresholds_high=t_high,
        human_stats=compute_human_baseline_stats(train_df),
    )
    categories = {c["audit_sample_category"] for c in queue}
    assert "false_positive_human_trap" in categories
    assert "missed_event_fn_audit" in categories
    assert all(c["rai_governance"]["autonomous_ban_permitted"] is False for c in queue)


def test_human_decision_validation() -> None:
    ok = validate_human_decision(
        "request_more_evidence",
        "High accounts_per_ip may reflect campus NAT; request device attestation before challenging.",
    )
    assert ok["decision"] == "request_more_evidence"

    with pytest.raises(ValueError, match="Invalid decision"):
        validate_human_decision("auto_ban", "Some justification that is long enough.")

    with pytest.raises(ValueError, match="Justification"):
        validate_human_decision("approve", "looks bad")
