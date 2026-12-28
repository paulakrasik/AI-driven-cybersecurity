"""Automated tests for Milestone 7 (M7) Release Candidate (`v1.0.0-rc1`):
  - Strictly scenario-blind & hint-free 24-case oversight packet (zero ground truth,
    zero scenario/drop/session cues, regex & recursive schema guards)
  - Sealed audit key 1-to-1 integrity, 12/12 human/bot balance across all 7 scenarios,
    zero autonomous bans, and JSONL audit log schema
  - Explicit policy-selection trade-off matrix (Recall delta vs. Human FPR reduction)
  - Clean-environment deterministic replay & exact pinned package verification
  - Draft final report PDF validity and 100% Markdown-to-CSV reconciliation
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import PROJECT_ROOT, RESULTS_DIR
from src.release_candidate import (
    assert_blind_packet_leak_free,
    run_clean_reproducibility_check,
)


def test_m7_blind_review_packet_24_cases_strictly_leak_free() -> None:
    pkt_path = RESULTS_DIR / "m7_blind_review_packet.json"
    key_path = RESULTS_DIR / "m7_blind_audit_key.json"
    log_path = RESULTS_DIR / "m7_blind_decisions_log.jsonl"
    sum_path = RESULTS_DIR / "m7_blind_oversight_summary.csv"
    if not pkt_path.exists():
        pytest.skip("Run `python -m src.run_m7_release_candidate` first.")

    packets = json.loads(pkt_path.read_text(encoding="utf-8"))
    sealed = json.loads(key_path.read_text(encoding="utf-8"))
    logs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").strip().splitlines()]
    summary = pd.read_csv(sum_path)

    assert len(packets) == 24
    assert len(sealed) == 24
    assert len(logs) == 24
    assert len(summary) == 24

    # Strict leak-freedom guard (forbidden keys + regex hint tokens + zero autonomous ban)
    assert_blind_packet_leak_free(packets)

    # Opaque case IDs match 1-to-1 across packet, sealed key, JSONL log, and summary CSV
    pkt_ids = [p["case_id"] for p in packets]
    assert pkt_ids == [f"RC1-CASE-{i:03d}" for i in range(1, 25)]
    assert [k["case_id"] for k in sealed] == pkt_ids
    assert [l["case_id"] for l in logs] == pkt_ids
    assert summary["case_id"].tolist() == pkt_ids

    # Balanced 12 humans / 12 bots spanning all 7 scenarios
    labels = [int(k["ground_truth_label"]) for k in sealed]
    assert labels.count(0) == 12
    assert labels.count(1) == 12
    covered_scenarios = {k["scenario"] for k in sealed}
    assert len(covered_scenarios) == 7

    # Zero autonomous bans and complete Meta-AI challenge + uncertainty fields
    for rec in logs:
        assert rec["autonomous_ban_permitted"] is False
        assert rec["human_decision"] in {"approve", "reject", "escalate", "request_more_evidence", "defer"}
        assert len(rec["meta_ai_challenge_check"]) > 15
        assert len(rec["uncertainty_note"]) > 15
        assert len(rec["telemetry_sha256_16"]) == 16


def test_m7_policy_tradeoff_matrix_explicit_recall_and_fpr_deltas() -> None:
    pol_path = RESULTS_DIR / "m7_policy_tradeoff_matrix.csv"
    if not pol_path.exists():
        pytest.skip("Run `python -m src.run_m7_release_candidate` first.")

    df = pd.read_csv(pol_path)
    assert len(df) == 30  # 6 scenarios x 5 policies
    required_cols = {
        "scenario",
        "policy",
        "human_challenge_fp_rate",
        "challenge_fpr_reduction_vs_std_pp",
        "recall_contained_at_tau_low",
        "recall_delta_vs_std_pp",
        "cost_per_1k_1to1",
        "cost_per_1k_5to1",
        "cost_per_1k_10to1",
    }
    assert required_cols.issubset(set(df.columns))

    # On S3 OOD Drop, verify 3-tier policy keeps subgroup FPR while recovering >10 pp recall over single-tier subgroup
    s3 = df[df["scenario"] == "S3_ood_flash_drop"].set_index("policy")
    assert float(s3.loc["two_tier_calibrated_policy", "human_challenge_fp_rate"]) == float(
        s3.loc["rf_subgroup_aware", "human_challenge_fp_rate"]
    )
    assert (
        float(s3.loc["two_tier_calibrated_policy", "recall_contained_at_tau_low"])
        - float(s3.loc["rf_subgroup_aware", "recall_contained_at_tau_low"])
        > 0.10
    )
    assert float(s3.loc["two_tier_calibrated_policy", "cost_per_1k_5to1"]) < float(
        s3.loc["rf_standard_strict_5pct", "cost_per_1k_5to1"]
    )


def test_m7_clean_environment_deterministic_replay_and_pins() -> None:
    repro = run_clean_reproducibility_check(PROJECT_ROOT)
    assert repro["all_pinned_dependencies_match"] is True
    assert repro["all_clean_data_replays_match"] is True
    assert repro["all_model_retraining_replays_match"] is True
    assert len(repro["clean_data_replay"]) == 6
    assert len(repro["model_retraining_replay"]) == 8  # 4 models x 2 independent holdout splits
    for split_rec in repro["clean_data_replay"]:
        assert split_rec["parsed_dataframe_equal"] is True
        assert split_rec["lf_normalized_sha256_equal"] is True
        assert split_rec["committed_matches_manifest"] is True
    for retrain_rec in repro["model_retraining_replay"]:
        assert retrain_rec["within_tolerance"] is True


def test_m7_manual_walkthrough_distinguishes_protocol_and_forbids_bans() -> None:
    manual_path = RESULTS_DIR / "m7_human_manual_review_record.json"
    if not manual_path.exists():
        pytest.skip("Run `python -m src.run_m7_release_candidate` first.")

    rec = json.loads(manual_path.read_text(encoding="utf-8"))
    assert rec["review_type"] == "exploratory_solo_author_manual_walkthrough"
    assert rec["cases_reviewed"] == 8
    assert rec["autonomous_bans_executed"] == 0
    assert "human_competence_limitation" in rec["governance_boundary_disclosure"]
    assert "deterministic_blind_protocol_scope" in rec["governance_boundary_disclosure"]
    for case in rec["cases"]:
        assert case["autonomous_ban_permitted"] is False
        assert case["case_id"].startswith("RC1-CASE-")
        assert case["manual_solo_author_decision"] in {
            "approve",
            "reject",
            "escalate",
            "request_more_evidence",
            "defer",
        }
        assert len(case["manual_rationale"]) > 20


def test_m7_presentation_pdf_ci_workflow_and_reproduction_log_valid() -> None:
    slides_path = PROJECT_ROOT / "report" / "presentation_draft.pdf"
    ci_path = PROJECT_ROOT.parent / ".github" / "workflows" / "final-project-ci.yml"
    log_path = RESULTS_DIR / "m7_reproduction_log.txt"

    assert slides_path.exists(), "Draft defense presentation PDF missing"
    raw = slides_path.read_bytes()
    assert raw.startswith(b"%PDF-"), "Presentation PDF must have valid %PDF header"
    assert len(raw) > 100_000, "Presentation PDF unexpectedly small"

    assert ci_path.exists(), "Linux second-platform GitHub Actions CI workflow missing"
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "ubuntu-latest" in ci_text
    assert "requirements.txt" in ci_text
    assert "pytest" in ci_text

    assert log_path.exists(), "Fresh reproduction log missing"
    log_text = log_path.read_text(encoding="utf-8")
    assert "All Pinned Dependencies Match: True" in log_text
    assert "All Clean Data Replays Match:  True" in log_text
    assert "All Retrained Models Match:    True" in log_text


def test_m7_manifest_artifact_tree_hash_matches_reproduction_log() -> None:
    manifest_path = RESULTS_DIR / "m7_release_manifest.json"
    log_path = RESULTS_DIR / "m7_reproduction_log.txt"
    if not manifest_path.exists() or not log_path.exists():
        pytest.skip("Run `python -m src.run_m7_release_candidate` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    log_text = log_path.read_text(encoding="utf-8")
    assert len(manifest["artifact_tree_sha256"]) == 64
    assert manifest["artifact_tree_sha256"] in log_text


def test_m7_release_manifest_and_draft_pdf_exist_and_valid() -> None:
    manifest_path = RESULTS_DIR / "m7_release_manifest.json"
    pdf_path = PROJECT_ROOT / "report" / "final_report_draft.pdf"
    if not manifest_path.exists():
        pytest.skip("Run `python -m src.run_m7_release_candidate` first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["release_candidate_version"] == "v1.0.0-rc1"
    assert manifest["artifact_count"] >= 50
    for item in manifest["artifacts"]:
        fp = PROJECT_ROOT / item["path"]
        assert fp.exists(), f"Manifest path missing: {item['path']}"
        assert len(item["sha256"]) == 64

    assert pdf_path.exists()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-"), "Draft report PDF must have valid %PDF header"
    assert len(raw) > 50_000, "Draft report PDF unexpectedly small"


def test_m7_docs_and_draft_report_reconcile_with_csv_artifacts() -> None:
    m7_doc_path = PROJECT_ROOT / "docs" / "M7_Release_Candidate.md"
    draft_md_path = PROJECT_ROOT / "report" / "final_report_draft.md"
    if not m7_doc_path.exists() or not draft_md_path.exists():
        pytest.skip("M7 docs not yet generated.")

    m7_doc = m7_doc_path.read_text(encoding="utf-8")
    draft_md = draft_md_path.read_text(encoding="utf-8")

    # Reconcile S3 OOD policy trade-off rows
    pol_df = pd.read_csv(RESULTS_DIR / "m7_policy_tradeoff_matrix.csv")
    s3 = pol_df[pol_df["scenario"] == "S3_ood_flash_drop"]
    for _, row in s3.iterrows():
        for col in ("human_challenge_fp_rate", "recall_contained_at_tau_low"):
            val = f"{float(row[col]):.4f}"
            assert val in m7_doc, f"M7 doc missing S3 {row['policy']} {col}={val}"
        for col in ("cost_per_1k_5to1", "cost_per_1k_10to1"):
            val = f"{float(row[col]):.2f}"
            assert val in m7_doc, f"M7 doc missing S3 {row['policy']} {col}={val}"

    # Reconcile 24-case blind oversight outcome totals in both M7 doc and draft report
    blind_df = pd.read_csv(RESULTS_DIR / "m7_blind_oversight_summary.csv")
    h_prot = int((blind_df["unblinded_outcome"] == "human_protected_no_challenge").sum())
    h_fp = int((blind_df["unblinded_outcome"] == "human_challenged_fp").sum())
    b_caught = int((blind_df["unblinded_outcome"] == "bot_challenged_or_escalated").sum())
    b_miss = int((blind_df["unblinded_outcome"] == "bot_missed_under_blind_telemetry").sum())
    for text, name in [(m7_doc, "M7_Release_Candidate.md"), (draft_md, "final_report_draft.md")]:
        assert f"{h_prot}/12" in text, f"{name} missing human protected count {h_prot}/12"
        assert f"{h_fp}/12" in text, f"{name} missing human challenged FP count {h_fp}/12"
        assert f"{b_caught}/12" in text, f"{name} missing bot caught count {b_caught}/12"
        assert f"{b_miss}/12" in text, f"{name} missing bot missed count {b_miss}/12"
