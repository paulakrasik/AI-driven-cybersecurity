"""Automated tests for Milestone 8 (M8) Final Submission Package (`v1.0.0`):
  - Final Technical Report PDF (`report/final_report.pdf`) & Markdown (`report/final_report.md`)
  - Final 8-Slide Defense Presentation PDF (`report/presentation.pdf`)
  - Self-contained Offline HTML Demo (`report/demo_walkthrough.html`) with zero execution errors
  - M8 Submission & Oral Defense Guide (`docs/M8_Final_Submission.md`) + solo authorship statement
  - Fresh M8 Final Manifest (`results/m8_final_manifest.json`) & Reproduction Log
    (`results/m8_final_reproduction_log.txt`) synchronized on exact `artifact_tree_sha256`
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import PROJECT_ROOT, RESULTS_DIR


def test_m8_final_report_and_presentation_pdfs_exist_and_valid() -> None:
    report_pdf = PROJECT_ROOT / "report" / "final_report.pdf"
    slides_pdf = PROJECT_ROOT / "report" / "presentation.pdf"

    assert report_pdf.exists(), "Final report PDF missing"
    raw_report = report_pdf.read_bytes()
    assert raw_report.startswith(b"%PDF-")
    assert len(raw_report) > 50_000

    assert slides_pdf.exists(), "Final defense presentation PDF missing"
    raw_slides = slides_pdf.read_bytes()
    assert raw_slides.startswith(b"%PDF-")
    assert len(raw_slides) > 100_000


def test_m8_offline_html_demo_walkthrough_is_complete_and_error_free() -> None:
    html_path = PROJECT_ROOT / "report" / "demo_walkthrough.html"
    assert html_path.exists(), "Offline HTML demo walkthrough missing"
    html_text = html_path.read_text(encoding="utf-8")
    assert len(html_text) > 100_000
    assert "Milestone 6" in html_text
    assert "Milestone 7" in html_text
    assert "Solo-Author Manual Walkthrough" in html_text
    assert "Traceback (most recent call last)" not in html_text


def test_m8_final_report_and_submission_guide_reconcile_with_csvs() -> None:
    final_md = (PROJECT_ROOT / "report" / "final_report.md").read_text(encoding="utf-8")
    m8_doc = (PROJECT_ROOT / "docs" / "M8_Final_Submission.md").read_text(encoding="utf-8")

    # Verify solo authorship & cross-platform Linux CI documentation
    for text, name in [(final_md, "final_report.md"), (m8_doc, "M8_Final_Submission.md")]:
        assert "Paula Krasikov" in text, f"{name} missing author"
        assert "52279187042" in text, f"{name} missing verified Linux CI run ID"
        assert "0.000000" in text, f"{name} missing 4-model retraining zero-delta evidence"

    # Reconcile S3 OOD 3-tier policy & 24-case blind outcomes in final_report.md
    pol_df = pd.read_csv(RESULTS_DIR / "m7_policy_tradeoff_matrix.csv")
    s3_3tier = pol_df[
        (pol_df["scenario"] == "S3_ood_flash_drop")
        & (pol_df["policy"] == "two_tier_calibrated_policy")
    ].iloc[0]
    assert f"{float(s3_3tier['human_challenge_fp_rate']):.4f}" in final_md
    assert f"{float(s3_3tier['recall_contained_at_tau_low']):.4f}" in final_md
    assert f"{float(s3_3tier['cost_per_1k_5to1']):.2f}" in final_md

    blind_df = pd.read_csv(RESULTS_DIR / "m7_blind_oversight_summary.csv")
    h_prot = int((blind_df["unblinded_outcome"] == "human_protected_no_challenge").sum())
    b_caught = int((blind_df["unblinded_outcome"] == "bot_challenged_or_escalated").sum())
    assert f"{h_prot}/12" in final_md
    assert f"{b_caught}/12" in final_md


def test_m8_final_manifest_and_reproduction_log_match_current_tree() -> None:
    manifest_path = RESULTS_DIR / "m8_final_manifest.json"
    log_path = RESULTS_DIR / "m8_final_reproduction_log.txt"
    assert manifest_path.exists(), "M8 final manifest missing"
    assert log_path.exists(), "M8 final reproduction log missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    log_text = log_path.read_text(encoding="utf-8")

    assert manifest["release_version"] == "v1.0.0"
    assert manifest["artifact_count"] >= 90
    assert len(manifest["artifact_tree_sha256"]) == 64
    assert manifest["artifact_tree_sha256"] in log_text
    assert "All Pinned Dependencies Match: True" in log_text
    assert "All Clean Data Replays Match:  True" in log_text
    assert "All Retrained Models Match:    True" in log_text
    for item in manifest["artifacts"]:
        assert (PROJECT_ROOT / item["path"]).exists(), f"Missing M8 manifest path: {item['path']}"
