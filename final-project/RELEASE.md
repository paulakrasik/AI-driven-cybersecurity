# Release Candidate Record — `v1.0.0-rc1` (Milestone 7 Code Freeze)

- **Project:** Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues
- **Author:** Paula Krasikov (Group 7 — Solo Project, Type 2 Integrated Project)
- **Instructor:** Dr. Andrei Kojukhov (HIT — AI-Driven Cybersecurity)
- **Release Status:** **Code Freeze Candidate (`v1.0.0-rc1`)** — ready for M7 instructor review prior to M8 final submission & defense.
- **Safety & Scope Boundary:** 100% isolated local synthetic simulation (`drop_01`–`drop_24`); zero live storefront interaction, zero real customer data, zero autonomous permanent account bans.

---

## 1. Frozen Component Inventory

| Layer | Frozen Modules / Artifacts | Role |
|---|---|---|
| **Data & Split Integrity** | `src/config.py`, `src/data_generator.py`, `data/*.csv`, `data/*_manifest.json` | 24 disjoint launch drops (`seed=42`, `2027`, `2028`), zero drop/IP/session overlap. |
| **Feature & Model Core** | `src/features.py`, `src/models.py`, `src/calibration.py` | Train-only scaling; Rule Baseline, Isolation Forest, Autoencoder (human-only), Random Forest; strict-bound, Split-Conformal UCB, Subgroup-Aware, and Hybrid RF+AE calibration. |
| **Adversarial & XAI** | `src/adversarial.py`, `src/xai.py`, `src/governance.py` | Isolated 3-round evasive-bot arms race; exact TreeSHAP & AE MSE decomposition; 3-tier RAI routing (`ALLOW` / `HUMAN_REVIEW` / `RECOMMEND_CHALLENGE`); evidence-gated ATT&CK / ATLAS / OWASP OAT mapping. |
| **Evaluation & RC1 Verification** | `src/evaluation.py`, `src/release_candidate.py`, `src/build_report_pdf.py` | 7-scenario normal/abnormal stress suite (11,200 test sessions), 95% bootstrap CIs, CPU latency benchmark, explicit policy trade-off matrix, 24-case strictly scenario-blind oversight audit, clean replay check, and 6-page PDF report builder. |
| **Executable Pipelines** | `src/run_baseline.py`, `src/run_m4_ai_integration.py`, `src/run_m5_end_to_end.py`, `src/run_m6_evaluation.py`, `src/run_m7_release_candidate.py` | Fully reproducible end-to-end milestone entrypoints. |
| **Demo & Draft Report** | `notebooks/01_end_to_end_demo.ipynb`, `report/final_report_draft.md`, `report/final_report_draft.pdf` | Offline executed interactive walkthrough + 6-page draft final report. |
| **Verification & Audit** | `tests/test_*.py`, `results/m7_reproducibility_check.json`, `results/m7_release_manifest.json` | Automated `pytest` verification gates + SHA-256 integrity manifest across all frozen artifacts. |

---

## 2. Exact Pinned Environment & One-Command Reproduction

Pinned Python runtime: **Python `3.12.16`** (all direct packages pinned with exact `==` in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml); complete transitive freeze in [`requirements-lock.txt`](requirements-lock.txt)).

```powershell
# 1. Create clean virtual environment from pinned dependencies
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Reproduce M3 -> M7 pipelines and rebuild draft final report PDF
.venv\Scripts\python.exe -m src.run_baseline
.venv\Scripts\python.exe -m src.run_m4_ai_integration
.venv\Scripts\python.exe -m src.run_m5_end_to_end
.venv\Scripts\python.exe -m src.run_m6_evaluation
.venv\Scripts\python.exe -m src.run_m7_release_candidate
.venv\Scripts\python.exe -m src.build_report_pdf

# 3. Execute full automated verification suite
.venv\Scripts\pytest.exe -v
```

---

## 3. Release Candidate Verification Gates (`v1.0.0-rc1`)

| Release Gate | Verification Evidence | Status |
|---|---|---|
| **Pinned Dependencies (12/12)** | `results/m7_reproducibility_check.json` (`all_pinned_dependencies_match: true`) | **PASS** |
| **Clean Deterministic Data Replay (6/6 splits)** | `train`, `calibration`, `test_in_dist`, `test_ood_drop`, `test_holdout_id`, `test_holdout_ood` DataFrame & LF-SHA-256 identical | **PASS** |
| **24-Drop Zero-Leakage Isolation** | `test_m6_zero_leakage_across_all_24_launch_drops` (`drop_01`–`drop_24`) | **PASS** |
| **Strict Calibration Bound (`<=2%`, `<=5%`)** | `16/826 = 0.0194`, `41/826 = 0.0496` across all 4 detectors | **PASS** |
| **Explicit Policy Recall Trade-Off (M5 Note)** | `results/m7_policy_tradeoff_matrix.csv` + `m7_policy_recall_fpr_tradeoff.png` | **PASS** |
| **24-Case Strictly Scenario-Blind Audit (M6 Note)** | Zero leaked keys/tokens verified fail-closed by `assert_blind_packet_leak_free`; `0` autonomous bans | **PASS** |
| **Markdown-to-CSV Reconciliation (M3–M7)** | Automated pytest assertions reconcile M3, M4, M5, M6, M7 docs & draft final report to CSVs | **PASS** |
| **Executed Demo Notebook & Draft Report PDF** | `notebooks/01_end_to_end_demo.ipynb` (0 errors) & `report/final_report_draft.pdf` (6 pages, visually inspected) | **PASS** |
| **Complete Artifact SHA-256 Manifest** | `results/m7_release_manifest.json` regenerated after all final edits | **PASS** |

---

## 4. Explicit Scope & Governance Boundaries (Output Quality vs. Supervisory Mechanism vs. Human Competence)

1. **Output Quality:** Evaluated across 24 synthetic disjoint drops (`S1`–`S7`), openly reporting both strong regimes (`S1` F1 `0.9453`, `S6` F1 `0.9611`) and honest static-model failure boundaries (`S5` zero-day residential-proxy recall `0.0589–0.1089`, `S7` slow-drip recall `0.0042` with economic win-rate collapse to `0.0850`).
2. **Supervisory Mechanisms:** Enforced deterministically in code — 3-tier RAI routing, zero autonomous permanent bans, strict fail-closed scenario/label blinding on 24 review cases, and SHA-256 telemetry audit logging.
3. **Human Competence Boundary:** Because this is a solo student project, the 24-case blind review validates the **blinding and audit workflow** under single-telemetry ambiguity (`8/12` humans protected, `4/12` reversible step-up FPs, `6/12` bots caught/escalated, `4/12` stealth bots deferred); it is **not** a multi-rater external SOC human-factors trial.

---

## 5. Sign-Off & Path to M8 (Final Submission — Due 2027-01-31)

- **Code Freeze Candidate Sign-Off:** Ready for M7 instructor review.
- **Planned M8 Additions (No Core Algorithm Changes Unless Requested by Instructor):**
  1. Incorporate any M7 instructor feedback into `report/final_report.pdf` (promoting draft to final).
  2. Add concise defense presentation slide deck (`report/presentation.pptx` / `.pdf`).
  3. Refresh `results/m7_reproducibility_check.json` and `results/m7_release_manifest.json` on the final M8 commit before defense.
