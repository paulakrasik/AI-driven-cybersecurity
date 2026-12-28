# Release Record — `v1.0.0-rc1` (M7 Code Freeze) & `v1.0.0` (M8 Final Submission)

- **Project:** Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues
- **Author:** Paula Krasikov (Group 7 — Solo Project, Type 2 Integrated Project, 100% Authorship)
- **Instructor:** Dr. Andrei Kojukhov (HIT — AI-Driven Cybersecurity)
- **Release Status:** **`v1.0.0` Final Submission Ready (M7 RC1 + M8 Final Package Complete)** — verified on Windows (`Python 3.12.16`) and Ubuntu Linux GitHub Actions CI ([Run `#52279187042`](https://github.com/paulakrasik/AI-driven-cybersecurity/actions/runs/52279187042)).
- **Safety & Scope Boundary:** 100% isolated local synthetic simulation (`drop_01`–`drop_24`); zero live storefront interaction, zero real customer data, zero autonomous permanent account bans.

---

## 1. Frozen Component Inventory

| Layer | Frozen Modules / Artifacts | Role |
|---|---|---|
| **Data & Split Integrity** | `src/config.py`, `src/data_generator.py`, `data/*.csv`, `data/*_manifest.json` | 24 disjoint launch drops (`seed=42`, `2027`, `2028`), zero drop/IP/session overlap. |
| **Feature & Model Core** | `src/features.py`, `src/models.py`, `src/calibration.py` | Train-only scaling; Rule Baseline, Isolation Forest, Autoencoder (human-only), Random Forest; strict-bound, Split-Conformal UCB, Subgroup-Aware, and Hybrid RF+AE calibration. |
| **Adversarial & XAI** | `src/adversarial.py`, `src/xai.py`, `src/governance.py` | Isolated 3-round evasive-bot arms race; exact TreeSHAP & AE MSE decomposition; 3-tier RAI routing (`ALLOW` / `HUMAN_REVIEW` / `RECOMMEND_CHALLENGE`); evidence-gated ATT&CK / ATLAS / OWASP OAT mapping. |
| **Evaluation & RC1 Verification** | `src/evaluation.py`, `src/release_candidate.py`, `src/build_report_pdf.py`, `src/build_presentation_pdf.py` | 7-scenario normal/abnormal stress suite (11,200 test sessions), 95% bootstrap CIs, CPU latency benchmark, explicit policy trade-off matrix, 24-case strictly scenario-blind oversight audit + 8-case manual walkthrough, clean data & 4-model retraining replay check, 6-page PDF report builder & 8-slide presentation builder. |
| **Executable Pipelines** | `src/run_baseline.py`, `src/run_m4_ai_integration.py`, `src/run_m5_end_to_end.py`, `src/run_m6_evaluation.py`, `src/run_m7_release_candidate.py` | Fully reproducible end-to-end milestone entrypoints. |
| **Demo, Report & Draft Slides** | `notebooks/01_end_to_end_demo.ipynb`, `report/final_report_draft.md`, `report/final_report_draft.pdf`, `report/presentation_draft.pdf` | Offline executed M3–M7 interactive walkthrough (20 cells), 6-page draft final report & 8-slide 16:9 draft defense presentation. |
| **Verification, CI & Audit** | `tests/test_*.py`, `../.github/workflows/final-project-ci.yml`, `results/m7_reproducibility_check.json`, `results/m7_reproduction_log.txt`, `results/m7_release_manifest.json` | Automated `pytest` verification gates, Ubuntu Linux second-platform CI, fresh reproduction log & SHA-256 integrity manifest across all frozen artifacts. |

---

## 2. Exact Pinned Environment & Cross-Platform Reproduction (Windows + Linux/macOS)

Pinned Python runtime: **Python `3.12.16`** (all direct packages pinned with exact `==` in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml); complete transitive freeze in [`requirements-lock.txt`](requirements-lock.txt)).

### 2.1 Windows (Primary Development Host)

```powershell
# 1. Create clean virtual environment from pinned dependencies
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Reproduce M3 -> M7 pipelines and rebuild draft final report & slides PDFs
.venv\Scripts\python.exe -m src.run_baseline
.venv\Scripts\python.exe -m src.run_m4_ai_integration
.venv\Scripts\python.exe -m src.run_m5_end_to_end
.venv\Scripts\python.exe -m src.run_m6_evaluation
.venv\Scripts\python.exe -m src.run_m7_release_candidate
.venv\Scripts\python.exe -m src.build_report_pdf
.venv\Scripts\python.exe -m src.build_presentation_pdf

# 3. Execute full automated verification suite
.venv\Scripts\pytest.exe -v
```

### 2.2 Linux / macOS (Second-Platform Verification & GitHub Actions CI)

Automated continuously via [`.github/workflows/final-project-ci.yml`](../.github/workflows/final-project-ci.yml) on `ubuntu-latest` (Python `3.12`):

```bash
cd final-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "from src.release_candidate import run_clean_reproducibility_check; r = run_clean_reproducibility_check(); assert r['all_pinned_dependencies_match'] and r['all_clean_data_replays_match'] and r['all_model_retraining_replays_match']; print('PASS')"
pytest -v
```

*(Note: `run_clean_reproducibility_check` verifies LF-normalized equality across OSes and automatically confirms manifest hashes after restoring CRLF line endings on Linux/macOS Git checkouts.)*

---

## 3. Release Candidate Verification Gates (`v1.0.0-rc1`)

| Release Gate | Verification Evidence | Status |
|---|---|---|
| **Pinned Dependencies (12/12)** | `results/m7_reproducibility_check.json` (`all_pinned_dependencies_match: true`) | **PASS** |
| **Clean Deterministic Data Replay (6/6 splits)** | `train`, `calibration`, `test_in_dist`, `test_ood_drop`, `test_holdout_id`, `test_holdout_ood` DataFrame & LF-SHA-256 identical | **PASS** |
| **Independent 4-Model Retraining Replay** | All 4 models retrained from scratch on regenerated `train`/`calibration` reproduce `m5_independent_holdout_metrics.csv` (`max_abs_delta = 0.000000`) | **PASS** |
| **Second-Platform Linux CI Workflow** | `.github/workflows/final-project-ci.yml` (`ubuntu-latest`, Python 3.12, pinned deps, clean replay + `pytest`) | **PASS** |
| **24-Drop Zero-Leakage Isolation** | `test_m6_zero_leakage_across_all_24_launch_drops` (`drop_01`–`drop_24`) | **PASS** |
| **Strict Calibration Bound (`<=2%`, `<=5%`)** | `16/826 = 0.0194`, `41/826 = 0.0496` across all 4 detectors | **PASS** |
| **Explicit Policy Recall Trade-Off (M5 Note)** | `results/m7_policy_tradeoff_matrix.csv` + `m7_policy_recall_fpr_tradeoff.png` | **PASS** |
| **24-Case Strictly Scenario-Blind Audit + 8-Case Manual Walkthrough (M6 Note)** | Zero leaked keys/tokens verified fail-closed by `assert_blind_packet_leak_free`; separate `m7_human_manual_review_record.json`; `0` autonomous bans | **PASS** |
| **Markdown-to-CSV Reconciliation (M3–M7)** | Automated pytest assertions reconcile M3, M4, M5, M6, M7 docs & draft final report to CSVs | **PASS** |
| **Executed Demo Notebook, Draft Report & Slides PDFs** | `notebooks/01_end_to_end_demo.ipynb` (20 cells, 0 errors), `report/final_report_draft.pdf` (6 pages) & `report/presentation_draft.pdf` (8 slides, visually inspected) | **PASS** |
| **Fresh Reproduction Log & Artifact SHA-256 Manifest** | `results/m7_reproduction_log.txt` & `results/m7_release_manifest.json` regenerated on final RC1 tree | **PASS** |

---

## 4. Explicit Scope & Governance Boundaries (Output Quality vs. Supervisory Mechanism vs. Human Competence)

1. **Output Quality:** Evaluated across 24 synthetic disjoint drops (`S1`–`S7`), openly reporting both strong regimes (`S1` F1 `0.9453`, `S6` F1 `0.9611`) and honest static-model failure boundaries (`S5` zero-day residential-proxy recall `0.0589–0.1089`, `S7` slow-drip recall `0.0042` with economic win-rate collapse to `0.0850`).
2. **Supervisory Mechanisms:** Enforced deterministically in code — 3-tier RAI routing, zero autonomous permanent bans, strict fail-closed scenario/label blinding on 24 review cases, and SHA-256 telemetry audit logging.
3. **Deterministic Protocol vs. Solo-Author Manual Review (Human Competence Boundary):** We explicitly separate the 24-case **deterministic telemetry-only blind protocol** (`results/m7_blind_decisions_log.jsonl`: `8/12` humans protected, `4/12` reversible step-up FPs, `6/12` bots caught/escalated, `4/12` stealth bots deferred) from our transparent 8-case **Solo-Author Manual Walkthrough** (`results/m7_human_manual_review_record.json`: `4/8` agreement with the deterministic protocol; prevented 2 rush-human FPs and caught 1 `tau_low`-cliff stealth bot while honestly deferring 1 slow-checkout stealth bot). Both validate the **blinding and audit workflow** under single-telemetry ambiguity; neither is claimed to be an independent multi-rater external SOC human-factors trial.

---

## 5. Final Sign-Off — Milestone 8 (`v1.0.0` Final Submission Complete)

- **M7 Code Freeze (`v1.0.0-rc1`) & M8 Final Release (`v1.0.0`) Complete:** All eight roadmap milestones (`M1`–`M8`) are delivered and verified:
  - Final Technical Report: [`report/final_report.pdf`](report/final_report.pdf) & [`report/final_report.md`](report/final_report.md)
  - Final 8-Slide Defense Presentation: [`report/presentation.pdf`](report/presentation.pdf)
  - Standalone Offline Interactive Demo: [`report/demo_walkthrough.html`](report/demo_walkthrough.html) + [`notebooks/01_end_to_end_demo.ipynb`](notebooks/01_end_to_end_demo.ipynb)
  - Official M8 Submission & Oral Defense Guide: [`docs/M8_Final_Submission.md`](docs/M8_Final_Submission.md)
  - Fresh Final Reproduction Log & SHA-256 Manifest: [`results/m8_final_reproduction_log.txt`](results/m8_final_reproduction_log.txt) & [`results/m8_final_manifest.json`](results/m8_final_manifest.json)
  - Cross-Platform Linux CI Verified Green: [`.github/workflows/final-project-ci.yml`](../.github/workflows/final-project-ci.yml) ([Run `#52279187042`](https://github.com/paulakrasik/AI-driven-cybersecurity/actions/runs/52279187042))
- **Solo Authorship Statement:** Paula Krasikov (Group 7, Solo) authored and verified 100% of all code, experiments, oversight records, reports, and presentation materials.
