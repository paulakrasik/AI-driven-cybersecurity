# Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues

**HIT — AI-Driven Cybersecurity | Final Project (Type 2: Integrated Project)**
- **Author:** Paula Krasikov (Group 7 — Solo Project)
- **Instructor:** Dr. Andrei Kojukhov
- **Current Milestone Status:** M1–M6 Approved (M5: 97 · M6: 98) · **M7 (`v1.0.0-rc1`) & M8 Final Submission (`v1.0.0`) Complete & Cross-Platform Verified (2026-12-28)**

> **Safety & Ethics Scope:** This project operates **100% locally in an isolated synthetic simulation**. It never connects to live retail websites, uses no real customer data or credentials, and executes no automated real-world account bans.

---

## 1. Problem Statement

Limited-edition product launches (collectibles, concert tickets) attract automated scalping bots that compete against human buyers in virtual waiting rooms. While naive high-speed bots are easy to block with static thresholds, **evasive bots** mimic human delays, jitter, and browsing paths. Conversely, aggressive blocking causes costly **False Positives** against legitimate anxious buyers refreshing rapidly or shoppers sharing campus/mobile NAT IP addresses.

This project builds a reproducible, governed AI detection pipeline that combines:
1. **Behavioral Anomaly & Supervised ML Detection** (Rule Baseline, Isolation Forest, Random Forest, and M4 Autoencoder) compared under **equal human False Positive Rate (FPR) budgets**.
2. **Scenario-Level Disjoint Splits & Unseen OOD Stress Testing** across 24 disjoint launch drops (`drop_01`–`drop_24`) to verify generalization beyond memorized generator rules.
3. **Multi-Round Adversarial ML Arms Race** (M4–M5) measuring easy-vs-hard-to-spoof features under realistic drop-sellout constraints.
4. **Explainability (XAI / TreeSHAP + AE MSE)** across both correct predictions and misclassifications (FP & FN).
5. **Evidence-Based MITRE ATLAS / ATT&CK Mapping & Gap Analysis** (explicitly proving where Enterprise ATT&CK does not fit e-commerce scalping, contrasted with OWASP Automated Threats v1.2).
6. **RAI Governance & Meta-AI Strictly Scenario-Blind Human Oversight** (*Decision Sovereignty*): 3-tier routing (`ALLOW`, `HUMAN_REVIEW`, `RECOMMEND_CHALLENGE`) with zero autonomous permanent bans and a 24-case leak-free blind oversight audit.

---

## 2. Architecture

![System Architecture](results/figures/architecture_diagram.png)

For full architectural diagrams, threat model (STRIDE, MITRE ATLAS, ATT&CK gap analysis), data schema, and quantitative targets, see [`docs/M2_Architecture_and_Data.md`](docs/M2_Architecture_and_Data.md) and [`report/final_report_draft.pdf`](report/final_report_draft.pdf).

---

## 3. Milestone Deliverables

| Milestone | Document / Artifact | Status |
|---|---|---|
| **M1 — Scope & Kickoff** | [`docs/M1_Scope_and_Kickoff.md`](docs/M1_Scope_and_Kickoff.md) | Approved (96) |
| **M2 — Architecture & Data** | [`docs/M2_Architecture_and_Data.md`](docs/M2_Architecture_and_Data.md) | Approved (97) |
| **M3 — Working Baseline** | [`docs/M3_Working_Baseline.md`](docs/M3_Working_Baseline.md) | Approved (95) |
| **M4 — AI Integration** | [`docs/M4_AI_Integration.md`](docs/M4_AI_Integration.md) (Autoencoder + 3-Round Arms Race) | Approved (95) |
| **M5 — End-to-End Integration** | [`docs/M5_End_to_End_Integration.md`](docs/M5_End_to_End_Integration.md) (Independent Holdout, OOD Calibration, TreeSHAP + FP/FN Oversight, Demo Notebook) | Approved (97) |
| **M6 — Testing & Evaluation** | [`docs/M6_Testing_and_Evaluation.md`](docs/M6_Testing_and_Evaluation.md) (7-Scenario Stress Suite, Strict Calibration Bound, Verified Taxonomy Audit, Measured CPU Benchmark) | Approved (98) |
| **M7 — Release Candidate (`v1.0.0-rc1`)** | [`docs/M7_Release_Candidate.md`](docs/M7_Release_Candidate.md) · [`RELEASE.md`](RELEASE.md) · [`report/final_report_draft.pdf`](report/final_report_draft.pdf) · [`report/presentation_draft.pdf`](report/presentation_draft.pdf) (Code Freeze, Explicit Recall Trade-Off Matrix, 24-Case Strictly Scenario-Blind Audit + 8-Case Solo-Author Manual Walkthrough, Clean Data & 4-Model Retraining Replay, Ubuntu Linux CI, Draft Report & Slides) | **Complete (Ready for Review)** |
| **M8 — Final Submission (`v1.0.0`)** | [`docs/M8_Final_Submission.md`](docs/M8_Final_Submission.md) · [`report/final_report.pdf`](report/final_report.pdf) · [`report/presentation.pdf`](report/presentation.pdf) · [`report/demo_walkthrough.html`](report/demo_walkthrough.html) · [`results/m8_final_reproduction_log.txt`](results/m8_final_reproduction_log.txt) (Final Report, 8-Slide Defense Deck, Standalone Offline HTML Demo, Verified Green Linux CI Run `#52279187042` & Solo Authorship Declaration) | **Complete (Ready for Defense)** |

---

## 4. Quickstart (Setup, Run & Test)

Run all commands from inside `final-project/`:

```bash
# Windows (PowerShell / Git Bash) — Option A: uv (recommended)
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Windows — Option B: standard python venv + pip
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt

# Linux / macOS (Second-Platform Verification — also automated in .github/workflows/final-project-ci.yml)
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -v
```

### Run the Reproducible M3–M7 Pipelines, Draft Report & Presentation Builders

```bash
# M3: Frozen dataset, 3 baseline models, 5-seed check, Meta-AI review queue & plots
.venv/Scripts/python.exe -m src.run_baseline

# M4: Neural Autoencoder 4-model comparison + 3-round isolated adversarial arms race
.venv/Scripts/python.exe -m src.run_m4_ai_integration

# M5: Independent holdout (seed=2027), OOD calibration, TreeSHAP + FP/FN casebook & error checks
.venv/Scripts/python.exe -m src.run_m5_end_to_end

# M6: 7-scenario normal/abnormal stress suite (24 disjoint drops), strict calibration audit,
#     verified framework coverage, measured CPU latency benchmark & oversight audit
.venv/Scripts/python.exe -m src.run_m6_evaluation

# M7: Explicit recall trade-off matrix, 24-case strictly scenario-blind audit, 8-case manual
#     walkthrough, clean data + 4-model retraining replay check & SHA-256 manifest
.venv/Scripts/python.exe -m src.run_m7_release_candidate

# Build 6-page Draft Final Report PDF & 8-slide Draft Defense Presentation PDF directly from CSV/JSON
.venv/Scripts/python.exe -m src.build_report_pdf
.venv/Scripts/python.exe -m src.build_presentation_pdf

# Optional: Re-execute the unified M3-M7 end-to-end Jupyter demo notebook
.venv/Scripts/jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/01_end_to_end_demo.ipynb
```

All direct dependencies are strictly pinned with exact `==` versions in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml), with a full transitive lockfile in [`requirements-lock.txt`](requirements-lock.txt) and automated Ubuntu Linux CI verification in [`../.github/workflows/final-project-ci.yml`](../.github/workflows/final-project-ci.yml).

### Run Automated Tests (`pytest`)

```bash
.venv/Scripts/pytest.exe -v
```

Current verified suite: **45 passed** (reproducibility, zero cross-split leakage across all 24 drops `drop_01`–`drop_24`, clean temporary-directory deterministic data replay + independent 4-model retraining replay to `0.0000` delta, bounded Train–Test overfitting gap across all 4 models, Autoencoder human-only training & determinism, strict calibration bound `<= 2.0%` / `<= 5.0%`, explicit M7 recall vs. FPR policy trade-off checks, exact TreeSHAP additivity & AE MSE decomposition, zero autonomous bans, 24-case fail-closed scenario/label-blind regex & schema isolation, explicit solo-author manual walkthrough boundary record, framework coverage guard, measured CPU latency sanity, 5 error-handling probes, exact dependency pinning, valid M7 Draft & M8 Final Report/Presentation PDFs, standalone offline HTML demo, verified green Ubuntu Linux CI workflow, fresh M7 & M8 reproduction logs, and automated report-to-CSV reconciliation across M3–M8).

---

## 5. Summary of Verified Results

### 5.1 M3–M4 Development Splits (Seed 42, 5% Calibrated Human FPR Budget)

| Split | Model | Precision | Recall (All Bots) | Recall (Evasive) | F1 | Realized Human FPR | FPR (Anxious Human) | FPR (Shared NAT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.9150 | 0.8381 | 0.6030 | 0.8749 | 0.0342 | 0.1765 | 0.0303 |
| `test_in_dist` | Isolation Forest | 0.8493 | 0.7971 | 0.5025 | 0.8224 | 0.0621 | 0.1123 | 0.2364 |
| `test_in_dist` | Autoencoder (M4) | 0.8642 | 0.6127 | 0.2613 | 0.7170 | 0.0423 | 0.0481 | 0.1515 |
| `test_in_dist` | Random Forest | 0.8835 | 0.9795 | 0.9497 | 0.9291 | 0.0567 | 0.1658 | 0.1879 |
| `test_ood_drop` | Rule Baseline | 0.5994 | 0.3895 | 0.1488 | 0.4722 | 0.1304 | 0.3750 | 0.0424 |
| `test_ood_drop` | Isolation Forest | 0.6398 | 0.3858 | 0.1436 | 0.4813 | 0.1088 | 0.1860 | 0.2203 |
| `test_ood_drop` | Autoencoder (M4) | 0.7712 | 0.3914 | 0.1828 | 0.5193 | **0.0582** | **0.0610** | 0.1271 |
| `test_ood_drop` | Random Forest | 0.7974 | 0.7959 | 0.7154 | 0.7966 | 0.1013 | 0.1890 | 0.1822 |

### 5.2 Independent Post-Tuning Holdout & M7 Explicit Policy Trade-Off (`seed=2027`, `drop_13`–`drop_14`)

| Policy (`S3` OOD Holdout, Fit Strictly on `calibration.csv`) | Threshold ($\tau_{\text{low}} / \tau_{\text{high}}$) | Challenge Human FPR | FPR Reduction | Containment Recall | **Recall Delta** | Cost / 1k (5:1) | Cost / 1k (10:1) |
|---|---|---:|---:|---:|---:|---:|---:|
| `rf_standard_strict_5pct` | `0.4187 / 0.4187` | 0.0958 | 0.00 pp | 0.7899 | 0.00 pp | 392.50 | 717.50 |
| `rf_conformal_ucb` | `0.4917 / 0.4917` | 0.0589 | +3.69 pp | 0.7315 | -5.84 pp | 286.25 | 486.25 |
| `rf_subgroup_aware` | `0.6300 / 0.6300` | 0.0230 | +7.28 pp | 0.5798 | **-21.01 pp** | 213.12 | **291.25** |
| `hybrid_rf_ae_subgroup` (`0.70 RF + 0.30 AE`) | `0.5738 / 0.5738` | 0.0258 | +7.00 pp | 0.5467 | **-24.32 pp** | 233.12 | 320.62 |
| **`two_tier_calibrated_policy` (Rec.)** | **`0.4917 / 0.6300`** | **0.0230** | **+7.28 pp** | **0.7315** | **-5.84 pp** | **209.47** | 318.06 |

See [`RELEASE.md`](RELEASE.md), [`docs/M7_Release_Candidate.md`](docs/M7_Release_Candidate.md), [`report/final_report_draft.pdf`](report/final_report_draft.pdf), and [`notebooks/01_end_to_end_demo.ipynb`](notebooks/01_end_to_end_demo.ipynb) for full details.

---

## 6. Repository Layout

```text
final-project/
├── README.md
├── RELEASE.md                   # M7 Release Candidate (v1.0.0-rc1) code-freeze record
├── pyproject.toml               # Exact pinned direct dependencies (Python 3.12.16)
├── requirements.txt             # Exact pinned direct dependencies
├── requirements-lock.txt        # Full transitive dependency freeze
├── docs/
│   ├── M1_Scope_and_Kickoff.md
│   ├── M2_Architecture_and_Data.md
│   ├── M3_Working_Baseline.md
│   ├── M4_AI_Integration.md
│   ├── M5_End_to_End_Integration.md
│   ├── M6_Testing_and_Evaluation.md
│   ├── M7_Release_Candidate.md
│   └── M8_Final_Submission.md
├── src/
│   ├── config.py                # Feature schema, spoofability map, base + holdout split specs
│   ├── data_generator.py        # Reproducible synthetic launch-queue generator + leakage guard
│   ├── features.py              # Leakage-safe train-only scaler and schema validation
│   ├── models.py                # Rule Baseline, Isolation Forest, Autoencoder, Random Forest
│   ├── calibration.py           # Strict bound, Split-Conformal UCB, Subgroup-Aware, Hybrid & Platt/Isotonic
│   ├── xai.py                   # Exact TreeSHAP, AE MSE decomposition & TP/TN/FP/FN casebook (M5)
│   ├── evaluation.py            # 7-scenario stress suite, bootstrap CIs, framework audit, latency (M6)
│   ├── release_candidate.py     # Explicit policy trade-off, 24-case scenario-blind audit & clean replay (M7)
│   ├── governance.py            # RAI 3-tier router, ATT&CK/ATLAS/OAT mapping, Meta-AI audit log
│   ├── adversarial.py           # Isolated adaptive evasive bot & 3-round arms-race simulator (M4)
│   ├── build_report_pdf.py      # Reproducible 6-page Draft Final Report PDF builder (M7)
│   ├── build_presentation_pdf.py # Reproducible 8-slide Draft Defense Presentation PDF builder (M7)
│   ├── run_baseline.py          # End-to-end M3 baseline pipeline
│   ├── run_m4_ai_integration.py # End-to-end M4 Autoencoder & arms-race pipeline
│   ├── run_m5_end_to_end.py     # End-to-end M5 independent holdout, calibration, SHAP & error checks
│   ├── run_m6_evaluation.py     # End-to-end M6 testing, stress evaluation & CPU latency benchmark
│   └── run_m7_release_candidate.py # End-to-end M7 RC1 trade-off, 24-case blind audit & clean replay
├── tests/
│   ├── test_data_generator.py
│   ├── test_pipeline.py
│   ├── test_governance.py
│   ├── test_m4_ai_integration.py
│   ├── test_m5_end_to_end.py    # Holdout, calibration, SHAP, oversight, pins & M3-M5 CSV reconciliation
│   ├── test_m6_evaluation.py    # 24-drop isolation, strict bound, taxonomy, latency & M6 reconciliation
│   ├── test_m7_release_candidate.py # 24-case leak-free blind guard, policy deltas, clean replay & M7 reconciliation
│   └── test_m8_final_submission.py  # Final report/slides PDFs, offline HTML demo, M8 manifest & reconciliation
├── data/                        # Frozen seed-42 & independent seed-2027 CSVs + SHA-256 manifests
├── results/                     # Verified M3-M7 CSVs, blind packets/keys/logs, RC1 manifest & figures/
├── notebooks/
│   ├── README.md
│   └── 01_end_to_end_demo.ipynb # Executed unified end-to-end demonstration notebook
└── report/
    ├── README.md
    ├── final_report_draft.md    # Draft final report (Markdown, M7 RC1)
    ├── final_report_draft.pdf   # Rendered 6-page Draft Final Report PDF (M7 RC1)
    ├── presentation_draft.pdf   # Rendered 8-slide Draft Defense Presentation PDF (M7 RC1)
    ├── final_report.md          # Final Technical Report (Markdown, M8 v1.0.0)
    ├── final_report.pdf         # Rendered 6-page Final Technical Report PDF (M8 v1.0.0)
    ├── presentation.pdf         # Rendered 8-slide Final Defense Presentation PDF (M8 v1.0.0)
    └── demo_walkthrough.html    # Standalone offline interactive HTML demo (M8 v1.0.0)
```
