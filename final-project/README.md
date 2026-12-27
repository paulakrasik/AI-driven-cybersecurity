# Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues

**HIT — AI-Driven Cybersecurity | Final Project (Type 2: Integrated Project)**
- **Author:** Paula Krasikov (Group 7 — Solo Project)
- **Instructor:** Dr. Andrei Kojukhov
- **Current Milestone Status:** M1–M4 Approved · M5 Submitted (2026-12-21) · **M6 Submitted (2026-12-27)**

> **Safety & Ethics Scope:** This project operates **100% locally in an isolated synthetic simulation**. It never connects to live retail websites, uses no real customer data or credentials, and executes no automated real-world account bans.

---

## 1. Problem Statement

Limited-edition product launches (collectibles, concert tickets) attract automated scalping bots that compete against human buyers in virtual waiting rooms. While naive high-speed bots are easy to block with static thresholds, **evasive bots** mimic human delays, jitter, and browsing paths. Conversely, aggressive blocking causes costly **False Positives** against legitimate anxious buyers refreshing rapidly or shoppers sharing campus/mobile NAT IP addresses.

This project builds a reproducible, governed AI detection pipeline that combines:
1. **Behavioral Anomaly & Supervised ML Detection** (Rule Baseline, Isolation Forest, Random Forest, and M4 Autoencoder) compared under **equal human False Positive Rate (FPR) budgets**.
2. **Scenario-Level Disjoint Splits & Unseen OOD Stress Testing** to verify generalization beyond memorized generator rules.
3. **Multi-Round Adversarial ML Arms Race** (M4–M5) measuring easy-vs-hard-to-spoof features under realistic drop-sellout constraints.
4. **Explainability (XAI / SHAP)** across both correct predictions and misclassifications (FP & FN).
5. **Evidence-Based MITRE ATLAS / ATT&CK Mapping & Gap Analysis** (explicitly noting where Enterprise ATT&CK does not fit e-commerce scalping, contrasted with OWASP Automated Threats).
6. **RAI Governance & Meta-AI Human Oversight** (*Decision Sovereignty*): 3-tier routing (`ALLOW`, `HUMAN_REVIEW`, `RECOMMEND_CHALLENGE`) with zero autonomous permanent bans and mandatory human review of borderline and missed-event audit samples.

---

## 2. Architecture

![System Architecture](results/figures/architecture_diagram.png)

For full architectural diagrams, threat model (STRIDE, MITRE ATLAS, ATT&CK gap analysis), data schema, and quantitative targets, see [`docs/M2_Architecture_and_Data.md`](docs/M2_Architecture_and_Data.md).

---

## 3. Milestone Deliverables

| Milestone | Document / Artifact | Status |
|---|---|---|
| **M1 — Scope & Kickoff** | [`docs/M1_Scope_and_Kickoff.md`](docs/M1_Scope_and_Kickoff.md) | Approved |
| **M2 — Architecture & Data** | [`docs/M2_Architecture_and_Data.md`](docs/M2_Architecture_and_Data.md) | Approved |
| **M3 — Working Baseline** | [`docs/M3_Working_Baseline.md`](docs/M3_Working_Baseline.md) | Approved |
| **M4 — AI Integration** | [`docs/M4_AI_Integration.md`](docs/M4_AI_Integration.md) (Autoencoder + 3-Round Arms Race) | Approved |
| **M5 — End-to-End Integration** | [`docs/M5_End_to_End_Integration.md`](docs/M5_End_to_End_Integration.md) (Independent Holdout, OOD Calibration, TreeSHAP + FP/FN Oversight, Live Demo Notebook) | Submitted (2026-12-21) |
| **M6 — Testing & Evaluation** | [`docs/M6_Testing_and_Evaluation.md`](docs/M6_Testing_and_Evaluation.md) (7-Scenario Normal/Abnormal Stress Suite, Strict Calibration Bound, Verified Taxonomy Audit, Measured CPU Benchmark & Blind Human Oversight) | Ready for review |
| **M7–M8** | Release Candidate, Final Report & Live Presentation | Planned (Jan 2027) |

---

## 4. Quickstart (Setup, Run & Test)

Run all commands from inside `final-project/`:

```bash
# Option A — using uv (recommended)
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Option B — using standard python venv + pip
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

### Run the Reproducible M3, M4, M5 & M6 Pipelines

```bash
# M3: Frozen dataset, 3 baseline models, 5-seed check, Meta-AI review queue & plots
.venv/Scripts/python.exe -m src.run_baseline

# M4: Neural Autoencoder 4-model comparison + 3-round isolated adversarial arms race
.venv/Scripts/python.exe -m src.run_m4_ai_integration

# M5: Independent holdout (seed=2027), OOD calibration, TreeSHAP + FP/FN casebook & error checks
.venv/Scripts/python.exe -m src.run_m5_end_to_end

# M6: 7-scenario normal/abnormal stress suite (24 disjoint drops), strict calibration audit,
#     verified framework coverage, measured CPU latency benchmark & blind analyst queue
.venv/Scripts/python.exe -m src.run_m6_evaluation

# Optional: Re-execute the unified end-to-end Jupyter demo notebook
.venv/Scripts/jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/01_end_to_end_demo.ipynb
```

All direct dependencies are strictly pinned with exact `==` versions in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml), with a full transitive lockfile in [`requirements-lock.txt`](requirements-lock.txt).

### Run Automated Tests (`pytest`)

```bash
.venv/Scripts/pytest.exe -v
```

Current verified result: **33 passed** (reproducibility, zero cross-split leakage across all 24 drops `drop_01`–`drop_24`, bounded Train–Test overfitting gap across all 4 models, Autoencoder human-only training & determinism, strict calibration bound enforcement `<= 2.0%` / `<= 5.0%`, OOD calibration FPR & asymmetric-cost reduction, exact TreeSHAP additivity & AE MSE decomposition, zero autonomous bans, strictly label-blind analyst queue isolation, framework coverage guard, measured CPU latency sanity, 5 error-handling probes, exact dependency pinning, and automated report-to-CSV reconciliation across M3–M6).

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

### 5.2 M5 Independent Post-Tuning Holdout & Calibration-Only OOD Mitigation (`seed=2027`, `drop_13`–`drop_14`)

| Holdout Split | Calibration Strategy (Fit on `calibration.csv` Only) | Threshold | Precision | Recall (All) | Recall (Evasive) | F1 | Human FPR | FPR (Anxious) | FPR (Shared NAT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_holdout_ood` | `rf_standard_quantile` (M3–M4 Baseline) | 0.4187 | 0.7961 | 0.7899 | 0.7372 | 0.7930 | 0.0958 | 0.1440 | 0.1984 |
| `test_holdout_ood` | **`rf_split_conformal_ucb`** (Recommended `tau_low`) | 0.4917 | 0.8545 | 0.7315 | 0.6642 | 0.7883 | **0.0589** | 0.0890 | 0.1215 |
| `test_holdout_ood` | **`rf_subgroup_aware`** (Recommended `tau_high`) | 0.6300 | **0.9226** | 0.5798 | 0.4745 | 0.7121 | **0.0230** | **0.0288** | **0.0567** |
| `test_holdout_ood` | `hybrid_rf_ae_subgroup` (`0.70 RF + 0.30 AE`) | 0.5738 | 0.9094 | 0.5467 | 0.4331 | 0.6829 | **0.0258** | 0.0314 | 0.0648 |

See [`docs/M3_Working_Baseline.md`](docs/M3_Working_Baseline.md), [`docs/M4_AI_Integration.md`](docs/M4_AI_Integration.md), [`docs/M5_End_to_End_Integration.md`](docs/M5_End_to_End_Integration.md), [`docs/M6_Testing_and_Evaluation.md`](docs/M6_Testing_and_Evaluation.md), and [`notebooks/01_end_to_end_demo.ipynb`](notebooks/01_end_to_end_demo.ipynb) for full details.

---

## 6. Repository Layout

```text
final-project/
├── README.md
├── pyproject.toml               # Exact pinned direct dependencies (Python 3.12.16)
├── requirements.txt             # Exact pinned direct dependencies
├── requirements-lock.txt        # Full transitive dependency freeze
├── docs/
│   ├── M1_Scope_and_Kickoff.md
│   ├── M2_Architecture_and_Data.md
│   ├── M3_Working_Baseline.md
│   ├── M4_AI_Integration.md
│   ├── M5_End_to_End_Integration.md
│   └── M6_Testing_and_Evaluation.md
├── src/
│   ├── config.py                # Feature schema, spoofability map, base + holdout split specs
│   ├── data_generator.py        # Reproducible synthetic launch-queue generator + leakage guard
│   ├── features.py              # Leakage-safe train-only scaler and schema validation
│   ├── models.py                # Rule Baseline, Isolation Forest, Autoencoder, Random Forest
│   ├── calibration.py           # Strict bound, Split-Conformal UCB, Subgroup-Aware, Hybrid & Platt/Isotonic
│   ├── xai.py                   # Exact TreeSHAP, AE MSE decomposition & TP/TN/FP/FN casebook (M5)
│   ├── evaluation.py            # 7-scenario stress suite, bootstrap CIs, framework audit, latency & blind queue (M6)
│   ├── governance.py            # RAI 3-tier router, ATT&CK/ATLAS/OAT mapping, Meta-AI audit log
│   ├── adversarial.py           # Isolated adaptive evasive bot & 3-round arms-race simulator (M4)
│   ├── run_baseline.py          # End-to-end M3 baseline pipeline
│   ├── run_m4_ai_integration.py # End-to-end M4 Autoencoder & arms-race pipeline
│   ├── run_m5_end_to_end.py     # End-to-end M5 independent holdout, calibration, SHAP & error checks
│   └── run_m6_evaluation.py     # End-to-end M6 testing, stress evaluation, latency & blind oversight
├── tests/
│   ├── test_data_generator.py
│   ├── test_pipeline.py
│   ├── test_governance.py
│   ├── test_m4_ai_integration.py
│   ├── test_m5_end_to_end.py    # Holdout, calibration, SHAP, oversight, pins & M3-M5 CSV reconciliation
│   └── test_m6_evaluation.py    # 24-drop isolation, strict bound, blind queue, taxonomy, latency & M6 reconciliation
├── data/                        # Frozen seed-42 & independent seed-2027 CSVs + SHA-256 manifests
├── results/                     # Verified M3-M6 metrics CSVs, SHAP/blind oversight JSON/JSONL, figures/
├── notebooks/
│   ├── README.md
│   └── 01_end_to_end_demo.ipynb # Executed unified end-to-end demonstration notebook (M5)
└── report/                      # Reserved for M7-M8 final report & presentation
```
