# Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues

**HIT — AI-Driven Cybersecurity | Final Project (Type 2: Integrated Project)**
- **Author:** Paula Krasikov (Group 7 — Solo Project)
- **Instructor:** Dr. Andrei Kojukhov
- **Current Milestone Status:** M1 Approved · **M2, M3 & M4 Submitted (2026-12-20)**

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
| **M2 — Architecture & Data** | [`docs/M2_Architecture_and_Data.md`](docs/M2_Architecture_and_Data.md) | Ready for review |
| **M3 — Working Baseline** | [`docs/M3_Working_Baseline.md`](docs/M3_Working_Baseline.md) | Ready for review |
| **M4 — AI Integration** | [`docs/M4_AI_Integration.md`](docs/M4_AI_Integration.md) (Autoencoder + 3-Round Arms Race) | Ready for review |
| **M5–M8** | SHAP (incl. FP/FN), End-to-End Live Demo Notebook, Final Report | Planned (Jan 2027) |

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

### Run the Reproducible M3 Baseline & M4 AI Integration Pipelines

```bash
# M3: Frozen dataset, 3 baseline models, 5-seed check, Meta-AI review queue & plots
.venv/Scripts/python.exe -m src.run_baseline

# M4: Neural Autoencoder 4-model comparison + 3-round isolated adversarial arms race
.venv/Scripts/python.exe -m src.run_m4_ai_integration
```

### Run Automated Tests (`pytest`)

```bash
.venv/Scripts/pytest.exe -v
```

Current verified result: **18 passed in 22.33s** (reproducibility, zero cross-split scenario/entity leakage, bounded Train–Test overfitting gap across all 4 models, Autoencoder human-only training & determinism, calibration budget enforcement, no autonomous bans, missed-event review sampling, budget-constrained adversarial optimization, and disjoint 3-round arms-race drops).

---

## 5. Summary of Verified M3–M4 Results (Seed 42, 5% Calibrated Human FPR Budget)

| Split | Model | Precision | Recall (All Bots) | Recall (Evasive) | F1 | Realized Human FPR | FPR (Anxious Human) | FPR (Shared NAT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.9150 | 0.8381 | 0.6030 | 0.8749 | 0.0342 | 0.1765 | 0.0303 |
| `test_in_dist` | Isolation Forest | 0.8493 | 0.7971 | 0.5025 | 0.8224 | 0.0621 | 0.1123 | 0.2364 |
| `test_in_dist` | Autoencoder (M4) | 0.8642 | 0.6127 | 0.2613 | 0.7170 | 0.0423 | 0.0374 | 0.1394 |
| `test_in_dist` | Random Forest | 0.8835 | 0.9795 | 0.9497 | 0.9291 | 0.0567 | 0.1658 | 0.1879 |
| `test_ood_drop` | Rule Baseline | 0.5994 | 0.3895 | 0.1488 | 0.4722 | 0.1304 | 0.3750 | 0.0424 |
| `test_ood_drop` | Isolation Forest | 0.6398 | 0.3858 | 0.1436 | 0.4813 | 0.1088 | 0.1860 | 0.2203 |
| `test_ood_drop` | Autoencoder (M4) | 0.7712 | 0.3914 | 0.1828 | 0.5193 | **0.0582** | **0.0494** | 0.1356 |
| `test_ood_drop` | Random Forest | 0.7974 | 0.7959 | 0.7154 | 0.7966 | 0.1013 | 0.1890 | 0.1822 |

See [`docs/M3_Working_Baseline.md`](docs/M3_Working_Baseline.md) for the baseline/Meta-AI walkthroughs and [`docs/M4_AI_Integration.md`](docs/M4_AI_Integration.md) for the 3-round adversarial arms race and empirical feature spoofability analysis.

---

## 6. Repository Layout

```text
final-project/
├── README.md
├── pyproject.toml
├── requirements.txt
├── docs/
│   ├── M1_Scope_and_Kickoff.md
│   ├── M2_Architecture_and_Data.md
│   ├── M3_Working_Baseline.md
│   └── M4_AI_Integration.md
├── src/
│   ├── config.py              # Feature schema, spoofability map, split specs, seeds
│   ├── data_generator.py      # Reproducible synthetic launch-queue generator + leakage guard
│   ├── features.py            # Leakage-safe train-only scaler and schema validation
│   ├── models.py              # Rule Baseline, Isolation Forest, Autoencoder, Random Forest
│   ├── governance.py          # RAI 3-tier router, ATT&CK/ATLAS/OAT mapping, Meta-AI review queue
│   ├── adversarial.py         # Isolated adaptive evasive bot & 3-round arms-race simulator (M4)
│   ├── run_baseline.py        # End-to-end M3 baseline pipeline
│   └── run_m4_ai_integration.py # End-to-end M4 Autoencoder & arms-race pipeline
├── tests/
│   ├── test_data_generator.py
│   ├── test_pipeline.py
│   ├── test_governance.py
│   └── test_m4_ai_integration.py
├── data/                      # Frozen seed-42 CSVs, generation_config.json, data_manifest.json
├── results/                   # Metrics JSON/CSV, sample_predictions.csv, sample_review_queue.json, figures/
├── notebooks/                 # Reserved for M4-M8 exploration & live demo notebook
└── report/                    # Reserved for M7-M8 final report & presentation
```
