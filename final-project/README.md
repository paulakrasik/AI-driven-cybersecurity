# Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues

**HIT — AI-Driven Cybersecurity | Final Project (Type 2: Integrated Project)**
- **Author:** Paula Krasikov (Group 7 — Solo Project)
- **Instructor:** Dr. Andrei Kojukhov
- **Current Milestone Status:** M1 Approved (96 formative) · **M2 & M3 Submitted (2026-12-20)**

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
| **M4 — AI Integration** | Autoencoder + Adaptive Evasive Bot & Arms Race | Planned (2027-01-03) |
| **M5–M8** | Multi-round Arms Race, SHAP (incl. FP/FN), Demo Notebook, Final Report | Planned (Jan 2027) |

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

### Run the Reproducible M3 Baseline Pipeline

```bash
.venv/Scripts/python.exe -m src.run_baseline
```

This single command:
- Generates and freezes the seed-42 scenario-disjoint splits in `data/` (`train.csv`, `calibration.csv`, `test_in_dist.csv`, `test_ood_drop.csv`, `generation_config.json`, `data_manifest.json`).
- Trains Rule Baseline, Isolation Forest (humans-only), and Random Forest strictly on `train.csv`.
- Calibrates thresholds strictly on `calibration.csv` for matched **2%** and **5%** human FPR budgets.
- Evaluates on In-Distribution Test, Unseen OOD Test, and a **5-seed stability suite** (`42, 101, 202, 303, 404`).
- Saves metrics, sample predictions, the Meta-AI analyst review queue (including FP & FN cases), and diagnostic plots to `results/`.

### Run Automated Tests (`pytest`)

```bash
.venv/Scripts/pytest.exe -v
```

Current verified result: **13 passed in 7.69s** (reproducibility, zero cross-split scenario/entity leakage, NaN/schema validation, calibration budget enforcement, no autonomous bans, missed-event review sampling).

---

## 5. Summary of Verified M3 Baseline Results (Seed 42, 5% Calibrated Human FPR Budget)

| Split | Model | Precision | Recall (All Bots) | Recall (Evasive) | F1 | Realized Human FPR | FPR (Anxious Human) | FPR (Shared NAT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.9150 | 0.8381 | 0.6030 | 0.8749 | 0.0342 | 0.1765 | 0.0303 |
| `test_in_dist` | Isolation Forest | 0.8493 | 0.7971 | 0.5025 | 0.8224 | 0.0621 | 0.1123 | 0.2364 |
| `test_in_dist` | Random Forest | 0.8667 | 0.9857 | 0.9648 | 0.9223 | 0.0665 | 0.1818 | 0.2303 |
| `test_ood_drop` | Rule Baseline | 0.5994 | 0.3895 | 0.1488 | 0.4722 | 0.1304 | 0.3750 | 0.0424 |
| `test_ood_drop` | Isolation Forest | 0.6398 | 0.3858 | 0.1436 | 0.4813 | 0.1088 | 0.1860 | 0.2203 |
| `test_ood_drop` | Random Forest | 0.7949 | 0.8202 | 0.7493 | 0.8074 | 0.1060 | 0.1948 | 0.1949 |

See [`docs/M3_Working_Baseline.md`](docs/M3_Working_Baseline.md) for the full 2%-budget table, 5-seed Mean ± Std results, figures, and Meta-AI case analyses (borderline, False Positive, and False Negative walkthroughs).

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
│   └── M3_Working_Baseline.md
├── src/
│   ├── config.py              # Feature schema, spoofability map, split specs, seeds
│   ├── data_generator.py      # Reproducible synthetic launch-queue generator + leakage guard
│   ├── features.py            # Leakage-safe train-only scaler and schema validation
│   ├── models.py              # Rule Baseline, Isolation Forest, Random Forest, FPR calibration
│   ├── governance.py          # RAI 3-tier router, ATT&CK/ATLAS/OAT mapping, Meta-AI review queue
│   └── run_baseline.py        # End-to-end M3 pipeline + multi-seed benchmark + figure generator
├── tests/
│   ├── test_data_generator.py
│   ├── test_pipeline.py
│   └── test_governance.py
├── data/                      # Frozen seed-42 CSVs, generation_config.json, data_manifest.json
├── results/                   # Metrics JSON/CSV, sample_predictions.csv, sample_review_queue.json, figures/
├── notebooks/                 # Reserved for M4-M8 exploration & live demo notebook
└── report/                    # Reserved for M7-M8 final report & presentation
```
