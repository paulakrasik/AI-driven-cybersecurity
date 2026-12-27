# Milestone 1 (M1) — Scope & Kickoff

- **Course:** AI-Driven Cybersecurity (Holon Institute of Technology — HIT)
- **Instructor:** Dr. Andrei Kojukhov
- **Student / Group:** Paula Krasikov (Group 7 — Solo Project)
- **Project Category:** Type 2 — Integrated Project
- **Milestone Status:** Approved by instructor on 7 Dec 2026
- **Repository Path:** `https://github.com/paulakrasik/AI-driven-cybersecurity/tree/main/final-project`

---

## 1. Project Title & Problem Statement

**Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues**

During high-demand limited-edition product launches (such as collectible figures or concert tickets), virtual waiting rooms receive simultaneous traffic from legitimate human shoppers and automated scalping bots. Simple rule-based filters fail against adaptive bots that randomize inter-request delays and imitate browsing sequences, while overly aggressive blocking harms legitimate buyers (false positives).

This project designs, implements, and evaluates a completely local, isolated, synthetic ML/XAI/Meta-AI pipeline that:
1. Detects automated bots in simulated launch queues using behavioral telemetry.
2. Evaluates detector resilience across a multi-round adversarial arms race against an adaptive evasive bot.
3. Explains model outputs (including misclassifications) using SHAP.
4. Maps observed behaviors to MITRE ATT&CK / MITRE ATLAS where genuinely supported by evidence, while explicitly analyzing where ATT&CK does not fit e-commerce scalping.
5. Preserves human decision sovereignty via Responsible AI (RAI) risk bands and Meta-AI review protocols for borderline cases.

---

## 2. Use Case

In a simulated virtual queue during a product launch, each user session produces behavioral and network telemetry (request rate, inter-request delay mean/variance, page sequence order and entropy, accounts per IP, failed login attempts, session duration, checkout speed, etc.).
- Sessions are scored by multiple ML models calibrated under matched false-positive budgets.
- Rather than automatically banning borderline users, suspicious or uncertain sessions are routed with evidence and explanations to a human analyst who selects one of five governed decisions (`approve`, `reject`, `escalate`, `request_more_evidence`, `defer`).
- Across at least three adversarial rounds, an adaptive bot tunes spoofable parameters (delays, jitter, page sequence) to reduce its assigned risk score while remaining fast enough to compete for limited inventory; the detector is retrained/hardened each round to study which features are easy vs. costly to spoof.

---

## 3. Core Success Criteria (Aligned with Instructor Feedback)

| # | Criterion | Target Milestone |
|---|---|---|
| 1 | Reproducible, strictly isolated synthetic data generator (`seed`-controlled) with three populations: Humans (including bot-like human edge cases), Simple Bots, and Evasive Bots | M2–M3 |
| 2 | Strict Train / Calibration / Test separation at the scenario (`drop_id`) level plus unseen Out-of-Distribution (OOD) test scenarios to prevent memorizing generator rules | M2–M3 |
| 3 | Baseline comparison: Rule-based baseline, **Isolation Forest** (unsupervised), and **Random Forest** (supervised) evaluated by Precision, Recall, F1, PR-AUC, and **False Positive Rate (FPR) on humans** under equal FP budgets | M3 |
| 4 | Addition of **Autoencoder** (unsupervised deep learning) for three-way model comparison | M4 |
| 5 | Pre-specified **Adversarial Arms Race** (≥ 3 rounds) in an isolated local simulator, with round-by-round performance plots and easy-vs-hard-to-spoof feature analysis | M4–M5 |
| 6 | **SHAP explanations** for true detections *and* misclassified cases (False Positives and False Negatives), plus evidence-based **MITRE ATT&CK / ATLAS** mapping and explicit ATT&CK limitation analysis | M5–M6 |
| 7 | **Meta-AI & RAI Human Oversight** documentation: verification, challenge, uncertainty awareness, FP cost analysis, and justified human decisions on borderline and missed cases | M3, M6 |
| 8 | Final written report, short presentation, and reproducible live demonstration (Jupyter Notebook) | M7–M8 |

### Scope Boundaries & Deferred Optional Items
Per instructor guidance (7 Dec 2026):
- **Strictly local synthetic simulation only:** Zero interaction with live retail websites or external services.
- **Deferred optional extensions:** An LLM analyst-summary agent and a queue rate-limiting simulator are explicitly deferred and will only be considered *after* all core objectives are completed and validated.

---

## 4. Planned Repository Structure

```text
final-project/
├── README.md                  # Problem statement, architecture, setup & run instructions
├── pyproject.toml             # Project metadata and dependencies
├── requirements.txt           # Pinned minimal requirements
├── docs/                      # Milestone deliverables (M1, M2, M3, ...)
├── src/                       # Modular Python source (generator, features, models, governance, arms race)
├── tests/                     # Automated pytest suite (reproducibility, leakage, schema, governance)
├── data/                      # Frozen synthetic datasets, config, and SHA-256 manifest
├── results/                   # Executed metrics, sample outputs, review queues, figures
├── notebooks/                 # Interactive experiments and final live demo notebook
└── report/                    # Final written report and presentation slides (M7–M8)
```

---

## 5. Course Milestone Schedule

| Milestone | Target Date | Scope | Status |
|---|---|---|---|
| **M1** — Scope & Kickoff | 2026-12-06 | Approved topic, solo scope, use case, success criteria, repo plan | Approved |
| **M2** — Architecture & Data | 2026-12-13 | Architecture diagram, synthetic data design, scenario splits, threat model, evaluation & Meta-AI plan | Approved (2026-12-21) |
| **M3** — Working Baseline | 2026-12-20 | Runnable baseline pipeline (Rules, Isolation Forest, Random Forest), frozen synthetic data, sample I/O, tests, README | Approved (2026-12-21) |
| **M4** — AI Integration | 2027-01-03 | Autoencoder model, adversarial evasive bot optimizer, 3-round arms race & feature spoofability analysis | Approved (2026-12-21) |
| **M5** — End-to-End Integration | 2027-01-10 | Post-tuning independent holdout (`seed=2027`), OOD calibration, exact TreeSHAP + TP/TN/FP/FN human oversight casebook, error handling, pinned dependencies & executed demo notebook | Submitted (2026-12-21) |
| **M6** — Testing & Evaluation | 2027-01-17 | 7-scenario normal/abnormal stress suite (24 disjoint drops), strict calibration bound audit, verified taxonomy coverage, measured CPU latency benchmark & strictly label-blind human oversight | Submitted (2026-12-27) |
| **M7** — Release Candidate | 2027-01-24 | Code freeze, draft report, reproducibility audit, instructor feedback | Planned |
| **M8** — Final Submission | 2027-01-31 | Final code, README, report, evaluation evidence, live demo presentation | Planned |
