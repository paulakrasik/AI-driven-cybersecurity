# Milestone 8 (M8) — Final Submission Package & Oral Defense Guide (`v1.0.0`)

- **Project:** Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues
- **Course:** AI-Driven Cybersecurity (HIT) — Final Project (Type 2: Integrated Project)
- **Author:** **Paula Krasikov (Group 7 — Solo Project, 100% Individual Authorship)**
- **Instructor:** Dr. Andrei Kojukhov
- **Final Release Version:** **`v1.0.0`** (2026-12-28)
- **Safety & Ethics Scope:** 100% isolated local synthetic simulation across 24 disjoint launch drops (`drop_01`–`drop_24`); zero live storefront interaction, zero real customer data, zero autonomous permanent bans.

---

## 1. Complete M8 Final Submission Deliverable Index

Every required deliverable from the course roadmap (`Final code, README, report, evaluation evidence and demonstration materials as instructed`) is frozen, verified, and linked below:

| Deliverable Category | Final Artifact Path | Verification Evidence |
|---|---|---|
| **Final Technical Report (PDF)** | [`report/final_report.pdf`](../report/final_report.pdf) | 6-page A4 report built dynamically from CSV/JSON (`python -m src.build_report_pdf --final`), visually inspected. |
| **Final Technical Report (Markdown)** | [`report/final_report.md`](../report/final_report.md) | 100% numeric reconciliation against committed CSVs enforced by automated `pytest`. |
| **Final Defense Presentation (PDF)** | [`report/presentation.pdf`](../report/presentation.pdf) | 8-slide 16:9 widescreen defense deck built dynamically (`python -m src.build_presentation_pdf --final`), visually inspected. |
| **Offline Interactive Demo (HTML)** | [`report/demo_walkthrough.html`](../report/demo_walkthrough.html) | Self-contained HTML export of the 20-cell executed M3–M7 notebook (zero tracebacks; opens in any browser). |
| **Executable Live Demo Notebook** | [`notebooks/01_end_to_end_demo.ipynb`](../notebooks/01_end_to_end_demo.ipynb) | 20 cells covering M3–M7 pipelines, TreeSHAP, 7-scenario stress matrix, policy trade-off, blind audit & replay. |
| **Final Source Code & Tests** | [`src/`](../src/) & [`tests/`](../tests/) | Modular Python 3.12 codebase + **45 automated `pytest` checks** covering M1–M8. |
| **Pinned Dependencies & Cross-Platform CI** | [`requirements.txt`](../requirements.txt), [`requirements-lock.txt`](../requirements-lock.txt), [`.github/workflows/final-project-ci.yml`](../../.github/workflows/final-project-ci.yml) | **12/12** exact `==` pins; verified green on **Ubuntu Linux GitHub Actions CI** ([Run `#52279187042`](https://github.com/paulakrasik/AI-driven-cybersecurity/actions/runs/52279187042)). |
| **Evaluation & Oversight Evidence** | [`results/`](../results/) | M3–M7 CSVs, 24-case leak-free blind review packet + sealed key + JSONL log, 8-case solo-author manual walkthrough (`m7_human_manual_review_record.json`), and verified figures. |
| **Final Reproduction Log & SHA-256 Manifest** | [`results/m8_final_reproduction_log.txt`](../results/m8_final_reproduction_log.txt) & [`results/m8_final_manifest.json`](../results/m8_final_manifest.json) | Regenerated on the final frozen `v1.0.0` tree; confirms 6/6 data replay + 4/4 model retraining replay (`0.000000` delta) + exact `artifact_tree_sha256`. |
| **Release & Milestone History (M1–M8)** | [`RELEASE.md`](../RELEASE.md) & [`docs/M1`–`M7`](.) | Full traceable evolution across all 8 milestones. |

---

## 2. Cross-Platform Verification Summary (Windows + Ubuntu Linux)

To prevent the stale-log or single-host reproducibility issues seen in earlier reviews, the final `v1.0.0` submission is verified on **two independent operating systems**:

1. **Primary Host (Windows 11, Python `3.12.16`):**
   - **12/12** pinned direct dependencies match (`requirements.txt`).
   - **6/6** base (`seed=42`) & independent holdout (`seed=2027`) splits replay byte/LF-SHA-256 identically in an isolated temporary directory.
   - **4/4** detectors retrained from scratch (`Rule`, `Isolation Forest`, `Autoencoder`, `Random Forest`) reproduce `results/m5_independent_holdout_metrics.csv` on both `test_holdout_id` and `test_holdout_ood` with **`0.000000` maximum absolute delta**.
   - **45/45** automated `pytest` tests pass cleanly (`results/m8_final_reproduction_log.txt`).
2. **Second Platform (Ubuntu Linux `ubuntu-latest`, Python `3.12` via GitHub Actions):**
   - Workflow [`.github/workflows/final-project-ci.yml`](../../.github/workflows/final-project-ci.yml) installs pinned `requirements.txt`, verifies CRLF/LF-normalized manifest equality + 4-model retraining replay, and runs `pytest -v`.
   - Verified green on [`d978b8f` (Run `#52279187042`)](https://github.com/paulakrasik/AI-driven-cybersecurity/actions/runs/52279187042) and re-triggered automatically on the final `v1.0.0` M8 commit.

---

## 3. Oral Defense Live Walkthrough Plan (5–7 Minutes)

1. **Problem & Architecture (Slide 2, 1 min):** Explain the asymmetric 5:1–10:1 customer-harm trade-off between scalping bots and legitimate anxious/NAT buyers across 24 disjoint simulated drops (`drop_01`–`drop_24`).
2. **Explicit Policy Trade-Off (Slide 3, 1 min):** Contrast single-tier `rf_subgroup_aware` (`2.30%` OOD FPR at `-21.01 pp` recall cost) against the recommended 3-tier RAI policy (`tau_low=0.4917` Conformal, `tau_high=0.6300` Subgroup: `2.30%` challenge FPR, `73.15%` containment recall, `-5.84 pp` delta, lowest 5:1 cost `209.47/1k`).
3. **Adversarial Arms Race & Failure Boundaries (Slides 4–5, 1.5 min):** Show static-rule collapse (`60.3% -> 0.7%`), RF retraining recovery (`0.0804` effective bot win rate), easy-vs-hard spoofability (`requests_per_min` AUC `0.529` vs. `checkout_fill_sec` `0.907`), and honest `S5` residential-proxy failure vs. `S7` economic self-deterrence (`0.0850` win rate).
4. **TreeSHAP & 24-Case Strictly Blind Governance (Slide 6, 1 min):** Show zero-hint blinding (`RC1-CASE-001..024`), honest deterministic blind outcomes (`8/12` humans protected, `4/12` reversible step-ups, `0` autonomous bans), and the separate 8-case solo-author manual walkthrough (`4/8` agreement; prevented 2 rush-human FPs & caught 1 `tau_low`-cliff bot).
5. **Framework Gap, CPU Latency & Live Notebook Demo (Slides 7–8 + `demo_walkthrough.html`, 1.5 min):** Show `0.0000` ATT&CK stealth coverage vs. `100%` OWASP OAT, `<85 ms / 1k sessions` CPU latency without GPU, and walk through live outputs in [`report/demo_walkthrough.html`](../report/demo_walkthrough.html) / [`notebooks/01_end_to_end_demo.ipynb`](../notebooks/01_end_to_end_demo.ipynb).

---

## 4. Solo Authorship & Contribution Declaration

This project was approved as a **solo project (Group 7)** at M1. **Paula Krasikov** is the sole author responsible for **100%** of:
- Problem formulation, threat modeling, and 24-drop leakage-free synthetic data generator;
- Implementation and evaluation of all 4 detectors, calibration policies, and the 3-round adversarial arms-race optimizer;
- TreeSHAP & Autoencoder MSE explainability, evidence-gated ATT&CK/ATLAS/OWASP OAT mapping, 24-case scenario-blind oversight protocol, and 8-case manual review walkthrough;
- Automated `pytest` test suite (45 tests), Ubuntu Linux GitHub Actions CI, reproducible report & presentation PDF builders, executed demo notebook, and offline HTML walkthrough.
