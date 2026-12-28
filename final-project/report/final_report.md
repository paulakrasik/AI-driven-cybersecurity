# Final Technical Report — Behavioral Bot Detection & Adversarial ML in Simulated Product-Launch Queues

- **Course:** AI-Driven Cybersecurity (HIT) — Final Project (Type 2: Integrated Project)
- **Author:** Paula Krasikov (Group 7 — Solo Project, 100% Individual Authorship)
- **Instructor:** Dr. Andrei Kojukhov
- **Release Version:** **Milestone 8 Final Submission (`v1.0.0`, 2026-12-28)**
- **Rendered Final PDF:** [`final_report.pdf`](final_report.pdf) (6 pages, built reproducibly via `python -m src.build_report_pdf --final`)
- **Final Defense Slides:** [`presentation.pdf`](presentation.pdf) (8 slides, 16:9 widescreen, built reproducibly via `python -m src.build_presentation_pdf --final`)
- **Offline Interactive Demo:** [`demo_walkthrough.html`](demo_walkthrough.html) (exported from executed 20-cell [`../notebooks/01_end_to_end_demo.ipynb`](../notebooks/01_end_to_end_demo.ipynb))
- **Safety Boundary:** 100% isolated local synthetic simulation (`drop_01`–`drop_24`). Zero interaction with live retail websites, zero real customer data, zero autonomous permanent bans.

---

## 1. Problem Statement & System Architecture

Limited-edition e-commerce launches (collectibles, concert tickets) experience intense automated scalping competition inside virtual waiting rooms. Naive high-rate bots are easily blocked by static rules, but **adaptive evasive bots** mimic human pacing, jitter, and navigation paths. Conversely, aggressive automated blocking harms legitimate high-intent shoppers—specifically **anxious refreshers** (rapid page refreshes, fast autofill) and **shared campus/mobile NAT users** (multiple legitimate accounts sharing one IP).

This project implements a complete, reproducible, and governed AI detection pipeline:
1. **Leakage-Safe Behavioral Data & Splits:** 24 disjoint simulated launch drops (`drop_01`–`drop_24`, `18,800` total sessions across development splits, independent post-tuning holdouts, and 7 normal/abnormal stress scenarios) with zero drop/IP/session overlap.
2. **Four-Model Detection Comparison Under Equal Human FPR Budgets:** Rule Baseline, Isolation Forest, human-only Neural Autoencoder (`MLPRegressor`), and regularized Random Forest.
3. **Shift-Resilient Calibration & Explicit Policy Trade-Offs:** Strict-bound calibration (`<= 2.0%` and `<= 5.0%`), Split-Conformal UCB, Subgroup-Aware calibration, and a recommended 3-tier RAI policy (`ALLOW`, `HUMAN_REVIEW`, `RECOMMEND_CHALLENGE`).
4. **Isolated 3-Round Adversarial ML Arms Race:** Adaptive evasive bot optimizing behavioral mimicry under realistic flash-drop sellout utility, paired with iterative defender retraining and empirical feature-spoofability analysis.
5. **Explainability (Exact TreeSHAP + AE MSE) & Strictly Scenario-Blind Human Oversight:** Local explanations across TP/TN/FP/FN cases plus a 24-case hint-free blind oversight audit and a separate 8-case solo-author manual walkthrough with SHA-256 decision logging.
6. **Evidence-Based Threat Mapping & Gap Analysis:** Verified MITRE ATT&CK, MITRE ATLAS, and OWASP Automated Threats (OAT v1.2) mappings explicitly demonstrating where Enterprise ATT&CK does *not* fit e-commerce scalping.

![System Architecture](../results/figures/architecture_diagram.png)

---

## 2. Independent Holdout Performance & Explicit Policy-Selection Trade-Off

All scalers, detectors, and calibration thresholds are fit strictly on `train.csv` (`drop_01`–`drop_04`, `3,200` sessions) and `calibration.csv` (`drop_05`–`drop_06`, `N_human = 826`). Strict-bound calibration enforces realized calibration FPR `16/826 = 0.0194` ($\le 2\%$) and `41/826 = 0.0496` ($\le 5\%$) across all four detectors.

### 2.1 Independent Post-Tuning Holdout (`seed=2027`, 5% Strict Budget)

Source: [`results/m5_independent_holdout_metrics.csv`](../results/m5_independent_holdout_metrics.csv).

| Holdout Split | Model | Precision | Recall (All) | Recall (Evasive) | F1 | PR-AUC | Human FPR | Anxious FPR | Shared NAT FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_holdout_id` (`S1`) | Rule Baseline | 0.8534 | 0.8263 | 0.6095 | 0.8396 | 0.9412 | 0.0594 | 0.3299 | 0.0169 |
| `test_holdout_id` (`S1`) | Isolation Forest | 0.8022 | 0.7564 | 0.4524 | 0.7786 | 0.9024 | 0.0780 | 0.1598 | 0.2416 |
| `test_holdout_id` (`S1`) | Autoencoder | 0.8184 | 0.6208 | 0.2714 | 0.7060 | 0.8355 | 0.0576 | 0.0464 | 0.2022 |
| `test_holdout_id` (`S1`) | **Random Forest** | **0.8836** | **0.9809** | **0.9571** | **0.9297** | **0.9891** | 0.0541 | 0.1753 | 0.1517 |
| `test_holdout_ood` (`S3`) | Rule Baseline | 0.5329 | 0.3463 | 0.1825 | 0.4198 | 0.6077 | 0.1436 | 0.3770 | 0.0486 |
| `test_holdout_ood` (`S3`) | Isolation Forest | 0.5597 | 0.3191 | 0.1484 | 0.4064 | 0.5802 | 0.1188 | 0.1780 | 0.2389 |
| `test_holdout_ood` (`S3`) | Autoencoder | 0.6468 | 0.2957 | 0.1509 | 0.4059 | 0.5985 | **0.0764** | **0.0576** | 0.2308 |
| `test_holdout_ood` (`S3`) | **Random Forest** | **0.7961** | **0.7899** | **0.7372** | **0.7930** | **0.8983** | 0.0958 | 0.1440 | 0.1984 |

### 2.2 Explicit Policy-Selection Trade-Off (`S3` OOD Drop)

Source: [`results/m7_policy_tradeoff_matrix.csv`](../results/m7_policy_tradeoff_matrix.csv).

| Policy | Challenge Human FPR | FPR Reduction (pp) | Containment Recall ($\ge\tau_{\text{low}}$) | **Recall Delta (pp)** | Cost / 1k (5:1) | Cost / 1k (10:1) |
|---|---:|---:|---:|---:|---:|---:|
| `rf_standard_strict_5pct` (`0.4187`) | 0.0958 | 0.00 | 0.7899 | 0.00 | 392.50 | 717.50 |
| `rf_conformal_ucb` (`0.4917`) | 0.0589 | +3.69 | 0.7315 | -5.84 | 286.25 | 486.25 |
| `rf_subgroup_aware` (`0.6300`) | 0.0230 | +7.28 | 0.5798 | **-21.01** | 213.12 | **291.25** |
| `hybrid_rf_ae_subgroup` (`0.5738`) | 0.0258 | +7.00 | 0.5467 | **-24.32** | 233.12 | 320.62 |
| **`two_tier_calibrated_policy` (`0.4917 / 0.6300`)** | **0.0230** | **+7.28** | **0.7315** | **-5.84** | **209.47** | 318.06 |

The trade-off is explicit: single-tier subgroup calibration slashes OOD human FPR from `9.58%` to `2.30%` at a steep **`-21.01 pp` recall loss**. By splitting into a 3-tier RAI policy (`tau_low = 0.4917` Conformal UCB for `HUMAN_REVIEW`; `tau_high = 0.6300` Subgroup-Aware for `RECOMMEND_CHALLENGE`), we preserve **`2.30%` human challenge FPR** while recovering **`+15.17 pp` bot containment recall** (`73.15%`, `-5.84 pp` vs. baseline) and achieving the lowest 5:1 asymmetric cost (`209.47 / 1k`).

![M7 Policy Trade-Off](../results/figures/m7_policy_recall_fpr_tradeoff.png)

---

## 3. Three-Round Adversarial Arms Race & 7-Scenario Failure Boundaries

- **Arms Race Trajectory (`results/m4_arms_race_metrics.csv`):** Static rules collapse from `0.6030` to `0.0067` recall in Round 1. Iterative adversarial retraining recovers Random Forest recall across all three rounds (`0.3467 -> 0.6033` in R1, `0.5333 -> 0.8933` in R2, `0.5633 -> 0.7133` in R3), suppressing effective bot win rate to **`0.0804`** vs. `0.4777` unmitigated.
- **Easy vs. Hard-to-Spoof Features (`results/m4_feature_spoofability.csv`):** Easily spoofed pacing metrics lose nearly all univariate separation by Round 3 (`requests_per_min` AUC `0.8272 -> 0.5285`; `mean_inter_req_sec` `0.8172 -> 0.5332`; `inter_req_cv` `0.7672 -> 0.5341`). Conversely, `checkout_fill_sec` remains strongly resilient (`0.9294 -> 0.9073`) because slowing checkout forfeits scarce inventory in a fast sellout.
- **Seven-Scenario Stress Boundaries (`results/m6_scenario_stress_matrix.csv`, `11,200` test sessions):**
  - Strong regimes: `S1` ID (`F1=0.9453` Subgroup RF), `S6` credential stuffing (`F1=0.9611`, `0.8313` selective `T1110.004` coverage), `S2` benign flash surge (Hybrid RF+AE cuts human FPR from `12.42%` to `3.81%`).
  - Honest failure boundaries: Against zero-day residential-proxy stealth (`S5`), static detectors miss `89%–94%` of bots (`recall 0.0589–0.1089`, `effective_bot_win_rate = 0.3431`); against slow-drip mimicry (`S7`), behavioral ML misses nearly all bots (`recall 0.0042`), but the bot's own sellout win probability collapses to **`0.0850`** (economic self-deterrence).

![M4 Arms Race Trajectory](../results/figures/m4_arms_race_trajectory.png)

---

## 4. Explainability (TreeSHAP + AE MSE) & 24-Case Strictly Scenario-Blind Human Oversight

Exact TreeSHAP attributions (verified additive within `1e-4`) and Autoencoder per-feature MSE explain both true detections and failure modes (FP anxious/NAT buyers and FN stealth bots). To resolve M6 feedback on scenario-context cueing, blind review was expanded 6× to **24 balanced cases** (12 humans, 12 bots across all 7 scenarios) under shuffled opaque IDs (`RC1-CASE-001`..`024`) with **zero** ground-truth labels, scenario names, drop IDs, raw session IDs, or hint tokens (enforced fail-closed by `assert_blind_packet_leak_free`):

- **Humans (`n=12`):** **`8/12` (66.7%) protected** without challenge (`4 defer`, `3 request_more_evidence`, `1 reject`); **`4/12` (33.3%) wrongly challenged** via reversible step-up (0 permanent bans) because extreme rush/NAT features triggered `>=3/4` detectors.
- **Bots (`n=12`):** **`6/12` (50.0%) caught/escalated** (`5 approve`, `1 offline escalate`); `2/12` (16.7%) held for external evidence; **`4/12` (33.3%) missed (`defer`)** on `S5`/`S7` stealth bots indistinguishable on 11 session features.
- **Deterministic Protocol vs. Solo-Author Manual Walkthrough (Human Competence Boundary):** Zero autonomous permanent bans (`0/24`) and 100% SHA-256 audit logging verify the governance mechanism. Alongside the 24-case deterministic blind protocol (`results/m7_blind_decisions_log.jsonl`), an explicit 8-case Solo-Author Manual Walkthrough (`results/m7_human_manual_review_record.json`) agreed on `4/8` cases, preventing 2 rush-human FPs (`RC1-CASE-011`, `017`) and escalating 1 `tau_low`-cliff stealth bot (`RC1-CASE-001`) while honestly deferring 1 slow-checkout stealth bot (`RC1-CASE-013`). Both remain solo-author validations rather than an external multi-rater SOC study.

![M7 Expanded 24-Case Strictly Scenario-Blind Audit](../results/figures/m7_blind_oversight_audit.png)

---

## 5. Framework Coverage Audit & Measured CPU Performance

- **Verified Taxonomy Coverage (`results/m6_framework_coverage_audit.csv`):** Enterprise ATT&CK covers **`0.0000` (0%)** of stealth scalping (`S5`, `S7`) and **`0.0000`** of `casual_buyer` humans, while selectively flagging `T1110.004` (`hypothesis_only`, pending IdP check) on **`0.8313`** of `S6` credential-stuffing bots. **OWASP Automated Threats** (`OAT-005`, `OAT-021`, `OAT-019`, `OAT-008`, `1.0000` core bot coverage) and **MITRE ATLAS** (`AML.T0015`, `AML.T0040`, `AML.T0043`) are the appropriate primary frameworks.
- **Measured Single-Threaded CPU Benchmark (`results/m6_cpu_latency_benchmark.csv`, Python `3.12.16`):** Scoring 1,000 sessions takes **`0.556 ms` p50** (Rule), **`1.118 ms` p50** (Autoencoder), **`18.870 ms` p50** (Random Forest, `52,994.5` sess/s), and **`23.676 ms` p50** (Isolation Forest). Running selective TreeSHAP on the 10% triage band (`100` sessions) takes **`63.485 ms` p50**, keeping total end-to-end 1,000-session latency under `~85 ms` on a laptop CPU.
- **Chosen Technologies & Acceleration Rationale (CPU vs. GPU / RAPIDS / NVIDIA Morpheus):** The pipeline uses strictly pinned CPU-only `Python 3.12.16`, `scikit-learn`, `shap`, `scipy`, `numpy`, and `pandas` so every experiment is 100% deterministic and reproducible across standard Windows and Ubuntu Linux CI runners without GPU hardware dependencies. Because measured single-threaded CPU throughput already exceeds `52,900` sessions/sec on tabular session features, GPU acceleration is unnecessary at course/mid-size drop scale; for hyperscale live queues (`>100k` sessions/sec) or deep raw-clickstream sequence models, the exact same modular scoring/triage stages map cleanly onto **NVIDIA Morpheus**, **RAPIDS cuML/cuDF**, and **Triton Inference Server**.

---

## 6. Limitations, Cross-Platform Reproducibility & Solo Authorship Statement

1. **Synthetic Data Scope:** All 24 drops are locally simulated; live retail deployment requires storefront calibration and customer conversion A/B testing.
2. **Single-Telemetry Observability Ceiling:** `S5` residential-proxy stealth and blind-review FPs prove 11 HTTP/queue features alone are insufficient against well-funded adversaries; production systems require cryptographic device attestation, TLS/JA4 fingerprints, payment-graph clustering, and account-tenure history.
3. **Adversarial Transparency Risk (`AML.T0044`):** SHAP attributions must remain restricted to internal authenticated analysts so adversaries cannot reverse-engineer thresholds.
4. **Cross-Platform Reproducibility Verified (Windows + Ubuntu Linux):** Clean temporary-directory replay confirmed **6/6** committed data splits match DataFrame and LF-SHA-256 digests, **4/4** independently retrained models reproduce `m5_independent_holdout_metrics.csv` to **`0.000000` delta**, **12/12** pinned dependencies match, and **GitHub Actions Ubuntu Linux CI** ([`.github/workflows/final-project-ci.yml`](../../.github/workflows/final-project-ci.yml), verified green on Run `#52279187042`) independently passed clean replay + full `pytest` suite (`results/m8_final_reproduction_log.txt`).
5. **Solo Authorship & Contribution Statement:** **Paula Krasikov (Group 7 — Solo Project)** independently designed, implemented, tested, verified, and authored **100%** of the codebase, synthetic simulation framework, adversarial arms-race protocol, calibration/XAI/governance modules, blind oversight records, final report, presentation slides, and demonstration materials under Dr. Andrei Kojukhov's supervision.
