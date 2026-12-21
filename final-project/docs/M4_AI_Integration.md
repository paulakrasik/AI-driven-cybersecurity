# Milestone 4 (M4) — AI Integration: Neural Autoencoder, Overfitting Audit & Multi-Round Adversarial Arms Race

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-20
- **Safety Boundary:** 100% isolated local synthetic simulation. All adversarial optimization probes run strictly against in-memory Python detectors; zero interaction with external retail sites.
- **Reproducibility:** All tables, JSON/CSV artifacts, figures, and test counts below come directly from verified runs of `python -m src.run_m4_ai_integration` and `pytest -v`.

---

## 1. What Was Integrated in M4

Building directly on the M3 baseline (`Rule Baseline`, `Isolation Forest`, regularized `Random Forest` with `max_depth=6, min_samples_leaf=15`), Milestone 4 integrates:

1. **Unsupervised Deep Learning Detector — Neural Autoencoder (`src/models.py:AutoencoderDetector`):**
   - Symmetric bottleneck architecture (`11 → 16 → 4 → 16 → 11`, ReLU activations, Adam optimizer, early stopping on an internal 15% validation slice of training humans).
   - Trained **strictly on human sessions (`label == 0`) from `train.csv`** using `LeakageSafePreprocessor` (standardization fit on train humans only).
   - Anomaly score derived from log-scaled reconstruction MSE (`log1p(MSE)`), normalized via robust training quantiles (zero calibration/test leakage) and thresholded strictly on `calibration.csv` human sessions at matched **2%** and **5%** FPR budgets.
2. **Explicit Overfitting & Generalization Audit (`results/m4_overfitting_audit.csv` + `pytest` guard):**
   - Compares `train`, `calibration`, `test_in_dist`, and `test_ood_drop` across all four models and enforces bounded Train–Test generalization gaps automatically in `tests/test_pipeline.py`.
3. **Adaptive Evasive Bot & 3-Round Adversarial Arms Race (`src/adversarial.py`):**
   - Models a black-box adaptive scalper operator (**MITRE ATLAS `AML.T0040` ML Inference API Access + `AML.T0015 / AML.T0043` Evade ML Model**) under realistic sellout-speed utility (`compute_drop_win_probability`) and escalating proxy/fingerprint budgets (`1.2 → 2.6 → 4.2`).
   - Enforces strictly disjoint `probe`, `adv_test_r{k}` (300 held-out bots), and `adv_audit_r{k}` (220 analyst-verified discoveries) drops per round, with calibration-only re-thresholding after every hardening step.

---

## 2. Four-Model Comparison & Overfitting Audit

### 2.1 Seed 42 Results — 5% Standard Calibrated Human FPR Budget

Source: [`results/m4_four_model_comparison.csv`](../results/m4_four_model_comparison.csv).

| Split | Model | Type | Precision | Recall (All Bots) | Recall (Evasive) | F1 | PR-AUC | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | Heuristic | 0.9150 | 0.8381 | 0.6030 | 0.8749 | 0.9606 | 0.0342 | 0.1765 | 0.0303 |
| `test_in_dist` | Isolation Forest | Unsup. ML | 0.8493 | 0.7971 | 0.5025 | 0.8224 | 0.9297 | 0.0621 | 0.1123 | 0.2364 |
| **`test_in_dist`** | **Autoencoder** | **Unsup. DL** | **0.8642** | **0.6127** | **0.2613** | **0.7170** | **0.8469** | **0.0423** | **0.0481** | **0.1515** |
| `test_in_dist` | Random Forest | Supervised | 0.8835 | 0.9795 | 0.9497 | 0.9291 | 0.9901 | 0.0567 | 0.1658 | 0.1879 |
| `test_ood_drop` | Rule Baseline | Heuristic | 0.5994 | 0.3895 | 0.1488 | 0.4722 | 0.6844 | 0.1304 | 0.3750 | 0.0424 |
| `test_ood_drop` | Isolation Forest | Unsup. ML | 0.6398 | 0.3858 | 0.1436 | 0.4813 | 0.6588 | 0.1088 | 0.1860 | 0.2203 |
| **`test_ood_drop`** | **Autoencoder** | **Unsup. DL** | **0.7712** | **0.3914** | **0.1828** | **0.5193** | **0.7053** | **0.0582** | **0.0610** | **0.1271** |
| `test_ood_drop` | Random Forest | Supervised | 0.7974 | 0.7959 | 0.7154 | 0.7966 | 0.8951 | 0.1013 | 0.1890 | 0.1822 |

### 2.2 Explicit Overfitting & Generalization Audit (Train vs. Calibration vs. Test ID vs. Unseen OOD)

Source: [`results/m4_overfitting_audit.csv`](../results/m4_overfitting_audit.csv) (Seed 42, 5% calibrated human FPR budget).

| Model | Train AUC | Cal AUC | Test ID AUC | **AUC Gap (Train − ID)** | Train F1 | Test ID F1 | **F1 Gap (Train − ID)** | Test OOD F1 | Train / ID / OOD Human FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Rule Baseline | 0.9747 | 0.9769 | 0.9804 | -0.0057 | 0.8518 | 0.8749 | -0.0231 | 0.4722 | 0.0547 / 0.0342 / 0.1304 |
| Isolation Forest | 0.9559 | 0.9651 | 0.9596 | -0.0037 | 0.8202 | 0.8224 | -0.0022 | 0.4813 | 0.0610 / 0.0621 / 0.1088 |
| Autoencoder | 0.9303 | 0.9212 | 0.9077 | +0.0226 | 0.7606 | 0.7170 | +0.0436 | 0.5193 | 0.0371 / 0.0423 / **0.0582** |
| Random Forest (`depth=6, leaf=15`) | 0.9987 | 0.9960 | 0.9953 | +0.0034 | 0.9584 | 0.9291 | +0.0293 | 0.7966 | 0.0348 / 0.0567 / 0.1013 |

- **No severe overfitting:** All four models keep `Train − Test ID` ROC-AUC gaps under **0.023** and F1 gaps under **0.044** (verified automatically by `test_bounded_train_vs_test_generalization_gap`). Tightening Random Forest regularization from `(depth=10, leaf=5)` to `(depth=6, leaf=15)` reduced the Train–ID F1 gap from `4.1%` to `2.9%` while improving Test ID F1 (`0.922 → 0.929`) and lowering Test ID Human FPR (`6.65% → 5.67%`).
- **Autoencoder OOD stability:** Across **5 seeds** ([`results/m4_multi_seed_summary.csv`](../results/m4_multi_seed_summary.csv)), Autoencoder holds **OOD Human FPR = `5.44% ± 0.41%`** (only `4.34% ± 1.33%` on anxious human buyers) while outperforming both Isolation Forest (`F1 0.468`, FPR `8.88%`) and Rule Baseline (`F1 0.470`, FPR `11.78%`) under distribution shift.

![M4 Four-Model Comparison](../results/figures/m4_four_model_comparison.png)

---

## 3. Three-Round Adversarial Arms Race Results

Source: [`results/m4_arms_race_metrics.csv`](../results/m4_arms_race_metrics.csv) and [`results/m4_adversarial_profiles.json`](../results/m4_adversarial_profiles.json).

### 3.1 Random Forest Trajectory (Deployed Primary Gate — Pre vs. Post Hardening, 5% Calibrated Human FPR)

| Round | Phase | Attacker Budget | Cal. Threshold | Recall (Adaptive Bots) | Evasion Rate (`1 - Recall`) | Realized Human FPR | Bot Speed Win Prob | **Effective Bot Win Rate** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Baseline | 0.0 | 0.4187 | **0.9497** | 0.0503 | 0.0567 | 0.5840 | **0.0137** |
| 1 | Pre-Hardening | 1.2 | 0.4187 | **0.3467** | 0.6533 | 0.0567 | 0.2863 | **0.1405** |
| 1 | Post-Hardening | 1.2 | 0.5758 | **0.6033** | 0.3967 | 0.0576 | 0.2863 | **0.0722** |
| 2 | Pre-Hardening | 2.6 | 0.5758 | **0.5333** | 0.4667 | 0.0576 | 0.5453 | **0.2261** |
| 2 | Post-Hardening | 2.6 | 0.5600 | **0.8933** | 0.1067 | 0.0629 | 0.5453 | **0.0297** |
| 3 | Pre-Hardening | 4.2 | 0.5600 | **0.5633** | 0.4367 | 0.0629 | 0.4777 | **0.1577** |
| 3 | Post-Hardening | 4.2 | 0.5725 | **0.7133** | 0.2867 | 0.0656 | 0.4777 | **0.0804** |

### 3.2 Cross-Model Transferability (Pre-Hardening Recall Against RF-Targeted Adaptive Bots)

| Round | Rule Baseline (Static) | Isolation Forest (Static) | Autoencoder (Static) | Random Forest (Pre-Hardening) |
|---:|---:|---:|---:|---:|
| R0 (Baseline) | 0.6030 | 0.5025 | 0.2613 | 0.9497 |
| R1 (Easy Spoof) | 0.0067 | 0.1200 | **0.1700** | 0.3467 |
| R2 (Stealth + Partial Proxy) | 0.1867 | 0.1967 | **0.3433** | 0.5333 |
| R3 (Residential Proxy + Stealth) | 0.0200 | 0.0600 | **0.2533** | 0.5633 |

![M4 Arms Race Trajectory](../results/figures/m4_arms_race_trajectory.png)

### Key Arms-Race Insights
1. **Classic Sawtooth Evasion & Hardening:** Every round of black-box probing significantly drops Random Forest recall (`95.0% → 34.7%` in R1, `53.3%` in R2, `56.3%` in R3), driving Effective Bot Win Rate up to `14.1%–22.6%`. Governed retraining on disjoint analyst-verified discoveries restores RF recall to `60.3% → 89.3% → 71.3%` while keeping Human FPR tightly anchored (`5.7%–6.6%`).
2. **Unsupervised Manifold Resilience (Autoencoder Beats Rules & IF in Every Adversarial Round):** Although Autoencoder had lower Round-0 baseline recall (`26.1%`), it **outperformed both Rule Baseline and Isolation Forest in all three adversarial rounds** (R1: `17.0%` vs `12.0%/0.7%`; R2: `34.3%` vs `19.7%/18.7%`; R3: `25.3%` vs `6.0%/2.0%`) while holding Human FPR at `4.23%` — demonstrating that perturbations tailored to fool decision trees do not transfer cleanly against a human-manifold reconstruction model.

---

## 4. Empirical Easy-vs-Hard-to-Spoof Feature Analysis

Source: [`results/m4_feature_spoofability.csv`](../results/m4_feature_spoofability.csv).

| Feature | Prior Class | Human Mean | R0 Bot Mean | R3 Bot Mean | AUC (R0) | AUC (R3) | AUC Drop | Empirical Category |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `checkout_fill_sec` | medium | 21.81 s | 8.33 s | 9.48 s | 0.9294 | **0.9073** | 0.0221 | **Hard to spoof** (constrained by sellout clock) |
| `session_duration_sec` | medium | 146.2 s | 76.9 s | 94.3 s | 0.8352 | **0.7530** | 0.0822 | **Hard to spoof** (launch window constraint) |
| `direct_checkout_ratio` | easy_medium | 0.314 | 0.553 | 0.453 | 0.8446 | **0.7284** | 0.1162 | **Hard to spoof** (decoy pages cost win speed) |
| `page_seq_entropy` | easy | 1.857 | 1.511 | 1.579 | 0.7305 | 0.7040 | 0.0266 | Moderately resilient |
| `header_anomaly_score` | medium | 0.129 | 0.338 | 0.219 | 0.8777 | 0.7023 | 0.1754 | Moderately resilient (partially bought down) |
| `accounts_per_ip` | hard_costly | 2.18 | 4.67 | 2.36 | 0.8649 | 0.6364 | **0.2285** | Moderately resilient (eroded by R3 residential proxies!) |
| `failed_logins` | medium_hard | 0.40 | 1.05 | 0.71 | 0.6828 | 0.6016 | 0.0812 | Moderately resilient |
| `unique_pages_ratio` | easy | 0.625 | 0.499 | 0.605 | 0.7052 | **0.5535** | 0.1517 | **Easily spoofed** (collapsed near chance) |
| `inter_req_cv` | easy_medium | 0.694 | 0.472 | 0.667 | 0.7672 | **0.5341** | 0.2332 | **Easily spoofed** (synthetic jitter mimics humans) |
| `mean_inter_req_sec` | easy | 6.29 s | 3.11 s | 6.26 s | 0.8172 | **0.5332** | 0.2840 | **Easily spoofed** (sleep throttling) |
| `requests_per_min` | easy | 13.21 | 23.41 | 11.87 | 0.8272 | **0.5285** | **0.2986** | **Easily spoofed** (collapsed to random chance!) |

![M4 Feature Spoofability](../results/figures/m4_feature_spoofability.png)

**Core Security Finding:** Pure rate/timing features (`requests_per_min`, `mean_inter_req_sec`, `inter_req_cv`, `unique_pages_ratio`) collapse completely to near random chance (**AUC 0.53–0.55**) by Round 3. Infrastructure features (`accounts_per_ip`) hold against cheap bots but erode significantly (`0.865 → 0.636`) once the attacker pays for residential proxies. By contrast, **utility-coupled features** (`checkout_fill_sec`, `session_duration_sec`, `direct_checkout_ratio`) remain strongly discriminative (**AUC 0.73–0.91**) because faking them directly destroys the scalper's probability of beating the flash-launch sellout clock!

---

## 5. Automated Verification (`pytest`)

All **18 automated tests** across `tests/` passed cleanly on 2026-12-20 (`18 passed in 22.33s`), including:
- `test_bounded_train_vs_test_generalization_gap` (verifies bounded Train–Test AUC and F1 gaps across all 4 models)
- `test_autoencoder_trains_on_humans_only_and_is_deterministic`
- `test_economic_cost_and_sellout_utility_direction`
- `test_optimizer_respects_cost_budget`
- `test_three_round_arms_race_end_to_end_and_disjoint_ids`

---

## 6. Limitations & Handoff to M5 (Due 2027-01-10)

- **Simulation Scope:** Drop-win probability and proxy cost models are analytical approximations rather than live retail conversion telemetry.
- **Next Steps (M5 — End-to-End Integration):**
  1. Integrate **SHAP** local/global explanations across TP, TN, **False Positives**, and **False Negatives**.
  2. Build the unified end-to-end **Jupyter Notebook** demonstration covering baseline → Autoencoder → 3-round arms race → SHAP → Meta-AI human review casebook.
