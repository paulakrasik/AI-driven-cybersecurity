# Milestone 4 (M4) — AI Integration: Neural Autoencoder & Multi-Round Adversarial Arms Race

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-20
- **Safety Boundary:** 100% isolated local synthetic simulation. All adversarial optimization probes run strictly against in-memory Python detectors; zero interaction with external retail sites.
- **Reproducibility:** All tables, JSON/CSV artifacts, figures, and test counts below come directly from verified runs of `python -m src.run_m4_ai_integration` and `pytest -v`.

---

## 1. What Was Integrated in M4

Building directly on the M3 baseline (`Rule Baseline`, `Isolation Forest`, `Random Forest`), Milestone 4 integrates the two core AI research components specified in M1/M2:

1. **Unsupervised Deep Learning Detector — Neural Autoencoder (`src/models.py:AutoencoderDetector`):**
   - Symmetric bottleneck architecture (`11 → 16 → 4 → 16 → 11`, ReLU activations, Adam optimizer, early stopping on an internal 15% validation slice of training humans).
   - Trained **strictly on human sessions (`label == 0`) from `train.csv`** using `LeakageSafePreprocessor` (standardization fit on train humans only).
   - Anomaly score derived from log-scaled reconstruction MSE (`log1p(MSE)`), normalized via robust training quantiles (zero calibration/test leakage) and thresholded strictly on `calibration.csv` human sessions at matched **2%** and **5%** FPR budgets.
2. **Adaptive Evasive Bot & 3-Round Adversarial Arms Race (`src/adversarial.py`):**
   - Models a black-box adaptive scalper operator (**MITRE ATLAS `AML.T0040` ML Inference API Access + `AML.T0015 / AML.T0043` Evade ML Model**).
   - Enforces **realistic economic and physical constraints** per round:
     - **Sellout Speed Constraint:** Slower checkouts and longer sessions decrease the bot's probability of securing limited inventory (`compute_drop_win_probability`), so the attacker must maximize **Effective Bot Win Rate** ($\text{P(evade)} \times \text{P(beat sellout)}$) rather than trivially sleeping forever.
     - **Escalating Economic Budget:** Round 1 (`B = 1.2`, cheap behavioral spoofing), Round 2 (`B = 2.6`, stealth + partial fingerprint spoofing), Round 3 (`B = 4.2`, residential proxy rotation + anti-detect browser farm).
   - **Zero-Leakage Hardening Protocol:** For each round $k \in \{1, 2, 3\}$, the simulator generates strictly disjoint `probe`, `adv_test_r{k}` (300 held-out bots), and `adv_audit_r{k}` (220 analyst-verified discoveries) drops. After pre-hardening evaluation across all four models, Random Forest is retrained with `adv_audit_r{k}` and **recalibrated strictly on `calibration.csv` humans** to maintain the fixed 5% human FPR budget.

---

## 2. Four-Model Comparison (Including Autoencoder)

### 2.1 Seed 42 Results — 5% Standard Calibrated Human FPR Budget

Source: [`results/m4_four_model_comparison.csv`](../results/m4_four_model_comparison.csv).

| Split | Model | Type | Precision | Recall (All Bots) | Recall (Evasive) | F1 | PR-AUC | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | Heuristic | 0.9150 | 0.8381 | 0.6030 | 0.8749 | 0.9606 | 0.0342 | 0.1765 | 0.0303 |
| `test_in_dist` | Isolation Forest | Unsup. ML | 0.8493 | 0.7971 | 0.5025 | 0.8224 | 0.9297 | 0.0621 | 0.1123 | 0.2364 |
| **`test_in_dist`** | **Autoencoder** | **Unsup. DL** | **0.8642** | **0.6127** | **0.2613** | **0.7170** | **0.8588** | **0.0423** | **0.0374** | **0.1394** |
| `test_in_dist` | Random Forest | Supervised | 0.8667 | 0.9857 | 0.9648 | 0.9223 | 0.9914 | 0.0665 | 0.1818 | 0.2303 |
| `test_ood_drop` | Rule Baseline | Heuristic | 0.5994 | 0.3895 | 0.1488 | 0.4722 | 0.6844 | 0.1304 | 0.3750 | 0.0424 |
| `test_ood_drop` | Isolation Forest | Unsup. ML | 0.6398 | 0.3858 | 0.1436 | 0.4813 | 0.6588 | 0.1088 | 0.1860 | 0.2203 |
| **`test_ood_drop`** | **Autoencoder** | **Unsup. DL** | **0.7712** | **0.3914** | **0.1828** | **0.5193** | **0.7016** | **0.0582** | **0.0494** | **0.1356** |
| `test_ood_drop` | Random Forest | Supervised | 0.7949 | 0.8202 | 0.7493 | 0.8074 | 0.9020 | 0.1060 | 0.1948 | 0.1949 |

### 2.2 Five-Seed Stability Summary (`42, 101, 202, 303, 404`, 5% FPR Budget)

Source: [`results/m4_multi_seed_summary.csv`](../results/m4_multi_seed_summary.csv).

| Split | Model | Precision (Mean ± Std) | Recall All Bots | Recall Evasive | F1 | Realized Human FPR |
|---|---|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.8852 ± 0.0255 | 0.8248 ± 0.0150 | 0.5466 ± 0.0475 | 0.8537 ± 0.0142 | 0.0451 ± 0.0099 |
| `test_in_dist` | Isolation Forest | 0.8588 ± 0.0113 | 0.7795 ± 0.0141 | 0.4298 ± 0.0430 | 0.8171 ± 0.0066 | 0.0543 ± 0.0072 |
| **`test_in_dist`** | **Autoencoder** | **0.8604 ± 0.0070** | **0.6869 ± 0.0526** | **0.2524 ± 0.0647** | **0.7629 ± 0.0313** | **0.0471 ± 0.0059** |
| `test_in_dist` | Random Forest | 0.8713 ± 0.0212 | 0.9886 ± 0.0023 | 0.9707 ± 0.0051 | 0.9261 ± 0.0116 | 0.0619 ± 0.0120 |
| `test_ood_drop` | Rule Baseline | 0.6215 ± 0.0372 | 0.3793 ± 0.0318 | 0.1577 ± 0.0264 | 0.4704 ± 0.0300 | 0.1178 ± 0.0221 |
| `test_ood_drop` | Isolation Forest | 0.6723 ± 0.0282 | 0.3600 ± 0.0304 | 0.1317 ± 0.0132 | 0.4684 ± 0.0287 | 0.0888 ± 0.0120 |
| **`test_ood_drop`** | **Autoencoder** | **0.7823 ± 0.0167** | **0.3886 ± 0.0435** | **0.1774 ± 0.0594** | **0.5183 ± 0.0429** | **0.0544 ± 0.0041** |
| `test_ood_drop` | Random Forest | 0.7964 ± 0.0242 | 0.8309 ± 0.0385 | 0.7715 ± 0.0463 | 0.8126 ± 0.0169 | 0.1078 ± 0.0171 |

![M4 Four-Model Comparison](../results/figures/m4_four_model_comparison.png)

### Key Autoencoder Finding
Comparing the two unsupervised models reveals a genuine architectural trade-off:
- **In-Distribution:** Isolation Forest outperforms Autoencoder (`F1 0.817 vs. 0.763`, `Evasive Recall 0.430 vs. 0.252`) because axis-aligned random splits isolate mild single-feature outliers more aggressively.
- **Unseen OOD Flash Launch:** Autoencoder delivers **dramatically better calibration stability and customer protection** — maintaining **5.44% ± 0.41% Human FPR** (only **4.34%** on anxious human refreshers, versus **14.3%** for IF, **18.8%** for RF, and **33.1%** for Rules!) while simultaneously achieving higher OOD F1 (`0.518` vs. `0.468` for IF and `0.470` for Rules). Because the Autoencoder learns the *joint low-dimensional human manifold* (`dim=4`), anxious legitimate shoppers remain well-reconstructed even when their refresh rate rises!

---

## 3. Three-Round Adversarial Arms Race Results

Source: [`results/m4_arms_race_metrics.csv`](../results/m4_arms_race_metrics.csv) and [`results/m4_adversarial_profiles.json`](../results/m4_adversarial_profiles.json).

### 3.1 Random Forest Trajectory (Deployed Primary Gate — Pre vs. Post Hardening, 5% Calibrated Human FPR)

| Round | Phase | Attacker Budget | Cal. Threshold | Recall (Adaptive Bots) | Evasion Rate (`1 - Recall`) | Realized Human FPR | Bot Speed Win Prob | **Effective Bot Win Rate** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Baseline | 0.0 | 0.3424 | **0.9648** | 0.0352 | 0.0665 | 0.5840 | **0.0083** |
| 1 | Pre-Hardening | 1.2 | 0.3424 | **0.6300** | 0.3700 | 0.0665 | 0.3837 | **0.0936** |
| 1 | Post-Hardening | 1.2 | 0.4956 | **0.8000** | 0.2000 | 0.0594 | 0.3837 | **0.0416** |
| 2 | Pre-Hardening | 2.6 | 0.4956 | **0.4867** | 0.5133 | 0.0594 | 0.3941 | **0.1553** |
| 2 | Post-Hardening | 2.6 | 0.5579 | **0.7833** | 0.2167 | 0.0558 | 0.3941 | **0.0478** |
| 3 | Pre-Hardening | 4.2 | 0.5579 | **0.5833** | 0.4167 | 0.0558 | 0.4863 | **0.1821** |
| 3 | Post-Hardening | 4.2 | 0.5883 | **0.7800** | 0.2200 | 0.0674 | 0.4863 | **0.0747** |

### 3.2 Cross-Model Transferability (Pre-Hardening Recall Against RF-Targeted Adaptive Bots)

| Round | Rule Baseline (Static) | Isolation Forest (Static) | Autoencoder (Static) | Random Forest (Pre-Hardening) |
|---:|---:|---:|---:|---:|
| R0 (Baseline) | 0.6030 | 0.5025 | 0.2613 | 0.9648 |
| R1 (Easy Spoof) | 0.0167 | 0.1067 | 0.1400 | 0.6300 |
| **R2 (Stealth + Partial Proxy)** | **0.0533** | **0.2367** | **0.5000** | **0.4867** |
| R3 (Residential Proxy + Fast Checkout) | 0.3000 | 0.1700 | 0.1333 | 0.5833 |

![M4 Arms Race Trajectory](../results/figures/m4_arms_race_trajectory.png)

### Key Arms-Race Insights
1. **Classic Sawtooth Arms-Race Dynamics:** Each time the adaptive bot probes Random Forest, pre-hardening recall plunges (`96.5% → 63.0% → 48.7% → 58.3%`), multiplying the bot's effective drop-win rate from **0.83% up to 18.21%**. Governed retraining on disjoint analyst-verified discoveries restores RF recall to **~78–80%** every round while holding human FPR steady (`5.58%–6.74%`), cutting effective bot wins by more than half.
2. **Non-Transferability & Complementary Defense (Round 2 Discovery!):** In Round 2, the bot tuned its parameters specifically to fool Random Forest's decision trees (dropping `requests_per_min` to `12.7` and raising `unique_pages_ratio` to `0.77` while keeping `direct_checkout_ratio` at `0.52`). That unnatural combination violated the learned human feature-correlation manifold — causing the **unsupervised Autoencoder's recall to jump to 50.0%**, briefly **outperforming** the pre-hardening supervised Random Forest (`48.7%`, F1 `0.604` vs. `0.570`)! This empirically supports **ensemble diversity** (pairing supervised + unsupervised manifold detectors).
3. **Asymptotic Ceiling:** Post-hardening RF recall plateaus near **78%** in Rounds 2–3 under the fixed 5% human FPR constraint, demonstrating that no single behavioral ML model achieves complete bot immunity without harming legitimate users.

---

## 4. Easy-vs-Hard-to-Spoof Feature Analysis

Source: [`results/m4_feature_spoofability.csv`](../results/m4_feature_spoofability.csv).

| Feature | Prior Classification | Human Mean | Round-0 Bot Mean | Round-3 Bot Mean | Univariate AUC (R0) | Univariate AUC (R3) | AUC Drop | Empirical Observation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `checkout_fill_sec` | medium | 21.11 s | 8.51 s | 7.62 s | 0.9294 | **0.9532** | -0.0238 | **Hardest to spoof under sellout pressure:** slowing checkout destroys drop-win rate, so the R3 optimizer kept checkout fast. |
| `direct_checkout_ratio` | easy_medium | 0.315 | 0.538 | 0.543 | 0.8446 | **0.8289** | 0.0157 | Retained strong signal because decoy browsing costs latency during flash launches. |
| `requests_per_min` | easy | 13.78 | 24.48 | 20.13 | 0.8272 | **0.8026** | 0.0246 | Partially spoofed in R2 (`12.7`), traded back up in R3 (`20.1`) once proxy budget freed stealth margin. |
| `header_anomaly_score` | medium | 0.123 | 0.328 | 0.228 | 0.8777 | **0.7531** | 0.1246 | Eroded noticeably when attacker invested in R3 browser-fingerprint spoofing, yet still informative. |
| `session_duration_sec` | medium | 150.7 s | 76.2 s | 109.7 s | 0.8352 | **0.6632** | 0.1720 | Moderately eroded as bots lingered longer in queue. |
| `failed_logins` | medium_hard | 0.43 | 0.96 | 0.97 | 0.6828 | **0.6531** | 0.0297 | Stable secondary indicator (not worth spending budget to eliminate completely). |
| `accounts_per_ip` | hard_costly | 1.98 | 4.59 | 2.13 | 0.8649 | **0.6038** | **0.2611** | **Largest erosion when budget is high (R3):** residential proxy rotation cut IP-density separability sharply, proving IP limits alone fail against well-funded scalpers. |

![M4 Feature Spoofability](../results/figures/m4_feature_spoofability.png)

**Security Takeaway:** Features that look "easy" in isolation (`requests_per_min`, `direct_checkout_ratio`) interact with the **physical sellout clock** (`checkout_fill_sec`), whereas an infrastructure feature (`accounts_per_ip`) is strong against low-budget bots (R0–R1) but can be bought down with residential proxies (R3). Effective defense therefore requires **multi-feature joint modeling + human Meta-AI review**, not single-threshold rules.

---

## 5. Automated Verification (`pytest`)

All **17 automated tests** (`tests/test_data_generator.py`, `tests/test_pipeline.py`, `tests/test_governance.py`, `tests/test_m4_ai_integration.py`) passed on 2026-12-20:

```text
tests/test_m4_ai_integration.py::test_autoencoder_trains_on_humans_only_and_is_deterministic PASSED
tests/test_m4_ai_integration.py::test_economic_cost_and_sellout_utility_direction PASSED
tests/test_m4_ai_integration.py::test_optimizer_respects_cost_budget PASSED
tests/test_m4_ai_integration.py::test_three_round_arms_race_end_to_end_and_disjoint_ids PASSED
============================== 17 passed in 21.35s ==============================
```

---

## 6. Limitations & Handoff to M5 (Due 2027-01-10)

- **Simulation Scope:** The drop-win probability and proxy cost model are transparent analytical approximations, not real retail conversion telemetry.
- **Hardening Scope:** Only the supervised Random Forest was retrained across rounds; unsupervised models (`Isolation Forest`, `Autoencoder`) were kept intentionally static to measure zero-shot transferability.
- **Next Steps (M5 — End-to-End Integration):**
  1. Integrate **SHAP** explanations across TP, TN, **False Positives**, and **False Negatives** (and test whether SHAP reveals easy-to-spoof vs. constrained features).
  2. Build the unified end-to-end **Jupyter Notebook** demonstration covering baseline → Autoencoder → 3-round arms race → SHAP → Meta-AI human review casebook.
