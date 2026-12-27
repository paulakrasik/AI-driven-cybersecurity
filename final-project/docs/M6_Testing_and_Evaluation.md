# Milestone 6 (M6) — Comprehensive Testing & Evaluation: Normal/Abnormal Stress Scenarios, Strict Calibration Audit, Framework Coverage & Blind Human Oversight

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-27
- **Execution Environment:** Python `3.12.16` (CPU-only, Windows), pinned dependencies in [`requirements.txt`](../requirements.txt) & [`requirements-lock.txt`](../requirements-lock.txt).
- **Safety Boundary:** 100% isolated local synthetic simulation across 24 disjoint launch drops (`drop_01`–`drop_24`); zero live retail interaction, zero real customer data, zero autonomous permanent bans.
- **Reproducibility Status:** All tables, confidence intervals, measured CPU timings, blind analyst queues, SHA-256 JSONL audit logs, and figures below were generated directly by `python -m src.run_m6_evaluation` and reconciled programmatically by `pytest -v`.

---

## Executive Summary & Traceability to Course M6 Rubric + V15 Instructor Notes

| Requirement / Instructor Note | M6 Implementation & Evidence | Verified Outcome |
|---|---|---|
| **M6 Course Rubric:** Test normal & abnormal scenarios; report suitable metrics, evidence, limitations & human oversight | 7-scenario normal/abnormal evaluation suite (`drop_11`–`drop_24`, 11,200 test sessions, zero overlap with `drop_01`–`drop_10`), 95% bootstrap CIs (`B=500`), 3-tier asymmetric-cost triage, and 4 blind-reviewed abnormal cases ([`src/evaluation.py`](../src/evaluation.py)). | Quantifies both strengths (**F1 `0.9453` ID**, **`0.9611` cred-stuffing**, **2.5× lower benign-surge FPR**) and honest failure boundaries (**`S5` zero-day residential-proxy stealth** recall collapse to `0.0589`–`0.1089`; **`S7` slow-drip** economic sellout collapse to `0.0850` win rate). |
| **V15 M3/M5 Calibration Note:** Fix strict calibration bound (`17/826=2.06%`, `42/826=5.08%` under inclusive `>=`) or document tolerance | Added `calibrate_threshold_strict_fpr` in [`src/calibration.py`](../src/calibration.py) and audited all 4 models in [`results/m6_strict_calibration_audit.csv`](../results/m6_strict_calibration_audit.csv). | Enforces **strict `<= 2.0%` (`16/826 = 0.0194`)** and **strict `<= 5.0%` (`41/826 = 0.0496`)** across all 4 models with zero holdout F1 degradation; documents exact `+1/826 (+0.12%)` discrete inclusive-quantile tolerance for frozen M3/M4 baselines. |
| **V15 M2 Note #1:** Confirm official taxonomy mapping IDs | Verified exact official IDs/names for MITRE ATT&CK, MITRE ATLAS, and OWASP OAT v1.2 ([`results/m6_verified_taxonomy_registry.json`](../results/m6_verified_taxonomy_registry.json)) + quantitative 7-scenario coverage audit ([`results/m6_framework_coverage_audit.csv`](../results/m6_framework_coverage_audit.csv)). | Proves empirically that ATT&CK covers **`0.0000` (0%)** of `S5`/`S7` stealth scalpers and **`0.0000`** of `casual_buyer` humans, while selectively firing `T1110.004` (`hypothesis_only`) on **`0.8313`** of `S6` credential-stuffing bots. |
| **V15 M2 Note #2:** Distinguish simulated throughput estimates from measured performance | Replaced M2's unmeasured `<5 ms/batch` estimate with a repeated local wall-clock CPU benchmark ([`results/m6_cpu_latency_benchmark.csv`](../results/m6_cpu_latency_benchmark.csv)). | Measured 1,000-session single-threaded CPU median latency: Rule `0.556 ms`, Autoencoder `1.118 ms`, Random Forest `18.870 ms` (`52,994.5` sess/s), Isolation Forest `23.676 ms`; selective TreeSHAP (100 triage sessions) `63.485 ms` (`1,575.2` sess/s). |
| **Blind Human Oversight:** Preserve ground-truth separation during analyst review | Exported strictly label-blind analyst queue ([`results/m6_blind_analyst_review_queue.json`](../results/m6_blind_analyst_review_queue.json)) separated from post-decision audit key ([`results/m6_human_oversight_stress_audit.json`](../results/m6_human_oversight_stress_audit.json)) & JSONL trail. | Automated test asserts **zero** ground-truth keys (`label`, `population`, `sub_population`) appear inside the analyst-facing review queue; `0` autonomous bans executed across all 11,200 evaluated sessions. |

---

## 1. Strict vs. Inclusive Calibration Bound Audit

In M3/M4, `calibrate_threshold_for_fpr` used `np.quantile(human_scores, 1 - alpha, method="higher")` paired with inclusive `score >= threshold`. On `calibration.csv` ($N_{\text{human}} = 826$), this boundary-inclusive rule flagged `17/826 = 0.0206` at $\alpha=0.02$ and `42/826 = 0.0508` at $\alpha=0.05$ (exact discrete off-by-one tolerance of $+1/826 = +0.0012$).

In M6, `calibrate_threshold_strict_fpr` selects the exact order statistic allowing at most $\lfloor N \cdot \alpha \rfloor$ calibration false positives (`16/826 = 0.0194` and `41/826 = 0.0496`) using `np.nextafter` to break boundary ties strictly. Source: [`results/m6_strict_calibration_audit.csv`](../results/m6_strict_calibration_audit.csv).

| Model | Budget ($\alpha$) | Calibration Mode | Threshold | Cal Human FP / 826 | Cal Human FPR | Strict Bound ($\le \alpha$) | Holdout ID F1 | Holdout ID FPR | Holdout OOD F1 | Holdout OOD FPR |
|---|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| Rule Baseline | 0.02 | `m3_inclusive_quantile` | 0.319627 | 17 | 0.0206 | No | 0.8118 | 0.0293 | 0.3694 | 0.0755 |
| Rule Baseline | 0.02 | **`m6_strict_bound`** | 0.319627 | **16** | **0.0194** | **Yes** | 0.8118 | 0.0293 | 0.3694 | 0.0755 |
| Rule Baseline | 0.05 | `m3_inclusive_quantile` | 0.275809 | 42 | 0.0508 | No | 0.8396 | 0.0594 | 0.4198 | 0.1436 |
| Rule Baseline | 0.05 | **`m6_strict_bound`** | 0.275809 | **41** | **0.0496** | **Yes** | 0.8396 | 0.0594 | 0.4198 | 0.1436 |
| Isolation Forest | 0.02 | **`m6_strict_bound`** | 0.478621 | **16** | **0.0194** | **Yes** | 0.7715 | 0.0248 | 0.3533 | 0.0460 |
| Isolation Forest | 0.05 | **`m6_strict_bound`** | 0.407207 | **41** | **0.0496** | **Yes** | 0.7786 | 0.0780 | 0.4064 | 0.1188 |
| Autoencoder | 0.02 | **`m6_strict_bound`** | 0.683904 | **16** | **0.0194** | **Yes** | 0.6521 | 0.0195 | 0.3267 | 0.0313 |
| Autoencoder | 0.05 | **`m6_strict_bound`** | 0.532676 | **41** | **0.0496** | **Yes** | 0.7060 | 0.0576 | 0.4059 | 0.0764 |
| Random Forest | 0.02 | `m3_inclusive_quantile` | 0.596254 | 17 | 0.0206 | No | 0.9417 | 0.0239 | 0.7346 | 0.0295 |
| Random Forest | 0.02 | **`m6_strict_bound`** | 0.596254 | **16** | **0.0194** | **Yes** | 0.9417 | 0.0239 | 0.7346 | 0.0295 |
| Random Forest | 0.02 | `m5_split_conformal_ucb` | 0.695028 | **10** | **0.0121** | **Yes** | 0.9317 | 0.0115 | 0.6650 | 0.0129 |
| Random Forest | 0.05 | `m3_inclusive_quantile` | 0.418746 | 42 | 0.0508 | No | 0.9297 | 0.0541 | 0.7930 | 0.0958 |
| Random Forest | 0.05 | **`m6_strict_bound`** | 0.418746 | **41** | **0.0496** | **Yes** | 0.9297 | 0.0541 | 0.7930 | 0.0958 |
| Random Forest | 0.05 | **`m5_split_conformal_ucb`** | 0.491691 | **31** | **0.0375** | **Yes** | **0.9406** | **0.0399** | 0.7883 | **0.0589** |

---

## 2. Seven-Scenario Normal & Abnormal Stress Evaluation (`drop_11`–`drop_24`)

All detectors were trained **strictly on `train.csv` (`drop_01`–`drop_04`)** and thresholded **strictly on `calibration.csv` (`drop_05`–`drop_06`)**. Evaluation spans **7 disjoint normal and abnormal scenarios** (1,600 sessions each = 11,200 test sessions; zero entity/drop overlap across all 24 drops `drop_01`–`drop_24`):

| Scenario ID | Drops | Regime | Human / Bot Split | Operational Stress Tested |
|---|---|---|---|---|
| `S1_normal_id_holdout` | `drop_11`–`drop_12` | **Normal (ID)** | 70.5% / 29.5% | Locked-box baseline generalization (`seed=2027`) |
| `S2_benign_flash_surge` | `drop_15`–`drop_16` | **Abnormal (FP Surge)** | **95.1% / 4.9%** (40% anxious, 25% shared NAT) | Base-rate fallacy & false-positive customer harm during viral drop hype |
| `S3_ood_flash_drop` | `drop_13`–`drop_14` | **Abnormal (OOD Shift)** | 67.9% / 32.1% (`stealth_scalper_ood`) | Unseen OOD sub-population shift (`seed=2027`) |
| `S4_extreme_bot_flood` | `drop_17`–`drop_18` | **Abnormal (Bot Flood)** | **29.0% / 71.0%** (40% naive, 30% OOD stealth) | High-volume attack saturation & analyst queue backlog |
| `S5_residential_proxy_stealth` | `drop_19`–`drop_20` | **Abnormal (Zero-Day Stealth)** | 65.0% / 35.0% (1–2 accts/IP, anti-detect headers) | Unseen well-funded residential-proxy adversary against static models |
| `S6_credential_stuffing_burst` | `drop_21`–`drop_22` | **Abnormal (Auth Abuse)** | 70.0% / 30.0% (high `failed_logins` + shared IPs) | Multi-account credential stuffing & selective ATT&CK `T1110.004` evidence |
| `S7_slow_drip_low_and_slow` | `drop_23`–`drop_24` | **Abnormal (Low-and-Slow)** | 70.0% / 30.0% (human RPM, ~17.3s checkout) | Behavioral mimicry limit vs. flash-drop sellout utility collapse |

### 2.1 Detector & Calibration Performance Across All 7 Scenarios

Source: [`results/m6_scenario_stress_matrix.csv`](../results/m6_scenario_stress_matrix.csv).

| Scenario | Detector / Policy | Precision | Recall (All) | F1 | PR-AUC | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_normal_id_holdout` | Rule Baseline | 0.8534 | 0.8263 | 0.8396 | 0.9412 | 0.0594 | 0.3299 | 0.0169 |
| `S1_normal_id_holdout` | Isolation Forest | 0.8022 | 0.7564 | 0.7786 | 0.9024 | 0.0780 | 0.1598 | 0.2416 |
| `S1_normal_id_holdout` | Autoencoder | 0.8184 | 0.6208 | 0.7060 | 0.8355 | 0.0576 | 0.0464 | 0.2022 |
| `S1_normal_id_holdout` | RF Standard (5%) | 0.8836 | 0.9809 | 0.9297 | 0.9891 | 0.0541 | 0.1753 | 0.1517 |
| `S1_normal_id_holdout` | RF Conformal UCB | 0.9107 | 0.9725 | 0.9406 | 0.9891 | 0.0399 | 0.1237 | 0.1180 |
| `S1_normal_id_holdout` | **RF Subgroup-Aware** | **0.9566** | 0.9343 | **0.9453** | 0.9891 | **0.0177** | 0.0670 | 0.0393 |
| `S2_benign_flash_surge` | Rule Baseline | 0.1410 | 0.5513 | 0.2245 | 0.5056 | 0.1721 | 0.3699 | 0.0397 |
| `S2_benign_flash_surge` | Autoencoder | 0.3200 | 0.5128 | 0.3941 | 0.3817 | 0.0558 | 0.0421 | 0.1241 |
| `S2_benign_flash_surge` | RF Standard (5%) | 0.2731 | 0.9103 | 0.4201 | 0.7138 | 0.1242 | 0.1714 | 0.1861 |
| `S2_benign_flash_surge` | RF Conformal UCB | 0.3110 | 0.8333 | 0.4530 | 0.7138 | 0.0946 | 0.1338 | 0.1365 |
| `S2_benign_flash_surge` | **RF Subgroup-Aware** | **0.4242** | 0.7179 | **0.5333** | 0.7138 | **0.0499** | 0.0797 | 0.0571 |
| `S2_benign_flash_surge` | **Hybrid RF+AE Subgroup** | **0.4775** | 0.6795 | **0.5608** | 0.7126 | **0.0381** | **0.0526** | **0.0571** |
| `S3_ood_flash_drop` | RF Standard (5%) | 0.7961 | 0.7899 | 0.7930 | 0.8983 | 0.0958 | 0.1440 | 0.1984 |
| `S3_ood_flash_drop` | RF Conformal UCB | 0.8545 | 0.7315 | 0.7883 | 0.8983 | 0.0589 | 0.0890 | 0.1215 |
| `S3_ood_flash_drop` | **RF Subgroup-Aware** | **0.9226** | 0.5798 | 0.7121 | 0.8983 | **0.0230** | **0.0288** | **0.0567** |
| `S4_extreme_bot_flood` | Autoencoder | 0.9630 | 0.5960 | 0.7363 | 0.9425 | 0.0560 | 0.0280 | 0.1589 |
| `S4_extreme_bot_flood` | RF Standard (5%) | 0.9517 | 0.8671 | 0.9074 | 0.9849 | 0.1078 | 0.1678 | 0.2430 |
| `S4_extreme_bot_flood` | RF Conformal UCB | 0.9613 | 0.8301 | 0.8909 | 0.9849 | 0.0819 | 0.1399 | 0.1682 |
| `S4_extreme_bot_flood` | **RF Subgroup-Aware** | **0.9841** | 0.7632 | 0.8597 | 0.9849 | **0.0302** | **0.0490** | **0.0654** |
| `S5_residential_proxy_stealth` | Autoencoder | 0.3750 | 0.0589 | 0.1019 | 0.3913 | 0.0529 | 0.0421 | 0.1535 |
| `S5_residential_proxy_stealth` | RF Standard (5%) | 0.3910 | **0.1089** | 0.1704 | 0.4611 | 0.0913 | 0.1748 | 0.1860 |
| `S5_residential_proxy_stealth` | RF Conformal UCB | 0.3267 | **0.0589** | 0.0998 | 0.4611 | 0.0654 | 0.1294 | 0.1302 |
| `S5_residential_proxy_stealth` | RF Subgroup-Aware | 0.3542 | **0.0304** | 0.0559 | 0.4611 | **0.0298** | 0.0583 | 0.0605 |
| `S6_credential_stuffing_burst` | Rule Baseline | 0.8824 | 1.0000 | 0.9375 | 0.9988 | 0.0571 | 0.2601 | 0.0303 |
| `S6_credential_stuffing_burst` | Isolation Forest | 0.8759 | 1.0000 | 0.9339 | 0.9979 | 0.0607 | 0.0897 | 0.2273 |
| `S6_credential_stuffing_burst` | RF Standard (5%) | 0.8755 | 0.9958 | 0.9318 | 0.9952 | 0.0607 | 0.1525 | 0.1667 |
| `S6_credential_stuffing_burst` | RF Conformal UCB | 0.9030 | 0.9896 | 0.9443 | 0.9952 | 0.0455 | 0.1121 | 0.1263 |
| `S6_credential_stuffing_burst` | **RF Subgroup-Aware** | **0.9456** | **0.9771** | **0.9611** | 0.9952 | **0.0241** | **0.0538** | **0.0758** |
| `S7_slow_drip_low_and_slow` | Autoencoder | 0.3016 | 0.0396 | 0.0700 | 0.3215 | 0.0393 | 0.0653 | 0.1419 |
| `S7_slow_drip_low_and_slow` | RF Standard (5%) | 0.0411 | **0.0063** | 0.0108 | 0.3011 | 0.0625 | 0.1859 | 0.2129 |
| `S7_slow_drip_low_and_slow` | RF Conformal UCB | 0.0476 | **0.0042** | 0.0077 | 0.3011 | 0.0357 | 0.1156 | 0.1097 |
| `S7_slow_drip_low_and_slow` | RF Subgroup-Aware | 0.0000 | **0.0000** | 0.0000 | 0.3011 | **0.0143** | 0.0302 | 0.0645 |

![M6 Scenario Stress Matrix](../results/figures/m6_scenario_stress_matrix.png)

### 2.2 Statistical Uncertainty — 95% Non-Parametric Bootstrap Confidence Intervals (`B = 500`)

Source: [`results/m6_bootstrap_confidence_intervals.csv`](../results/m6_bootstrap_confidence_intervals.csv) (Random Forest Conformal UCB `0.4917` vs. Subgroup-Aware `0.6300`).

| Scenario | Strategy | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | Human FPR [95% CI] |
|---|---|---:|---:|---:|---:|
| `S1_normal_id_holdout` | `rf_conformal_ucb` | 0.9109 [0.8872, 0.9353] | 0.9725 [0.9582, 0.9870] | 0.9406 [0.9254, 0.9550] | 0.0397 [0.0296, 0.0507] |
| `S1_normal_id_holdout` | `rf_subgroup_aware` | 0.9569 [0.9374, 0.9746] | 0.9345 [0.9103, 0.9554] | 0.9455 [0.9294, 0.9596] | 0.0176 [0.0098, 0.0257] |
| `S2_benign_flash_surge` | `rf_conformal_ucb` | 0.3103 [0.2474, 0.3716] | 0.8361 [0.7531, 0.9140] | 0.4517 [0.3790, 0.5215] | 0.0948 [0.0814, 0.1102] |
| `S2_benign_flash_surge` | `rf_subgroup_aware` | 0.4272 [0.3447, 0.5135] | 0.7207 [0.6284, 0.8146] | 0.5352 [0.4541, 0.6126] | 0.0499 [0.0396, 0.0607] |
| `S3_ood_flash_drop` | `rf_conformal_ucb` | 0.8532 [0.8213, 0.8842] | 0.7313 [0.6962, 0.7689] | 0.7874 [0.7574, 0.8135] | 0.0595 [0.0456, 0.0749] |
| `S3_ood_flash_drop` | `rf_subgroup_aware` | 0.9231 [0.8926, 0.9529] | 0.5792 [0.5379, 0.6232] | 0.7115 [0.6758, 0.7477] | 0.0228 [0.0139, 0.0313] |
| `S4_extreme_bot_flood` | `rf_subgroup_aware` | 0.9840 [0.9755, 0.9911] | 0.7625 [0.7374, 0.7900] | 0.8591 [0.8419, 0.8756] | 0.0303 [0.0164, 0.0453] |
| `S5_residential_proxy_stealth` | `rf_conformal_ucb` | 0.3269 [0.2392, 0.4163] | 0.0589 [0.0400, 0.0776] | 0.0997 [0.0690, 0.1303] | 0.0653 [0.0510, 0.0795] |
| `S6_credential_stuffing_burst` | `rf_subgroup_aware` | 0.9451 [0.9247, 0.9642] | 0.9774 [0.9627, 0.9895] | 0.9609 [0.9477, 0.9728] | 0.0243 [0.0153, 0.0332] |
| `S7_slow_drip_low_and_slow` | `rf_conformal_ucb` | 0.0439 [0.0000, 0.1111] | 0.0039 [0.0000, 0.0104] | 0.0071 [0.0000, 0.0190] | 0.0361 [0.0249, 0.0462] |

---

## 3. Operational 3-Tier Triage, Alert Fatigue & Asymmetric Cost Analysis

Comparing the **M3/M4 Standard Policy** ($\tau_{\text{low}}=0.4187$, $\tau_{\text{high}}=0.5963$) against the **M5/M6 Calibrated Policy** ($\tau_{\text{low}}=0.4917$ Conformal UCB, $\tau_{\text{high}}=0.6300$ Subgroup-Aware) across all 7 scenarios. Asymmetric cost weights wrongly challenging a human at $w_{\text{FP}} \in \{1, 5, 10\}$, routing a human to manual review at $0.25 \cdot w_{\text{FP}}$, and allowing a bot at $w_{\text{FN}} = 1$.

Source: [`results/m6_triage_and_asymmetric_cost.csv`](../results/m6_triage_and_asymmetric_cost.csv).

| Scenario | Policy | Review Alerts / 1k | Human Challenge FP Rate | Bot Contained Rate | Unmitigated Bot Speed Win | **Effective Bot Win Rate** | Cost / 1k (5:1 FP:FN) | **Cost / 1k (10:1 FP:FN)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_normal_id_holdout` | `m3_standard_policy` | 33.1 | 0.0239 | 0.9809 | 0.7670 | 0.0023 | 116.56 | 227.50 |
| `S1_normal_id_holdout` | **`m5_calibrated_policy`** | **26.9** | **0.0177** | 0.9725 | 0.7670 | 0.0042 | **90.16** | **172.19** |
| `S2_benign_flash_surge` | `m3_standard_policy` | 71.2 | 0.0565 | 0.9103 | 0.6932 | 0.0269 | 353.59 | 702.81 |
| `S2_benign_flash_surge` | **`m5_calibrated_policy`** | **48.1** | **0.0499** | 0.8333 | 0.6932 | 0.0690 | **298.75** | **589.38** |
| `S3_ood_flash_drop` | `m3_standard_policy` | 100.6 | 0.0295 | 0.7899 | 0.6083 | 0.0831 | 223.75 | 380.00 |
| `S3_ood_flash_drop` | **`m5_calibrated_policy`** | **73.1** | **0.0230** | 0.7315 | 0.6083 | 0.1116 | **194.84** | **303.44** |
| `S4_extreme_bot_flood` | `m3_standard_policy` | 81.2 | 0.0345 | 0.8671 | 0.7441 | 0.0493 | 170.94 | 247.50 |
| `S4_extreme_bot_flood` | **`m5_calibrated_policy`** | **62.5** | **0.0302** | 0.8301 | 0.7441 | 0.0683 | 183.12 | **245.62** |
| `S5_residential_proxy_stealth` | `m3_standard_policy` | 56.9 | 0.0394 | 0.1089 | 0.3783 | 0.3153 | 482.19 | 652.50 |
| `S5_residential_proxy_stealth` | **`m5_calibrated_policy`** | **33.1** | **0.0298** | 0.0589 | 0.3783 | **0.3431** | **455.16** | **580.94** |
| `S6_credential_stuffing_burst` | `m3_standard_policy` | 25.0 | 0.0295 | 0.9958 | 0.7435 | 0.0016 | 131.72 | 262.19 |
| `S6_credential_stuffing_burst` | **`m5_calibrated_policy`** | **18.8** | **0.0241** | 0.9896 | 0.7435 | 0.0053 | **106.25** | **209.38** |
| `S7_slow_drip_low_and_slow` | `m3_standard_policy` | 31.9 | 0.0196 | 0.0063 | **0.0858** | 0.0844 | 404.38 | 510.62 |
| `S7_slow_drip_low_and_slow` | **`m5_calibrated_policy`** | **16.2** | **0.0143** | 0.0042 | **0.0858** | **0.0850** | **367.50** | **436.25** |

![M6 Operational Triage and Asymmetric Cost](../results/figures/m6_triage_and_asymmetric_cost.png)

### Key Operational & Security Conclusions
1. **Calibrated Policy Dominates Under Realistic E-Commerce FP Penalties:** `m5_calibrated_policy` strictly lowers `human_challenge_fp_rate` and cuts analyst manual review backlog by **19%–49%** in **all 7/7 scenarios**, achieving lower expected asymmetric cost in **7/7 scenarios at 10:1 FP:FN** and **6/7 scenarios at 5:1 FP:FN** (only slightly higher at 5:1 on `S4` where 71% of traffic is malicious).
2. **Honest Zero-Day Failure Mode (`S5_residential_proxy_stealth`):** Against a well-funded zero-day adversary combining residential proxies (`1–2` accounts/IP), anti-detect headers, and moderate ~10.5s checkouts, static-trained behavioral detectors miss `89%–94%` of bots (`effective_bot_win_rate = 0.3431`). Defending against `S5` strictly requires **continual adversarial hardening (M4 arms-race loop)** plus **independent out-of-band signals** (cryptographic device attestation, payment-instrument graph analysis, account age).
3. **Economic Self-Deterrence of Extreme Stealth (`S7_slow_drip_low_and_slow`):** While a slow-drip bot can mimic human browsing cleanly enough to evade behavioral ML (`recall = 0.0042`), doing so collapses its unmitigated sellout-win probability to **`0.0858`** (`effective_bot_win_rate = 0.0850` vs. `0.7670` in `S1`) — confirming that the flash-launch sellout clock imposes a real physical lower bound on profitable bot stealth.

---

## 4. Verified Taxonomy Registry & Empirical Framework Coverage Audit

### 4.1 Verified Official Taxonomy Identifiers

Source: [`results/m6_verified_taxonomy_registry.json`](../results/m6_verified_taxonomy_registry.json).

| Framework | Verified ID | Official Name | Tactic / Category | Operational Applicability |
|---|---|---|---|---|
| MITRE ATT&CK (Enterprise) | `T1110.004` | Brute Force: Credential Stuffing | `TA0006` — Credential Access | Conditional (`hypothesis_only` when `failed_logins >= 3` & `accounts_per_ip >= 3`; requires IdP/breach-list corroboration) |
| MITRE ATT&CK (Enterprise) | `T1119` | Automated Collection | `TA0009` — Collection | Weak analogy (post-compromise harvesting; conservatively gated at `RPM >= 35` & `CV <= 0.25`) |
| MITRE ATT&CK (Enterprise) | `T1078` | Valid Accounts | `TA0001` — Initial Access | Not asserted from session telemetry alone (cannot separate created vs. compromised accounts) |
| MITRE ATLAS | `AML.T0040` | ML Model Inference API Access | ML Model Access | Direct fit (black-box score probing in adversarial arms race) |
| MITRE ATLAS | `AML.T0015` | Evade ML Model | Defense Evasion | Direct fit (behavioral mimicry pushing risk score below threshold) |
| MITRE ATLAS | `AML.T0043` | Craft Adversarial Data | ML Attack Staging | Direct fit (optimizing jitter/decoy/proxy profiles under sellout utility) |
| MITRE ATLAS | `AML.T0044` | Full ML Model Access | ML Model Access | Analytical governance risk (leaked analyst SHAP explanations) |
| OWASP Automated Threats (OAT v1.2) | `OAT-005` | Scalping | Business Logic Abuse | Primary operational fit |
| OWASP Automated Threats (OAT v1.2) | `OAT-021` | Denial of Inventory | Business Logic Abuse | Primary operational fit |
| OWASP Automated Threats (OAT v1.2) | `OAT-019` | Account Creation | Account / Identity Abuse | Direct operational fit (`accounts_per_ip >= 4`) |
| OWASP Automated Threats (OAT v1.2) | `OAT-008` | Credential Stuffing | Authentication Abuse | Direct operational fit on `S6` auth-abuse bursts |

### 4.2 Empirical 7-Scenario Framework Coverage Audit

Source: [`results/m6_framework_coverage_audit.csv`](../results/m6_framework_coverage_audit.csv).

| Scenario | Humans | Bots | ATT&CK Any (Bots) | ATT&CK `T1110.004` (Bots) | ATT&CK `T1119` (Bots) | ATT&CK Any (Humans) | ATT&CK (Casual Humans) | OWASP OAT Core (Bots) | OWASP `OAT-019` (Bots) | ATLAS Applicable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `S1_normal_id_holdout` | 1,128 | 472 | 0.5508 | 0.3136 | 0.4873 | 0.0142 | **0.0000** | 1.0000 | 0.8750 | No |
| `S2_benign_flash_surge` | 1,522 | 78 | 0.3974 | 0.1923 | 0.3590 | 0.0322 | **0.0000** | 1.0000 | 0.5769 | No |
| `S3_ood_flash_drop` | 1,086 | 514 | 0.2062 | 0.1109 | 0.1790 | 0.0359 | **0.0000** | 1.0000 | 0.4183 | Yes |
| `S4_extreme_bot_flood` | 464 | 1,136 | 0.5572 | 0.2843 | 0.5238 | 0.0323 | **0.0000** | 1.0000 | 0.6743 | Yes |
| `S5_residential_proxy_stealth` | 1,040 | 560 | **0.0000** | **0.0000** | **0.0000** | 0.0173 | **0.0000** | **1.0000** | 0.0179 | **Yes** |
| `S6_credential_stuffing_burst` | 1,120 | 480 | **0.8542** | **0.8313** | 0.1688 | 0.0161 | **0.0000** | **1.0000** | 0.8792 | No |
| `S7_slow_drip_low_and_slow` | 1,120 | 480 | **0.0000** | **0.0000** | **0.0000** | 0.0152 | **0.0000** | **1.0000** | 0.0271 | **Yes** |

![M6 Empirical Framework Coverage Gap](../results/figures/m6_framework_coverage_gap.png)

This audit provides direct empirical justification for Instructor M1/M2 guidance: Enterprise ATT&CK drops to **`0.0000`** coverage on stealth scalping (`S5`, `S7`) — where **OWASP OAT** (`1.0000`) and **MITRE ATLAS** are the accurate frameworks — while selectively flagging `T1110.004` (`0.8313`) when genuine credential-stuffing evidence appears (`S6`), with **`0.0000`** false ATT&CK triggers on `casual_buyer` humans across all 7 scenarios.

---

## 5. Measured Local CPU Performance Benchmark (Replacing M2 Estimates)

Per M2 feedback, measured wall-clock CPU performance is explicitly distinguished from earlier conceptual estimates (`<5 ms/batch`). Measurements were collected on a single CPU thread (`Python 3.12.16`, `n_runs = 20` after warmup for detectors, `n_runs = 10` for TreeSHAP).

Source: [`results/m6_cpu_latency_benchmark.csv`](../results/m6_cpu_latency_benchmark.csv).

| Pipeline Component | Batch Size | Runs | Mean (ms) | Median p50 (ms) | Tail p95 (ms) | Tail p99 (ms) | Measured Throughput (sessions/sec) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rule_baseline` | 1,000 | 20 | 0.596 | **0.556** | 0.887 | 0.959 | **1,797,429.7** |
| `autoencoder` | 1,000 | 20 | 1.215 | **1.118** | 1.669 | 1.803 | **894,574.4** |
| `random_forest` | 1,000 | 20 | 19.113 | **18.870** | 20.431 | 21.140 | **52,994.5** |
| `isolation_forest` | 1,000 | 20 | 24.084 | **23.676** | 29.153 | 30.898 | **42,237.5** |
| `treeshap_selective_10pct` | 100 | 10 | 64.422 | **63.485** | 69.052 | 69.896 | **1,575.2** |

![M6 Measured CPU Latency and Throughput](../results/figures/m6_latency_and_throughput.png)

**Engineering Insight:** On a standard laptop CPU with zero GPU acceleration, scoring 1,000 launch sessions takes **`18.870 ms` p50** (`20.431 ms` p95) for Random Forest and **`1.118 ms` p50** for the neural Autoencoder — comfortably exceeding real-time queue triage needs (`>50,000` sessions/sec). Because exact TreeSHAP is ~34× heavier per session (`63.485 ms` per 100 sessions), running SHAP **selectively on `HUMAN_REVIEW` and `RECOMMEND_CHALLENGE` sessions** (typically 5%–15% of queue volume) keeps total end-to-end batch latency under `~85 ms` per 1,000 sessions while preserving full analyst explainability.

---

## 6. Human Oversight Stress Metrics & Strictly Label-Blind Case Review

### 6.1 Scenario-Level Disagreement & Single-Source Blind-Spot Audit

Source: [`results/m6_oversight_stress_metrics.csv`](../results/m6_oversight_stress_metrics.csv).

| Scenario | Cross-Model Disagreement | Disagreement on Humans | Unanimous-ALLOW FN Rate (Bots) | RF `HUMAN_REVIEW` Sessions | RF `RECOMMEND_CHALLENGE` Sessions | Autonomous Bans Executed |
|---|---:|---:|---:|---:|---:|---:|
| `S1_normal_id_holdout` | 0.2444 | 0.1764 | 0.0127 | 43 | 461 | **0** |
| `S2_benign_flash_surge` | 0.3194 | 0.3108 | 0.0769 | 77 | 132 | **0** |
| `S3_ood_flash_drop` | 0.3862 | 0.2716 | 0.1751 | 117 | 323 | **0** |
| `S4_extreme_bot_flood` | 0.3194 | 0.2586 | 0.1171 | 100 | 881 | **0** |
| `S5_residential_proxy_stealth` | 0.1906 | 0.2135 | **0.8518** | 53 | 48 | **0** |
| `S6_credential_stuffing_burst` | 0.1913 | 0.1473 | **0.0000** | 30 | 496 | **0** |
| `S7_slow_drip_low_and_slow` | 0.1100 | 0.1375 | **0.9542** | 26 | 16 | **0** |

Notice that on `S5` (`0.8518`) and `S7` (`0.9542`), **all four models unanimously agreed `ALLOW` on the vast majority of evasive bots** — proving quantitatively why cross-model consensus over a single session log is *not* independent proof of benignity and why periodic post-drop FN auditing is mandatory.

### 6.2 Strictly Label-Blind Abnormal-Scenario Review Queue & Post-Decision Audit

To preserve true blind human review, [`results/m6_blind_analyst_review_queue.json`](../results/m6_blind_analyst_review_queue.json) strictly strips all ground-truth metadata (`label`, `population`, `sub_population`). Decisions were recorded strictly from telemetry, model disagreement, local TreeSHAP/AE-MSE explanations, and framework evidence, then audited offline in [`results/m6_human_oversight_stress_audit.json`](../results/m6_human_oversight_stress_audit.json) and [`results/m6_human_decisions_audit.jsonl`](../results/m6_human_decisions_audit.jsonl):

| Session ID | Scenario | RF / AE Scores | RAI Tier | Blind Analyst Decision | Post-Decision Offline Audit | Key Analytical Lesson |
|---|---|---|---|---|---|---|
| `drop_16_sess_00746` | `S2_benign_flash_surge` | `0.9328` / `0.2864` | `RECOMMEND_CHALLENGE` | **`reject`** | **FP** (`shared_nat_mobile`, `failed_logins=0`) | Strong cross-model disagreement (`AE=0.286`, `IF=0.302`) + `failed_logins=0` prevented blocking a legitimate shared-NAT shopper during drop hype (`SHA-256: 7345b346b0902aa3`). |
| `drop_20_bot_sess_00203` | `S5_residential_proxy_stealth` | `0.0001` / `0.0752` | `ALLOW` | **`escalate`** | **FN** (`stealth_residential_proxy`, win prob `0.0715`) | Post-drop FN audit exposed negative SHAP (`checkout_fill_sec=17.38s`, `-0.1296`; `accounts_per_ip=1`, `-0.1204`) overriding automation; escalated for retraining (`SHA-256: ca0c3350bffe6213`). |
| `drop_21_bot_sess_00099` | `S6_credential_stuffing_burst` | `0.9995` / `1.0000` | `RECOMMEND_CHALLENGE` | **`approve`** | **TP** (`credential_stuffing_scalper`, `failed_logins=7`, `T1110.004`) | Concordant high-risk telemetry (`accounts_per_ip=7`, `failed_logins=7`, `AE MSE 7.08`) justifies step-up challenge; `T1110.004` stays `hypothesis_only` pending IdP check (`SHA-256: f898b61aed6e061d`). |
| `drop_23_bot_sess_00155` | `S7_slow_drip_low_and_slow` | `0.0001` / `0.0836` | `ALLOW` | **`defer`** | **FN** (`slow_drip_mimicry_bot`, win prob `0.1320`) | Indistinguishable from a normal buyer on session telemetry alone (`checkout=16.17s`), but slow timing neutralizes flash-drop scalping profit; deferred to offline monitoring (`SHA-256: 8a83d2be841f1f1e`). |

---

## 7. Consolidated Limitations & Handoff to M7 (Release Candidate)

1. **Parametric Simulation Scope:** All 24 launch drops (`drop_01`–`drop_24`) are synthetic; while deliberately overlapping and scenario-disjoint, real e-commerce deployments require calibration on live storefront logs and A/B testing of customer conversion drop-off.
2. **Single-Telemetry Ceiling (`S5` & `S7`):** As empirically demonstrated in Section 2, any behavioral detector operating solely on 11 per-session HTTP/queue features has a fundamental observability ceiling against residential-proxy + anti-detect adversaries. Real production defense requires multi-source corroboration (TLS/JA4 telemetry, cryptographic device attestation, payment-instrument clustering, and historical account tenure).
3. **Single-Machine CPU Benchmark:** Measured CPU timings reflect a single Windows x86_64 Python `3.12.16` process without Kafka/network serialization overhead; production queue systems must also budget for network I/O and feature-store lookup latency.
4. **Automated Verification:** All **33 automated tests** (`pytest -v`) across M3–M6 — including strict calibration bound enforcement, 24-drop leakage isolation, blind-queue ground-truth exclusion, asymmetric-cost dominance, latency sanity, pinned dependencies, and 100% Markdown-to-CSV reconciliation across M3, M4, M5, and M6 — pass cleanly.
5. **Handoff to M7 (Release Candidate — Due 2027-01-24):** Freeze codebase, run clean-environment reproducibility check from `requirements-lock.txt`, assemble the unified draft final report (`report/`), and incorporate final instructor feedback before M8 presentation.
