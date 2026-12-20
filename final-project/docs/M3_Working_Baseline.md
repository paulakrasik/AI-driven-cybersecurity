# Milestone 3 (M3) — Working Baseline Pipeline, Evidence & Verification

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-20
- **Execution Environment:** Python 3.12.16 (CPU-only, Windows), `scikit-learn==1.10.0`, `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `pytest==9.2.0`
- **Reproducibility Status:** Executed end-to-end locally; all tables, JSON/CSV artifacts, figures, and test results below come directly from verified runs of `python -m src.run_baseline` and `pytest -v`.

---

## 1. Setup & Reproducible Execution

From `final-project/`:

```bash
# 1. Create virtual environment and install dependencies
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# (Or with standard pip: python -m venv .venv && pip install -r requirements.txt)

# 2. Run the full reproducible M3 baseline pipeline
.venv/Scripts/python.exe -m src.run_baseline

# 3. Run automated unit, leakage, calibration, and governance tests
.venv/Scripts/pytest.exe -v
```

---

## 2. Frozen Synthetic Dataset Inventory (Seed 42)

All splits are generated locally with `src/data_generator.py` using disjoint `drop_id`, `session_id`, `account_id`, and `ip_cluster_id` namespaces (verified automatically by `verify_no_leakage`). Full parameters and hashes are recorded in [`data/generation_config.json`](../data/generation_config.json) and [`data/data_manifest.json`](../data/data_manifest.json).

| Split File | Launch Drops | Total Rows | Humans (`label=0`) | Bots (`label=1`) | Sub-Population Breakdown | SHA-256 (first 12 hex) |
|---|---|---:|---:|---:|---|---|
| `data/train.csv` | `drop_01`–`drop_04` | 3,200 | 2,213 | 987 | casual: 1,526; anxious: 406; shared_nat: 281; naive_bot: 616; stealth_bot: 371 | `560428a09a4a` |
| `data/calibration.csv` | `drop_05`–`drop_06` | 1,200 | 826 | 374 | casual: 577; anxious: 121; shared_nat: 128; naive_bot: 243; stealth_bot: 131 | `59de585485d0` |
| `data/test_in_dist.csv` | `drop_07`–`drop_08` | 1,600 | 1,112 | 488 | casual: 760; anxious: 187; shared_nat: 165; naive_bot: 289; stealth_bot: 199 | `44193330855c` |
| `data/test_ood_drop.csv` | `drop_09`–`drop_10` | 1,600 | 1,066 | 534 | casual: 486; anxious: 344; shared_nat: 236; naive_bot: 151; stealth_ood: 383 | `31dbf2c7f207` |

![Feature Distributions Showing Human-Bot Overlap](../results/figures/feature_distributions.png)

---

## 3. Baseline Model Results (Equal Human-FPR Budgets)

All three M3 models — **Rule-Based Baseline**, **Isolation Forest** (unsupervised, trained strictly on `train` human sessions), and **Random Forest** (supervised, trained on all `train` sessions) — have their decision thresholds calibrated **exclusively on `calibration.csv` human sessions** to hit matched FPR budgets of **2% (Strict)** and **5% (Standard)**.

### 3.1 Seed 42 Results — Calibrated Thresholds & Performance (5% Standard FPR Budget)

Source: [`results/baseline_summary.csv`](../results/baseline_summary.csv) and [`results/baseline_metrics.json`](../results/baseline_metrics.json).

| Split | Model | Cal. Threshold | Precision | Recall (All Bots) | Recall (Simple) | Recall (Evasive) | F1 | PR-AUC | Human FPR (Overall) | FPR: Anxious Human | FPR: Shared NAT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `calibration` | Rule Baseline | 0.2758 | 0.8824 | 0.8422 | 1.0000 | 0.5496 | 0.8618 | 0.9567 | 0.0508 | 0.3058 | 0.0391 |
| `calibration` | Isolation Forest | 0.4072 | 0.8814 | 0.8342 | 1.0000 | 0.5267 | 0.8571 | 0.9415 | 0.0508 | 0.1240 | 0.1875 |
| `calibration` | Random Forest | 0.3424 | 0.8981 | 0.9893 | 1.0000 | 0.9695 | 0.9415 | 0.9932 | 0.0508 | 0.1901 | 0.1406 |
| **`test_in_dist`** | **Rule Baseline** | 0.2758 | 0.9150 | 0.8381 | 1.0000 | 0.6030 | 0.8749 | 0.9606 | **0.0342** | 0.1765 | 0.0303 |
| **`test_in_dist`** | **Isolation Forest** | 0.4072 | 0.8493 | 0.7971 | 1.0000 | 0.5025 | 0.8224 | 0.9297 | **0.0621** | 0.1123 | 0.2364 |
| **`test_in_dist`** | **Random Forest** | 0.3424 | 0.8667 | 0.9857 | 1.0000 | 0.9648 | 0.9223 | 0.9914 | **0.0665** | 0.1818 | 0.2303 |
| **`test_ood_drop`** | **Rule Baseline** | 0.2758 | 0.5994 | 0.3895 | 1.0000 | **0.1488** | 0.4722 | 0.6844 | **0.1304** | **0.3750** | 0.0424 |
| **`test_ood_drop`** | **Isolation Forest** | 0.4072 | 0.6398 | 0.3858 | 1.0000 | **0.1436** | 0.4813 | 0.6588 | **0.1088** | 0.1860 | 0.2203 |
| **`test_ood_drop`** | **Random Forest** | 0.3424 | 0.7949 | 0.8202 | 1.0000 | **0.7493** | 0.8074 | 0.9020 | **0.1060** | 0.1948 | 0.1949 |

### 3.2 Seed 42 Results — Strict 2% Human FPR Budget (Challenge Tier)

| Split | Model | Cal. Threshold | Precision | Recall (All Bots) | Recall (Evasive) | F1 | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.3196 | 0.9373 | 0.7357 | 0.3518 | 0.8243 | 0.0216 | 0.1230 | 0.0061 |
| `test_in_dist` | Isolation Forest | 0.4786 | 0.9282 | 0.7152 | 0.3015 | 0.8079 | 0.0243 | 0.0321 | 0.1152 |
| `test_in_dist` | Random Forest | 0.5912 | 0.9507 | 0.9488 | 0.8744 | 0.9497 | 0.0216 | 0.0749 | 0.0606 |
| `test_ood_drop` | Rule Baseline | 0.3196 | 0.7331 | 0.3240 | 0.0574 | 0.4494 | 0.0591 | 0.1744 | 0.0127 |
| `test_ood_drop` | Isolation Forest | 0.4786 | 0.8116 | 0.3146 | 0.0444 | 0.4534 | 0.0366 | 0.0640 | 0.0720 |
| `test_ood_drop` | Random Forest | 0.5912 | 0.9023 | 0.6573 | 0.5222 | 0.7606 | 0.0356 | 0.0727 | 0.0551 |

### 3.3 Five-Seed Stability Summary (`42, 101, 202, 303, 404`, 5% FPR Budget)

Source: [`results/multi_seed_summary.csv`](../results/multi_seed_summary.csv).

| Split | Model | Precision (Mean ± Std) | Recall All Bots | Recall Evasive | F1 | Human FPR |
|---|---|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.8852 ± 0.0255 | 0.8248 ± 0.0150 | 0.5466 ± 0.0475 | 0.8537 ± 0.0142 | 0.0451 ± 0.0099 |
| `test_in_dist` | Isolation Forest | 0.8588 ± 0.0113 | 0.7795 ± 0.0141 | 0.4298 ± 0.0430 | 0.8171 ± 0.0066 | 0.0543 ± 0.0072 |
| `test_in_dist` | Random Forest | 0.8713 ± 0.0212 | 0.9886 ± 0.0023 | 0.9707 ± 0.0051 | 0.9261 ± 0.0116 | 0.0619 ± 0.0120 |
| `test_ood_drop` | Rule Baseline | 0.6215 ± 0.0372 | 0.3793 ± 0.0318 | 0.1577 ± 0.0264 | 0.4704 ± 0.0300 | 0.1178 ± 0.0221 |
| `test_ood_drop` | Isolation Forest | 0.6723 ± 0.0282 | 0.3600 ± 0.0304 | 0.1317 ± 0.0132 | 0.4684 ± 0.0287 | 0.0888 ± 0.0120 |
| `test_ood_drop` | Random Forest | 0.7964 ± 0.0242 | 0.8309 ± 0.0385 | 0.7715 ± 0.0463 | 0.8126 ± 0.0169 | 0.1078 ± 0.0171 |

![Model Comparison ID vs OOD](../results/figures/model_comparison_fpr_budget.png)

![Risk Score Overlap Across Sub-Populations](../results/figures/score_distributions.png)

---

## 4. Key Analytical Findings from M3 Baseline

1. **Simple bots are trivial; evasive bots expose model limits.** Every model detects 100% of `naive_scalper` sessions across all splits and seeds. Under the unseen OOD launch (`test_ood_drop`), however, evasive-bot recall at the 5% budget collapses to **14.9%** (Rules), **14.4%** (Isolation Forest), and drops sharply from **96.5% to 74.9%** (Random Forest; **52.2%** at the strict 2% budget).
2. **Overall FPR hides severe sub-population harm.** While `casual_buyer` FPR stays near **0.0%–1.2%**, edge-case legitimate shoppers bear almost all false positives:
   - Rule Baseline flags **17.7% (ID) → 37.5% (OOD)** of `anxious_refresher` human fans because static speed/ratio rules confuse frantic F5 refreshing with bots.
   - Isolation Forest flags **23.6% (ID) / 22.0% (OOD)** of `shared_nat_mobile` buyers because shared IP clusters look statistically unusual relative to typical 1-account-per-IP humans.
3. **Threshold calibration drifts under distribution shift.** Thresholds strictly calibrated to `≤ 5%` human FPR on `calibration.csv` drift to **10.6%–13.0%** realized human FPR on `test_ood_drop.csv` when launch urgency rises. This empirically motivates both **periodic recalibration** and **non-autonomous RAI governance**.

---

## 5. Sample Inputs, Outputs & Meta-AI Human Review Walkthrough

Full sample inputs/outputs are saved in [`results/sample_predictions.csv`](../results/sample_predictions.csv) and [`results/sample_review_queue.json`](../results/sample_review_queue.json) (16 structured cases spanning ID and OOD). Below are three concrete observed cases demonstrating Meta-AI verification, challenge, and Decision Sovereignty:

### Case A — Borderline Human Trap (`drop_07_sess_00552`, `test_in_dist`, Ground Truth: Human `shared_nat_mobile`)
- **Observed Telemetry:** `accounts_per_ip = 7.0` ($z = +2.65$ vs. human mean `2.03`), `checkout_fill_sec = 8.47 s`, `requests_per_min = 16.6`, `page_seq_entropy = 1.85`, `failed_logins = 0`, `header_anomaly_score = 0.11`.
- **Model Scores (5% threshold):** Rule Baseline = `0.1842` (Allow), Isolation Forest = `0.2250` (Allow), Random Forest = `0.4966` (Flagged → **`HUMAN_REVIEW`** tier; `cross_model_disagreement = True`).
- **Meta-AI Verification & Analyst Decision:** Only `accounts_per_ip` deviates strongly; browsing entropy, timing, and header score look completely human. Consistent with university/office NAT. **Governed Decision:** `request_more_evidence` (check payment instrument uniqueness / device attestation; do NOT block).

### Case B — High-Risk False Positive (`drop_07_sess_00458`, `test_in_dist`, Ground Truth: Human `anxious_refresher`)
- **Observed Telemetry:** `direct_checkout_ratio = 0.6535`, `unique_pages_ratio = 0.1344`, `checkout_fill_sec = 8.72 s`, `header_anomaly_score = 0.3701`, `accounts_per_ip = 3.0`, `failed_logins = 0`, `requests_per_min = 15.5`.
- **Model Scores:** Rule Baseline = `0.1936` (Allow), Isolation Forest = `0.3765` (Allow), Random Forest = `0.9350` (**`RECOMMEND_CHALLENGE`**; `autonomous_ban_permitted = False`).
- **Meta-AI Challenge:** Despite RF emitting **0.9350**, both Rule Baseline and Isolation Forest disagree, and `requests_per_min` (`15.5`) plus `failed_logins` (`0`) contradict aggressive bot automation. Treating `0.935` as a calibrated 93.5% probability of malice would wrongly ban a legitimate buyer using browser autofill and a privacy extension. **Governed Decision:** `reject` permanent block; at most issue a reversible step-up challenge or `request_more_evidence`.

### Case C — Missed-Event Audit Sample / False Negative (`drop_07_sess_00723`, `test_in_dist`, Ground Truth: `stealth_scalper` Bot)
- **Observed Telemetry:** `requests_per_min = 21.8`, `inter_req_cv = 0.47`, `page_seq_entropy = 0.97` ($z = -1.80$), `checkout_fill_sec = 14.87 s`, `accounts_per_ip = 2.0`, `header_anomaly_score = 0.11`.
- **Model Scores:** Rule Baseline = `0.1207` (Allow), Isolation Forest = `0.1700` (Allow), Random Forest = `0.2010` (Allow). **All three models unanimously agreed `ALLOW`.**
- **Meta-AI Reflection:** Unanimous agreement across three detectors reading the *same* session telemetry did **not** guarantee benignity. By throttling checkout and spoofing headers/jitter, the evasive bot blended into normal traffic. Including random low-score sessions in post-drop audit queues is necessary to surface blind spots and feed verified labels into M4–M5 adversarial retraining.

---

## 6. Automated Verification (`pytest`)

All 13 automated tests in `tests/` passed cleanly on 2026-12-20:

```text
tests/test_data_generator.py::test_deterministic_generation PASSED
tests/test_data_generator.py::test_different_seeds_produce_distinct_features PASSED
tests/test_data_generator.py::test_schema_and_finite_values PASSED
tests/test_data_generator.py::test_zero_scenario_and_entity_leakage PASSED
tests/test_data_generator.py::test_leakage_guard_catches_overlap PASSED
tests/test_data_generator.py::test_ood_split_contains_unseen_stealth_variant PASSED
tests/test_governance.py::test_rai_router_never_allows_autonomous_ban PASSED
tests/test_governance.py::test_attack_mapping_not_forced_on_normal_human PASSED
tests/test_governance.py::test_review_queue_includes_missed_events_and_fp_cases PASSED
tests/test_governance.py::test_human_decision_validation PASSED
tests/test_pipeline.py::test_preprocessor_rejects_nan_and_unfitted PASSED
tests/test_pipeline.py::test_models_output_bounded_scores_and_meet_calibration_budget PASSED
tests/test_pipeline.py::test_isolation_forest_trains_only_on_humans PASSED
============================== 13 passed in 7.69s ==============================
```

---

## 7. Current Limitations & Next Steps (M4 — Due 2027-01-03)

- **Synthetic boundary:** Results reflect controlled synthetic launch telemetry, not production retail logs.
- **Unimplemented M4–M5 components (by design per roadmap):**
  - **M4:** Add **Autoencoder** (unsupervised DL baseline trained strictly on human sessions) and implement the **adaptive evasive bot optimizer** with sellout-time & proxy-cost constraints for the first arms-race loop.
  - **M5:** Complete the ≥3-round arms race, add **SHAP** local/global explanations (explicitly auditing FP and FN attributions), and build the reproducible Jupyter demonstration notebook.
