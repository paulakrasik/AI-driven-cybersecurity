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
| `calibration` | Random Forest | 0.4187 | 0.8981 | 0.9893 | 1.0000 | 0.9695 | 0.9415 | 0.9921 | 0.0508 | 0.1901 | 0.1484 |
| **`test_in_dist`** | **Rule Baseline** | 0.2758 | 0.9150 | 0.8381 | 1.0000 | 0.6030 | 0.8749 | 0.9606 | **0.0342** | 0.1765 | 0.0303 |
| **`test_in_dist`** | **Isolation Forest** | 0.4072 | 0.8493 | 0.7971 | 1.0000 | 0.5025 | 0.8224 | 0.9297 | **0.0621** | 0.1123 | 0.2364 |
| **`test_in_dist`** | **Random Forest** | 0.4187 | 0.8835 | 0.9795 | 1.0000 | 0.9497 | 0.9291 | 0.9901 | **0.0567** | 0.1658 | 0.1879 |
| **`test_ood_drop`** | **Rule Baseline** | 0.2758 | 0.5994 | 0.3895 | 1.0000 | **0.1488** | 0.4722 | 0.6844 | **0.1304** | **0.3750** | 0.0424 |
| **`test_ood_drop`** | **Isolation Forest** | 0.4072 | 0.6398 | 0.3858 | 1.0000 | **0.1436** | 0.4813 | 0.6588 | **0.1088** | 0.1860 | 0.2203 |
| **`test_ood_drop`** | **Random Forest** | 0.4187 | 0.7974 | 0.7959 | 1.0000 | **0.7154** | 0.7966 | 0.8951 | **0.1013** | 0.1890 | 0.1822 |

### 3.2 Seed 42 Results — Strict 2% Human FPR Budget (Challenge Tier)

| Split | Model | Cal. Threshold | Precision | Recall (All Bots) | Recall (Evasive) | F1 | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.3196 | 0.9373 | 0.7357 | 0.3518 | 0.8243 | 0.0216 | 0.1230 | 0.0061 |
| `test_in_dist` | Isolation Forest | 0.4786 | 0.9282 | 0.7152 | 0.3015 | 0.8079 | 0.0243 | 0.0321 | 0.1152 |
| `test_in_dist` | Random Forest | 0.5963 | 0.9520 | 0.9344 | 0.8392 | 0.9431 | 0.0207 | 0.0642 | 0.0667 |
| `test_ood_drop` | Rule Baseline | 0.3196 | 0.7331 | 0.3240 | 0.0574 | 0.4494 | 0.0591 | 0.1744 | 0.0127 |
| `test_ood_drop` | Isolation Forest | 0.4786 | 0.8116 | 0.3146 | 0.0444 | 0.4534 | 0.0366 | 0.0640 | 0.0720 |
| `test_ood_drop` | Random Forest | 0.5963 | 0.8924 | 0.6367 | 0.4935 | 0.7432 | 0.0385 | 0.0785 | 0.0593 |

### 3.3 Five-Seed Stability Summary (`42, 101, 202, 303, 404`, 5% FPR Budget)

Source: [`results/multi_seed_summary.csv`](../results/multi_seed_summary.csv).

| Split | Model | Precision (Mean ± Std) | Recall All Bots | Recall Evasive | F1 | Human FPR |
|---|---|---:|---:|---:|---:|---:|
| `test_in_dist` | Rule Baseline | 0.8852 ± 0.0255 | 0.8248 ± 0.0150 | 0.5466 ± 0.0475 | 0.8537 ± 0.0142 | 0.0451 ± 0.0099 |
| `test_in_dist` | Isolation Forest | 0.8588 ± 0.0113 | 0.7795 ± 0.0141 | 0.4298 ± 0.0430 | 0.8171 ± 0.0066 | 0.0543 ± 0.0072 |
| `test_in_dist` | Random Forest | 0.8774 ± 0.0182 | 0.9840 ± 0.0028 | 0.9589 ± 0.0056 | 0.9275 ± 0.0097 | 0.0581 ± 0.0095 |
| `test_ood_drop` | Rule Baseline | 0.6215 ± 0.0372 | 0.3793 ± 0.0318 | 0.1577 ± 0.0264 | 0.4704 ± 0.0300 | 0.1178 ± 0.0221 |
| `test_ood_drop` | Isolation Forest | 0.6723 ± 0.0282 | 0.3600 ± 0.0304 | 0.1317 ± 0.0132 | 0.4684 ± 0.0287 | 0.0888 ± 0.0120 |
| `test_ood_drop` | Random Forest | 0.7932 ± 0.0142 | 0.8066 ± 0.0370 | 0.7378 ± 0.0468 | 0.7993 ± 0.0166 | 0.1065 ± 0.0109 |

![Model Comparison ID vs OOD](../results/figures/model_comparison_fpr_budget.png)

![Risk Score Overlap Across Sub-Populations](../results/figures/score_distributions.png)

---

## 4. Key Analytical Findings from M3 Baseline

1. **Simple bots are trivial; evasive bots expose model limits.** Every model detects 100% of `naive_scalper` sessions across all splits and seeds. Under the unseen OOD launch (`test_ood_drop`), however, evasive-bot recall at the 5% budget collapses to **14.9%** (Rules), **14.4%** (Isolation Forest), and drops sharply from **95.0% to 71.5%** (Random Forest; **49.4%** at the strict 2% budget).
2. **Overall FPR hides severe sub-population harm.** While `casual_buyer` FPR stays near **0.0%–1.2%**, edge-case legitimate shoppers bear almost all false positives:
   - Rule Baseline flags **17.7% (ID) → 37.5% (OOD)** of `anxious_refresher` human fans because static speed/ratio rules confuse frantic F5 refreshing with bots.
   - Isolation Forest flags **23.6% (ID) / 22.0% (OOD)** of `shared_nat_mobile` buyers because shared IP clusters look statistically unusual relative to typical 1-account-per-IP humans.
3. **Threshold calibration drifts under distribution shift.** Thresholds strictly calibrated to `≤ 5%` human FPR on `calibration.csv` drift to **10.1%–13.0%** realized human FPR on `test_ood_drop.csv` when launch urgency rises. This empirically motivates both **periodic recalibration** and **non-autonomous RAI governance**.

---

## 5. Sample Inputs, Outputs & Meta-AI Human Review Walkthrough

Full sample inputs/outputs are saved in [`results/sample_predictions.csv`](../results/sample_predictions.csv) and [`results/sample_review_queue.json`](../results/sample_review_queue.json) (16 structured cases spanning ID and OOD). Below are three concrete observed cases demonstrating Meta-AI verification, challenge, and Decision Sovereignty:

### Case A — Borderline Human Trap (`drop_07_sess_00552`, `test_in_dist`, Ground Truth: Human `shared_nat_mobile`)
- **Observed Telemetry:** `accounts_per_ip = 7.0` ($z = +2.65$ vs. human mean `2.03`), `checkout_fill_sec = 8.47 s`, `requests_per_min = 16.6`, `page_seq_entropy = 1.85`, `failed_logins = 0`, `header_anomaly_score = 0.11`.
- **Model Scores (5% threshold):** Rule Baseline = `0.1842` (Allow), Isolation Forest = `0.2250` (Allow), Random Forest = `0.5408` (Flagged → **`HUMAN_REVIEW`** tier; `cross_model_disagreement = True`).
- **Meta-AI Verification & Analyst Decision:** Only `accounts_per_ip` deviates strongly; browsing entropy, timing, and header score look completely human. Consistent with university/office NAT. **Governed Decision:** `request_more_evidence` (check payment instrument uniqueness / device attestation; do NOT block).

### Case B — High-Risk False Positive (`drop_07_sess_00458`, `test_in_dist`, Ground Truth: Human `anxious_refresher`)
- **Observed Telemetry:** `direct_checkout_ratio = 0.6535`, `unique_pages_ratio = 0.1344`, `checkout_fill_sec = 8.72 s`, `header_anomaly_score = 0.3701`, `accounts_per_ip = 3.0`, `failed_logins = 0`, `requests_per_min = 15.5`.
- **Model Scores:** Rule Baseline = `0.1936` (Allow), Isolation Forest = `0.3765` (Allow), Random Forest = `0.9160` (**`RECOMMEND_CHALLENGE`**; `autonomous_ban_permitted = False`).
- **Meta-AI Challenge:** Despite RF emitting **0.9160**, both Rule Baseline and Isolation Forest disagree, and `requests_per_min` (`15.5`) plus `failed_logins` (`0`) contradict aggressive bot automation. Treating `0.916` as a calibrated 91.6% probability of malice would wrongly ban a legitimate buyer using browser autofill and a privacy extension. **Governed Decision:** `reject` permanent block; at most issue a reversible step-up challenge or `request_more_evidence`.

### Case C — Missed-Event Audit Sample / False Negative (`drop_08_sess_00739`, `test_in_dist`, Ground Truth: `stealth_scalper` Bot)
- **Observed Telemetry:** `requests_per_min = 14.2`, `inter_req_cv = 0.33`, `page_seq_entropy = 2.18`, `checkout_fill_sec = 12.04 s`, `accounts_per_ip = 4.0`, `header_anomaly_score = 0.31` ($z = +1.83$).
- **Model Scores:** Rule Baseline = `0.1703` (Allow), Isolation Forest = `0.2606` (Allow), Random Forest = `0.2284` (Allow). **All three models unanimously agreed `ALLOW`.**
- **Meta-AI Reflection:** Unanimous agreement across three detectors reading the *same* session telemetry did **not** guarantee benignity. By throttling checkout and spoofing browsing breadth, the evasive bot blended into normal traffic. Including random low-score sessions in post-drop audit queues is necessary to surface blind spots and feed verified labels into M4–M5 adversarial retraining.

---

## 6. Automated Verification (`pytest`)

All **18 automated tests** across M3 and M4 (including `test_bounded_train_vs_test_generalization_gap` verifying bounded Train–Test overfitting gaps) passed cleanly on 2026-12-20 (`18 passed in 22.33s`).

---

## 7. Current Limitations & Next Steps (M4 — Due 2027-01-03)

- **Synthetic boundary:** Results reflect controlled synthetic launch telemetry, not production retail logs.
- **Unimplemented M4–M5 components (by design per roadmap):**
  - **M4:** Add **Autoencoder** (unsupervised DL baseline trained strictly on human sessions) and implement the **adaptive evasive bot optimizer** with sellout-time & proxy-cost constraints for the first arms-race loop.
  - **M5:** Complete the ≥3-round arms race, add **SHAP** local/global explanations (explicitly auditing FP and FN attributions), and build the reproducible Jupyter demonstration notebook.
