# Milestone 5 (M5) — End-to-End Integration: OOD Calibration, XAI (SHAP), Human Oversight & Independent Holdout Verification

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-21
- **Execution Environment:** Python `3.12.16` (CPU-only, Windows), exact pinned versions in [`requirements.txt`](../requirements.txt), [`pyproject.toml`](../pyproject.toml), and full transitive freeze in [`requirements-lock.txt`](../requirements-lock.txt).
- **Safety Boundary:** 100% isolated local synthetic simulation; zero interaction with live e-commerce websites, zero real user data, and zero autonomous permanent account bans.
- **Reproducibility Status:** All tables, SHA-256 hashes, JSON/JSONL audit records, figures, and executed notebook outputs below were generated directly by `python -m src.run_m5_end_to_end`, `jupyter-nbconvert --execute notebooks/01_end_to_end_demo.ipynb`, and verified by `pytest -v` (including automated report-to-CSV reconciliation checks).

---

## Executive Traceability to Instructor M4 Feedback

| Instructor M4 Feedback Item | M5 Implementation & Artifacts | Verified Outcome |
|---|---|---|
| **1. Improve threshold calibration & examine FPR in OOD scenarios** | [`src/calibration.py`](../src/calibration.py) implements calibration-only Split-Conformal finite-sample UCB ($\delta=0.05$), Worst-Case Subgroup Calibration (human subgroup FPR $\le 7.5\%$), Hybrid RF+AE Subgroup Calibration, plus Platt/Isotonic probability calibration (`Brier`/`ECE`). | Cuts Random Forest OOD Human FPR on the new independent OOD holdout from **`0.0958` → `0.0589`** (Split-Conformal UCB, F1 `0.7883`) and **`0.0230`** (Subgroup-Aware, Precision `0.9226`), using **zero OOD data** during calibration. |
| **2. Full reconciliation between reported numbers and result files + pin library versions** | Audited every M3/M4 table against `results/*.csv` (fixed 4 stale Autoencoder sub-population FPR cells in [`M4_AI_Integration.md`](M4_AI_Integration.md) and [`README.md`](../README.md)), added automated `pytest` report-to-CSV reconciliation assertions, and pinned exact `==` versions in [`requirements.txt`](../requirements.txt), [`pyproject.toml`](../pyproject.toml), and [`requirements-lock.txt`](../requirements-lock.txt). | **100% exact reconciliation** verified programmatically by `test_markdown_reports_reconcile_with_csv_artifacts` and `test_dependencies_are_strictly_pinned`. |
| **3. Complete XAI (SHAP) and Human Oversight, addressing FP & FN cases** | [`src/xai.py`](../src/xai.py) integrates exact TreeSHAP (`shap.TreeExplainer`, verified additivity `atol=1e-4`) + per-feature Autoencoder MSE attribution, and builds an 8-case audited Human Oversight Casebook ([`results/m5_human_oversight_casebook.json`](../results/m5_human_oversight_casebook.json)) + timestamped SHA-256 JSONL audit log ([`results/m5_human_decisions_audit.jsonl`](../results/m5_human_decisions_audit.jsonl)). | Covers all four confusion quadrants (`TP`, `TN`, `FP`, `FN`) plus borderline `HUMAN_REVIEW`, showing how SHAP explains *both* misleading human FPs (`anxious_refresher`, `shared_nat_mobile`) and stealth-bot FNs where residential-proxy spoofing masks residual speed cues. |
| **4. New independent test set created after model tuning** | [`src/config.py`](../src/config.py) and [`src/data_generator.py`](../src/data_generator.py) add locked-box holdout splits generated with `INDEPENDENT_HOLDOUT_SEED = 2027` (`drop_11`–`drop_14`), untouched during all M3/M4 feature, regularization, and calibration design. | Zero leakage across all 14 drops (`verify_no_leakage`); saved in `data/test_holdout_id.csv`, `data/test_holdout_ood.csv`, and [`data/holdout_manifest.json`](../data/holdout_manifest.json). |
| **5. M5 Course Deliverable: Complete workflow, error handling & reproducible execution** | [`src/run_m5_end_to_end.py`](../src/run_m5_end_to_end.py) + executed [`notebooks/01_end_to_end_demo.ipynb`](../notebooks/01_end_to_end_demo.ipynb) + 5 controlled error-handling probes ([`results/m5_error_handling_checks.json`](../results/m5_error_handling_checks.json)). | End-to-end pipeline runs cleanly with zero warnings; 5/5 invalid-input & governance-violation probes handled safely. |

---

## 1. Exact Environment Pinning & Reproducible Execution

All direct dependencies are pinned with exact `==` versions in [`requirements.txt`](../requirements.txt) and [`pyproject.toml`](../pyproject.toml) (Python `3.12.16`):

```text
numpy==2.5.5
pandas==3.1.2
scikit-learn==1.10.0
scipy==1.18.1
matplotlib==3.11.2
shap==0.54.1
pytest==9.2.0
nbformat==5.11.1
nbconvert==7.18.0
nbclient==0.11.0
ipykernel==7.4.0
jupyter-client==8.10.0
```

A complete transitive freeze (`uv pip freeze`) is archived in [`requirements-lock.txt`](../requirements-lock.txt). To reproduce M5 end-to-end from `final-project/`:

```bash
# 1. Recreate exact environment
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt

# 2. Run M5 independent holdout, calibration, SHAP, oversight & error-handling pipeline
.venv/Scripts/python.exe -m src.run_m5_end_to_end

# 3. Execute the unified demonstration notebook in-place
.venv/Scripts/jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/01_end_to_end_demo.ipynb

# 4. Run full automated verification & report-to-CSV reconciliation suite
.venv/Scripts/pytest.exe -v
```

### Report-to-CSV Reconciliation Audit Note
During the M5 audit, every metric reported across `docs/M3_Working_Baseline.md`, `docs/M4_AI_Integration.md`, and `README.md` was checked programmatically against `results/*.csv`. Four sub-population FPR cells for the M4 Autoencoder (`test_in_dist` and `test_ood_drop` Anxious/Shared NAT FPR) were updated in [`docs/M4_AI_Integration.md`](M4_AI_Integration.md) and [`README.md`](../README.md) to match [`results/m4_four_model_comparison.csv`](../results/m4_four_model_comparison.csv) exactly (`0.0481`/`0.1515` on `test_in_dist` and `0.0610`/`0.1271` on `test_ood_drop`). Automated reconciliation assertions in [`tests/test_m5_end_to_end.py`](../tests/test_m5_end_to_end.py) now enforce 100% agreement between all milestone Markdown reports and source CSVs on every test run.

---

## 2. Independent Post-Tuning Holdout Dataset (`seed=2027`)

To prevent evaluation optimism after M3/M4 hyperparameter selection (`RandomForestDetector(max_depth=6, min_samples_leaf=15)`) and calibration design, two brand-new locked-box holdout splits were generated strictly **after** all model and calibration logic was frozen, using a distinct RNG seed (`2027`) and fresh launch-drop namespaces (`drop_11`–`drop_14`).

Source: [`data/holdout_manifest.json`](../data/holdout_manifest.json).

| Holdout Split File | Launch Drops | Total Rows | Humans (`label=0`) | Bots (`label=1`) | Sub-Population Breakdown | SHA-256 (first 12 hex) |
|---|---|---:|---:|---:|---|---|
| `data/test_holdout_id.csv` | `drop_11`–`drop_12` | 1,600 | 1,128 | 472 | casual: 756; anxious: 194; shared_nat: 178; naive_bot: 262; stealth_bot: 210 | `98ae1b28798a` |
| `data/test_holdout_ood.csv` | `drop_13`–`drop_14` | 1,600 | 1,086 | 514 | casual: 457; anxious: 382; shared_nat: 247; naive_bot: 103; stealth_ood: 411 | `c4ea7045a317` |

- **Leakage Verification:** `verify_no_leakage` confirms **0 shared `drop_id`, `session_id`, `account_id`, or `ip_cluster_id`** across all 6 splits (`train`, `calibration`, `test_in_dist`, `test_ood_drop`, `test_holdout_id`, `test_holdout_ood` — 14 drops total, 10,800 sessions).
- **Harder Shifted OOD Mix (`test_holdout_ood`):** Increases anxious human shoppers to 24% (382 sessions), shared-NAT mobile buyers to 15.4% (247 sessions), and unseen `stealth_scalper_ood` bots to 25.7% (411 sessions).

### 2.1 Four-Model Baseline Performance on the Independent Holdout (Standard 5% & Strict 2% Budgets)

Source: [`results/m5_independent_holdout_metrics.csv`](../results/m5_independent_holdout_metrics.csv). All models were trained strictly on `train.csv` and thresholded strictly on `calibration.csv` (seed 42).

| Holdout Split | Budget | Model | Threshold | Precision | Recall (All) | Recall (Evasive) | F1 | PR-AUC | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_holdout_id` | 5% | Rule Baseline | 0.2758 | 0.8534 | 0.8263 | 0.6095 | 0.8396 | 0.9412 | 0.0594 | 0.3299 | 0.0169 |
| `test_holdout_id` | 5% | Isolation Forest | 0.4072 | 0.8022 | 0.7564 | 0.4524 | 0.7786 | 0.9024 | 0.0780 | 0.1598 | 0.2416 |
| `test_holdout_id` | 5% | Autoencoder | 0.5327 | 0.8184 | 0.6208 | 0.2714 | 0.7060 | 0.8355 | 0.0576 | 0.0464 | 0.2022 |
| `test_holdout_id` | 5% | Random Forest | 0.4187 | 0.8836 | 0.9809 | 0.9571 | 0.9297 | 0.9891 | 0.0541 | 0.1753 | 0.1517 |
| `test_holdout_ood` | 5% | Rule Baseline | 0.2758 | 0.5329 | 0.3463 | 0.1825 | 0.4198 | 0.6077 | 0.1436 | 0.3770 | 0.0486 |
| `test_holdout_ood` | 5% | Isolation Forest | 0.4072 | 0.5597 | 0.3191 | 0.1484 | 0.4064 | 0.5802 | 0.1188 | 0.1780 | 0.2389 |
| `test_holdout_ood` | 5% | Autoencoder | 0.5327 | 0.6468 | 0.2957 | 0.1509 | 0.4059 | 0.5985 | 0.0764 | 0.0576 | 0.2308 |
| `test_holdout_ood` | 5% | Random Forest | 0.4187 | 0.7961 | 0.7899 | 0.7372 | 0.7930 | 0.8983 | **0.0958** | 0.1440 | 0.1984 |
| `test_holdout_id` | 2% | Random Forest | 0.5963 | 0.9427 | 0.9407 | 0.8667 | 0.9417 | 0.9891 | 0.0239 | 0.0825 | 0.0618 |
| `test_holdout_ood` | 2% | Random Forest | 0.5963 | 0.9083 | 0.6167 | 0.5207 | 0.7346 | 0.8983 | 0.0295 | 0.0419 | 0.0648 |

**Independent Holdout Confirmation:** On the completely unseen `test_holdout_id` (`seed=2027`), Random Forest achieves **F1 `0.9297`** (vs. `0.9291` on M3/M4 `test_in_dist`) and **PR-AUC `0.9891`** (vs. `0.9901`), confirming zero overfitting to the M3/M4 development splits. Equally importantly, on `test_holdout_ood`, standard quantile calibration again drifts from the nominal 5% human FPR budget to **`0.0958`** (`0.1440` on anxious buyers and `0.1984` on shared-NAT buyers), directly motivating the M5 calibration upgrades below.

---

## 3. Improved Threshold Calibration & OOD False Positive Analysis

### 3.1 Why Standard Empirical Quantile Calibration Fails Under OOD Shift
On `calibration.csv`, `casual_buyer` accounts for ~70% of human traffic and receives near-zero risk scores (`casual_buyer` FPR = `0.0000`). Consequently, a single pooled 95th-percentile threshold (`0.4187`) concentrates almost the entire 5% error budget onto the minority human edge cases (`anxious_refresher` FPR `0.1901`, `shared_nat_mobile` FPR `0.1484`). During a hyped flash launch (`test_ood_drop` and `test_holdout_ood`), anxious and shared-NAT shoppers double as a fraction of human traffic, causing realized overall human FPR to nearly double (`0.0541 → 0.0958`) even though the model itself has not changed.

### 3.2 Calibration-Only Strategies (Zero OOD Data Used)
Implemented in [`src/calibration.py`](../src/calibration.py), all strategies are fit **exclusively on `calibration.csv` human sessions** (`n = 826`):

1. **`rf_standard_quantile` ($\tau = 0.4187$):** Baseline empirical `0.95` quantile on pooled calibration humans.
2. **`rf_split_conformal_ucb` ($\tau = 0.4917$):** Exact finite-sample Beta/Clopper-Pearson upper confidence bound ($\delta = 0.05$, target $\alpha = 0.05$) selecting the order statistic whose 95%-confidence true FPR upper bound is $\le 0.05$.
3. **`rf_subgroup_aware` ($\tau = 0.6300$):** Computes per-subgroup human calibration thresholds capping **each** human sub-population's FPR at $\le 0.075$:
   - `casual_buyer`: `0.0547`
   - `shared_nat_mobile`: `0.6106`
   - `anxious_refresher`: `0.6300`
   - Takes $\tau = \max_g \tau_g = 0.6300$. Because *every* human sub-population is individually capped, any OOD mixture re-weighting of human sub-populations remains provably bounded without ever touching OOD data.
4. **`hybrid_rf_ae_subgroup` ($\tau = 0.5738$):** Combines supervised Random Forest (`0.70`) with human-manifold Autoencoder (`0.30`) and applies the same worst-case subgroup cap.

### 3.3 Calibration Strategy Comparison Across M4 OOD & M5 Independent Holdouts

Source: [`results/m5_calibration_comparison.csv`](../results/m5_calibration_comparison.csv).

| Split | Strategy | Threshold | Precision | Recall (All) | Recall (Evasive) | F1 | Human FPR (Overall) | FPR: Anxious | FPR: Shared NAT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_ood_drop` | `rf_standard_quantile` | 0.4187 | 0.7974 | 0.7959 | 0.7154 | 0.7966 | 0.1013 | 0.1890 | 0.1822 |
| `test_ood_drop` | `rf_split_conformal_ucb` | 0.4917 | 0.8365 | 0.7378 | 0.6345 | 0.7841 | **0.0722** | 0.1337 | 0.1314 |
| `test_ood_drop` | `rf_subgroup_aware` | 0.6300 | 0.9141 | 0.6180 | 0.4674 | 0.7374 | **0.0291** | 0.0581 | 0.0466 |
| `test_ood_drop` | `hybrid_rf_ae_subgroup` | 0.5738 | 0.9271 | 0.5955 | 0.4360 | 0.7252 | **0.0235** | 0.0378 | 0.0508 |
| `test_ood_drop` | `autoencoder_standard` | 0.5327 | 0.7712 | 0.3914 | 0.1828 | 0.5193 | 0.0582 | 0.0610 | 0.1271 |
| `test_holdout_id` | `rf_standard_quantile` | 0.4187 | 0.8836 | 0.9809 | 0.9571 | 0.9297 | 0.0541 | 0.1753 | 0.1517 |
| `test_holdout_id` | `rf_split_conformal_ucb` | 0.4917 | 0.9107 | 0.9725 | 0.9381 | 0.9406 | **0.0399** | 0.1237 | 0.1180 |
| `test_holdout_id` | `rf_subgroup_aware` | 0.6300 | 0.9566 | 0.9343 | 0.8524 | **0.9453** | **0.0177** | 0.0670 | 0.0393 |
| `test_holdout_id` | `hybrid_rf_ae_subgroup` | 0.5738 | 0.9598 | 0.9110 | 0.8000 | 0.9348 | **0.0160** | 0.0464 | 0.0506 |
| `test_holdout_id` | `autoencoder_standard` | 0.5327 | 0.8184 | 0.6208 | 0.2714 | 0.7060 | 0.0576 | 0.0464 | 0.2022 |
| **`test_holdout_ood`** | **`rf_standard_quantile`** | **0.4187** | **0.7961** | **0.7899** | **0.7372** | **0.7930** | **0.0958** | **0.1440** | **0.1984** |
| **`test_holdout_ood`** | **`rf_split_conformal_ucb`** | **0.4917** | **0.8545** | **0.7315** | **0.6642** | **0.7883** | **0.0589** | **0.0890** | **0.1215** |
| **`test_holdout_ood`** | **`rf_subgroup_aware`** | **0.6300** | **0.9226** | **0.5798** | **0.4745** | **0.7121** | **0.0230** | **0.0288** | **0.0567** |
| **`test_holdout_ood`** | **`hybrid_rf_ae_subgroup`** | **0.5738** | **0.9094** | **0.5467** | **0.4331** | **0.6829** | **0.0258** | **0.0314** | **0.0648** |
| `test_holdout_ood` | `autoencoder_standard` | 0.5327 | 0.6468 | 0.2957 | 0.1509 | 0.4059 | 0.0764 | 0.0576 | 0.2308 |

![M5 OOD Calibration Improvement](../results/figures/m5_ood_calibration_improvement.png)

- **Recommended Two-Threshold Operational Policy:** Pair **`rf_split_conformal_ucb` (`0.4917`)** as `tau_low` (entry into `HUMAN_REVIEW`, preserving `0.7315` OOD bot recall while nearly halving OOD FPR to `0.0589`) with **`rf_subgroup_aware` (`0.6300`)** as `tau_high` (entry into `RECOMMEND_CHALLENGE`, keeping OOD human FPR at just `0.0230` and anxious-shopper FPR at `0.0288` with `0.9226` precision). On `test_holdout_id`, `rf_subgroup_aware` even *improves* F1 (`0.9297 → 0.9453`) while slashing overall human FPR by 3× (`0.0541 → 0.0177`).

### 3.4 Probability Calibration (`Brier` & `ECE`) — Crucial OOD Caveat

Source: [`results/m5_probability_calibration.csv`](../results/m5_probability_calibration.csv). Post-hoc Isotonic and Platt calibrators were fit strictly on `calibration.csv`.

| Model | Calibrator | Split | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE | Interpretation |
|---|---|---|---:|---:|---:|---:|---|
| Random Forest | Isotonic | `test_holdout_id` | 0.0323 | **0.0260** | 0.0497 | **0.0099** | 5× ECE reduction in-distribution |
| Random Forest | Platt | `test_holdout_id` | 0.0323 | **0.0252** | 0.0497 | **0.0211** | Strong ID probability calibration |
| Random Forest | Isotonic | `test_holdout_ood` | 0.0900 | **0.1099** | 0.0401 | **0.0893** | **Degrades under OOD shift!** |
| Random Forest | Platt | `test_holdout_ood` | 0.0900 | **0.1022** | 0.0401 | **0.0765** | **Degrades under OOD shift!** |
| Autoencoder | Isotonic | `test_holdout_id` | 0.1106 | 0.1087 | 0.0566 | 0.0350 | Improves ID calibration |
| Autoencoder | Platt | `test_holdout_id` | 0.1106 | 0.1069 | 0.0566 | 0.0237 | Improves ID calibration |
| Autoencoder | Isotonic | `test_holdout_ood` | 0.1840 | 0.2021 | 0.0495 | 0.1339 | **Degrades under OOD shift!** |
| Autoencoder | Platt | `test_holdout_ood` | 0.1840 | 0.1967 | 0.0495 | 0.1166 | **Degrades under OOD shift!** |

**Key RAI Finding:** While post-hoc Isotonic/Platt calibration dramatically improves in-distribution probability quality (`ECE 0.0497 → 0.0099`), **ID-fit probability calibrators actually *worsen* both ECE and Brier score under OOD distribution shift** (`ECE 0.0401 → 0.0893`). This empirically validates the course Lecture 5 warning: risk scores must be routed via conservative subgroup-bounded thresholds and human oversight rather than interpreted as calibrated probabilities of maliciousness during unseen launch shifts.

---

## 4. Explainability (XAI): Exact TreeSHAP & Autoencoder MSE Attribution

Implemented in [`src/xai.py`](../src/xai.py):
- **Supervised Random Forest:** Exact `shap.TreeExplainer` over the positive bot class (`rf_base_value = 0.4998`). Automated tests verify exact additivity `base_value + sum(shap_i) == rf.score(x)` within `1e-4`.
- **Unsupervised Autoencoder:** Exact per-feature standardized squared reconstruction error `(X_scaled - X_hat_scaled)^2`, whose mean equals the exact Autoencoder MSE (`atol=1e-6`).

### 4.1 Global Feature Attribution on Independent Holdouts

Source: [`results/m5_shap_global_importance.csv`](../results/m5_shap_global_importance.csv).

| Feature | Mean `\|SHAP\|` (Holdout ID) | Mean `\|SHAP\|` (Holdout OOD) | Mean Signed SHAP (OOD Humans) | Mean Signed SHAP (OOD Bots) | Mean AE MSE (OOD Humans) | Mean AE MSE (OOD Bots) |
|---|---:|---:|---:|---:|---:|---:|
| `accounts_per_ip` | 0.1276 | **0.1484** | -0.0847 | **-0.0070** | 0.1666 | 0.2785 |
| `checkout_fill_sec` | 0.1439 | **0.1438** | -0.1070 | **+0.0903** | 0.1874 | 0.3224 |
| `header_anomaly_score` | 0.0889 | 0.0939 | -0.0681 | +0.0365 | 0.4236 | **1.5390** |
| `session_duration_sec` | 0.0746 | 0.0788 | -0.0574 | +0.0182 | 0.1690 | 0.3027 |
| `requests_per_min` | 0.0370 | 0.0379 | -0.0078 | +0.0229 | 0.4164 | **1.4354** |
| `direct_checkout_ratio` | 0.0306 | 0.0301 | -0.0155 | +0.0034 | 0.4857 | 0.6427 |
| `mean_inter_req_sec` | 0.0233 | 0.0249 | -0.0015 | +0.0191 | 0.0461 | 0.0717 |
| `inter_req_cv` | 0.0224 | 0.0214 | -0.0162 | -0.0075 | 0.3631 | 0.6617 |
| `page_seq_entropy` | 0.0037 | 0.0062 | -0.0015 | +0.0049 | 0.3940 | 0.8924 |
| `unique_pages_ratio` | 0.0030 | 0.0045 | +0.0003 | +0.0027 | 0.4736 | 1.1252 |
| `failed_logins` | 0.0030 | 0.0037 | -0.0013 | -0.0005 | 0.1261 | 0.3653 |

![M5 Global SHAP Summary](../results/figures/m5_shap_global_summary.png)

**Critical XAI-to-Adversarial Insight:** Although `accounts_per_ip` has the highest global Mean `|SHAP|` on `test_holdout_ood` (`0.1484`), its **mean signed SHAP on OOD bots is negative (`-0.0070`)** because residential-proxy `stealth_scalper_ood` bots present only `1–2` accounts per IP, actively *pulling down* their bot risk score! Meanwhile, **`checkout_fill_sec`** retains a large positive signed SHAP on OOD bots (`+0.0903`) and strongly negative SHAP on humans (`-0.1070`), independently confirming M4's empirical finding that utility-coupled checkout timing is much harder for scalpers to spoof than IP sharing.

---

## 5. Human Oversight & Meta-AI Casebook (Covering TP, TN, FP & FN)

Source: [`results/m5_human_oversight_casebook.json`](../results/m5_human_oversight_casebook.json) and tamper-evident JSONL audit trail [`results/m5_human_decisions_audit.jsonl`](../results/m5_human_decisions_audit.jsonl) (`autonomous_ban_permitted = false` on all 8/8 cases).

![M5 Local SHAP Across TP, FP, FN Cases](../results/figures/m5_shap_cases_tp_fp_fn.png)

### 5.1 Complete 8-Case Audited Holdout Summary

| Session ID | Split | Quadrant | Ground Truth Sub-Pop | RF Score | AE Score | RAI Tier | Top Bot-Pushing SHAP | Top Human-Pushing SHAP | Governed Human Decision | Audit SHA-256 (16) |
|---|---|---|---|---:|---:|---|---|---|---|---|
| `drop_12_sess_00398` | Holdout ID | **FP** | `anxious_refresher` | 0.8649 | 0.2371 | `RECOMMEND_CHALLENGE` | `accounts_per_ip=4` (`+0.1649`) | `failed_logins=0` (`-0.0100`) | **`reject`** | `a87ab34c8e08ddcf` |
| `drop_11_sess_00542` | Holdout ID | **FP** | `shared_nat_mobile` | 0.8541 | 0.1505 | `RECOMMEND_CHALLENGE` | `checkout_fill_sec=8.27` (`+0.1640`) | `direct_checkout_ratio=0.20` (`-0.0552`) | **`request_more_evidence`** | `d3b6670ff876070d` |
| `drop_11_sess_00755` | Holdout ID | **FN** | `stealth_scalper` | 0.1486 | 0.0467 | `ALLOW` | `requests_per_min=26.01` (`+0.0598`) | `accounts_per_ip=2` (`-0.1464`) | **`escalate`** | `7fa4de2be2c671a7` |
| `drop_12_sess_00038` | Holdout ID | **TN** | `casual_buyer` | 0.0001 | 0.0327 | `ALLOW` | `unique_pages_ratio=0.75` (`+0.0010`) | `checkout_fill_sec=18.56` (`-0.1497`) | **`defer`** | `361d9f2554c00d50` |
| `drop_14_sess_00766` | Holdout OOD | **TP** (Borderline) | `stealth_scalper_ood` | 0.6128 | 0.1879 | `HUMAN_REVIEW` | `accounts_per_ip=3` (`+0.1124`) | `header_anomaly_score=0.13` (`-0.1224`) | **`request_more_evidence`** | `7721f547995766d7` |
| `drop_13_sess_00341` | Holdout OOD | **FP** | `anxious_refresher` | 0.8970 | 0.1515 | `RECOMMEND_CHALLENGE` | `accounts_per_ip=5` (`+0.1519`) | `direct_checkout_ratio=0.35` (`-0.0327`) | **`reject`** | `279a8aa5932ee4e7` |
| `drop_13_sess_00763` | Holdout OOD | **FN** | `stealth_scalper_ood` | 0.0657 | 0.2453 | `ALLOW` | `requests_per_min=25.93` (`+0.0471`) | `accounts_per_ip=2` (`-0.1448`) | **`escalate`** | `a1b3dfdc7814427f` |
| `drop_13_sess_00587` | Holdout OOD | **TP** | `naive_scalper` | 0.9997 | 1.0000 | `RECOMMEND_CHALLENGE` | `checkout_fill_sec=1.94` (`+0.1288`) | `page_seq_entropy=0.70` (`-0.0039`) | **`approve`** | `4548af238fc60192` |

### 5.2 Deep-Dive XAI Critique on Misclassifications (FP & FN)

1. **False Positives — Faithful SHAP Can Still Be Operationally Misleading:**
   - **Anxious Human Shoppers (`drop_12_sess_00398` ID, RF=`0.8649`; `drop_13_sess_00341` OOD, RF=`0.8970`):** TreeSHAP faithfully explains *why* Random Forest fired (`accounts_per_ip` `+0.1649`/`+0.1519`, `checkout_fill_sec` `+0.0360`/`+0.1454`, `header_anomaly_score` `+0.0634`/`+0.0751`). Yet the Autoencoder (`0.2371`/`0.1515`), Isolation Forest (`0.2444`/`0.3286`), and Rule Baseline (`0.2281`/`0.2561`) all strongly disagree (`cross_model_disagreement = True`). Without shopper context (browser autofill, privacy extensions, household Wi-Fi), an analyst blindly trusting RF+SHAP would permanently block a genuine fan. **Governed Decision:** `reject` permanent block.
   - **Shared-NAT Mobile Buyer (`drop_11_sess_00542` ID, RF=`0.8541`, AE=`0.1505`):** Driven by `checkout_fill_sec=8.27s` (`+0.1640`) and `accounts_per_ip=5.0` (`+0.1399`), while `direct_checkout_ratio=0.2012` (`-0.0552`) and `session_duration_sec=99.05s` (`-0.0542`) show normal human browsing. Session telemetry alone cannot distinguish carrier-grade NAT from a bot proxy pool. **Governed Decision:** `request_more_evidence` (device attestation & payment-instrument uniqueness).
2. **False Negatives — How SHAP Exposes Evasion Mechanics & Single-Source Blind Spots:**
   - **ID & OOD Missed Stealth Bots (`drop_11_sess_00755`, RF=`0.1486`; `drop_13_sess_00763`, RF=`0.0657`):** All four detectors unanimously scored `ALLOW` (`cross_model_disagreement = False`). Post-drop random FN auditing + TreeSHAP exposes the exact evasion mechanism: spoofing `accounts_per_ip=2.0` (`SHAP -0.1464` / `-0.1448`), clean `header_anomaly_score` (`-0.0956` / `-0.1267`), and throttled `checkout_fill_sec` (`-0.0851` / `-0.1050`) completely overpowered residual high request speed (`requests_per_min=26.01`/`25.93`, `SHAP +0.0598`/`+0.0471`). Notice also on OOD FN `drop_13_sess_00763` that the Autoencoder reconstructed `inter_req_cv=0.901` (`MSE 1.0628`) and `page_seq_entropy=0.9959` (`MSE 0.6964`) poorly (`AE=0.2453` vs `RF=0.0657`), providing a subtle secondary anomaly clue. **Governed Decision:** `escalate` verified traces to threat engineering for the next adversarial hardening round.
3. **Borderline Uncertainty (`drop_14_sess_00766`, RF=`0.6128`, `HUMAN_REVIEW`) vs. Clear Bot (`drop_13_sess_00587`, RF=`0.9997`, AE=`1.0000`):**
   - On `drop_14_sess_00766`, competing SHAP forces (`accounts_per_ip=3.0` `+0.1124` vs. `header_anomaly_score=0.1305` `-0.1224`) place the session inside the `HUMAN_REVIEW` gray band (`[0.5963, 0.6300)`), triggering `request_more_evidence` rather than an autonomous ban.
   - Only on `drop_13_sess_00587`, where multiple concordant indicators align (`checkout_fill_sec=1.94s`, `accounts_per_ip=11`, `requests_per_min=80.02`, `header_anomaly_score=0.82`), does the analyst select `approve` for a proportionate step-up challenge — still deferring any permanent ban until independent account-level corroboration arrives.

---

## 6. Complete Workflow Demo, Error Handling & Automated Verification

### 6.1 Reproducible End-to-End Demonstration Notebook
[`notebooks/01_end_to_end_demo.ipynb`](../notebooks/01_end_to_end_demo.ipynb) executes the entire project lifecycle end-to-end in a single reproducible notebook (executed via `jupyter-nbconvert --execute --inplace` with all tables and figures embedded):
1. Frozen dataset & new independent holdout (`seed=2027`) integrity + leakage audit.
2. Four-model comparison & overfitting verification.
3. Calibration-only OOD FPR mitigation & honest ECE/Brier analysis.
4. 3-round isolated adversarial arms race & feature spoofability summary.
5. Exact TreeSHAP + Autoencoder MSE explanations across TP, TN, FP, and FN cases + governed human decision audit log.
6. Controlled error-handling verification.

### 6.2 Controlled Error-Handling Verification

Source: [`results/m5_error_handling_checks.json`](../results/m5_error_handling_checks.json).

| Check | Fault Injected | Status | Clean Exception Raised |
|---|---|---|---|
| `missing_feature_column` | Dropped `checkout_fill_sec` from input frame | `handled_cleanly` | `Missing required feature columns: ['checkout_fill_sec']` |
| `nan_feature_value` | Injected `NaN` into `requests_per_min` | `handled_cleanly` | `Input features contain NaN or infinite values.` |
| `infinite_feature_value` | Injected `+inf` into `mean_inter_req_sec` | `handled_cleanly` | `Input features contain NaN or infinite values.` |
| `invalid_governance_decision` | Passed `auto_ban_permanently` to `record_human_decision` | `handled_cleanly` | `Invalid decision 'auto_ban_permanently'. Must be one of ('approve', 'reject', 'escalate', 'request_more_evidence', 'defer').` |
| `short_analyst_justification` | Passed `"looks bad"` (`< 15 chars`) as justification | `handled_cleanly` | `Justification must cite observed evidence and uncertainty (>= 15 chars).` |

### 6.3 Automated Verification (`pytest`)
All **26 automated tests** across `tests/` (including M5 independent holdout leakage checks, OOD calibration improvement verification, exact TreeSHAP additivity, Autoencoder MSE decomposition, 5 error-handling probes, 4-quadrant human oversight audit verification, **report-to-CSV reconciliation**, and **exact dependency pinning**) pass cleanly with zero failures and zero warnings.

---

## 7. Limitations & Handoff to M6 (Testing & Evaluation)

- **Synthetic Simulation Boundary:** Although `test_holdout_id` and `test_holdout_ood` (`seed=2027`) eliminate post-tuning evaluation leakage, both splits still originate from our parametric launch-queue simulator rather than production storefront telemetry.
- **Single-Source Correlation Limit:** Even when Random Forest, Autoencoder, Isolation Forest, and Rules agree, all four consume the same 11-feature session log; independent corroboration (payment uniqueness, device attestation, account history) remains essential before permanent enforcement.
- **Handoff to M6 (Due 2027-01-17):** Conduct stress/sensitivity testing across extreme bot ratios and unseen attack variants, finalize the full MITRE ATT&CK / ATLAS / OWASP OAT gap audit table, and synthesize end-to-end M3–M6 evaluation evidence for the M7 release candidate and M8 final report/presentation.
