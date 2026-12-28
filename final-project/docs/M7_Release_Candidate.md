# Milestone 7 (M7) — Release Candidate (`v1.0.0-rc1`): Code Freeze, Instructor Feedback Resolution, Draft Final Report & Clean Reproducibility Verification

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-28
- **Release Tag / Candidate:** `v1.0.0-rc1` (see [`RELEASE.md`](../RELEASE.md))
- **Execution Environment:** Python `3.12.16` (CPU-only, Windows), exact pinned dependencies in [`requirements.txt`](../requirements.txt) & [`requirements-lock.txt`](../requirements-lock.txt).
- **Safety Boundary:** 100% isolated local synthetic simulation across 24 disjoint launch drops (`drop_01`–`drop_24`); zero live retail interaction, zero real customer data, zero autonomous permanent bans.
- **Reproducibility Status:** All tables, blind review packets, sealed keys, SHA-256 logs, figures, and clean-replay checks below were produced by `python -m src.run_m7_release_candidate` and verified by `pytest -v`.

---

## Executive Summary & Traceability to M5/M6 Instructor Feedback + M7 Roadmap

| Course / Instructor Requirement | M7 RC1 Implementation & Evidence | Verified Outcome |
|---|---|---|
| **M5 Instructor Feedback (97/100):** *"Make the recall trade-off explicit when selecting a policy."* | Built explicit 5-policy × 6-scenario trade-off matrix ([`results/m7_policy_tradeoff_matrix.csv`](../results/m7_policy_tradeoff_matrix.csv)) and Pareto visualization ([`results/figures/m7_policy_recall_fpr_tradeoff.png`](../results/figures/m7_policy_recall_fpr_tradeoff.png)). | Quantifies exact recall sacrifice vs. customer-harm reduction: on `S3` OOD, single-tier `rf_subgroup_aware` cuts FPR by `7.28 pp` (`9.58% -> 2.30%`) at an explicit **`-21.01 pp` recall cost** (`78.99% -> 57.98%`); recommended **`two_tier_calibrated_policy`** keeps **`2.30%` challenge FPR** while recovering **`73.15%` bot containment (`-5.84 pp` delta)** and lowest 5:1 cost (`209.47/1k`). |
| **M6 Instructor Feedback (98/100):** *"The four cases retain scenario context that can cue reviewers. Expand the blind sample and remove scenario hints before drawing conclusions about analyst performance."* | Expanded blind review 6× to **24 balanced cases** (12 humans, 12 bots across all 7 scenarios) under shuffled opaque IDs (`RC1-CASE-001`..`024`) with **zero** scenario names, drop IDs, raw session IDs, or cue tokens ([`results/m7_blind_review_packet.json`](../results/m7_blind_review_packet.json)), enforced fail-closed by `assert_blind_packet_leak_free`. | Post-unblinding reveals honest, uninflated single-telemetry limits: **`8/12` humans protected** (`4/12` wrongly challenged via reversible step-up because extreme rush/NAT features triggered `>=3/4` detectors), **`6/12` bots caught/escalated**, `2/12` held for evidence, and **`4/12` stealth bots deferred** — with **`0` autonomous bans**. |
| **M7 Roadmap:** Code freeze candidate, draft report, documentation & reproducibility check | Froze code (`v1.0.0-rc1`), authored [`RELEASE.md`](../RELEASE.md), unified Draft Final Report ([`report/final_report_draft.md`](../report/final_report_draft.md) & [`report/final_report_draft.pdf`](../report/final_report_draft.pdf)), ran clean-directory deterministic replay ([`results/m7_reproducibility_check.json`](../results/m7_reproducibility_check.json)) and SHA-256 artifact manifest ([`results/m7_release_manifest.json`](../results/m7_release_manifest.json)). | **6/6** base & holdout CSV splits match byte/LF SHA-256 and parsed DataFrames cleanly; **12/12** pinned dependencies match installed runtime; all automated `pytest` verification gates pass. |
| **Governance Clarity:** Distinguish output quality, supervisory mechanisms & human competence | Explicitly separated across Section 2.3, [`RELEASE.md`](../RELEASE.md), and the Draft Final Report. | Solo-author blind review validates the *blinding & audit mechanism*, not external multi-rater human factors. |

---

## 1. Explicit Policy-Selection Trade-Off Analysis (Resolving M5 Feedback)

Selecting an operating threshold for launch-queue bot defense requires an **explicit, transparent trade-off** between protecting legitimate high-intent shoppers (Human Challenge FPR) and containing scalping bots (Recall). Single-tier policies force an uncomfortable binary choice; a calibrated 3-tier RAI policy (`ALLOW` / `HUMAN_REVIEW` / `RECOMMEND_CHALLENGE`) decouples immediate user friction (`tau_high`) from bot containment (`tau_low`).

**Asymmetric Cost Model (per 1,000 sessions):**
$$\text{Cost}_{w} = \frac{w \cdot \text{FP}_{\text{challenge}} + 0.25w \cdot \text{FP}_{\text{review}} + 1.0 \cdot \text{FN}_{\text{allow}} + 0.30 \cdot \text{FN}_{\text{review}}}{N / 1000}$$
where $w \in \{1, 5, 10\}$ weights wrongful friction against a legitimate customer relative to a missed bot (and $0.30 \cdot \text{FN}_{\text{review}}$ conservatively charges residual bot-win leakage during manual triage, extending M6's baseline cost model).

### 1.1 Explicit Recall vs. Human-FPR Trade-Off Across Key Regimes

Source: [`results/m7_policy_tradeoff_matrix.csv`](../results/m7_policy_tradeoff_matrix.csv).

| Scenario | Policy | $\tau_{\text{low}}$ / $\tau_{\text{high}}$ | Challenge Human FPR | FPR Reduction vs. Std (pp) | Bot Containment Recall ($\ge\tau_{\text{low}}$) | **Recall Delta vs. Std (pp)** | Direct Challenge Recall ($\ge\tau_{\text{high}}$) | Cost / 1k (1:1) | **Cost / 1k (5:1)** | **Cost / 1k (10:1)** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1_normal_id_holdout` | `rf_standard_strict_5pct` | `0.4187 / 0.4187` | 0.0541 | 0.00 | 0.9809 | 0.00 | 0.9809 | 43.75 | 196.25 | 386.88 |
| `S1_normal_id_holdout` | `rf_conformal_ucb` | `0.4917 / 0.4917` | 0.0399 | +1.42 | 0.9725 | -0.84 | 0.9725 | 36.25 | 148.75 | 289.38 |
| `S1_normal_id_holdout` | `rf_subgroup_aware` | `0.6300 / 0.6300` | 0.0177 | +3.64 | 0.9343 | **-4.66** | 0.9343 | 31.88 | **81.88** | **144.38** |
| `S1_normal_id_holdout` | **`two_tier_calibrated_policy`** | `0.4917 / 0.6300` | **0.0177** | **+3.64** | **0.9725** | **-0.84** | 0.9343 | **27.91** | 93.53 | 175.56 |
| `S2_benign_flash_surge` | `rf_standard_strict_5pct` | `0.4187 / 0.4187` | 0.1242 | 0.00 | 0.9103 | 0.00 | 0.9103 | 122.50 | 595.00 | 1185.62 |
| `S2_benign_flash_surge` | `rf_conformal_ucb` | `0.4917 / 0.4917` | 0.0946 | +2.96 | 0.8333 | -7.70 | 0.8333 | 98.12 | 458.12 | 908.12 |
| `S2_benign_flash_surge` | `rf_subgroup_aware` | `0.6300 / 0.6300` | 0.0499 | +7.43 | 0.7179 | **-19.24** | 0.7179 | 61.25 | 251.25 | 488.75 |
| `S2_benign_flash_surge` | `hybrid_rf_ae_subgroup` | `0.5738 / 0.5738` | **0.0381** | **+8.61** | 0.6795 | **-23.08** | 0.6795 | **51.88** | **196.88** | **378.12** |
| `S2_benign_flash_surge` | **`two_tier_calibrated_policy`** | `0.4917 / 0.6300` | **0.0499** | **+7.43** | **0.8333** | **-7.70** | 0.7179 | 67.94 | 300.44 | 591.06 |
| `S3_ood_flash_drop` | `rf_standard_strict_5pct` | `0.4187 / 0.4187` | 0.0958 | 0.00 | 0.7899 | 0.00 | 0.7899 | 132.50 | 392.50 | 717.50 |
| `S3_ood_flash_drop` | `rf_conformal_ucb` | `0.4917 / 0.4917` | 0.0589 | +3.69 | 0.7315 | -5.84 | 0.7315 | 126.25 | 286.25 | 486.25 |
| `S3_ood_flash_drop` | `rf_subgroup_aware` | `0.6300 / 0.6300` | 0.0230 | +7.28 | 0.5798 | **-21.01** | 0.5798 | 150.62 | 213.12 | **291.25** |
| `S3_ood_flash_drop` | `hybrid_rf_ae_subgroup` | `0.5738 / 0.5738` | 0.0258 | +7.00 | 0.5467 | **-24.32** | 0.5467 | 163.12 | 233.12 | 320.62 |
| `S3_ood_flash_drop` | **`two_tier_calibrated_policy`** | `0.4917 / 0.6300` | **0.0230** | **+7.28** | **0.7315** | **-5.84** | 0.5798 | **122.59** | **209.47** | 318.06 |
| `S4_extreme_bot_flood` | `rf_standard_strict_5pct` | `0.4187 / 0.4187` | 0.1078 | 0.00 | 0.8671 | 0.00 | 0.8671 | **125.62** | 250.62 | 406.88 |
| `S4_extreme_bot_flood` | **`two_tier_calibrated_policy`** | `0.4917 / 0.6300` | **0.0302** | **+7.76** | **0.8301** | **-3.70** | 0.7632 | 147.38 | **197.38** | 259.88 |
| `S6_credential_stuffing_burst` | `rf_standard_strict_5pct` | `0.4187 / 0.4187` | 0.0607 | 0.00 | 0.9958 | 0.00 | 0.9958 | 43.75 | 213.75 | 426.25 |
| `S6_credential_stuffing_burst` | **`two_tier_calibrated_policy`** | `0.4917 / 0.6300` | **0.0241** | **+3.66** | **0.9896** | **-0.62** | 0.9771 | 24.87 | 107.38 | 210.50 |

![M7 Explicit Recall vs Human FPR Trade-Off](../results/figures/m7_policy_recall_fpr_tradeoff.png)

### 1.2 Explicit Operational Policy-Selection Rule
1. **Default Consumer Flash-Launch Policy (`two_tier_calibrated_policy`, $\tau_{\text{low}}=0.4917$, $\tau_{\text{high}}=0.6300$):** Best balanced choice when customer FP harm is 5:1–10:1 and an analyst triage band is available. On `S3` OOD, it cuts human challenge FPR from `9.58%` to **`2.30%`** (`-7.28 pp`) while **avoiding the `-21.01 pp` single-tier subgroup recall drop**, retaining **`73.15%` bot containment** (`-5.84 pp` vs. baseline) and achieving the lowest 1:1 (`122.59`) and 5:1 (`209.47`) cost.
2. **Ultra-High-FP-Penalty / Zero-Analyst-Capacity Drops (`rf_subgroup_aware` or `hybrid_rf_ae_subgroup`):** Prefer only when no live human triage queue exists and customer abandonment cost exceeds `10:1` (e.g., viral hype drop `S2`), explicitly accepting a **`-19.24 pp` to `-24.32 pp` recall sacrifice** in exchange for `2.30%–4.99%` FPR.
3. **Under Confirmed Volumetric Bot Flood (`S4`, 71% bots) with Equal Cost (1:1):** Only when bot volume overwhelms legitimate buyers AND FP penalties are symmetric (1:1) does the lower threshold (`rf_standard_strict_5pct`) outperform on raw cost (`125.62` vs. `147.38`); even in `S4`, at 5:1 FP:FN, `two_tier_calibrated_policy` still wins (`197.38` vs. `250.62`).

---

## 2. Expanded 24-Case Strictly Scenario-Blind & Hint-Free Human Oversight Audit (Resolving M6 Feedback)

### 2.1 Blinding Protocol & Automated Leak Prevention
To eliminate every potential reviewer cue identified in M6:
- **Sample Expansion (6×):** Expanded from 4 cases to **24 stratified cases** (exactly **12 humans** and **12 bots**) spanning all 7 normal/abnormal scenarios (`S1`–`S7`) and all 4 confusion quadrants (`TP`, `TN`, `FP`, `FN`) plus borderline `HUMAN_REVIEW` cases.
- **Complete Cue Stripping & Shuffling:** Cases were shuffled deterministically (`seed=202707`) and assigned opaque IDs (`RC1-CASE-001`..`RC1-CASE-024`). All `label`, `population`, `sub_population`, `scenario`, `drop_id`, raw `session_id` (which previously contained `_bot_` / `drop_XX`), `audit_category`, and `quadrant` fields were strictly removed from [`results/m7_blind_review_packet.json`](../results/m7_blind_review_packet.json) and isolated inside [`results/m7_blind_audit_key.json`](../results/m7_blind_audit_key.json).
- **Fail-Closed Automated Guard:** `assert_blind_packet_leak_free` recursively checks every JSON key and scans the full serialized review packet against 17 forbidden regex hint patterns before any blind review executes.

### 2.2 Post-Unblinding Audit Outcomes (`N = 24`)

Source: [`results/m7_blind_oversight_summary.csv`](../results/m7_blind_oversight_summary.csv) and [`results/m7_blind_decisions_log.jsonl`](../results/m7_blind_decisions_log.jsonl).

| Unblinded Ground Truth | `approve` (Step-Up Challenge) | `request_more_evidence` | `reject` (Clear Alert) | `escalate` (Offline Audit) | `defer` (Monitor Only) | Total | Post-Unblinding Operational Summary |
|---|---:|---:|---:|---:|---:|---:|---|
| **Humans (`label=0`)** | 4 | 3 | 1 | 0 | 4 | **12** | **`8/12` (66.7%) protected** (`0` challenge); **`4/12` (33.3%) wrongly challenged** (reversible step-up only, `0` bans). |
| **Bots (`label=1`)** | 5 | 2 | 0 | 1 | 4 | **12** | **`6/12` (50.0%) caught/escalated** (`5 approve`, `1 escalate`); `2/12` (16.7%) held for evidence; **`4/12` (33.3%) missed** (`S5`/`S7` stealth). |
| **Total** | **9** | **5** | **1** | **1** | **8** | **24** | **Autonomous permanent bans executed: `0 / 24` (`0.0%`).** |

![M7 Expanded 24-Case Strictly Scenario-Blind Oversight Audit](../results/figures/m7_blind_oversight_audit.png)

### 2.3 Crucial Governance Distinction: Deterministic Blind Protocol vs. Solo-Author Manual Walkthrough
Removing scenario hints produced a **far more honest and scientifically valuable finding** than the 4-case M6 review. To avoid conflating detector performance, supervisory machinery, and human judgment, we explicitly separate all four layers:
1. **Detector Output Quality:** When extreme `anxious_refresher` or `shared_nat_mobile` humans trigger 3 of 4 detectors (`RC1-CASE-011`, `017`, `021`, `022`), they look indistinguishable from bots on 11 per-session HTTP/queue features; conversely, `S5` residential-proxy and `S7` slow-drip bots (`RC1-CASE-001`, `002`, `008`, `016`) blend completely into human browsing (`RF <= 0.4909`, `0/4` models flagged).
2. **Supervisory Mechanism (Verified Deterministically):** The 3-tier governance mechanism strictly enforced **zero autonomous permanent bans (`0/24`)**, held 100% of borderline `HUMAN_REVIEW` cases (`3` humans, `2` bots) for external corroboration rather than rushing to challenge, protected `8/12` humans from wrongful friction, rejected a high-RF shared-NAT FP (`RC1-CASE-009`, `AE=0.2864`) based purely on cross-model disagreement, and logged every decision with `meta_ai_challenge_check`, `uncertainty_note`, and `telemetry_sha256_16`.
3. **Deterministic Blind Protocol (`N=24`) vs. Solo-Author Manual Walkthrough (`N=8`):** While [`results/m7_blind_decisions_log.jsonl`](../results/m7_blind_decisions_log.jsonl) evaluates a deterministic telemetry-only blind triage heuristic across all 24 packets, [`results/m7_human_manual_review_record.json`](../results/m7_human_manual_review_record.json) records an explicit 8-case manual solo-author walkthrough across stratified blind packets (`RC1-CASE-001`, `003`, `004`, `005`, `009`, `011`, `013`, `017`). Manual review agreed with the deterministic protocol on **`4/8` (`50.0%`)** cases and diverged honestly on 4 cases: it escalated `RC1-CASE-001` (`RF=0.4909`, `0.0008` below `tau_low`, `checkout=6.10s`, unblinded `S5` stealth bot) for offline audit, held `RC1-CASE-011` and `RC1-CASE-017` (`AE <= 0.292`, human-plausible timing/checkout, unblinded `anxious_refresher` humans) for more evidence instead of challenging, and deferred `RC1-CASE-013` (`RF=0.066`, `checkout=13.77s`, unblinded stealth bot).
4. **Human Competence Boundary (Explicit Limitation):** Both reviews are solo-student validations demonstrating blinding integrity and protocol-vs-human divergence; neither constitutes an external multi-rater SOC human-factors study.

---

## 3. Clean-Environment Deterministic Data & 4-Model Retraining Replay + Linux CI

Source: [`results/m7_reproducibility_check.json`](../results/m7_reproducibility_check.json), [`results/m7_reproduction_log.txt`](../results/m7_reproduction_log.txt), [`results/m7_release_manifest.json`](../results/m7_release_manifest.json), and [`../../.github/workflows/final-project-ci.yml`](../../.github/workflows/final-project-ci.yml).

- **Exact Pinned Runtime (`requirements.txt`):** **12/12** direct dependencies (`numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `matplotlib==3.11.2`, `shap==0.54.1`, `pytest==9.2.0`, `nbformat==5.11.1`, `nbconvert==7.18.0`, `nbclient==0.11.0`, `ipykernel==7.4.0`, `jupyter-client==8.10.0`) matched installed versions on Python `3.12.16`.
- **Isolated Clean Data Replay:** All 6 committed CSV splits (`train`, `calibration`, `test_in_dist`, `test_ood_drop` at `seed=42`; `test_holdout_id`, `test_holdout_ood` at `seed=2027`) were regenerated into an isolated temporary directory and verified **100% DataFrame-identical** and **LF-normalized SHA-256 identical** to committed files and manifests (with cross-platform CRLF/LF manifest verification for Linux/macOS):

| Split | Seed | Rows | Parsed DataFrame Equal | LF SHA-256 Equal | Matches Manifest | SHA-256 Prefix (LF) |
|---|---:|---:|:---:|:---:|:---:|---|
| `train` | 42 | 3,200 | PASS | PASS | PASS | `4bf7484ba584ba41` |
| `calibration` | 42 | 1,200 | PASS | PASS | PASS | `10d4cc66376164ac` |
| `test_in_dist` | 42 | 1,600 | PASS | PASS | PASS | `b036faa75f09860e` |
| `test_ood_drop` | 42 | 1,600 | PASS | PASS | PASS | `86d31e7f63c3a0fb` |
| `test_holdout_id` | 2027 | 1,600 | PASS | PASS | PASS | `7145eeb720e78a4e` |
| `test_holdout_ood` | 2027 | 1,600 | PASS | PASS | PASS | `66e8f1b309da75db` |

- **Independent 4-Model Retraining Replay (`all_model_retraining_replays_match: true`, `exact_zero_delta: true`):** All 4 models (`RuleBasedBotDetector`, `IsolationForestDetector`, `AutoencoderDetector`, `RandomForestDetector`) were retrained from scratch inside the isolated clean replay on freshly regenerated `train.csv`, calibrated strictly on `calibration.csv`, and evaluated on regenerated `test_holdout_id` and `test_holdout_ood`, reproducing every committed metric (`precision`, `recall_all_bots`, `f1`, `roc_auc`, `fpr_human_overall`) in `results/m5_independent_holdout_metrics.csv` to **`0.000000` maximum absolute delta**.
- **Second-Platform Continuous Integration:** GitHub Actions workflow [`.github/workflows/final-project-ci.yml`](../../.github/workflows/final-project-ci.yml) independently installs pinned `requirements.txt` on `ubuntu-latest` (Python `3.12`), runs the clean data + 4-model retraining replay check, and executes the full `pytest -v` suite on every push.

---

## 4. Draft Final Report, Draft Defense Presentation & Handoff to M8 (Final Submission)

- **Draft Final Report (Ready for Instructor Feedback):**
  - Markdown source: [`report/final_report_draft.md`](../report/final_report_draft.md)
  - Rendered 6-page A4 PDF: [`report/final_report_draft.pdf`](../report/final_report_draft.pdf) (reproducible via `python -m src.build_report_pdf`)
- **Draft Defense Presentation Deck (8-Slide 16:9 Widescreen PDF):**
  - Rendered PDF: [`report/presentation_draft.pdf`](../report/presentation_draft.pdf) (reproducible directly from CSV/JSON artifacts via `python -m src.build_presentation_pdf`)
- **Live Demonstration Notebook (M3–M7 Unified):** [`notebooks/01_end_to_end_demo.ipynb`](../notebooks/01_end_to_end_demo.ipynb) (20 cells executed cleanly with 0 errors)
- **Code Freeze & Fresh Reproduction Log:** [`RELEASE.md`](../RELEASE.md) (`v1.0.0-rc1`) & [`results/m7_reproduction_log.txt`](../results/m7_reproduction_log.txt)
- **Remaining M8 Finalization (Due 2027-01-31):** Incorporate any instructor feedback on the M7 draft report and draft slides, promote both to final versions, and confirm the final pre-defense build SHA.
