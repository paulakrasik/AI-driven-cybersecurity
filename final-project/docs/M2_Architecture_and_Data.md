# Milestone 2 (M2) — Architecture, Data Design, Threat Model & Evaluation Plan

- **Project:** Behavioral Bot Detection and Adversarial ML in Simulated Product-Launch Queues
- **Student / Group:** Paula Krasikov (Group 7 — Solo, Type 2 Integrated Project)
- **Date:** 2026-12-20
- **Safety Boundary:** 100% local, isolated synthetic simulation. No live scraping, no external retail interaction, no real user data or credentials.

---

## 1. System Architecture & Data Flow

The system follows the layered AI-SOC architecture studied in the course (Lectures 4–5 and Labs 2a, 2b, 4): separating **telemetry generation**, **deterministic feature extraction**, **ML anomaly/classification scoring**, **calibrated policy routing (RAI)**, **explainability (XAI)**, and **human-supervised Meta-AI review**.

```mermaid
flowchart TD
    A["Isolated Synthetic Launch-Queue Simulator<br/>(Humans incl. Edge Cases, Simple Bots, Evasive Bots)<br/>Fixed Seeds + Disjoint drop_id Scenarios"] --> B["Scenario-Level Splitter & Leakage Guard<br/>Train (Drops 1-4) | Calibration (Drops 5-6)<br/>Test ID (Drops 7-8) | Test OOD (Drops 9-10)"]

    B --> C["Deterministic Feature Pipeline<br/>11 Behavioral & Network Features<br/>(StandardScaler fit on Train ONLY)"]

    C --> D1["Rule-Based Baseline<br/>(Transparent Heuristic Score)"]
    C --> D2["Isolation Forest<br/>(Unsupervised — Fit on Train Humans Only)"]
    C --> D3["Random Forest<br/>(Supervised — Fit on Train All Classes)"]
    C --> D4["Autoencoder [M4]<br/>(Unsupervised DL — Fit on Train Humans Only)"]

    D1 & D2 & D3 & D4 --> E["Threshold Calibration Engine<br/>(Fit on Calibration Split ONLY)<br/>Equal-FPR Budgets: 2% Strict / 5% Standard"]

    E --> F["RAI Policy & 3-Tier Triage Router<br/>Low Risk: ALLOW<br/>Borderline Band: HUMAN_REVIEW<br/>High Risk: RECOMMEND_CHALLENGE (Human Approval)"]

    F --> G["XAI Layer [M5: SHAP]<br/>Feature Attribution for TP, TN, FP, and FN Cases"]
    F & G --> H["Meta-AI Verification & Human Analyst Queue<br/>Check Evidence Independence, Uncertainty, Missed Events<br/>Decisions: approve | reject | escalate | request_more_evidence | defer"]

    H --> I["Audit Log & Multi-Round Arms Race [M4-M5]<br/>Adaptive Bot Tunes Spoofable Parameters Under Sellout Constraint<br/>Detector Hardening Across >= 3 Rounds"]
```

*(A rendered PNG version of this architecture diagram is generated automatically by the pipeline at `results/figures/architecture_diagram.png`.)*

### Architectural Separation of Responsibilities

| Layer | Responsibility | Hard Invariant / Control |
|---|---|---|
| **1. Data Generator** | Simulates product-launch queue sessions across distinct drops (`drop_id`) | Fully local, deterministic via explicit `seed`, zero real PII |
| **2. Split & Feature Layer** | Enforces scenario-level disjoint splits and computes 11 typed numerical features | `StandardScaler` fit on `train` only; zero entity/drop overlap across splits |
| **3. Detection Models** | Produce continuous bot-risk scores `[0, 1]` | Unsupervised models (IF, future AE) see **only human training sessions**; RF uses labeled training split |
| **4. Calibration Engine** | Maps raw scores to decision thresholds using **only the Calibration split** | Guarantees fair cross-model comparison at identical human FPR budgets (2% and 5%) |
| **5. RAI Governance Router** | Converts risk score into a proportionate operational tier (`ALLOW`, `HUMAN_REVIEW`, `RECOMMEND_CHALLENGE`) | **No autonomous permanent account bans**; borderline sessions route to human review |
| **6. XAI & Meta-AI Layer** | Surfaces feature evidence, uncertainty flags, single-source correlation warnings, and missed-event samples | Human analyst retains final **Decision Sovereignty**; model scores are never treated as calibrated probabilities of malice |

---

## 2. Synthetic Data Design & Leakage Controls

### 2.1 Populations and Realistic Edge-Case Sub-Populations

A common failure mode of synthetic cybersecurity datasets is overly clean class separation, which yields inflated F1 ≈ 1.00 and hides real-world False Positive (FP) risks. To address instructor feedback explicitly, each population includes realistic sub-behaviors with deliberate overlap:

| Population | Sub-population | Share (ID) | Behavioral Characteristics | Why It Matters |
|---|---|---|---|---|
| **Human (`label=0`)** | `casual_buyer` | 48% | Natural browsing (3–6 distinct pages), moderate request rate, irregular inter-request timing (high CV), 1–2 accounts/IP, normal checkout time (12–45 s) | Baseline benign shopper |
| **Human (`label=0`)** | `anxious_refresher` | 12% | Legitimate fan refreshing rapidly before/during drop launch (elevated request rate, shorter delays, lower page variety) | **FP stress test:** mimics bot speed |
| **Human (`label=0`)** | `shared_nat_mobile` | 10% | Legitimate buyer on university/office Wi-Fi or carrier-grade NAT (4–9 accounts sharing one IP, occasional login typo) | **FP stress test:** mimics bot IP sharing |
| **Simple Bot (`label=1`)** | `naive_scalper` | 18% | High request rate, very low inter-request variance (robotic cadence), skips product browsing straight to cart/checkout (`direct_checkout_ratio` high), many accounts per IP, elevated failed logins | Baseline automated threat |
| **Evasive Bot (`label=1`)** | `stealth_scalper` | 12% | Injects random timing jitter, visits 2–4 decoy pages to mimic browsing, moderates request rate, uses semi-rotated proxy pools — yet remains constrained by launch sellout speed and multi-account economics | Core adversarial challenge |

### 2.2 Feature Schema & Spoofability Taxonomy

Every session record contains metadata (`session_id`, `drop_id`, `split`, `population`, `sub_population`, `label`, `ip_cluster_id`, `account_id`) plus **11 behavioral and network features** fed to the models:

| # | Feature Name | Unit / Range | Definition | Adversary Spoofability |
|---|---|---|---|---|
| 1 | `requests_per_min` | req/min (`>0`) | Mean HTTP requests per minute during the launch session | **Easy** (bot can throttle, at cost of win speed) |
| 2 | `mean_inter_req_sec` | seconds (`>0`) | Mean interval between consecutive requests | **Easy** (sleep injection) |
| 3 | `inter_req_cv` | ratio (`≥0`) | Coefficient of variation ($\sigma / \mu$) of inter-request intervals | **Easy–Medium** (synthetic jitter can mimic variance, though correlated bursts leak) |
| 4 | `page_seq_entropy` | bits (`[0, 3]`) | Shannon entropy of visited page types (`home`, `catalog`, `product`, `queue`, `cart`, `checkout`) | **Easy** (add decoy page fetches) |
| 5 | `unique_pages_ratio` | ratio (`[0, 1]`) | Fraction of distinct page types visited before checkout attempt | **Easy** (decoy browsing) |
| 6 | `direct_checkout_ratio` | ratio (`[0, 1]`) | Share of requests hitting `/queue`, `/cart`, or `/checkout` endpoints directly | **Easy–Medium** (adding decoy requests raises latency) |
| 7 | `checkout_fill_sec` | seconds (`>0`) | Time from entering `/checkout` to submitting payment/order form | **Medium** (artificial sleep reduces checkout win rate during sellouts) |
| 8 | `accounts_per_ip` | count (`≥1`) | Distinct accounts observed from the same IP address within the launch window | **Hard / Costly** (requires residential proxy infrastructure per account) |
| 9 | `failed_logins` | count (`≥0`) | Failed authentication attempts prior to entering the queue | **Medium–Hard** (elevated when reusing credential-stuffed or newly bought accounts) |
| 10 | `session_duration_sec` | seconds (`>0`) | Total session length from first request to drop completion/exit | **Medium** (bounded by inventory sellout time) |
| 11 | `header_anomaly_score` | score (`[0, 1]`) | Normalized mismatch between TLS/HTTP headers and claimed browser profile | **Medium** (headless browser spoofing helps, but full fingerprint parity is costly) |

### 2.3 Independent Scenario-Level Splits & Data Leakage Controls

To prevent data leakage and test generalization beyond memorized generator parameters, data is partitioned by **disjoint launch scenarios (`drop_id`)** and **disjoint entity namespaces** (non-overlapping `ip_cluster_id`, `account_id`, and `session_id` pools):

| Split | Scenarios (`drop_id`) | Sessions | Purpose | Allowed Operations |
|---|---|---|---|---|
| **`train`** | `drop_01` – `drop_04` | 3,200 | Model training | Fit `StandardScaler`, Isolation Forest (humans only), Random Forest (all classes), and future Autoencoder (humans only) |
| **`calibration`** | `drop_05` – `drop_06` | 1,200 | Threshold selection & hyperparameter validation | Select thresholds matching target human FPR budgets (2% and 5%); tune RAI borderline band |
| **`test_in_dist`** | `drop_07` – `drop_08` | 1,600 | Held-out in-distribution evaluation | **Read-only evaluation**; never used for fitting, scaling, or threshold tuning |
| **`test_ood_drop`** | `drop_09` – `drop_10` | 1,600 | **Unseen Out-of-Distribution (OOD) generalization test** | **Read-only evaluation** under shifted conditions (see below) |

#### What Changes in the Unseen OOD Scenarios (`test_ood_drop`)?
The OOD scenarios simulate a high-hype flash launch whose generative parameters were **never seen during training or calibration**:
1. **Higher human urgency:** Greater proportion of `anxious_refresher` (22% vs. 12%) and `shared_nat_mobile` (15% vs. 10%) shoppers, increasing FP pressure.
2. **Shifted bot composition & unseen stealth strategy:** Higher share of evasive bots (24% vs. 12%) using **unseen residential-proxy evasion** (lower `accounts_per_ip`, slower `checkout_fill_sec`, richer decoy browsing, lower `header_anomaly_score`) and shifted launch-window base rates.
3. **Explicit Leakage Verification (automated in `tests/test_data_generator.py`):**
   - `assert set(train.drop_id).isdisjoint(cal.drop_id, test_id.drop_id, test_ood.drop_id)`
   - `assert set(train.session_id).isdisjoint(...)` and disjoint `account_id` / `ip_cluster_id` pools across splits.
   - Verified zero leakage in scaler/threshold fitting via unit tests.

---

## 3. Threat Model (STRIDE, MITRE ATLAS & MITRE ATT&CK Gap Analysis)

### 3.1 Protected Assets & Adversary Profile
- **Protected Assets:** Fair queue allocation for legitimate human customers, limited inventory integrity, authentication service availability, and detector/governance integrity.
- **Adversary:** Financially motivated scalping operator running automated checkout bots across multiple accounts and proxies.
  - **Knowledge / Access:** Black-box to grey-box query access — the operator cannot edit model weights, but observes outcomes (blocked / challenged / allowed / checkout success) across launch attempts and iteratively adjusts bot parameters (timing, jitter, browsing sequence, proxy density).
  - **Economic & Physical Constraints:** Must complete checkout within the limited inventory window (e.g., `T_sellout`), and faces real monetary cost for residential proxies (reducing `accounts_per_ip`) and browser-fingerprint realism (`header_anomaly_score`).

### 3.2 Pipeline Threat Analysis (STRIDE Summary)

| STRIDE Category | Threat to the Launch-Queue Detection System | Mitigation in Architecture |
|---|---|---|
| **Spoofing** | Evasive bots spoof human request cadence, page paths, and browser headers | Multi-feature behavioral fusion + harder-to-spoof network/economic signals (`accounts_per_ip`, `checkout_fill_sec`) |
| **Tampering** | Poisoning training logs if unverified automated labels are fed back into retraining | Human-verified audit labels required before retraining; frozen calibration splits |
| **Repudiation** | Disputed customer blocks without traceable rationale | Full structured audit log (`session_id`, score, threshold, top features, analyst decision & justification) |
| **Information Disclosure** | Publicly exposing exact SHAP rules or thresholds helps bots reverse-engineer evasion | Explanations are internal analyst-facing only; never returned verbatim to end-user error pages |
| **Denial of Service** | Bot surge floods queue/detector or induces massive analyst review backlog (alert fatigue) | Fast vectorized CPU inference (<5 ms/batch) + bounded 3-tier routing so only true borderline sessions enter human review |
| **Elevation of Privilege** | Automated model directly banning accounts without oversight | Hard RAI boundary: ML outputs are advisory; high-impact bans require human authorization |

### 3.3 MITRE ATLAS Mapping (Adversarial ML Threats)

Because this project explicitly studies an adaptive adversary targeting an ML detector, **MITRE ATLAS** is the primary framework for modeling the adversarial arms race:

| Observed / Simulated Behavior | MITRE ATLAS Technique | Evidence Basis & Scope |
|---|---|---|
| Bot iteratively queries simulated launch endpoint and observes risk/block feedback | [AML.T0040 — ML Model Inference API Access](https://atlas.mitre.org/techniques/AML.T0040) | Direct: evasive bot queries the detector interface in simulation rounds |
| Bot tunes delays, jitter, and page transitions to push risk score below threshold | [AML.T0015 — Evade ML Model](https://atlas.mitre.org/techniques/AML.T0015) / [AML.T0043 — Craft Adversarial Data](https://atlas.mitre.org/techniques/AML.T0043) | Direct: parameter optimization across arms-race rounds 1–3+ |
| Risk of attacker abusing leaked SHAP explanations to identify high-weight features | [AML.T0044 — Full ML Model Access / Reconnaissance](https://atlas.mitre.org/techniques/AML.T0044) | Analytical risk discussed in XAI security section |

### 3.4 Evidence-Based MITRE ATT&CK Mapping & Explicit Framework Limitations

Following course standards (Lab 1 / Lab 2a / Instructor M1 feedback), **MITRE ATT&CK is mapped strictly where telemetry provides concrete evidence — and NOT forced onto behaviors outside ATT&CK's domain.**

| Observable Session Evidence | Candidate MITRE ATT&CK Mapping | Confidence & Caveat (Observed vs. Inferred) |
|---|---|---|
| Elevated `failed_logins` (≥ 3) combined with high `accounts_per_ip` | [TA0006 Credential Access — T1110.004 Credential Stuffing](https://attack.mitre.org/techniques/T1110/004/) | **Moderate (hypothesis only):** High failed logins on shared IPs are *consistent* with credential stuffing, but can also reflect a user forgetting a password behind campus NAT. Cannot confirm compromise without identity-provider/breach-list corroboration. |
| Automated rapid traversal of product/inventory pages (`requests_per_min` high, low `inter_req_cv`) | [TA0009 Collection — T1119 Automated Collection](https://attack.mitre.org/techniques/T1119/) | **Weak / Partial analogy:** Technically captures automated data retrieval, but ATT&CK defines T1119 primarily for post-compromise enterprise data harvesting rather than public storefront scraping. |
| Suspected use of purchased or compromised shopper accounts | [TA0001 Initial Access — T1078 Valid Accounts](https://attack.mitre.org/techniques/T1078/) | **Inferred only (unconfirmed):** Behavioral telemetry alone cannot distinguish a newly created bot account from a compromised legitimate account. |

#### Where MITRE ATT&CK Does NOT Fit (Gap Analysis)
Enterprise MITRE ATT&CK models **post-compromise enterprise intrusions** (endpoint execution, privilege escalation, lateral movement, data exfiltration). In e-commerce product-launch bot defense:
1. **No host compromise occurs:** Scalping bots operate externally against public web APIs using valid HTTP flows. Tactics such as *Execution*, *Persistence*, *Privilege Escalation*, and *Lateral Movement* do not apply.
2. **Economic abuse vs. classic intrusion:** Queue jumping, inventory hoarding, and scalping exploit **business logic** rather than software vulnerabilities.
3. **Better-aligned complementary taxonomy:** **OWASP Automated Threats to Web Applications (OAT)** directly describes these behaviors — specifically **OAT-005 (Scalping)**, **OAT-021 (Denial of Inventory)**, **OAT-019 (Account Creation)**, and **OAT-008 (Credential Stuffing)**. Documenting this boundary avoids misleading SOC alerts and demonstrates calibrated CTI reasoning.

---

## 4. Quantitative Evaluation Plan & Acceptance Targets

### 4.1 Fair Comparison Under Equal False Positive Budgets

Comparing an unsupervised model and a supervised model at arbitrary default thresholds is invalid because one may operate at 1% FPR while another operates at 15% FPR. Therefore, all models are evaluated under **matched human False Positive Rate (FPR) operating points** calibrated **exclusively on the `calibration` split**:
- **Strict Operating Point (`FPR_target ≤ 2.0%` on human sessions):** Reflects high-value retail launches where mistakenly blocking legitimate customers is very costly.
- **Standard Operating Point (`FPR_target ≤ 5.0%` on human sessions):** Reflects aggressive anti-scalping launches where secondary challenges (e.g., step-up verification or human review) are acceptable.

### 4.2 Quantitative Targets

| Metric | Scope | Target (M3 Baseline — ID Test) | Target (M3 Baseline — OOD Test) | Rationale |
|---|---|---|---|---|
| **Human FPR (Strict Tier)** | All models | **≤ 2.5%** (target calibrated at 2.0%) | **≤ 5.0%** (explicitly measure drift!) | Protects real customers; OOD drift reveals fragility |
| **Human FPR (Standard Tier)** | All models | **≤ 5.5%** (target calibrated at 5.0%) | **≤ 8.0%** | Bounded alert/challenge burden |
| **Random Forest — Recall (All Bots @ 5% FPR)** | Supervised | **≥ 0.88** | **≥ 0.70** | Strong in-distribution performance; OOD drop expected & analyzed |
| **Random Forest — Evasive Bot Recall (@ 5% FPR)** | Supervised | **≥ 0.72** | **≥ 0.50** | Tests detection beyond trivial naive bots |
| **Isolation Forest — Recall (All Bots @ 5% FPR)** | Unsupervised | **≥ 0.60** | **≥ 0.50** | Trained on humans only — lower ID recall than RF, potentially steadier under unseen bot shifts |
| **Rule Baseline — Recall (@ matched FPR)** | Heuristic | Benchmark reference | Benchmark reference | Demonstrates where static rules fail on evasive bots and over-flag anxious humans |
| **Multi-Seed Stability** | 5 seeds (`42, 101, 202, 303, 404`) | Report Mean ± Std for all metrics | Report Mean ± Std for all metrics | Prevents cherry-picking a single lucky seed |

### 4.3 Cost of False Positives vs. False Negatives

In product-launch e-commerce, **errors are asymmetric**:
- **False Positive (Human classified as Bot):** A genuine fan waiting in a drop queue is blocked or kicked out. Impact: lost sale, high customer churn, social media backlash, and potential accessibility/fairness harm (e.g., penalizing users on shared university/mobile NAT IPs or fast anxious refreshers).
- **False Negative (Bot classified as Human):** A scalper secures limited stock, degrading fairness and driving legitimate buyers to secondary resale markets.
- **Architectural Response:** Instead of binary `ALLOW / BLOCK`, the RAI router uses **two calibrated thresholds** ($\tau_{\text{low}}, \tau_{\text{high}}$):
  - `score < τ_low` → `ALLOW`
  - `τ_low ≤ score < τ_high` → `HUMAN_REVIEW` (borderline gray zone; no automatic block)
  - `score ≥ τ_high` → `RECOMMEND_CHALLENGE` (reversible step-up challenge or human-approved block; **never autonomous permanent ban**)

---

## 5. Pre-Specified Adversarial Arms-Race Protocol (M4–M6)

All adversarial experiments run **strictly inside the local Python simulator**:
1. **Round 0 (Baseline):** Train detectors on clean `train` split (Humans + Simple Bots + Baseline Evasive Bots). Calibrate thresholds on `calibration` split. Measure baseline recall on `evasive_bot` and FPR on `human`.
2. **Round $k \in \{1, 2, 3\}$ (Attacker Adaptation):**
   - The adaptive bot queries the current detector's risk score on candidate parameter vectors (throttled `requests_per_min`, increased `inter_req_cv`, decoy pages raising `page_seq_entropy`, slower `checkout_fill_sec`), subject to a **realistic drop-win utility constraint**:
     $$\text{session\_duration\_sec} \le T_{\text{sellout}} \quad \text{and} \quad \text{proxy\_cost}(\text{accounts\_per\_ip}) \le B_{\text{budget}}$$
   - Generate a fresh held-out Round-$k$ adversarial batch and measure **pre-retraining evasion degradation** (drop in Recall & F1).
3. **Round $k$ (Defender Hardening):**
   - Incorporate human-verified samples from Round-$k$ review into an expanded training set (keeping test drops strictly disjoint), recalibrate thresholds to preserve the **same human FPR budget**, and re-evaluate on both Round-$k$ and a fresh Round-$(k+1)$ attacker.
4. **Feature Resilience Analysis:** Quantify per-feature shift across rounds to empirically separate **easy-to-spoof** features from **costly/hard-to-spoof** features.

---

## 6. XAI, RAI & Meta-AI Human Oversight Protocol

Directly applying Lecture 5 and Lab 2a (*Decision Sovereignty*):
1. **Explainability (XAI — SHAP in M5, Transparent Feature Deviations in M3):**
   - Explain **True Positives**, **True Negatives**, **False Positives** (e.g., anxious human refresher or shared-NAT buyer), and **False Negatives** (stealth bot that slipped past threshold).
   - Explicitly test whether explanations can be **plausible yet misleading** (e.g., SHAP highlighting `accounts_per_ip` on a legitimate campus NAT user).
2. **Meta-AI Verification & Challenge Protocol:**
   - Every flagged or sampled case in the analyst review queue includes:
     - **Raw observed telemetry** (separated from model score)
     - **Model agreement / disagreement** across Rule Baseline, Isolation Forest, and Random Forest (recognizing that agreement across models trained on the *same* session log is **correlated**, not independent corroboration!)
     - **Uncertainty indicators** (borderline score proximity, OOD feature range warning, missing external corroboration such as device attestation / payment instrument / historical account age)
     - **Missed-event audit sampling:** A small random sample of low-score sessions (potential FNs) is included in periodic review so analysts verify blind spots, not only alerts.
   - **Five Governed Human Decisions:** `approve`, `reject`, `escalate`, `request_more_evidence`, `defer` — each recorded with mandatory free-text justification referencing observed evidence, uncertainty, and proportionality.

---

## 7. Reproducibility & Verification Plan

- **Deterministic Seeds:** Master seed `42` for the frozen benchmark dataset plus multi-seed evaluation suite (`42, 101, 202, 303, 404`).
- **Frozen Artifacts:** `data/generation_config.json` and `data/data_manifest.json` (with exact row counts and SHA-256 hashes of every CSV).
- **Automated Verification (`pytest`):** Unit and integration tests verifying reproducibility, disjoint scenario/entity splits (zero leakage), calibration-only threshold fitting, governance routing invariants (no autonomous bans), and schema validation.
- **CPU-First Execution:** Runs completely on a standard laptop CPU in under 15 seconds with `python -m src.run_baseline`.
