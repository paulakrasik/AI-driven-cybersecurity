# Lab 2b – High Load Observability in an Agentic SOC Pipeline

**Student Name:** Paula Krasikov  
**Student ID:** `211513015`  
**Workload Profile Evaluated:** `burst` (benchmarked against `normal` baseline)  
**System & Experiment Conditions:** Local Windows/Docker environment running Redpanda (single partition `morpheus.alerts:0`), Python 3.13 (`morpheus_lite_detector.py`, `agent_orchestrator.py`, `label.provider = deterministic`), and Streamlit Dashboard.

---

## 1. Executive Summary & Reproducible Setup

To evaluate how an AI assisted Security Operations Center (SOC) pipeline behaves under sudden telemetry surges, two isolated experiments were executed on the **Morpheus Lite** architecture (`Telemetry Generator -> Redpanda -> AI Detector -> Agent Orchestrator -> Dashboard`):

1. **Baseline Run (`normal`):** 500 synthetic events at a target rate of `25 eps` (`run_id: 65ff8a1b-212c-4d43-a848-912482040cb2`, executed `2026-11-27 14:10:32–14:11:10 UTC`).
2. **High Load Stress Run (`burst`):** 2,000 synthetic events emitted in high-intensity waves at a target rate of `100 eps` (`run_id: 4ab04f5b-9c99-4a43-a314-b1c3349237af`, executed `2026-11-27 14:26:54–14:29:26 UTC`).

**Isolation Protocol:** Prior to each run, consumers were started before telemetry generation, and `data/high_load_metrics.jsonl` was cleared to prevent cross-run metric contamination. Both runs achieved **100% event completion** with zero dropped messages, but the `burst` workload drove the **Detector** stage to **97.5% peak utilization**, inflating full pipeline end to end latency from a mean of **9.09 s** to **59.92 s** (peaking at **120.21 s**).

## 2. Quantitative Comparison: `Normal` vs. `Burst`

All figures below are derived directly from the exported telemetry logs (`lab2b_normal_65ff8a1b_metrics.csv` and `lab2b_burst_4ab04f5b_metrics.csv`) and cross-checked with the live dashboard.

| Metric | `normal` Profile (Baseline) | `burst` Profile (High-Load) | Relative Change / Impact |
| :--- | :--- | :--- | :--- |
| **Run ID** | `65ff8a1b` | `4ab04f5b` | Clean isolated runs |
| **Target Arrival Rate** | `25.0 eps` | `100.0 eps` | `4.0x` target rate |
| **Total Events Generated / Processed** | `500` events / `500` alerts | `2,000` events / `2,000` alerts | `100%` completion (0 dropped) |
| **Generator Active Emission Window** | `19.94 s` | `31.15 s` | Concentrated burst waves |
| **Total Pipeline Drain Duration** | `37.94 s` | `151.48 s` | `3.99x` total recovery time |
| **Generator Arrival Rate ($\lambda$)** | Mean: `25.19 eps` (Max: `63.63`) | Mean: `78.09 eps` (Max: `155.66`) | $\lambda \gg \mu_1$ during burst waves |
| **Detector Throughput ($\mu_1$)** | Mean: `13.43 eps` (Median: `13.43`) | Mean: `13.28 eps` (Median: `13.46`) | Hard capacity ceiling at `~13.4 eps` |
| **Orchestrator Throughput ($\mu_2$)** | Mean: `14.51 eps` (Median: `13.50`) | Mean: `13.41 eps` (Median: `13.48`) | Paced by Detector output rate |
| **Detector Queue Wait (`queue_wait_ms`)** | Mean: `8,943.36 ms` (`8.94 s`)<br>P95: `16,844.13 ms` | Mean: `59,852.73 ms` (`59.85 s`)<br>P95: `114,512.03 ms` (Max: `120.10 s`) | **`6.69x` increase** in mean wait |
| **Detector Processing (`stage_latency_ms`)** | Mean: `66.90 ms` (Median: `64.61 ms`) | Mean: `67.20 ms` (Median: `63.36 ms`) | **Unchanged** (no compute degradation) |
| **Orchestrator Queue Wait (`queue_wait_ms`)** | Mean: `60.56 ms` (Median: `7.90 ms`) | Mean: `8.49 ms` (Median: `7.48 ms`) | Negligible (`< 9 ms` average) |
| **Orchestrator Processing (`stage_latency_ms`)** | Mean: `38.60 ms` (Median: `35.89 ms`) | Mean: `36.30 ms` (Median: `35.26 ms`) | Stable (`~27.5 eps` theoretical capacity) |
| **Orchestrator XAI Latency (`xai_latency_ms`)** | Mean: `0.006 ms` | Mean: `0.006 ms` | Deterministic XAI overhead is negligible |
| **Full-Pipeline E2E Latency** | Mean: `9,093.15 ms` (`9.09 s`)<br>P95: `16,956.22 ms` (Max: `17.87 s`) | Mean: `59,915.34 ms` (`59.92 s`)<br>P95: `114,605.08 ms` (Max: `120.21 s`) | **`6.59x` increase**; **>99.8%** due to queuing |
| **Peak Ingress Backlog (`Kafka -> Detector`)** | `238` events (at `t = 19 s`) | `1,580` events (at `t = 31 s`) | **`6.64x` larger** peak queue depth |
| **Peak Alert Backlog (`Detector -> Orch.`)** | `14` alerts | `1` alert | Downstream queue never accumulated |
| **Detector Utilization ($\rho_1$)** | Mean: `89.9%` | Mean: `89.2%` / Peak: `97.5%` | Critical saturation ($\rho \to 1$) |
| **Orchestrator Utilization ($\rho_2$)** | Mean: `56.0%` | Mean: `48.7%` / Peak: `53.5%` | Ample spare capacity (~46% headroom) |

---

## 3. Visual Evidence & Telemetry Charts

### 3.1 Dashboard State After Burst Execution & Queue Drain
<img width="1920" height="817" alt="ef33c05c-1572-4451-9d1b-0571867c3c18" src="https://github.com/user-attachments/assets/90b2da0a-5c75-480e-88e0-89e333ef400a" />



*Dashboard verification (`run_id: 4ab04f5b`): All 2,000 events completed all pipeline stages (`Generated`, `Detected`, `Alerts`, `Orchestrated`). Both `Ingress backlog` and `Alert backlog` drained to `0 / 500`, while `Detector utilization` hit `97.5%` and E2E latency reached `114,274.7 ms`.*

### 3.2 Pipeline Stage Throughput Over Time
<img width="2778" height="1067" alt="32updated" src="https://github.com/user-attachments/assets/2a9a1423-7705-4a6e-b504-23dfc32ad94e" />


*Figure 1 demonstrates the arrival-vs-service mismatch ($\lambda > \mu_1$). During the `burst` run, generator arrival waves repeatedly spike between `60 eps` and `155.7 eps` over the first `31.15 s`, while the Detector remains capped at a flat service ceiling of `~13.4 eps` across the entire `151.48 s` run.*

### 3.3 Queue Backlog Trajectory & Latency Decomposition
<img width="2779" height="1827" alt="33ופגשאקג" src="https://github.com/user-attachments/assets/db57ee03-0bf8-4f93-96cb-e0c5579472a2" />


*Figure 2 (top) captures the sawtooth accumulation of `Ingress backlog` up to `1,580` events at `t = 31 s`, followed by a steady linear drain back to `0` by `t = 151 s`. Figure 2 (bottom) confirms that stage processing time (`Detector + Orchestrator`) stays flat at `~0.10 s`, proving that queue wait accounts for virtually 100% of end-to-end latency.*

---

## 4. Systems Observation & Inference

### 4.1 Bottleneck Identification
The sole bottleneck in the pipeline is the **AI Detector** (`morpheus_lite_detector.py`, executing Isolation Forest anomaly detection and user behavioral fingerprinting). Three independent signals confirm this:
1. **Throughput Mismatch ($\lambda > \mu_1$):** Mean arrival rate in `burst` (`78.09 eps`, peaking at `155.66 eps`) exceeded the Detector's maximum service rate (`~13.4 eps`) by nearly **6x**. Notably, even during the `normal` baseline (`target = 25 eps`), arrival rate exceeded the single-worker Detector capacity ($\lambda = 25.19 > \mu_1 = 13.43$), causing a transient `238`-event queue (`8.94 s` mean wait) rather than zero queuing—demonstrating why baseline assumptions must be verified empirically rather than assumed.
2. **Selective Queue Accumulation:** Backlog accumulated exclusively upstream of the Detector (`Ingress backlog` peaked at `1,580` events), whereas the downstream `Alert backlog` remained at `0–1` events because the Orchestrator (`36.30 ms` mean stage latency, `~27.5 eps` capacity) easily absorbed the Detector's `~13.4 eps` output stream.
3. **Utilization Asymmetry ($\rho$):** The Detector operated at **97.5% peak utilization** (critical zone), whereas the Orchestrator operated at only **53.5% peak utilization**.

### 4.2 Latency Decomposition & Little's Law (L = λ · W)
* **Waiting vs. Service Time:** Detector processing latency (`stage_latency_ms`) was invariant to load (`66.90 ms` in `normal` vs. `67.20 ms` in `burst`). In contrast, queue wait time (`queue_wait_ms`) surged from `8.94 s` to `59.85 s` (max `120.10 s`), accounting for **99.89%** of total end-to-end latency.
* **Little's Law Verification:** Applying $L = \lambda_{\text{eff}} \times W$ to the `burst` run with effective throughput $\lambda_{\text{eff}} \approx 13.28\text{ eps}$ and mean system time $W \approx 59.92\text{ s}$ yields an average system occupancy of $L \approx 13.28 \times 59.92 \approx 796\text{ events}$ in flight closely matching the empirical mean queue depth (~half of the `1,580` peak during linear buildup and drain).

### 4.3 Queue Stability & Recovery (`Burst` vs. `Sustained` Overload)
Because the `burst` workload ended after `31.15 s`, the system exhibited **bounded backlog growth followed by full recovery**: once emission stopped, the `1,580`-event queue drained linearly at `~13.3 eps` and reached `0` at `t = 151.48 s` (~`120 s` post-burst). In contrast, under a `sustained` overload where $\lambda > \mu_1$ persists indefinitely, the queue would grow without bound, causing memory exhaustion, broker disk saturation, and cascading timeouts.

---

## 5. Security Implications, Architectural Mitigations & Trade-offs

### 5.1 Attacker Defender Computational Asymmetry
An attacker can generate cheap, high-volume telemetry bursts (`>150 eps`) in seconds, saturating expensive ML inference (`~67 ms/event`). Although zero alerts were dropped, **detection visibility was delayed by up to 2 minutes (`120.21 s`)**—a window wide enough for automated credential stuffing, lateral movement, or data exfiltration to succeed before SOC analysts or automated containment playbooks receive the alert.

### 5.2 Proposed Architectural Changes & Engineering Trade offs

| Proposed Change | Mechanism | Security & Engineering Trade-off |
| :--- | :--- | :--- |
| **1. Cheap Ingress Pre-Filtering (Admission Control)** | Deploy lightweight deterministic rules ahead of the Detector to fast-path or drop known benign high-frequency events, reducing $\lambda$ before ML inference. | Aggressive filtering lowers load and tail latency, **but** risks suppressing weak, low and slow, or novel threat signals (*false negatives*) and requires false-negative auditing. |
| **2. Horizontal Scaling via Partitioned Consumer Groups** | Increase `morpheus.telemetry` Kafka partitions (from `1` to `6–8`) and run parallel Detector workers in
