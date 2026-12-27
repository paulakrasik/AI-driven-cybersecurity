# Lab 2b – High-Load Observability in an Agentic SOC Pipeline

**Student Name:** Paula Krasikov  
**Group:** 7  
**Student ID:** `211513015`  
**Assigned High-Load Profile:** `burst` (benchmarked against `normal` baseline)  
**Pipeline & Environment:** Morpheus Lite `v0.3.4` (`Telemetry Generator -> Redpanda -> AI Detector -> Agent Orchestrator -> Streamlit Dashboard`), local Windows/Docker Redpanda (`raw.logs` and `morpheus.alerts`, single partition), Python 3.13, `label.provider = deterministic` XAI.  
**Submission Artifacts:**
- Raw Baseline CSV: [`Lab2B_211513015_normal.csv`](Lab2B_211513015_normal.csv) (`7,393` rows, `run_id: e72f362e-71c9-4a87-80d4-533cff3f5ee0`)
- Raw High-Load CSV: [`Lab2B_211513015_burst.csv`](Lab2B_211513015_burst.csv) (`29,730` rows, `run_id: 734127a6-8766-4350-a77b-58f2189dfc36`)
- Dashboard Verification Screenshot: [`Lab2B_211513015_burst_dashboard.png`](Lab2B_211513015_burst_dashboard.png)
- Concise 2-Page Analysis PDF: [`Lab2B_211513015_burst_analysis.pdf`](Lab2B_211513015_burst_analysis.pdf)
- Reflection Document: [`reflection.md`](reflection.md)
- Reproducible Analysis Script & Summary CSV: [`analyze_lab2b.py`](analyze_lab2b.py) | [`lab2b_metrics_summary.csv`](lab2b_metrics_summary.csv)
- Complete Section 10 Submission Archive: [`Lab2B_211513015_burst.zip`](Lab2B_211513015_burst.zip)

---

## 1. Executive Summary & Clean-Run Reproducibility Protocol

> **Re-Execution Transparency Note:** In the initial submission, raw event-level CSVs from the original November runs (`65ff8a1b` / `4ab04f5b`) had been lost during a workstation migration and only a 23-row summary file remained. To ensure full independent verifiability, **both `normal` and `burst` experiments were cleanly re-executed end-to-end on the live Morpheus Lite `v0.3.4` pipeline**, and all statistics, charts, tables, and conclusions below are derived exclusively from these freshly exported authentic raw CSV files via `python analyze_lab2b.py`.

Two isolated workloads were executed following the Student Guide clean-run protocol (removing only `data/high_load_metrics.jsonl` prior to each run, starting `morpheus_lite_detector.py` and `agent_orchestrator.py` and waiting until both reported READY and finished Kafka consumer-group partition assignment before starting `telemetry_generator.py`, and waiting for 100% queue drainage before export):

1. **Baseline (`normal`):** `500` synthetic events at `target_rate = 25.0 eps`  
   - `run_id`: `e72f362e-71c9-4a87-80d4-533cff3f5ee0` (`2026-12-27 12:33:32.869 – 12:33:52.986 UTC`, span `20.12 s`)  
   - Raw CSV SHA-256: `7b261bb5d293f35d6f4303663838c141c9c1ad3a69b63e1847c97e1b84be429a`
2. **High-Load (`burst`):** `2,000` synthetic events at `target_rate = 100.0 eps` in periodic burst waves  
   - `run_id`: `734127a6-8766-4350-a77b-58f2189dfc36` (`2026-12-27 12:38:21.255 – 12:39:23.639 UTC`, span `62.38 s`)  
   - Raw CSV SHA-256: `5523482c590f286d3d3d3e96811d4a3030f8f8549ebd5eeef8d849f455ff4a49`

Both runs achieved **100% end-to-end completion** (`500/500` and `2,000/2,000` events generated, detected, alerted, and orchestrated; `0` orchestrator failures; `0` dropped messages). Under `burst`, however, the workload exposed a **coupled two-stage bottleneck**:
- **Primary surge choke point — Detector (`~36.17 eps` active ceiling vs. `80.75 eps` active burst arrival):** accumulated **`1,160` queued ingress events** (`232%` of configured 500-event capacity) and added **`16.07 s` mean (`30.55 s` max)** queue wait.
- **True steady-state capacity ceiling — Orchestrator (`~32.32 alerts/s` active ceiling vs. Detector's `36.17 alerts/s` output):** could **not** keep pace with the fully loaded Detector, accumulating a secondary **`214`-alert backlog** and adding **`2.85 s` mean (`6.90 s` max)** additional downstream wait.
- Full-pipeline end-to-end latency surged **`68.0x`** in mean (`279.0 ms -> 18,985.2 ms`, peaking at **`37.50 s`**), with **`99.67%`** of total latency caused by queue waiting and only **`0.27%`** by actual stage processing.

---

## 2. Quantitative Comparison Table (Section 7)

All values below are independently computed from [`Lab2B_211513015_normal.csv`](Lab2B_211513015_normal.csv) and [`Lab2B_211513015_burst.csv`](Lab2B_211513015_burst.csv) and saved in [`lab2b_metrics_summary.csv`](lab2b_metrics_summary.csv). Both **active-window rates** (events divided by each stage's active processing duration) and **full-run / reported `throughput_eps` averages** are shown explicitly so idle periods do not obscure active overload.

| Metric (Units) | `normal` Baseline (`e72f362e`) | `burst` High-Load (`734127a6`) | Relative Impact / Notes |
| :--- | :--- | :--- | :--- |
| **Run ID / Profile** | `e72f362e` / `normal` | `734127a6` / `burst` | Clean isolated local runs |
| **Raw CSV Export Rows** | `7,393` rows | `29,730` rows | Authentic dashboard schema |
| **Target Arrival Rate (`eps`)** | `25.0 eps` | `100.0 eps` | `4.00x` target rate |
| **Generated / Detected / Alerts / Orchestrated** | `500 / 500 / 500 / 500` | `2,000 / 2,000 / 2,000 / 2,000` | `100%` completion (`0` failed) |
| **Generator Active Emission Window (`s`)** | `19.93 s` (`0.12–20.04 s`) | `24.77 s` (`0.12–24.89 s`) | High-intensity periodic waves |
| **Total Pipeline Drain Duration (`s`)** | `20.12 s` | `62.38 s` | `3.10x` total recovery duration |
| **Mean Generator Throughput — Active Window (`eps`)** | `25.09 eps` | `80.75 eps` | `3.22x` active arrival rate |
| **Mean Generator Throughput — Full-Run Elapsed (`eps`)** | `24.86 eps` | `32.06 eps` | Includes `37.5 s` post-burst idle |
| **Mean Generator Reported `throughput_eps` (`eps`)** | `25.38 eps` (Med: `25.00`, Max: `137.02`) | `110.34 eps` (Med: `99.53`, Max: `222.34`) | Peaked at `6.1x` Detector ceiling |
| **Mean Detector Throughput (`eps`)** | `24.69 eps` (Active: `25.08`, Max: `26.39`) | `36.02 eps` (Active: `36.17`, Max: `39.17`) | Hard single-worker ceiling `~36.2 eps` |
| **Mean Orchestrator Throughput (`alerts/s`)** | `27.16 /s` (Active: `26.60`, Max: `30.05`) | `32.28 /s` (Active: `32.32`, Max: `33.91`) | **`3.85 alerts/s` slower** than Detector |
| **Maximum Ingress Backlog (`events`)** | `8` events (at `t = 2.12 s`) | **`1,160` events** (at `t = 24.88 s`) | `145x` larger (`232%` of 500 cap) |
| **Maximum Alert Backlog (`alerts`)** | `26` alerts (at `t = 1.31 s`, warmup) | **`214` alerts** (at `t = 55.40 s`) | `8.23x` larger; grew until Det finished |
| **Final Post-Drain Backlog (Ingress / Alert)** | `0 / 0` | `0 / 0` | Full drain after emission ended |
| **Mean Detector Utilization ($\rho_1$, `%`)** | `72.45%` (Dash snap: `70.6%`) | `87.33%` (Active: `87.69%`, Dash: `88.2%`) | Sustained high-load saturation |
| **Mean Orchestrator Utilization ($\rho_2$, `%`)** | `83.47%` (Dash snap: `70.0%`) | `88.16%` (Active: `88.28%`, Dash: `87.6%`) | Highest sustained utilization |
| **Detector Queue Wait (`ms`)** | Mean: `33.54 ms`<br>Med: `3.38 ms` \| P95: `224.19 ms` | Mean: **`16,071.77 ms`** (`16.07 s`)<br>P95: `28,220.67 ms` \| Max: `30,549.14 ms` | **`479x` increase** in mean wait |
| **Detector Processing (`stage_latency_ms`)** | Mean: `29.35 ms` (Med: `28.65`, P95: `38.20`) | Mean: `24.24 ms` (Med: `23.19`, P95: `31.60`) | Load-invariant (no compute slowdown) |
| **Orchestrator Queue Wait (`ms`)** | Mean: `187.95 ms`<br>Med: `6.35 ms` \| P95: `822.17 ms` | Mean: **`2,850.91 ms`** (`2.85 s`)<br>P95: `6,280.85 ms` \| Max: `6,898.03 ms` | **`15.2x` increase**; downstream queue |
| **Orchestrator Processing (`stage_latency_ms`)** | Mean: `30.73 ms` (Med: `28.06`, P95: `30.49`) | Mean: `27.31 ms` (Med: `26.70`, P95: `29.71`) | `3.07 ms/event` slower than Detector |
| **Orchestrator XAI Latency (`xai_latency_ms`)** | Mean: `0.0035 ms` (Max: `0.0094 ms`) | Mean: `0.0033 ms` (Max: `0.0261 ms`) | Deterministic XAI is negligible |
| **Full-Pipeline E2E Latency (`ms`)** | Mean: `279.00 ms` (Tail-200: `62.15 ms`)<br>Med: `64.89 ms` \| P95: `1,093.51 ms` | Mean: **`18,985.15 ms`** (`18.99 s`)<br>P95: `34,584.32 ms` \| Max: **`37,495.56 ms`** | **`68.0x` increase**; **`99.67%`** queue wait |

*Note on `normal` warmup:* Alert #1 in `normal` experienced a single `1,168.21 ms` cold-start processing spike (`t = 1.32 s`), briefly building a `26`-alert queue that drained within ~2 seconds. For the remainder of the baseline run, steady-state `tail(200)` E2E latency averaged just **`62.15 ms`** (`4.90 ms` detector wait, `4.47 ms` orchestrator wait).

---

## 3. Visual Evidence & Telemetry Charts

### 3.1 Live Streamlit Dashboard Verification (`burst`, `run_id: 734127a6`)
![Dashboard State After Burst Execution](images/lab2b_fig1.png)

*Live dashboard capture (`Lab2B_211513015_burst_dashboard.png`) after full completion of `burst` (`run_id: 734127a6`): all `2,000/2,000` events completed every stage (`Generated`, `Detected`, `Alerts`, `Orchestrator received`, `Orchestrated`) and both queues drained to `0 / 500`. Note how the dashboard's `tail(200)` window displays `Full-pipeline E2E latency: 34544.6 ms` (`Detector queue wait: 28220.0 ms`, `Orchestrator queue wait: 6245.9 ms`) and `HIGH LOAD` status—reflecting the worst-case tail of the drained queue rather than the full-run average (`18,985.2 ms`).*

### 3.2 Chart 1 – Pipeline Stage Throughput Over Elapsed Time (`normal` vs. `burst`)
![Stage Throughput Comparison](images/lab2b_fig2.png)

*Figure 2 compares arrival and service rates across both profiles. Under `normal` (left), all three stages remain tightly coupled around `25 eps`. Under `burst` (right), generator waves surge repeatedly to `100–222 eps` across `0.12–24.89 s`, far exceeding both the Detector ceiling (`~36.2 eps`, finishing at `t = 55.45 s`) and the slightly lower Orchestrator ceiling (`~32.3 alerts/s`, finishing at `t = 62.38 s`).*

### 3.3 Chart 2 – Two-Stage Backlog Trajectory & Latency Decomposition (`burst`)
![Backlog Trajectory and Latency Decomposition](images/lab2b_fig3.png)

*Figure 3 (top) illustrates the three distinct operational phases of `burst`: (1) sawtooth ingress accumulation to `1,160` events during emission (`0.12–24.89 s`), (2) linear ingress drain coupled with steady downstream alert backlog growth up to `214` alerts (`24.89–55.45 s`), and (3) final alert drain to zero (`55.45–62.38 s`). Figure 3 (bottom) confirms that stage processing remains flat at `~0.05 s` combined while queue waiting accounts for `99.67%` of end-to-end latency.*

---

## 4. Engineering Analysis (Section 8 Questions Q6–Q12)

### Q6. Which component is the bottleneck? (Quantitative Evidence)
The `burst` telemetry demonstrates a **coupled two-stage bottleneck** with two distinct roles:
1. **Primary surge choke point — AI Detector (`morpheus_lite_detector.py`):** During the `24.77 s` burst window, arrival averaged `80.75 eps` (reported mean `110.34 eps`, peaking at `222.34 eps`) against a Detector service ceiling of **`36.17 eps`** (`87.33%` mean utilization; `88.2%` dashboard snapshot). This `>2.2x` arrival-to-service mismatch generated a **`1,160`-event ingress backlog** (`232%` of configured 500-event capacity) and accounted for **`84.7%`** of full-pipeline E2E latency (`16,071.8 ms` mean wait).
2. **True steady-state pipeline capacity ceiling — Agent Orchestrator (`agent_orchestrator.py`):** Per-event Orchestrator processing (`27.31 ms` mean) is **`3.07 ms` slower** than Detector processing (`24.24 ms` mean). Consequently, when the Detector ran continuously at `36.17 alerts/s`, the Orchestrator capped out at **`32.32 alerts/s`** (`88.16%` mean utilization—the highest in the pipeline), creating a secondary **`214`-alert queue** and **`2,850.9 ms`** mean downstream wait.

### Q7. Did backlog grow, stabilize, or drain? (Active Period vs. Post-Emission)
Backlog **grew continuously throughout the active emission window** and **drained only after the generator stopped**:
- **Active burst (`0.12–24.89 s`):** Ingress backlog rose in sawtooth waves from `0` to `1,160` events (net accumulation `~44.6 events/s`) because $\lambda_{\text{active}} (80.75) \gg \mu_1 (36.17)$. Simultaneously, alert backlog crept upward as soon as the Detector reached steady full throttle.
- **Post-emission ingress drain (`24.89–55.45 s`):** Once emission stopped, ingress backlog drained linearly at `~36.2 eps` back to `0` by `t = 55.45 s`. However, because the Detector fed alerts into `morpheus.alerts` faster than the Orchestrator could consume them (`36.17 > 32.32 alerts/s`), the **alert backlog continued growing** during this entire phase until peaking at **`214` alerts at `t = 55.40 s`**.
- **Final alert drain (`55.45–62.38 s`):** Only after the Detector completed all `2,000` events did the Orchestrator drain the remaining `214` alerts in `6.93 s`, returning both queues to `0`. Under a *sustained* overload where $\lambda > \mu_2$ persists indefinitely, both queues would grow without bound until broker storage or memory limits failed.

### Q8. Was end-to-end latency dominated by queue waiting or processing?
End-to-end latency was overwhelmingly dominated by **queue waiting (`99.67%`)**, not processing (`0.27%`):
- **Combined queue waiting:** Detector (`16,071.77 ms`) + Orchestrator (`2,850.91 ms`) = **`18,922.68 ms`** (`99.67%` of mean full-pipeline E2E `18,985.15 ms`).
- **Combined stage processing:** Detector (`24.24 ms`) + Orchestrator (`27.31 ms`) = **`51.56 ms`** (`0.27%` of E2E; deterministic XAI added just `0.0033 ms`). The remaining `~10.9 ms` (`0.06%`) reflects Kafka broker and serialization transit.
- **Little's Law check ($L = \lambda \cdot W$):**
  - Ingress stage: $L_1 \approx 36.17\text{ eps} \times 16.07\text{ s} \approx 581\text{ events}$, closely matching the empirical mean ingress backlog of **`578.2` events**.
  - Alert stage: $L_2 \approx 32.32\text{ /s} \times 2.85\text{ s} \approx 92\text{ alerts}$, consistent with the empirical mean alert backlog of **`78.3` alerts** (measured over the full `62.38 s` timeline including early low-backlog seconds).

### Q9. Did the orchestrator keep pace with the detector?
**No.** During the `normal` baseline (`25 eps`), the Orchestrator easily matched the Detector (`26.60` vs. `25.08 eps` active) with zero sustained alert backlog. Under `burst`, however, the Detector emitted an alert for every processed event (`2,000/2,000` alerts at `36.17 alerts/s`), outpacing the Orchestrator (`32.32 alerts/s`) by **`3.85 alerts/s`**. That sustained rate deficit built a **`214`-alert queue** and added **`2.85 s` mean (`6.90 s` max)** of extra triage delay after detection was already complete.

### Q10. Which metric provided the earliest warning of overload?
Timestamped CSV telemetry from `734127a6` reveals a clear lead-lag hierarchy:
1. **Generator arrival rate ($\lambda$):** Crossed `50 eps` at **`t = 0.15 s`** (`59.4 eps`) and `80 eps` at **`t = 0.16 s`** (`94.6 eps`) — the earliest leading indicator that arrival exceeded capacity (`~36 eps`).
2. **Ingress backlog depth (`raw.logs` consumer lag):** Crossed `50` queued events at **`t = 0.38 s`**, hit the `50%` warning threshold (`250`) at **`t = 4.26 s`**, and breached the `85%` critical threshold (`425`) at **`t = 7.96 s`**.
3. **Detector queue wait:** Breached `500 ms` at **`t = 0.80 s`** and `1,000 ms` at **`t = 1.31 s`**.
4. **Full-pipeline E2E latency & downstream alert backlog (lagging indicators):** E2E crossed `1,000 ms` at `t = 1.22 s` and `5,000 ms` at `t = 5.86 s`, while `alert_backlog` did not cross `50` alerts until **`t = 19.21 s`** (and never breached the `250`-alert warning threshold despite `6.90 s` max downstream wait).

**Operational conclusion:** Monitoring the arrival-to-capacity ratio ($\lambda / \mu$) and **ingress queue lag** alerts operators seconds before end-to-end latency SLAs fail.

### Q11. Prioritized Architectural Improvement & Security Trade-Off
- **Prioritized Improvement:** **Co-scale both Kafka stages horizontally via partitioned consumer groups** (increasing `raw.logs` and `morpheus.alerts` from `1` partition to `4–8` partitions keyed by `host`/`user`, running parallel Detector and Orchestrator workers) **combined with lightweight ingress pre-filtering / alert deduplication**.
  - *Why co-scaling is essential:* Because our CSV data proved the Orchestrator (`32.3 alerts/s`) has a *lower* ceiling than the Detector (`36.2 eps`), scaling only the Detector would merely **move the 1,160-event backlog downstream** into `morpheus.alerts` without increasing end-to-end throughput. Additionally, emitting alerts on `100%` of events (`2,000/2,000`) floods triage; filtering or deduplicating low-risk benign events before orchestration immediately relieves downstream pressure.
- **Security Trade-Off:**
  - *Ingress pre-filtering / higher alert thresholds* dramatically reduce queuing delay and protect real-time SOC visibility during volumetric floods (countering attacker-defender computational asymmetry), **but** introduce **false-negative (evasion) risk** if an attacker blends low-and-slow malicious activity into events matched by benign fast-path rules.
  - *Horizontal consumer scaling* preserves full inspection coverage without blind spots, **but** increases compute/memory cost and can break cross-host behavioral correlation if partition keys are poorly chosen.

### Q12. How did the high-load (`burst`) run differ from the `normal` baseline?
- **Queue regime shift:** Under `normal` (`25 eps` target), $\lambda < \mu_1$ and $\lambda < \mu_2$, keeping the pipeline in a stable low-queue regime (max ingress backlog `8`, steady-state tail-200 E2E `62.15 ms`). Under `burst` (`100 eps` target, `4x` events), $\lambda \gg \mu_1 > \mu_2$, pushing both stages into saturation (`87.3%` and `88.2%` mean utilization) and causing a nonlinear queuing collapse: peak ingress backlog expanded **`145x`** (`8 -> 1,160`), mean E2E latency expanded **`68.0x`** (`279 ms -> 18,985 ms`, max `37.50 s`), and total drain duration tripled (`20.12 s -> 62.38 s`).
- **Security impact:** Even though zero events were dropped, attackers generating a `25 s` telemetry burst delayed SOC alert delivery by up to **`37.5 seconds`**—an operational blind window that grows linearly with burst duration.

---

## 5. Reflection & Reproducibility Summary

A detailed standalone reflection addressing all four Section 9 questions (initial dashboard impression vs. CSV confirmation/contradiction, telemetry completeness, single-run uncertainties, and architectural changes) is provided in [`reflection.md`](reflection.md).

### Reproducing Every Number & Figure
```powershell
cd labs/lab2b
python analyze_lab2b.py
```
Running `analyze_lab2b.py` reads [`Lab2B_211513015_normal.csv`](Lab2B_211513015_normal.csv) and [`Lab2B_211513015_burst.csv`](Lab2B_211513015_burst.csv) directly and regenerates [`lab2b_metrics_summary.csv`](lab2b_metrics_summary.csv), [`images/lab2b_fig2.png`](images/lab2b_fig2.png), [`images/lab2b_fig3.png`](images/lab2b_fig3.png), and [`Lab2B_211513015_burst_analysis.pdf`](Lab2B_211513015_burst_analysis.pdf) with zero hardcoded telemetry figures.
