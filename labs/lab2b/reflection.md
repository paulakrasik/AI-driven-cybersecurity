# Lab 2b Reflection – High-Load Observability & Bottleneck Diagnosis

**Student:** Paula Krasikov  
**Group:** 7 | **Student ID:** `211513015`  
**Evaluated Runs (Morpheus Lite `v0.3.4`, `deterministic` XAI, Local Windows/Docker Redpanda):**
- `normal` baseline (`500` events, target `25.0 eps`): `run_id = e72f362e-71c9-4a87-80d4-533cff3f5ee0`  
  - CSV: `Lab2B_211513015_normal.csv` (`7,393` rows, SHA-256: `7b261bb5d293f35d6f4303663838c141c9c1ad3a69b63e1847c97e1b84be429a`)
- `burst` high-load (`2,000` events, target `100.0 eps`): `run_id = 734127a6-8766-4350-a77b-58f2189dfc36`  
  - CSV: `Lab2B_211513015_burst.csv` (`29,730` rows, SHA-256: `5523482c590f286d3d3d3e96811d4a3030f8f8549ebd5eeef8d849f455ff4a49`)

> **Provenance & Clean Re-Execution Disclosure:** Original raw per-event CSV files from earlier runs (`65ff8a1b` / `4ab04f5b`) were lost during a workstation migration. Rather than relying on reconstructed summary figures, both `normal` and `burst` experiments were cleanly re-executed on the real Morpheus Lite `v0.3.4` pipeline under the clean-run isolation protocol (`data/high_load_metrics.jsonl` cleared before each run; consumers initialized and assigned to partitions prior to telemetry emission). During validation of an intermediate re-run (`a8d2ea61`), CSV inspection exposed a `19.9 s` Kafka consumer-group rebalance artifact caused by abruptly terminating the preceding consumer; `burst` was therefore re-executed cleanly (`734127a6`) with consumers pre-joined so that `detector` began processing at `t = 0.16 s` with zero startup distortion.

---

## 1. What did the live dashboard initially suggest?

Looking at the post-drain Streamlit dashboard (`Lab2B_211513015_burst_dashboard.png`, `run_id: 734127a6`) at a glance created three partially misleading impressions:
1. **Backlog looked healthy (`0 / 500`):** After the queue finished draining, both `Ingress backlog` and `Alert backlog` displayed `0 / 500`, and all progress bars showed `2000/2000`. Without inspecting the time-series charts or raw CSV, a superficial glance at the headline counters would understate how severely the ingress queue had overflowed (`1,160` events, `232%` of nominal capacity).
2. **Latency looked even worse than the full-run average:** The dashboard displayed `Full-pipeline E2E latency: 34,544.6 ms` (`Detector queue wait: 28,220.0 ms`, `Orchestrator queue wait: 6,245.9 ms`). Because `dashboard.py` computes KPI latency cards via `recent_mean(..., n=200)` (`tail(200)`), those cards reflected only the **last 200 events**—the very tail of the queue that waited the longest—rather than the entire run.
3. **Both stages appeared almost identically loaded:** The dashboard reported `Detector utilization: 88.2%` and `Orchestrator utilization: 87.6%`, while showing `Generated events/s: 123.2` even though the generator had stopped `37.5 s` earlier (because `dashboard.py` displays `latest_value` for throughput). From the summary cards alone, it was not immediately obvious that the Detector (`38.1 eps`) was actually *faster* than the Orchestrator (`30.4 alerts/s`) or how the two queues interacted in sequence.

---

## 2. What did independent CSV analysis confirm or contradict?

Recomputing every metric directly from the `29,730`-row `Lab2B_211513015_burst.csv` and `7,393`-row `Lab2B_211513015_normal.csv` via `analyze_lab2b.py` yielded clear confirmations and important corrections:

- **Confirmed:**
  - **Queue waiting dominates E2E latency:** Combined waiting (`16,071.8 ms` Detector + `2,850.9 ms` Orchestrator = `18,922.7 ms`) accounted for **`99.67%`** of full-pipeline E2E latency (`18,985.2 ms`), whereas actual stage processing (`24.24 ms + 27.31 ms = 51.56 ms`) was only **`0.27%`** and remained load-invariant across `normal` and `burst`.
  - **100% completion and full recovery after burst termination:** All cumulative counters (`events_sent`, `events_processed`, `alerts_emitted`, `events_received`, `orchestrator:events_processed`) reached exactly `2,000` (`500` in `normal`), and both queues returned cleanly to `0`.
  - **Exact dashboard formula alignment:** Reproducing `dashboard.py`'s `tail(200)` logic on the raw CSV matched every single dashboard KPI to the tenth of a millisecond (`34,544.56 ms` E2E, `28,220.01 ms` Detector wait, `6,245.87 ms` Orchestrator wait, `88.18%` / `87.58%` utilizations).

- **Contradicted / Refined:**
  - **True mean E2E latency vs. dashboard tail window:** The true full-run mean E2E latency was **`18,985.2 ms`** (median `18,837.4 ms`, P95 `34,584.3 ms`, max `37,495.6 ms`)—nearly **half** the `34,544.6 ms` displayed on the post-drain dashboard card.
  - **A coupled two-stage bottleneck, not just a single Detector bottleneck:** Prior intuition (and slower-hardware runs where Detector inference took `~67 ms`) might assume the Detector is the *only* bottleneck and the Orchestrator sits idle. The raw CSV proved the opposite on this host: while the Detector was the primary **burst-arrival choke point** (`36.17 eps` active vs. `80.75 eps` burst arrival, peaking at `1,160` ingress backlog), the Orchestrator's per-event stage latency (`27.31 ms`) exceeded the Detector's (`24.24 ms`), capping the Orchestrator at **`32.32 alerts/s`** (`3.85 alerts/s` slower than the Detector). Consequently, `alert_backlog` climbed steadily throughout the Detector drain phase to **`214` alerts at `t = 55.40 s`** and added `6.93 s` of extra recovery time.
  - **Active-window vs. full-run generator rate:** Averaging `2,000` events over the entire `62.38 s` run gives `32.06 eps`—which would falsely appear *below* Detector capacity (`36.17 eps`). Only by separating the `24.77 s` active emission window (`80.75 eps` active; `110.34 eps` reported mean; `222.34 eps` peak) does the true `>2.2x` overload become visible.

---

## 3. What uncertainty remains in this bottleneck diagnosis?

Several methodological and measurement limitations remain and must be explicitly bounded:
1. **Single run per workload profile:** Each profile (`normal`, `burst`) was measured once (`n = 1`). Local OS scheduling jitter, Docker Desktop VM resource contention, and Python GC pauses can shift per-event latencies by several milliseconds across runs. Multi-trial repetitions (e.g., `5` runs per profile with confidence intervals) would be required for formal capacity sizing.
2. **Incomplete per-event JSONL sample lines (~0.6%–1.9% in `burst`, ~0.6%–6.6% in `normal`):** Three separate Python processes (`generator`, `detector`, `orchestrator`) append concurrently to `data/high_load_metrics.jsonl` without cross-process file locking on Windows. As a result, while every final cumulative counter reached `2,000` (`500` in `normal`), individual metric sample counts in `burst` ranged from `1,962` (`generator:events_sent`, `1.90%` missing) to `1,991` (`orchestrator:xai_latency_ms`, `0.45%` missing), and in `normal` from `467` (`orchestrator:events_received`, `6.60%` missing) to `499`. Although `>98%` sampling in `burst` makes mean/P95/max latency estimates highly robust, exact per-event reconstruction has minor gaps.
3. **No host hardware utilization telemetry:** The proxy utilization metric ($\rho = \text{rate} \times \text{stage\_latency\_ms} / 10$) measures single-threaded stage busy-fraction—not physical CPU, RAM, disk I/O, or Redpanda broker saturation. We therefore do **not** claim CPU or memory exhaustion.
4. **Deterministic XAI and 100% alert emission rate:** Both runs used `label.provider = deterministic` (`0.0033 ms` XAI latency) and emitted an alert for `100%` of events (`2,000/2,000`). Replacing deterministic XAI with an LLM call (`500–2,000 ms/alert`) would collapse Orchestrator throughput by orders of magnitude, whereas realistic SOC alert rates (`1%–10%` of raw logs) would dramatically reduce Orchestrator load relative to the Detector.
5. **Warmup transient in `normal`:** Alert #1 in `normal` incurred a one-off `1,168.2 ms` cold-start processing spike that inflated `normal` full-run mean E2E (`279.0 ms`) relative to steady-state (`62.2 ms`). Including a short warmup discard window would yield cleaner steady-state baselines.

---

## 4. What would you change in the architecture, and why?

Based directly on the two-stage bottleneck discovered in `734127a6`, I would prioritize three coordinated changes:
1. **Co-scale both Kafka stages horizontally (`4–8` partitions on `raw.logs` and `morpheus.alerts` with matched Detector and Orchestrator consumer groups):** Scaling only the Detector would immediately expose the Orchestrator's lower `~32.3 alerts/s` ceiling and shift the `1,160`-event backlog downstream. Partitioning by `host` or `user` preserves per-entity temporal ordering while multiplying aggregate service capacity.
2. **Add selective alert gating and lightweight ingress pre-filtering / deduplication:** Sending `100%` of synthetic events through full orchestration wastes scarce triage capacity. Introducing a fast deterministic pre-filter and risk-threshold gating before `morpheus.alerts` reduces downstream arrival rate $\lambda_2$, with a documented security trade-off: filtered traffic must be audited periodically via shadow sampling so low-and-slow threats are not silently dropped (false negatives).
3. **Decouple observability logging and alert on leading indicators:** Replace concurrent unlocked appends to a single JSONL file with per-process structured metric sinks (or Prometheus/OpenTelemetry scraping) to eliminate missing telemetry lines, and trigger operational autoscaling/load-shedding alarms on **ingress consumer lag** (`t = 0.38 s` warning) rather than lagging E2E latency cards.
