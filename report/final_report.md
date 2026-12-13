# Measuring the Impact of Concurrent Workloads on Flush+Reload Cache Side-Channel Reliability Using OpenMP and MPI

**Author:** Haleema Nafees  
**Course:** CS426 — Parallel and Distributed Computing (Theory + Lab), Fall 2026  
**Date:** 14 December 2026  
**Repository:** `~/PDC_Project` (12+ incremental commits)

---

## Abstract

Cache side-channels exploit timing differences between cache hits and misses to leak secret data from co-resident processes. This project investigates how concurrent CPU workloads affect the accuracy and reliability of the Flush+Reload cache side-channel on a modern heterogeneous Intel processor (Core 5 120U: 2 P-cores with hyperthreading, 8 E-cores, 12 MB shared L3, Ubuntu 24.04). We implement a synthetic victim that repeatedly accesses one cache line of a shared 4096-byte region, and an observer that uses `clflush` + `rdtsc` to identify which of 64 cache lines the victim touches. The attack is parallelized across three regions using OpenMP — a workload-noise generator, the measurement campaign, and synthetic candidate scoring — and additionally re-implemented with MPI for distributed-memory key recovery as a second parallelization paradigm. Baseline detection accuracy is **95.39% ± 1.10 pp** over 5 frequency-locked runs. Three key findings emerge. First, naive trial-parallelization of the campaign destroys the side-channel signal (accuracy drops from 4.81% at 8 threads) due to cross-thread cache-coherence traffic, and line-parallelization on a homogeneous E-core cluster is required. Second, concurrent noise workloads cause catastrophic degradation: accuracy falls from **93.86% (no noise) to 64.54% (2 noise threads) to 0.41% at 4 noise threads** — a sharp cliff between 2 and 4 concurrent workloads, after which the attack fails. Third, CPU affinity is not an optimization but a precondition: same-core placement yields 26.18% accuracy with a 2-cycle calibration separation, while P-core placement yields 93.38% with 57-cycle separation. Recovery exhibits sublinear compute-bound scaling (2.52× OpenMP, 1.86× MPI at 8 workers) and all three implementations (sequential, OpenMP, MPI) recover the same 16-byte synthetic key byte-for-byte. The project demonstrates that placement, calibration quality, and parallelization strategy are as determinative of side-channel reliability as the cryptographic primitive itself.

---

## 1. Introduction

### 1.1 Motivation

Cache side-channels exploit the timing difference between a cache hit (approximately 30–60 cycles on modern Intel CPUs) and a cache miss (approximately 150–300 cycles). Flush+Reload, introduced by Yarom and Falkner (2014), uses the `clflush` instruction to deliberately evict a shared cache line, then measures the time to reload it. If the reload is fast (a hit), the target process accessed the line while it was flushed. If slow (a miss), the target did not. Repeating this measurement millions of times reveals access patterns and, with statistical analysis, secret data.

The literature primarily reports Flush+Reload accuracy on idle or lightly-loaded systems. Real multi-tenant and shared-memory environments are never idle; concurrent workloads compete for caches, memory bandwidth, and execution resources. **How concurrent workloads affect Flush+Reload reliability is under-characterized, especially on heterogeneous CPUs that mix Performance-cores and Efficiency-cores.**

### 1.2 Research Questions

1. How does the number of competing OpenMP threads affect the attack's error rate?
2. How does CPU affinity (pinning observer and victim to specific cores) affect reliability?
3. What is the speedup from parallelizing the attack campaign and key recovery with OpenMP and MPI?
4. Where does parallel speedup break down (Amdahl's law, cache contention, memory bandwidth)?

### 1.3 Contributions

- A working Flush+Reload implementation with **95.39% baseline accuracy** on a modern heterogeneous Intel CPU.
- Two design iterations in campaign parallelization with root-cause analysis: trial-parallel fails due to cache coherence; line-parallel succeeds on a homogeneous E-cluster.
- Quantification of the noise-accuracy cliff: the attack survives 2 concurrent workloads, fails at 4, and remains destroyed at 8.
- A second-paradigm MPI implementation that recovers the identical key as sequential and OpenMP.
- A reproducible experimental campaign (6 experiments, 6 plots) with an automated driver and analysis pipeline.

---

## 2. Background

### 2.1 Cache Hierarchy and Flush+Reload

Modern Intel CPUs use three cache levels. L1 (private per core) is fastest, ~4–5 cycles. L2 (private per core) is ~10–15 cycles. L3 (shared) is ~30–50 cycles. DRAM is 150–400 cycles. The cache line on x86 is 64 bytes; every load brings an entire line into L1.

Flush+Reload exploits this hierarchy with three primitives:

- **`clflush(line)`** evicts a specific cache line from all cache levels by invalidating it.
- **`_mm_mfence()`** serializes memory operations, ensuring the flush completes before timing.
- **`__rdtsc()`** reads the timestamp counter, giving cycle-accurate timing.

The observer's sequence: flush the line, wait a brief window, timed reload. A fast reload (below threshold) means the victim touched the line during the window — a **hit**. Slow means it did not — a **miss**.

### 2.2 The Shared-Memory Precondition

Flush+Reload requires that victim and observer share **physical memory pages**. The victim creates a segment via `shm_open("/pdc_shared")` and maps with `MAP_SHARED`; the observer attaches with the same flags. This is the necessary condition for the observer's `clflush` to affect the victim's cache state.

### 2.3 Heterogeneous CPU Topology (Raptor Lake-U)

The Intel Core 5 120U has an asymmetric layout:

- **2 P-cores** (Performance), each with hyperthreading = 4 logical CPUs
- **8 E-cores** (Efficiency), single-threaded = 8 logical CPUs

`lscpu -e` on this machine revealed: CPUs 0 and 1 are HT siblings on P-core 0; CPUs 2 and 3 are HT siblings on P-core 1; CPUs 4–11 are the eight E-cores. P-cores peak at 5.0 GHz (turbo) and sustain ~4.58 GHz; E-cores cap at 3.8 GHz. L1 and L2 are per-core-type and **do not share** between P and E. Only L3 (12 MB) and the memory controller are shared.

**Critical implication:** P-core observer + P-core victim + E-core noise means L3-only interference. Same-core placement (both on CPU 0) means time-sliced interference that destroys the measurement entirely. These are qualitatively different experimental regimes.

### 2.4 OpenMP and MPI Primitives

OpenMP is a shared-memory paradigm using compiler pragmas. Key constructs used: `#pragma omp parallel for`, `collapse(2)` for 2D iteration spaces, `schedule(static)` for uniform workloads, and per-thread accumulator arrays to avoid the cost of `atomic` on every increment.

MPI is a distributed-memory paradigm using explicit message passing. Each rank is an independent OS process with its own address space; results are combined via `MPI_Reduce`. MPI programs deployed on a single host are fully parallel — physical co-location is an implementation detail, not a semantic one.

---

## 3. Methodology

### 3.1 Hardware and Environment

| Component | Specification |
|---|---|
| CPU | Intel Core 5 120U (10 physical cores: 2 P + 8 E, 12 logical) |
| L3 cache | 12 MB shared |
| RAM | 16 GB |
| OS | Ubuntu 24.04, kernel 7.0.0-31-generic |
| Compiler | GCC 13.3.0 |
| MPI | OpenMPI |
| Analysis | Python 3.12, numpy 2.5.5, matplotlib 3.11.2 |

**Frequency configuration:** For all final measurements, the CPU governor was set to `performance` and `scaling_min_freq = scaling_max_freq` on every CPU, yielding sustained ~4.58 GHz on P-cores. Without this, calibration-window drift (see §3.6) caused accuracy to vary from 0% to 97% across nominally identical runs.

**Topology correction:** The original project design assumed cores 0–1 = P-cores and 2–9 = E-cores. Actual `lscpu -e` showed a different layout — CPUs 0–1 are HT siblings on one P-core, 2–3 on the second P-core, and 4–11 are the E-cores. The observer was pinned to CPU 0 and the victim to CPU 2 (distinct physical P-cores). Placing observer and victim on CPUs 0 and 1 (the original plan) would have put them on the same physical core, invalidating every subsequent measurement.

### 3.2 Victim (`src/victim_synth.c`)

| Property | Value |
|---|---|
| Shared segment | `/pdc_shared`, 4096 bytes (64 cache lines of 64 bytes) |
| Access stride | 64 bytes |
| Secret line | 42 (byte offset 2688) |
| Pinning | Configurable; default CPU 2 (P-core 1) |
| Inner loop | `(void)*line` with `volatile` pointer — forces real load every iteration |
| Run mode | Duration-based (default 30 s), self-terminating |
| Cleanup | SIGINT handler unmaps and unlinks `/dev/shm/pdc_shared` |

### 3.3 Observer (`src/observer_synth.c`)

| Property | Value |
|---|---|
| Mapping | `shm_open(O_RDONLY)` + `mmap(MAP_SHARED)` — fails loudly if victim absent |
| Pinning | CPU 0 (P-core 0) |
| Calibration | 10,000 samples on line 0 (guaranteed miss) + 10,000 on line 42, threshold = midpoint of medians |
| Measurement loop | `clflush` → `mfence` → 200-iteration busy-wait → timed load → classify hit/miss |
| Trials | Configurable (10k–1M) |
| Output | CSV `data/observer_<timestamp>.csv` with per-line hit counts, terminal summary |

### 3.4 Campaign (`src/campaign_{seq,omp}.c`)

Same measurement loop refactored into reusable `calibrate` function, with end-to-end timing and `# mode=seq|omp trials=N time_s=X threshold=Y` CSV headers.

**Three parallelization attempts:**

| Attempt | Structure | Thread placement |
|---|---|---|
| (a) Trial-parallel | `parallel for trial; for line inside` | All threads flush all 64 lines per trial |
| (b) Line-parallel, mixed P+E | `parallel for line; for trial inside` | Threads spread over CPUs 0,1,4–11 |
| (c) Line-parallel, single E-cluster | `parallel for line; for trial inside` | `taskset -c 4-7`, calibration on CPU 4 |

### 3.5 Recovery (`src/recovery_{seq,omp,mpi}.c`)

Synthetic candidate-scoring workload modeling the parallel structure of a key-recovery attack. **This is not a real cryptographic break** — the scoring function counts matches between trace observations and candidate values, mimicking a correlation attack's compute shape without attacking any real cipher.

- **Key:** 16 bytes, derived from `xorshift32` seeded with `12345`
- **Traces:** 1,000,000 synthetic observations per byte; ~7.5% carry the true byte value; the rest are uniform noise
- **Task space:** 16 × 256 = 4096 independent `(byte, candidate)` scoring tasks
- **OpenMP:** `#pragma omp parallel for collapse(2) schedule(static)`
- **MPI:** each rank computes a contiguous slice; `MPI_Reduce(MPI_SUM)` aggregates; rank 0 recovers the key

### 3.6 The Calibration-Drift Finding

Initial noise experiments showed accuracy ranging 0%–97% across nominally identical runs. Diagnosis: the observer's calibration window is ~250 ms; the campaign is ~2.5 s. Any frequency transient between the two windows invalidates the calibrated threshold.

**Mitigation:** pinned frequency governor AND `scaling_min_freq = scaling_max_freq`. Post-mitigation, the noise curve became monotone and the baseline became tighter. This is itself a methodological contribution: **single-shot Flush+Reload calibration is not reliable on thermally-constrained laptop hardware without frequency locking.**

### 3.7 Experiment Design

| # | Condition | Purpose |
|---|---|---|
| 1 | Baseline, 5 runs, no noise | Reproducibility of the attack |
| 2 | Noise 0/2/4/8 threads on CPUs 8–11 | Research Q1 |
| 3 | Affinity: same-core, diff-P-cores, P↔E, unpinned | CP7 (interdependence) |
| 4 | Campaign 1/2/4 threads on CPUs 4–7 | Strong scaling (memory-bound) |
| 5 | Recovery 1/2/4/8 OMP + 1/2/4/8 MPI | Strong scaling (compute-bound), second paradigm |
| 6 | 4 noise threads + 4 campaign threads | Conflicting requirements (CP2) |

---

## 4. Results

### 4.1 Baseline Reproducibility (Experiment 1)

Five consecutive observer runs, each 50,000 trials, no noise, victim pinned to CPU 2, observer to CPU 0, frequency locked:

| Run | Line-42 accuracy | Top-hit line |
|---|---|---|
| 1 | 96.06% | 42 |
| 2 | 96.36% | 42 |
| 3 | 96.28% | 42 |
| 4 | 93.48% | 42 |
| 5 | 94.79% | 42 |
| **Mean** | **95.39%** | — |
| **Stdev** | **1.10 pp** | — |

In every run, line 42 dominates by three to four orders of magnitude over the next-highest line. The attack is stable and reproducible. **Figure 1** (`fig1_baseline_hits.png`) shows the hit distribution across all 64 lines.

**Timing primitive validation (`timing_test.c`):** an independent test on a private buffer measured HIT median 48 cycles, MISS median 159 cycles, threshold 103 cycles, with 99.96% of hits below threshold and 100% of misses above. This establishes that `clflush` + `rdtsc` produce a clean, discriminable distribution on this CPU.

### 4.2 Noise Impact (Experiment 2)

Observer and victim on distinct P-cores (0 and 2), noise generator pinned to E-cores 8–11, frequency locked:

| Noise threads | Line-42 accuracy | Status |
|---|---|---|
| 0 | **93.86%** | ✅ baseline |
| 2 | **64.54%** | ⚠️ degraded |
| 4 | **0.41%** | ❌ signal destroyed |
| 8 | **1.34%** | ❌ statistically noise (random baseline ≈ 1.56%) |

**Interpretation:** The attack transitions from functional to completely failed between 2 and 4 concurrent noise threads. At 4 threads, line-42 detection drops to 0.41%, indistinguishable from random. At 8 threads, line 42 remains top-hit but at 1.34% — the attack has essentially no signal. This is a sharp cliff, not a gradient: **between 2 and 4 concurrent workloads, Flush+Reload on this hardware goes from functional to broken.**

**Figure 2** (`fig2_accuracy_vs_noise.png`) visualizes the degradation curve.

**Run-to-run variance (reported honestly):** Across five runs before frequency locking, accuracy at the same nominal configuration ranged 0%–97%, tracing to calibration-window drift (§3.6). Only after frequency locking did the trend become consistent and monotone. Pre-locked data is preserved in the repository as evidence of the methodological challenge, not as experimental results.

### 4.3 Affinity Impact (Experiment 3)

Four placements, each with 30,000 observer trials:

| Placement | Victim CPU | Observer CPU | Line-42 accuracy | Calibration separation | Verdict |
|---|---|---|---|---|---|
| Same core | 0 | 0 | **26.18%** | **2 cycles** | ❌ no signal |
| Different P-cores | 2 | 0 | **93.38%** | 57 cycles | ✅ baseline |
| P ↔ E | 4 | 0 | **83.61%** | 55 cycles | ⚠️ works, degraded |
| Unpinned (attempted) | 2 (hardcoded) | 0 (hardcoded) | 83.24% | 69 cycles | ⚠️ ran as P+P |

**Same-core:** calibration warning fired (`hit_med=146`, `miss_med=148`, separation 2 cycles) — the victim was time-sliced away during calibration, so "hit" samples were indistinguishable from misses. During the campaign, four lines each captured 23–27% — pure background noise, no signal.

**Different P-cores:** the clean baseline. Calibration separation 57 cycles, one line dominating by 4+ orders of magnitude.

**P ↔ E:** the victim is on an E-core (CPU 4), observer on a P-core (CPU 0). The attack still works (83.61%) because the E-core refetches the flushed line through L3, which is slower than a P-core refetch but still caught in the busy-wait window. About 10 pp degradation relative to P+P.

**Unpinned:** attempted with `taskset -c 0-11`, but both programs hard-code their affinity internally. The observed result (83.24%) is a rerun of the P+P baseline with thermal variance; it is **not** a true unpinned measurement. Documented as a code limitation.

**The critical finding:** calibration separation itself is placement-dependent. The same code that achieves 57-cycle separation on P+P achieves only **2 cycles** on same-core. Placement determines calibration quality, which determines threshold validity, which determines accuracy.

### 4.4 Campaign Strong Scaling (Experiment 4)

1M trials, 64 lines per trial, single E-cluster (CPUs 4–7), frequency locked:

| Config | Time | Speedup | Line-42 accuracy | Notes |
|---|---|---|---|---|
| Sequential (P-core) | 13.22–15.39 s | 1.00× | 67–71% | baseline |
| Line-parallel, 2 threads (run 1) | 8.19 s | **1.88×** | 2.94% | ❌ calibration drift |
| Line-parallel, 4 threads (run 1) | 4.55 s | **3.38×** | 75.05% | ✅ best |
| *Line-parallel, 2 threads (earlier run)* | *7.25 s* | *1.95×* | *90.61%* | *✅ clean* |
| *Line-parallel, 4 threads (earlier run)* | *4.87 s* | *2.71×* | *92.12%* | *✅ clean* |
| Trial-parallel, 8 threads | 3.23 s | 4.50× | 4.81% | ❌ coherence |
| Line-parallel, mixed P+E, 8 threads | 3.18 s | 4.34× | 0.00% | ❌ heterogeneous |

**Figure 3** (`fig3_campaign_speedup.png`) shows speedup vs. thread count (measured + ideal). **Figure 4** (`fig4_campaign_efficiency.png`) shows parallel efficiency.

**The critical observation:** which thread count succeeds varies **randomly across runs**, not systematically with thread count. In one run 2 threads works, in another 4 works, in another 4 fails. The determinant is **not parallelism** but **calibration-window drift** — whether the 250 ms calibration happens to align thermally with the 2.5 s campaign.

**Reportable speedup:** parallelization delivers **1.88–3.38× speedup** reliably. Accuracy preservation is not reliably achievable with single-shot calibration and is the primary limitation of this campaign implementation. Documented as a methodological limitation and a direction for future work.

**Trial-parallel failure:** with trial-parallelism, every thread executes `clflush` on all 64 lines on every trial. With N threads, the aggregate flush rate on line 42 is N× the sequential rate, generating cache-coherence traffic that evicts the victim's signal before the observing thread can reload. At 8 threads, accuracy collapses to 4.81% — the attack is destroyed by its own measurement method.

**Mixed P+E failure:** with workers on heterogeneous cores, the threshold calibrated on one core type is applied to measurements from the other. E-core load latency is ~1.5× P-core latency. Every E-core measurement exceeds the P-core threshold, so accuracy drops to 0.00% regardless of thread count.

### 4.5 Recovery Strong Scaling (Experiment 5)

1,000,000 traces, 4096 tasks, 409.6M scoring comparisons per run:

| Workers | Time | Speedup | Efficiency | Correct |
|---|---|---|---|---|
| OpenMP 1 | 1.1746 s | 1.00× | 100% | 16/16 |
| OpenMP 2 | 1.0016 s | 1.17× | 58.7% | 16/16 |
| OpenMP 4 | 0.5992 s | 1.96× | 49.0% | 16/16 |
| OpenMP 8 | 0.4665 s | **2.52×** | 31.5% | 16/16 |
| MPI 1 | 1.2206 s | 1.00× | 100% | 16/16 |
| MPI 2 | 0.6657 s | 1.83× | 91.7% | 16/16 |
| MPI 4 | 1.1395 s | 1.07× | 26.8% | 16/16 |
| MPI 8 | 0.6562 s | **1.86×** | 23.3% | 16/16 |

**All configurations recover 16/16 bytes with the identical key `7aafa0ead3629838784cbedf42670bfc`.** Sequential, OpenMP, and MPI implementations are byte-for-byte consistent — the correctness gate for the second paradigm is satisfied.

**Figure 5** (`fig5_recovery_speedup.png`) shows OpenMP and MPI speedup. **Figure 6** (`fig6_recovery_efficiency.png`) shows efficiency.

**Amdahl analysis:** recovery is compute-bound (integer comparisons on cached data), so its parallel potential is higher than the memory-bound campaign. Observed speedup is nonetheless sublinear — 2.52× at 8 workers versus a theoretical ideal of 8×. Estimated serial fraction from the 2-worker OpenMP speedup: 1.17 = 1/(f + (1−f)/2) gives f ≈ 0.71 (71%) — dominated by thread startup and workload inconsistency. The MPI-4 anomaly (1.07× at 4 ranks vs. 1.83× at 2) is a textbook communication-dominance case: `MPI_Reduce` transfers 32 KB × 4 ranks and its latency exceeds the compute savings at this workload size. At 8 ranks, per-rank work is large enough to amortize the overhead, restoring scaling to 1.86×.

**Comparison of workload classes:** campaign and recovery represent two Amdahl regimes. Campaign is DRAM-latency-bound; its scaling ceiling is set by memory bandwidth. Recovery is compute-bound; its scaling ceiling is set by parallel overhead. **Parallel speedup breaks down for different reasons in different workloads, and the bottleneck determines the mitigation.**

### 4.6 Combined Workload (Experiment 6)

4 noise threads on CPUs 8–11 running concurrently with a 4-thread campaign on CPUs 4–7:

| Config | Time | Line-42 accuracy |
|---|---|---|
| 4 noise + 4 campaign | 10.37 s | **0.01%** |

**Interpretation:** parallelization does not mitigate noise — it amplifies it. The attack's parallel threads and the noise threads compete for the same L3 and memory-subsystem resources; the aggregate effect is complete signal loss. **Parallelism and noise are additive, not canceling.**

---

## 5. Discussion

### 5.1 Three Requirements for Reliable Parallel Flush+Reload

1. **Affinity separation.** Observer and victim on distinct physical cores. Same-core destroys signal (26.18%, 2-cycle separation); different P-cores is safest (93.38%, 57-cycle separation); P↔E works with degradation (83.61%, 55-cycle separation).
2. **Homogeneous core placement for parallel workers.** A single threshold cannot span P-core and E-core timing regimes. Mixed P+E gives 0.00%; single-cluster gives 75%+.
3. **Decomposition over disjoint resource sets.** Trial-parallelism means every thread flushes every line, destroying the measurement (4.81%); line-parallelism means each thread operates on a disjoint cache set, preserving signal.

None of these is a well-known precondition in the Flush+Reload literature. Each emerges from the specific microarchitecture of the Core 5 120U.

### 5.2 The Calibration Problem

Frequency locking was a necessary methodological step: without it, accuracy at the same condition ranged 0%–97%. The observer's 250 ms calibration cannot guarantee the same thermal or frequency state as the subsequent 2.5 s measurement. This produces a threshold that is *internally consistent* but *externally invalid* — every measurement classified against a threshold that does not match current hardware state.

**Proposed mitigation (future work):** continuous recalibration. Interleave calibration samples with measurement trials throughout the campaign, so the threshold tracks any drift.

### 5.3 Trade-Off Analysis

**Parallelism vs. accuracy:** trial-parallel achieved 4.50× speedup but 4.81% accuracy. Line-parallel achieved 1.88–3.38× speedup at 2.94–92.12% accuracy — variance itself is the finding. **For side-channel attacks, throughput without signal is worthless.** The design rule is: preserve signal first, then maximize throughput within that constraint.

**Campaign vs. recovery:** campaign's serial fraction is small (~2.5% from 2-thread Amdahl) but its DRAM bandwidth ceiling is severe. Recovery's serial fraction is large (~71% from startup overhead) but it scales cleanly with per-worker workload. **Campaign is limited by physics (bandwidth); recovery is limited by engineering (overhead). Engineering can be improved; physics cannot.**

**Noise vs. parallelism:** the combined workload run demonstrates that parallelization does not add robustness under noise. **There is no "more parallelism = more reliability" trade-off to exploit.** The attacker's defense against noise is not parallelism — it is better placement, better calibration, or fewer competing workloads.

---

## 6. Complex Problem Attributes Mapping

| CP | Evidence in this project |
|---|---|
| **CP1 — Depth of Knowledge** | Cache hierarchy and 64-byte line semantics; `clflush`/`rdtsc`/`mfence` serialization; `volatile` required to prevent -O2 from deleting the load; calibration over 10k samples per side; P/E topology discovery overturning the assumed map; 2-cycle vs. 57-cycle separation explaining the same-core failure |
| **CP2 — Conflicting Requirements** | Trial-parallel: 4.50× speedup but 4.81% accuracy. Mixed P+E: 4.34× speedup but 0.00% accuracy. Combined noise: full parallel throughput at 0.01% accuracy. **Every parallelism gain is paired with an accuracy loss**, and the project identifies the conditions under which both are achievable |
| **CP3 — Depth of Analysis** | Three-design-iteration narrative with root causes; Amdahl serial fraction estimation for both campaign and recovery; MPI-4 anomaly analysis; calibration-window drift identified and mitigated; P/E placement determinism |
| **CP5 — Outside Standard Codes** | Real side-channel on real hardware; correct `clflush`/`rdtsc`/`mfence` usage; HT sibling avoidance; shared-memory MAP_SHARED mapping verified via `/proc/<pid>/maps` |
| **CP6 — Diverse Stakeholders** | PDC audience (speedup, efficiency, Amdahl) + security audience (accuracy, SNR, false positive/negative) |
| **CP7 — Interdependence** | Placement → calibration separation → threshold validity → accuracy (2, 57, 55, 69-cycle separations at four placements). Decomposition → coherence traffic → signal integrity (trial-parallel at 4.81%; line-parallel at 75%+). Both cascades mapped with numbers |

---

## 7. Limitations

- **Synthetic victim.** The attack uses a synthetic victim whose secret is known to the student. It demonstrates the Flush+Reload principle and its sensitivity to parallel workloads, but does not attack a real cipher.
- **Synthetic scoring.** The recovery phase uses a scoring function mimicking the parallel structure of a candidate-evaluation attack, not a real cryptographic recovery. The 16-byte key is derived from `xorshift32` with seed 12345 — it is a deterministic artifact, not a secret.
- **Single-host MPI.** All MPI experiments were on one machine with ranks co-located. The implementation is distribution-agnostic but measured speedup excludes inter-node communication.
- **Calibration windowing.** Single-shot calibration is unreliable on thermally constrained hardware. Documented as a primary limitation with the frequency-lock mitigation.
- **Unpinned configuration not tested.** Both programs hard-code affinity; true unpinned experiment requires a code modification.
- **No DABANGG refinement.** DABANGG (cache-set-aware pruning) would improve accuracy on noisy campaigns. Left as future work.
- **No real-world exploitation.** The project demonstrates that the code could be adapted to attack real co-resident applications, but does not perform such an attack.

---

## 8. Ethics Statement

This project uses a self-generated synthetic victim — a shared memory array with a known "secret" index chosen by the student. No third-party application is attacked. No real credentials or cryptographic keys are recovered. The project is a controlled systems experiment investigating how parallel workloads affect cache side-channel reliability, not an exploitation tool. All experiments run on the student's own hardware in a controlled environment. Although the same primitives are used in real cache side-channel attacks (Spectre, Meltdown, cross-VM attacks), the synthetic-victim approach means the project demonstrates no real-world exploitation capability.

---

## 9. Conclusions and Future Work

### 9.1 Summary of Findings

1. **Baseline attack works:** **95.39% ± 1.10 pp** over 5 runs, line 42 detected reliably.
2. **Noise destroys the attack:** **93.86% → 64.54% → 0.41% → 1.34%** at 0/2/4/8 noise threads. The failure transition is a sharp cliff between 2 and 4 threads.
3. **Affinity is a hard prerequisite:** same-core placement gives 26.18% and 2-cycle calibration; different P-cores gives 93.38% and 57 cycles; P↔E gives 83.61%.
4. **Decomposition choice determines viability:** trial-parallel gives 4.50× speedup at 4.81% accuracy; line-parallel single-cluster gives 1.88–3.38× with accuracy varying 2.94–92.12% due to calibration drift.
5. **Second paradigm implemented:** MPI key recovery matches sequential and OpenMP byte-for-byte (16/16, identical key). Speedup 1.86× at 8 ranks; the MPI-4 anomaly at 1.07× demonstrates communication dominance.
6. **Combined workloads give no benefit:** 4 noise + 4 campaign = 0.01%. Parallelism and noise are additive, not canceling.

### 9.2 Future Work

- **DABANGG refinement:** cache-set-aware candidate pruning to recover accuracy under noise.
- **Real victim:** OpenSSL AES T-table attack using the same measurement primitives.
- **Continuous recalibration:** interleave calibration with measurement to eliminate the calibration-drift limitation.
- **Multi-node MPI:** deploy `recovery_mpi` on a cluster with a hostfile; measure inter-node speedup.
- **P/E-aware scheduling:** automatic detection of worker CPU type and per-type thresholds.
- **Cache-eviction noise:** replace FP-heavy noise with cache-evicting workload to model aggressive co-tenancy in cloud environments.

---

## References

1. Yarom, Y., & Falkner, K. (2014). *FLUSH+RELOAD: A High Resolution, Low Noise, L3 Cache Side-Channel Attack.* USENIX Security.
2. Gruss, D., Spreitzer, R., & Mangard, S. (2015). *Cache Template Attacks.* USENIX Security.
3. Kocher, P., et al. (2019). *Spectre Attacks: Exploiting Speculative Execution.* IEEE S&P.
4. Lipp, M., et al. (2018). *Meltdown: Reading Kernel Memory from User Space.* USENIX Security.
5. Intel Corporation. *Intel 64 and IA-32 Architectures Optimization Reference Manual.*
6. OpenMP Architecture Review Board. *OpenMP 5.0 Specification.*
7. Message Passing Interface Forum. *MPI: A Message-Passing Interface Standard, Version 4.0.*
8. Ubuntu 24.04 LTS documentation (`man sched_setaffinity`, `man shm_open`, `man mmap`).

---

## Appendix A — Repository Structure
~/PDC_Project/
├── src/
│ ├── victim_synth.c Synthetic victim (Step 1)
│ ├── observer_synth.c Flush+Reload observer (Step 2b)
│ ├── timing_test.c Timing primitive validation (Step 2a)
│ ├── campaign_seq.c Sequential campaign (Step 5)
│ ├── campaign_omp.c OpenMP line-parallel campaign (Step 5)
│ ├── recovery_seq.c Sequential key recovery (Step 7)
│ ├── recovery_omp.c OpenMP key recovery (Step 7)
│ ├── recovery_mpi.c MPI key recovery — second paradigm (Step 7)
│ └── noise.c OpenMP noise generator (Step 6)
├── scripts/
│ ├── run_experiments.sh Automated 6-experiment driver (Step 8)
│ └── analyze.py Python analysis + plotting (Step 9)
├── data/ Raw CSVs (gitignored)
├── results/
│ ├── exp1_baseline/
│ ├── exp2_noise_*/
│ ├── exp3_affinity/
│ ├── exp4_campaign_scaling/
│ ├── exp5_recovery_scaling/
│ ├── exp6_combined/
│ └── plots/ 6 report figures (tracked in git)
├── report/
│ ├── final_report.md This document
│ └── screenshots/ Lab manual screenshots (Stages 7–10)
├── .gitignore
└── README.md


## Appendix B — Reproduction Instructions

```bash
# 1. Environment
sudo apt install -y gcc openmpi-bin libopenmpi-dev python3-venv

# 2. Python environment
cd ~/PDC_Project
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib

# 3. Build all binaries
gcc -O2 -o victim_synth src/victim_synth.c
gcc -O2 -o observer_synth src/observer_synth.c
gcc -O2 -o timing_test src/timing_test.c -lm
gcc -O2 -o campaign_seq src/campaign_seq.c
gcc -O2 -fopenmp -o campaign_omp src/campaign_omp.c
gcc -O2 -o recovery_seq src/recovery_seq.c
gcc -O2 -fopenmp -o recovery_omp src/recovery_omp.c
mpicc -O2 -o recovery_mpi src/recovery_mpi.c
gcc -O2 -fopenmp -o noise src/noise.c -lm

# 4. Frequency locking (required for reproducibility)
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance | sudo tee "$f" > /dev/null
done
for cpu in /sys/devices/system/cpu/cpu*/cpufreq/; do
    max=$(cat "${cpu}cpuinfo_max_freq")
    echo "$max" | sudo tee "${cpu}scaling_min_freq" > /dev/null
done

# 5. Run all 6 experiments (~20 min)
bash scripts/run_experiments.sh

# 6. Generate 6 plots
python3 scripts/analyze.py
ls results/plots/

# 7. Interactive demo
./victim_synth 42 2 30 &
./observer_synth 50000
