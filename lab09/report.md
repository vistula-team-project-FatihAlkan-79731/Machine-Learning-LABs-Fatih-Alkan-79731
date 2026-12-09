# Lab 9 – Benchmarking and Acceleration Concepts

**Student:** Fatih Alkan (79731)

## 1. Goal

Measure the inference cost of the Fashion-MNIST CNN the way a benchmark should be measured:
- with a protocol fixed *before* the first measurement;
- with percentiles and repeated independent runs instead of a single number;
- with scaling curves for batch size and threads.

Then use a roofline-style experiment to explain *why* the numbers are what they are: compute-bound, memory-bound, or neither. Estimate the energy and carbon of training and inference, and compare two runtimes with an explicit statistical decision rule.

Reading: Reddi, Ch. 11 *AI Acceleration* (§11.3 compute primitives, §11.4 memory systems, model-to-hardware mapping); Ch. 12 *Benchmarking AI* (§§12.4–12.8 components, granularity, training, inference and energy measurement, §12.9 limitations); Ch. 18 *Sustainable AI* (§18.3 carbon footprint, §18.3.4 training vs. inference).

## 2. Method

**Protocol first (step 1).** [`protocol.md`](protocol.md) was written and committed (`Lab 09: benchmark protocol (written before measuring)`) before any Lab 9 script was run. It follows the Ch. 12.4 components:

| Component | Setting in the protocol |
|---|---|
| System under test | 2-vCPU cloud VM, Intel Xeon 5th Gen "Emerald Rapids" @ 2.1 GHz, AVX-512/VNNI/AMX, 7.8 GB RAM, Python 3.11, torch 2.3.1, onnxruntime 1.18.0 |
| Workload | single-sample inference of the Lab 3/6 CNN: 20,490 parameters, 2.06 MFLOP per image |
| Data | the same test image for every single-sample call |
| Metrics | p50/p95/p99 latency (`perf_counter_ns` around one forward call), throughput = batch / p50 |
| Run rules | warm-up 10 (timed but excluded), 100 repetitions, seed 42; 5 independent runs per runtime in fresh processes, alternating order |
| Controlled conditions | sequential jobs only, load average recorded |
| Comparison rule | fixed in advance (section 3.7) |

"Close apps, plug in laptop" has no direct equivalent on a cloud VM: power and frequency are controlled by the provider, and other tenants can disturb the measurement. That is the main limitation. The 5 independent runs exist to measure its effect.

Everything runs with `python lab09/src/run_all.py`:

| Step | Script | Output |
|---|---|---|
| 1 | `protocol.md` | the protocol |
| – | `src/train_cnn.py` – trains the fixed workload once (5 epochs, test accuracy 0.8962), CodeCarbon-tracked, ONNX export checked (max \|diff\| 7.6e-6 < 1e-4) | `results/energy_training.json`, `results/environment.json` |
| 2 | `src/latency.py` + `src/latency_run.py` (one fresh process per run) | `results/latency_runs.csv`, `results/latency_summary.csv`, `results/latency_histogram.png`, `results/cold_start.png`, `results/raw/` |
| 3 | `src/throughput.py` | `results/throughput.csv/.png` |
| 4 | `src/threads.py` | `results/threads.csv/.png` |
| 5 | `src/roofline.py` | `results/roofline_*.csv`, `results/roofline_peak.json`, `results/roofline.png` |
| 6 | `src/energy.py` | `results/energy.csv`, `results/energy_inference.json` |
| 7 | `src/compare_runtimes.py` | `results/runtime_comparison.csv/.png` |

**Deviation from the protocol (reported, as the protocol requires).** The first run of step 3 used the rule "the first doubling with < 10 % gain". It picked batch 2, because throughput was flat from 1 to 2 and then rose again at 4. That does not match the intended meaning of "stops improving". The rule was corrected to "the batch size after which *every* further doubling gains < 10 %", and steps 3 and 5 were re-run (step 5 uses the step 3 numbers). The measurement settings did not change. Between the two runs the batch-1 median moved from 0.146 to 0.133 ms, a first impression of the run-to-run variation on this VM.

## 3. Results

### 3.1 Single-sample latency (step 2)

Per independent run (100 timed calls each, after 10 warm-up calls; `results/latency_runs.csv`):

| Run | p50 (µs) | p95 (µs) | p99 (µs) | First call (µs) | First call / p50 |
|---|---|---|---|---|---|
| 0 | 142.3 | 173.3 | 212.1 | 1,642 | 11.5× |
| 1 | 150.0 | 204.4 | 280.0 | 1,342 | 8.9× |
| 2 | 145.7 | 234.9 | 285.6 | 1,155 | 7.9× |
| 3 | 146.2 | 235.8 | 318.0 | 1,703 | 11.6× |
| 4 | 149.0 | 221.6 | 237.6 | 1,160 | 7.8× |
| **pooled (500 calls)** | **146.4** | **223.0** | **285.6** | median 1,342 | |

![Latency histogram](results/latency_histogram.png)

- **The median is stable, the tail is not.**
  - p50 varies by only ±2.7 % between runs (142–150 µs).
  - p99 varies by ±20 % (212–318 µs).
  - The distribution is right-skewed: a narrow peak at 130–160 µs and a long tail up to 469 µs.
  - Tail events come from things outside the model: timer interrupts, scheduling of the 2 PyTorch threads, other tenants of the host. That is why a single run, or a mean, would mislead. The mean (157 µs) already sits above the median because of the tail. A user-facing latency budget must be set on p95/p99, not on the average.
- **Cold start is real and large.** The first call after loading the model takes 1.2–1.7 ms, **8–12× the steady-state p50**: one-time allocation of buffers and the oneDNN convolution primitives, cold instruction and data caches, and lazy initialisation of the thread pool. The warm-up calls after it are still 10–50 % slower than the steady state on average (warm-up mean 159–220 µs), with occasional spikes. Excluding the 10 warm-up calls is therefore justified for steady-state numbers. For a serverless or scale-to-zero deployment, however, the cold call *is* the latency the first user sees.
- **Process start is much larger still.** About 1.8 s from process start to a ready model, mostly importing torch and loading the dataset tensors.

![Cold start](results/cold_start.png)

### 3.2 Throughput vs batch size (step 3)

`results/throughput.csv` (2 threads):

| Batch | p50 per batch (ms) | Throughput (images/s) | Gain vs previous | Achieved GFLOP/s |
|---|---|---|---|---|
| 1 | 0.133 | 7,498 | – | 15.5 |
| 2 | 0.249 | 8,042 | 1.07× | 16.6 |
| 4 | 0.382 | 10,473 | 1.30× | 21.6 |
| 8 | 0.634 | 12,624 | 1.21× | 26.0 |
| 16 | 1.248 | 12,819 | 1.02× | 26.5 |
| 32 | 2.493 | 12,834 | 1.00× | 26.5 |
| 64 | 4.388 | **14,584** | 1.14× | 30.1 |
| 128 | 8.999 | 14,223 | 0.98× | 29.3 |

![Throughput](results/throughput.png)

**Throughput stops improving after batch 8.**
- It rises 1.7× from batch 1 to batch 8 (7.5k → 12.6k images/s), with the overhead of each call (Python dispatch, kernel launch, memory allocation) shared by more images.
- From 8 to 128 it is essentially flat (12.6–14.6k images/s): batch 16 and 32 add nothing, and the small step at 64 is about the size of the run-to-run noise.
- The corrected automatic rule reports "after 64", because the 1.14× step at 64 is just above its 10 % threshold. The plot shows the plateau starting at 8.
- At the plateau, latency grows linearly with the batch (8 ms for 128 images), so larger batches only add waiting time.
- The machine never gets close to its compute peak: 30 GFLOP/s is 11 % of the 269 GFLOP/s that the same CPU reaches on a large matmul (section 3.4). This small CNN does not have enough work per layer to fill the vector units.

### 3.3 Thread scaling (step 4)

Fresh process per thread count (`results/threads.csv`); the VM has **2 logical CPUs**, so 4 and 8 threads are oversubscribed:

| Threads | p50 batch 1 (ms) | Speed-up batch 1 | p50 batch 128 (ms) | Speed-up batch 128 | Ideal |
|---|---|---|---|---|---|
| 1 | 0.179 | 1.00× | 15.95 | 1.00× | 1 |
| 2 (= max) | 0.140 | **1.28×** (efficiency 64 %) | 8.67 | **1.84×** (efficiency 92 %) | 2 |
| 4 (oversubscribed) | 0.381 | 0.47× | 10.07 | 1.58× | 4 |
| 8 (oversubscribed) | 0.440 | 0.41× | 15.97 | 1.00× | 8 |

![Threads](results/threads.png)

- **A single image barely parallelises.** Each layer of one 28 × 28 image is only microseconds of work. Splitting it across threads costs synchronisation (barriers after every operator) that is comparable to the work itself: 1.28× instead of 2×.
- **A batch of 128 parallelises well:** 1.84×, i.e. 92 % efficiency, because each thread gets whole images. This is Amdahl's law in practice: the parallel fraction is large for batch 128 (~92 %) and small for batch 1 (≈ 44 % by Amdahl's formula).
- **Oversubscription is harmful.** With 4 or 8 threads on 2 CPUs the threads are time-sliced by the OS, and every barrier waits for a thread that is not running. Batch 1 becomes 2.5–3× *slower* than with 1 thread, and batch 128 falls back to single-thread speed.

The rule: never use more compute threads than physical cores, and for single-sample serving use 1–2 threads per request and scale out over requests instead.

### 3.4 Roofline (step 5)

**Published peak of this CPU** (`results/roofline_peak.json`):
- **Compute:** 2 cores × 2.1 GHz × 64 FP32 FLOP/cycle (two AVX-512 FMA units × 16 lanes × 2) = **268.8 GFLOP/s** at base clock (499 GFLOP/s at the 3.9 GHz turbo of this CPU family).
- **Memory:** Emerald Rapids has 8 DDR5-5600 channels at 44.8 GB/s each = **358.4 GB/s per socket**, shared by all cores of the host.
- **Ridge point:** 268.8 / 358.4 = **0.75 FLOP/byte**.

Matrix multiplication, n × n · n × n (`results/roofline_matmul.csv`):

| n | p50 | Achieved GFLOP/s | Arithmetic intensity (n/6 FLOP/B) | of base peak | Class |
|---|---|---|---|---|---|
| 128 | 0.023 ms | 183.9 | 21 | 68 % | compute-bound |
| 256 | 0.125 ms | 267.5 | 43 | 100 % | compute-bound |
| 512 | 1.047 ms | 256.5 | 85 | 95 % | compute-bound |
| 1024 | 7.795 ms | 275.5 | 171 | 102 % | compute-bound |
| 2048 | 63.46 ms | 270.7 | 341 | 101 % | compute-bound |

Element-wise add c = a + b (3·4·N bytes moved, 1/12 FLOP per byte; `results/roofline_add.csv`):

| N | Working set | p50 | Achieved bandwidth | Where the data lives |
|---|---|---|---|---|
| 2¹⁰ | 12 KB | 0.8 µs | 16 GB/s | L1, but the time is call overhead |
| 2¹⁴ | 192 KB | 2.1 µs | 80 GB/s | L2 |
| 2¹⁸ | 3 MB | 20 µs | **161 GB/s** | L2 (2 × 2 MB) |
| 2²⁰ | 12 MB | 0.27 ms | 46 GB/s | L3 |
| 2²² | 48 MB | 1.06 ms | 47 GB/s | L3 |
| 2²⁴ | 192 MB | 5.4 ms | 37 GB/s | L3 / DRAM boundary (260 MB L3) |
| 2²⁶ | 768 MB | 30.5 ms | **26 GB/s** | DRAM |

![Roofline](results/roofline.png)

**Classification.**
- **Matmul is compute-bound.** Its intensity (n/6 = 21–341 FLOP/B) lies far to the right of the ridge point (0.75 FLOP/B with the published bandwidth, ≈ 10 FLOP/B even with the 26 GB/s this VM really gets from DRAM). The measurement confirms it: from n = 256 on, it runs at 95–102 % of the base-clock peak. Slightly above 100 % means the cores ran a little above the 2.1 GHz base clock; against the turbo ceiling it is 54 %. Only n = 128 falls short (68 %): its 23 µs are too short to hide call and threading overhead.
- **Element-wise add is memory-bound.** Its intensity of 0.083 FLOP/B is left of every ridge point. Its speed is set entirely by where the data lives: 161 GB/s while the 3 MB working set fits in L2, 37–47 GB/s from L3, 26 GB/s from DRAM. That is only 2.2 GFLOP/s, **1 % of the compute peak**: the vector units wait for memory almost all the time. The 26 GB/s is also only 7 % of the published socket bandwidth, because a 2-vCPU slice can keep only a few memory requests in flight; a published peak is an upper bound for the whole chip, not what one tenant gets.
- **The CNN is neither: it is overhead-bound.** One image needs ≈ 2.06 MFLOP and moves ≈ 0.43 MB (weights plus every activation written and read once), an intensity of ≈ 4.8 FLOP/B. At that intensity the roofline would allow ≈ 125 GFLOP/s even with the measured DRAM bandwidth. The model reaches 15 GFLOP/s at batch 1 and 30 GFLOP/s at batch 128, far below *both* roofs. The time goes into per-operator overhead, small kernels and synchronisation, not into arithmetic or DRAM traffic; this is also why batching and threads help so little (sections 3.2–3.3). The fix for such a workload is a lighter runtime and operator fusion, not a faster chip (section 3.6).

### 3.5 Energy and carbon (step 6)

CodeCarbon 2.4.2, offline tracker, country Poland (`results/energy.csv`):

| Run | Work | Duration | Energy | CO₂eq | Energy per 1,000 images |
|---|---|---|---|---|---|
| Training, 5 epochs | 275,000 images (forward + backward), batch 128 | 32.5 s | **0.302 Wh** | 0.191 g | 1.10 mWh |
| Inference | 10,000 test images, one image per call | 1.65 s | **0.0153 Wh** | 0.0097 g | 1.53 mWh |

- One training run costs as much energy as **≈ 197,000 single-image inferences**. For a model served at scale, inference overtakes training very quickly, which is the point of Ch. 18.3.4: a deployed model with a million predictions per day would use five times its training energy every single day.
- **Per image, single-sample inference used *more* energy than a training step** (1.53 vs 1.10 mWh per 1,000 images), although a training step does about three times the arithmetic (forward + backward + update). One-image calls waste most of their time on overhead (section 3.4), and overhead also draws power. Batching inference requests is therefore an energy optimisation as well as a throughput one.

**Why these numbers are estimates, not measurements:**
1. **CPU power is modelled.** Inside this virtual machine there is no access to Intel RAPL energy counters. CodeCarbon fell back to its *constant* mode (`codecarbon_cpu_mode: "constant"`): a fixed 30.5 W for the CPU, derived from a TDP-style table, not the real power draw of the 2 vCPUs used.
2. **RAM power is a rule of thumb** (≈ 0.375 W per GB → 2.9 W), not a measurement.
3. **Carbon uses an annual average grid intensity** for Poland (633 g CO₂/kWh), not the real-time mix at the hour of the run, and not the data-centre location's actual electricity contract.
4. **What is left out:**
   - the host's share of cooling and power conversion (PUE);
   - idle power of the physical server;
   - networking;
   - the embodied emissions of manufacturing the hardware.
5. **Short runs amplify the error:** the inference run lasted only 1.65 s with power sampled every second.

The numbers are good for *comparing* runs on the same setup (training vs inference, batch vs single-sample), not as absolute values.

### 3.6 PyTorch vs ONNX Runtime under the same protocol (step 7)

Both runtimes: the same weights (ONNX export verified to 7.6e-6), the same image, the same 2 threads, 5 independent fresh-process runs each in alternating order, warm-up 10 and 100 timed calls (`results/runtime_comparison.csv`):

| | PyTorch (eager, inference_mode) | ONNX Runtime (CPU EP, ORT_ENABLE_ALL) |
|---|---|---|
| Per-run p50 (µs) | 142.3, 150.0, 145.7, 146.2, 149.0 | 33.8, 37.8, 32.1, 44.5, 31.4 |
| Median of the run p50s | **146.2 µs** | **33.8 µs** |
| Run-to-run range | 7.7 µs | 13.1 µs |
| Median of the run p99s | 280 µs | 73 µs |
| First call (median) | 1,342 µs | 192 µs |

| Decision rule (fixed in protocol.md) | Result |
|---|---|
| (a) difference of medians (112.4 µs) > run-to-run range of both runtimes (max 13.1 µs) | ✅ 8.6× larger |
| (b) Mann-Whitney U on the 5 + 5 run medians, p < 0.05 | ✅ U = 25, p = 0.008 (all 5 PyTorch runs slower than all 5 ORT runs; the smallest p possible with 5 vs 5) |
| Ratio of medians, 95 % bootstrap CI | **4.33×** (3.32–4.67) |
| **Verdict** | **different: ONNX Runtime is ≈ 4.3× faster** |

![Runtime comparison](results/runtime_comparison.png)

The difference is not noise. The slowest ONNX Runtime run (44.5 µs) is still more than 3× faster than the fastest PyTorch run (142.3 µs), and even the bootstrap lower bound of the speed-up is 3.3×. The reason follows from section 3.4: the workload is overhead-bound.
- **PyTorch eager** dispatches every operator through Python and its dispatcher (checking types, devices, autograd state) and allocates a new output tensor each time.
- **ONNX Runtime** executes a pre-optimised static graph: Conv+ReLU fused, memory planned once, no Python between operators.

It also warms up faster (first call 0.19 ms vs 1.34 ms). ORT shows one consistent outlier: in all 5 runs the 5th call (4th warm-up call) takes ≈ 240 µs. This is the protocol's warm-up doing its job, and it is a reason to warm up a serving process before it takes traffic.

## 4. Conclusions

1. **Write the protocol first, and report distributions.** With warm-up, repetitions and 5 independent runs fixed in advance, the median latency of the CNN was stable to ±3 % (146 µs), while p99 moved ±20 % between runs. The first call was 8–12× slower than steady state. A single run, a mean, or a measurement that includes the cold call would each give a different and misleading "latency".
2. **Scaling stops early for small models.** Throughput rose 1.7× up to batch 8 and then plateaued. Two threads gave 1.28× for one image but 1.84× for 128 images, and oversubscribing 2 cores with 4–8 threads made single-image inference up to 2.5× slower. Batch and thread settings must match the workload and the core count.
3. **The roofline separates the three regimes.**
   - Large matmuls are compute-bound and reach ~100 % of the published 269 GFLOP/s.
   - The element-wise add is memory-bound: 161 GB/s in cache but only 26 GB/s from DRAM, about 1 % of the compute peak.
   - The CNN sits far below both roofs: it is overhead-bound. Its bottleneck is software (dispatch, small kernels), not the hardware.
4. **Inference dominates the footprint at scale.** One training run equals about 200k single-image predictions, and per image, unbatched inference even used more energy than a training step. Since CodeCarbon could only model power inside the VM (constant mode, average grid intensity), these figures are estimates for comparison, not measured joules.
5. **The runtime matters more than the hardware for this workload.** Under the pre-registered rule, ONNX Runtime was 4.3× faster than PyTorch eager (95 % CI 3.3–4.7, p = 0.008), 8.6× more than the run-to-run variation. This is exactly the improvement the roofline analysis predicted for an overhead-bound model.
