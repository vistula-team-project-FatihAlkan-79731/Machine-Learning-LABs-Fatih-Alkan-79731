# Lab 9 – Benchmark Protocol

**Student:** Fatih Alkan (79731)
**Status:** written and committed *before* any Lab 9 measurement was taken. The scripts in `src/` implement exactly this protocol; any deviation found while measuring is listed in the report, not silently changed here.

Structure follows the benchmark components of Reddi Ch. 12.4: system under test, workload, dataset, metrics, run rules, and reporting.

## 1. Purpose

Characterise the **single-sample inference** cost of the Fashion-MNIST CNN, i.e. the model of Labs 3 and 6:
- Conv 1→16 → ReLU → MaxPool → Conv 16→32 → ReLU → MaxPool → Linear 1568→10;
- 20,490 parameters; 2.0 MFLOP per image.

The goal is to report how this cost behaves under batching and threading, where it sits on a roofline of the machine, what it costs in energy, and whether ONNX Runtime is faster than PyTorch. Every claim must be backed by repeated measurements, not by a single run.

## 2. System under test (SUT)

| Item | Value (recorded automatically in `results/environment.json`) |
|---|---|
| Hardware | cloud virtual machine (KVM), Intel Xeon (5th Gen Xeon Scalable "Emerald Rapids", family 6 model 207) @ 2.1 GHz, **2 vCPUs** (2 cores × 1 thread), AVX-512 + AVX-512 VNNI + AMX, L2 2 MB/core, 7.7 GB RAM |
| Software | Linux, Python 3.11, torch 2.3.1, onnxruntime 1.18.0, numpy 1.26.4, codecarbon 2.4.2 (pinned in `requirements.txt`) |
| Frameworks | PyTorch eager under `torch.inference_mode()`; ONNX Runtime 1.18.0, CPUExecutionProvider, `ORT_ENABLE_ALL` graph optimisations |
| Threads | PyTorch intra-op threads = number of logical CPUs (2) unless the experiment varies it; ONNX Runtime `intra_op_num_threads` = same value, `inter_op_num_threads` = 1 |

## 3. Workload and data

- **Model.** The CNN above, trained once for 5 epochs (Adam, lr 1e-3, batch 128, seed 42); that training run is also the "one training run" of the energy measurement. Weights are frozen for all inference measurements. Same weights for PyTorch and ONNX Runtime (exported with `torch.onnx.export`, opset 17, outputs checked to agree within 1e-4).
- **Input.** Fashion-MNIST test images, normalised with mean 0.2860 / std 0.3530.
  - *Single-sample:* always the same test image (index 0), so input content is not a variable.
  - *Batches:* the first *b* test images.
- **Seed** 42 for Python, NumPy and torch.

## 4. Metrics (definitions)

| Metric | Definition |
|---|---|
| Latency | wall-clock time of one forward call, `time.perf_counter_ns()` immediately before and after the call. Pre-processing is excluded: the input tensor is prepared beforehand. |
| Percentiles | p50, p95, p99 of the timed repetitions (NumPy linear interpolation). Mean and standard deviation are reported only as extra information. |
| Throughput | images / s = batch size ÷ median latency of that batch size |
| Speed-up | median latency at 1 thread ÷ median latency at *t* threads; ideal = *t* |
| Achieved FLOP/s | matmul: 2·n³ / median time |
| Achieved bandwidth | element-wise add c = a + b of N float32: 3·4·N bytes / median time |
| Energy | kWh and kg CO₂eq estimated by CodeCarbon (offline tracker, country POL) |

## 5. Run rules

1. **Warm-up 10, repetitions 100, seed 42** for every latency measurement. Warm-up calls are timed but *not* included in the statistics; they are kept separately to study cold-start effects.
2. **Independent runs.** The single-sample latency of PyTorch and ONNX Runtime is measured in **5 independent runs**, each a fresh Python process; the order alternates PyTorch, ORT, PyTorch, … to spread any drift of the machine over both runtimes. The spread of the 5 per-run medians is the **run-to-run variation**.
3. **Cold start.** In each fresh process, the time of the very first forward call (after loading the model) is recorded, together with the first 10 warm-up calls.
4. **Batch sweep.** b ∈ {1, 2, 4, 8, 16, 32, 64, 128}, warm-up 10, repetitions 100 each, at the default thread count.
5. **Thread sweep.** t ∈ {1, 2, 4, 8, max}, where max = number of logical CPUs. Duplicate values are measured once. Measured at batch 1 (the workload of this protocol) and at batch 128 (enough work to parallelise). Thread counts above the number of cores (4, 8 on this 2-vCPU machine) are oversubscription and are reported as such.
6. **Roofline micro-benchmarks.**
   - Matmul n × n · n × n float32, n ∈ {128, 256, 512, 1024, 2048}.
   - Element-wise add of N float32, N = 2¹⁰ … 2²⁶ (the large sizes do not fit in cache).
   - Warm-up 10 / repetitions 100 for every size, except 20 repetitions for n = 2048 and N ≥ 2²⁴, because one call takes long.
   - The results are compared with the published peak of the CPU (FLOP/s from cores × clock × FLOPs per cycle, memory bandwidth from the DDR5 channels).
7. **Energy.** CodeCarbon tracks the 5-epoch training run and one inference run: all 10,000 test images, single-sample, as in the latency workload.
8. **Controlled conditions.** The lab manual's "close apps, plug in laptop" translates to this cloud VM as follows.
   - No other job of mine runs during a measurement (training and benchmarks are sequential).
   - The load average is recorded before every experiment.
   - Power state and frequency scaling are controlled by the cloud provider and cannot be changed; this is a stated limitation, because other tenants of the physical host can disturb measurements ("noisy neighbours"). The independent runs of rule 2 exist to quantify that disturbance.
9. **Comparison rule (step 7).** PyTorch and ONNX Runtime are called different only if both hold:
   - the difference of their medians is larger than the run-to-run variation (the range of per-run medians) of *both* runtimes;
   - a two-sided Mann-Whitney U test on the per-run medians gives p < 0.05.

   A 95 % bootstrap confidence interval of the ratio of medians is reported as well.

## 6. Reporting

Every result file in `results/` comes with the environment record. Plots:
- latency histogram with the percentiles marked;
- warm-up / cold-start curve;
- throughput vs batch size;
- speed-up vs threads, with the ideal line;
- roofline with the published ceilings and the measured points.

The report states the limitations: shared cloud CPU, CodeCarbon's estimation method, and timer resolution for sub-0.1 ms calls.
