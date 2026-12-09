# Lab 8 – Quantization and Export

**Student:** Fatih Alkan (79731)

## 1. Goal

Reduce the numerical precision of the Lab 7 Fashion-MNIST models from 32-bit floating point to 8-bit integers and measure what this costs in accuracy and gains in size and speed. The lab goes from the arithmetic of quantization (done by hand) to PyTorch's dynamic and static post-training quantization, then to an ONNX export that is checked against the original. Finally, quantization is combined with the pruning and distillation of Lab 7 to choose a model for four deployment targets (Cloud, Edge, Mobile, TinyML). Step 6 is the first milestone of the individual project (GTSRB traffic-sign recognition).

Reading: Reddi, Ch. 10 *Model Optimizations*: §10.3 optimization dimensions, §10.4 model compression, §10.5 numerical precision optimization (§10.5.5.1 post-training quantization, §10.5.5.2 quantization-aware training) and §10.8.

## 2. Method

Everything runs with `python lab08/src/run_all.py`, which also runs the project pipeline of step 6.

| Step | Script | Output |
|---|---|---|
| 0 | `src/prepare_models.py` – fp32 models with the Lab 7 recipes | `results/fp32_models.csv` |
| 1 | `src/manual_quant.py` | `results/manual_quant*.csv/.txt/.png` |
| 2 | `src/dynamic_quant.py` | `results/dynamic_quant.csv`, `results/dynamic_quant_layers.txt` |
| 3 | `src/static_quant.py` | `results/static_quant.csv`, `results/calibration_study.csv`, `results/calibration_ranges.csv`, `results/static_quant_graph.txt` |
| 4 | `src/onnx_export.py` | `results/onnx_validation.csv` |
| 5 | `src/compare.py` | `results/variants.csv`, `results/variants.png` |
| 6 | `project/src/run_all.py` | `project/` (data pipeline, baseline model, `metrics.json`) |

**Measurement environment.**
- Machine: a cloud Linux VM with an Intel Xeon (5th Gen Xeon Scalable "Emerald Rapids"), 2 vCPUs at 2.1 GHz with AVX-512 VNNI, 7.7 GB RAM; PyTorch uses 2 threads.
- Software: Python 3.11, torch 2.3.1, onnx 1.16.1, onnxruntime 1.18.0, numpy 1.26.4, the versions pinned in `requirements.txt` (`results/versions.txt`).
- Latency method: median of 300 calls (batch 1) or 30 calls (batch 256) after warm-up, under `torch.no_grad()`, measured in one process for every comparison table.

**Models (step 0, same recipes as Lab 7, `results/fp32_models.csv`).**

| Model | Description | Parameters | fp32 size | Test accuracy |
|---|---|---|---|---|
| baseline | BigCNN, 10 epochs, Adam 1e-3 | 997,434 | 3.81 MB | 0.9207 |
| pruned | baseline with 50 % of the conv filters removed (L2 norm), 3 fine-tuning epochs at lr 3e-4. Lab 7 showed that only *structured* pruning gives a real CPU speed-up, so this is the pruned variant. | 476,474 | 1.82 MB | 0.9249 |
| distilled | SmallCNN student, distilled from the baseline: T = 4, α = 0.5, KL(p_teacher ‖ p_student), the direction that was better in every seed in Lab 7; 10 epochs | 103,750 | 0.40 MB | 0.9056 |

**Quantization backend.** `l8.quant_backend()` picks **fbgemm** on Intel/AMD (x86) and **qnnpack** on ARM (Apple Silicon), as the manual asks. This machine is x86, so all quantized runs use **fbgemm** (recorded in every result file).

## 3. Results

### 3.1 Manual quantization of a weight tensor (step 1)

Symmetric quantization with zero-point 0:

| Quantity | Formula |
|---|---|
| Largest integer | q_max = 2^(b−1) − 1 (127 / 7 / 1 for 8 / 4 / 2 bits) |
| Scale | s = max\|W\| / q_max (one per tensor, or one per output channel) |
| Integer code | q = clamp(round(W / s), −q_max, q_max), stored as int8 |
| Reconstruction | Ŵ = q · s |

A worked example from `results/manual_quant_example.txt` (conv2, 8 bits, per tensor): max|W| = 0.532127, so s = 0.532127 / 127 = 0.00418997. The weight −0.048208 becomes −0.048208 / s = −11.506 → q = −12 → Ŵ = −12 · s = −0.050280, an error of 2.1e-3. That is half a step, the largest possible rounding error.

Two tensors of the trained baseline (`results/manual_quant.csv`):

| Tensor | Bits | Granularity | Levels used | Weights → 0 | MSE | SQNR (dB) |
|---|---|---|---|---|---|---|
| conv2.weight (64×32×3×3) | 8 | per-tensor | 183 | 2.3 % | 1.45e-6 | 37.2 |
| | 8 | per-channel | 254 | 1.3 % | 5.09e-7 | **41.8** |
| | 4 | per-tensor | 14 | 37.6 % | 4.84e-4 | 12.0 |
| | 4 | per-channel | 15 | 21.7 % | 1.67e-4 | **16.6** |
| | 2 | per-tensor | 3 | 99.3 % | 7.24e-3 | 0.2 |
| | 2 | per-channel | 3 | 90.3 % | 5.27e-3 | 1.6 |
| fc1.weight (144×6272) | 8 | per-tensor | 193 | 6.8 % | 9.78e-7 | 33.2 |
| | 8 | per-channel | 255 | 1.6 % | 2.61e-7 | **38.9** |
| | 4 | per-tensor | 14 | 66.8 % | 2.32e-4 | 9.5 |
| | 4 | per-channel | 15 | 25.9 % | 8.43e-5 | **13.8** |
| | 2 | per-tensor | 3 | 99.9 % | 2.03e-3 | 0.04 |
| | 2 | per-channel | 3 | 88.9 % | 1.80e-3 | 0.5 |

Effect on the model when **every** Conv2d/Linear weight is replaced by its reconstruction (activations stay float32; `results/manual_quant_accuracy.csv`):

| Bits | Per-tensor | Per-channel |
|---|---|---|
| 32 (fp32 reference) | 0.9207 | 0.9207 |
| 8 | 0.9206 | 0.9203 |
| 4 | 0.9145 | 0.9160 |
| 2 | 0.0996 (chance) | 0.2185 |

![Manual quantization](results/manual_quant.png)

- **Each bit removed multiplies the error by about 4.** The step size s doubles with every bit removed, and a uniform rounding error has variance s²/12, so the MSE should grow by 4 per bit and 4⁴ = 256 from 8 to 4 bits. Measured: ×334 for conv2 and ×237 for fc1, close to the theory. In decibels that is ≈ 6 dB per bit (37.2 → 12.0 dB for 4 fewer bits).
- **8 bits are free for the weights:** SQNR above 33 dB, and the accuracy changes by at most 0.04 points. 4 bits cost 0.5–0.6 points; 2 bits destroy the model.
- **Why the 2-bit model collapses.** With q_max = 1 there are only three levels {−s, 0, +s}, and s is set by the single largest weight. Every weight smaller than s/2 becomes 0: 99.3 % of conv2 and 99.9 % of fc1 with per-tensor scales. The network is effectively erased (accuracy 0.0996 = chance on 10 classes).
- **Per-channel scaling is always better, and more so at low precision.** Weight ranges differ a lot between output channels: the per-channel scales of conv2 span 0.00058 … 0.00419, a factor of 7. A per-tensor scale is set by the channel with the largest weights and wastes resolution on all the others. At 8 bits, per-tensor quantization uses only 183 of the 255 levels on conv2. Per-channel quantization uses 254 of them and gains 4.6 dB on conv2 and 5.7 dB on fc1. At 4 bits it cuts the share of weights rounded to zero on fc1 from 67 % to 26 %. Per-channel weight scales cost almost nothing at run time: one scale per output channel is applied once to the accumulated sum. That is why PyTorch's fbgemm configuration uses them by default.

### 3.2 Dynamic quantization (step 2)

`quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`, backend **fbgemm** (`results/dynamic_quant.csv`, `results/dynamic_quant_layers.txt`):

| Model | Backend | Test accuracy | Size | Latency b1 | Latency b256 |
|---|---|---|---|---|---|
| baseline fp32 | – | 0.9207 | 3.81 MB | 0.552 ms | 45.3 ms |
| dynamic quant | fbgemm | 0.9203 (−0.04 pp) | **1.22 MB (3.1× smaller)** | 0.525 ms (1.05×) | 44.0 ms (1.03×) |

Only `fc1` and `fc2` became `DynamicQuantizedLinear`. Dynamic quantization in PyTorch supports `nn.Linear` and recurrent layers only, so the three convolutions stay in fp32. This explains the result:
- **Size:** fc1 holds 90.6 % of the parameters, so storing it in int8 shrinks the file 3.1×.
- **Speed:** almost no gain, because 87 % of the FLOPs are in the convolutions, which still run in fp32. On top of that, a dynamic layer has to find the min/max of its input activation and quantize it on every call.

Dynamic quantization is the right tool for models dominated by Linear layers (transformers, LSTMs, MLPs), and the wrong one for a CNN.

### 3.3 Static quantization and calibration (step 3)

FX graph-mode post-training static quantization works in three stages:
1. `prepare_fx` fuses Conv+ReLU and Linear+ReLU and inserts observers.
2. Calibration runs **500 random training images** (seeded) through the model, so the observers record activation ranges.
3. `convert_fx` turns weights *and* activations into int8. The default fbgemm configuration uses per-channel weight scales and histogram-based activation ranges.

Results (`results/static_quant.csv`):

| Model | Backend | Test accuracy | Size | Latency b1 | Latency b256 |
|---|---|---|---|---|---|
| baseline fp32 | – | 0.9207 | 3.81 MB | 0.629 ms | 49.2 ms |
| static quant | fbgemm | 0.9192 (−0.15 pp) | **0.97 MB (3.9× smaller)** | **0.290 ms (2.2×)** | **18.5 ms (2.7×)** |

Now every convolution runs as an int8 kernel. With AVX-512 VNNI, one instruction does four int8 multiply-adds per 32-bit lane, and the activations moved between layers are 4× smaller. The model becomes 2.2–2.7× faster at a cost of 0.15 points of accuracy. The size is almost exactly ¼ of fp32 plus a few scales and zero-points.

**Why the calibration subset must represent real data.** Calibration sets each activation's scale and zero-point once and for all. At inference, any value outside the calibrated range is clipped, and any range wider than necessary wastes resolution. The same model was calibrated with different sets (`results/calibration_study.csv`, `results/calibration_ranges.csv`):

| Calibration set | Input range seen | Range of the input quantizer | Test accuracy | Drop vs fp32 |
|---|---|---|---|---|
| 500 random training images | −0.81 … 2.02 | 5.69 | 0.9192 | 0.15 pp |
| 500 images of one class (Trouser) | −0.81 … 2.02 | 5.69 | 0.9190 | 0.17 pp |
| 10 random training images | −0.81 … 2.02 | 5.69 | 0.9198 | 0.09 pp |
| 500 Gaussian-noise images | −4.59 … 4.63 | 16.39 | 0.9200 | 0.07 pp |
| 500 training images at 30 % brightness | −0.81 … 0.04 | 1.71 | 0.8623 | **5.84 pp** |
| 500 all-black images | −0.81 (constant) | 1.63 | 0.8507 | **7.00 pp** |
| 500 training images, *not normalised* | 0 … 1 | – | 0.7104 | **21.03 pp** |

- **What matters is that calibration covers the real *range* of activations.** Darker images (night footage) produce smaller activations, so the scales become too small. At inference, every bright pixel and every strong activation is clipped: −5.8 points.
- **A pipeline bug is the worst case.** Calibrating on un-normalised pixels (0…1) while inference uses normalised inputs (−0.81…2.02) costs 21 points. All negative inputs are clipped to the calibrated zero, and the activation ranges deeper in the network are wrong for every layer.
- **Too narrow ranges hurt more than too wide ones.** Gaussian noise covers an even wider input range (16.4 instead of 5.7): resolution is lost, but nothing is clipped, and with 256 levels on a well-behaved 28 × 28 input the loss is negligible (0.07 points).
- **Small or one-class sets happen to work on this dataset.** Every Fashion-MNIST image contains black background and bright pixels, so 10 images or 500 trousers already reach the full −0.81…2.02 input range. This would not hold for data whose statistics vary by class or condition (night/day traffic signs, as in my project).

The rule is therefore that the calibration set must be drawn from the **same distribution and the same preprocessing** as the deployment data, including its extremes. A biased set produces wrong scales that silently cost accuracy, with no error message.

### 3.4 ONNX export and validation (step 4)

`torch.onnx.export` (opset 17, dynamic batch dimension), `onnx.checker`, then logits of PyTorch vs ONNX Runtime 1.18 on all 10,000 test images (`results/onnx_validation.csv`):

| Model | .onnx size | max \|diff\| | mean \|diff\| | Within 1e-4 | Same prediction | PyTorch b1 → ORT b1 | PyTorch b256 → ORT b256 |
|---|---|---|---|---|---|---|---|
| baseline | 3.81 MB | 7.6e-6 | 6.5e-7 | ✅ | 100 % | 0.570 → **0.186 ms (3.1×)** | 44.4 → 17.6 ms (2.5×) |
| pruned | 1.82 MB | 5.7e-6 | 5.4e-7 | ✅ | 100 % | 0.239 → **0.074 ms (3.2×)** | 20.7 → 6.0 ms (3.4×) |
| distilled | 0.40 MB | 9.5e-6 | 1.0e-6 | ✅ | 100 % | 0.177 → **0.062 ms (2.9×)** | 20.9 → 5.0 ms (4.2×) |

All three exports agree with PyTorch to within 1e-5, an order of magnitude below the required 1e-4. They give identical predictions and identical test accuracy. The remaining differences are float32 rounding from a different order of operations: ORT fuses Conv+ReLU and folds constants.

ONNX Runtime is 2.5–4.2× faster than PyTorch eager at the same thread count. At batch 1 the gain comes from removing per-operator overhead: PyTorch's Python dispatch costs microseconds per layer, and a 0.2 ms model has only a few dozen microseconds of real work. At batch 256 the gain comes from ORT's fused, pre-packed convolution kernels. Lab 9 tests this difference with a proper protocol.

### 3.5 Variants and deployment choice (step 5)

All variants measured in one process, same protocol (`results/variants.csv`):

| Variant | Precision | Params | Test acc | Δ acc | Size | Compression | Latency b1 | Speed-up b1 | Latency b256 | Speed-up b256 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | fp32 | 997,434 | 0.9207 | – | 3.81 MB | 1.0× | 0.571 ms | 1.00× | 46.1 ms | 1.00× |
| pruned (50 % filters) | fp32 | 476,474 | 0.9249 | +0.42 | 1.82 MB | 2.1× | 0.304 ms | 1.87× | 20.3 ms | 2.27× |
| distilled | fp32 | 103,750 | 0.9056 | −1.51 | 0.40 MB | 9.5× | 0.203 ms | 2.81× | 20.4 ms | 2.26× |
| dynamic quant | int8 Linear | 997,434 | 0.9203 | −0.04 | 1.22 MB | 3.1× | 0.591 ms | 0.97× | 46.7 ms | 0.99× |
| static quant | int8 | 997,434 | 0.9192 | −0.15 | 0.97 MB | 3.9× | 0.319 ms | 1.79× | 18.3 ms | 2.52× |
| **pruned + quant** | int8 | 476,474 | **0.9251** | **+0.44** | 0.47 MB | 8.1× | 0.304 ms | 1.88× | 15.8 ms | 2.92× |
| **distilled + quant** | int8 | 103,750 | 0.9057 | −1.50 | **0.11 MB** | **34.3×** | 0.242 ms | 2.36× | **14.2 ms** | **3.24×** |
| *extra:* distilled + quant in ONNX Runtime | int8 (QDQ) | 103,750 | 0.9060 | −1.47 | 0.11 MB | 34.0× | **0.063 ms** | **9.02×** | **7.5 ms** | **6.13×** |

![Variants](results/variants.png)

- **The compression methods multiply.** Pruning (2.1×) × int8 (3.9×) gives 8.1×; distillation (9.5×) × int8 gives 34×. Quantization changes the *representation* of each weight, while pruning and distillation reduce the *number* of weights, so they combine almost without interference. Quantizing the pruned or distilled model cost nothing: +0.02 and +0.01 points, within noise.
- **Speed does not multiply the same way.** At batch 1 the PyTorch int8 models are no faster than their fp32 versions; distilled + quant is even slower than distilled (0.242 vs 0.203 ms). These models take 0.2–0.3 ms, which is mostly per-operator overhead, and quantize/dequantize steps add operators. At batch 256, where arithmetic dominates, int8 helps clearly: 20.3 → 15.8 ms for the pruned model, 20.4 → 14.2 ms for the student. The same int8 student in ONNX Runtime has neither problem and is the fastest variant at both batch sizes (9× and 6×).
- **Dynamic quantization is the only variant without a speed-up** (section 3.2): it suits Linear-heavy models, not CNNs.
- **The pruned models are slightly *more* accurate than the baseline** (+0.4 points): the 3 extra fine-tuning epochs at a low learning rate help more than the removed filters hurt, as already seen in Lab 7.

**Which variant for which target.**

| Target | Typical constraints | Choice | Why |
|---|---|---|---|
| **Cloud** | plenty of memory, batched requests, cost per request and accuracy matter | **pruned + static int8** (exported to ONNX Runtime for serving) | the most accurate variant (92.5 %), 2.9× higher batch throughput than the baseline, and an 8× smaller file that also makes deployments and autoscaling faster. The 1.5 points the student would lose are not worth saving on a server. |
| **Edge** (gateway, Raspberry-Pi-class CPU, single requests) | low batch-1 latency, MBs of memory, no GPU | **pruned + static int8** | keeps the best accuracy at 0.30 ms per image and 0.47 MB, and runs on any CPU with an int8 backend (fbgemm on x86, qnnpack on ARM). If the target has ONNX Runtime, the distilled int8 model in ORT (0.063 ms) is the choice when latency matters more than 1.5 points of accuracy. |
| **Mobile** | app size, battery (energy per inference), ARM CPU | **distilled + int8**, exported through ONNX Runtime (or PyTorch Mobile with qnnpack) | 0.11 MB adds nothing to the app size, and it is the fastest variant (0.063 ms in ORT); the least work per image means the least energy per prediction. 90.6 % accuracy is acceptable for a consumer feature. |
| **TinyML** (microcontroller: ~256 KB–1 MB flash, ~100–500 KB SRAM, no OS, int8-only kernels) | everything must fit in on-chip memory | **distilled + static int8** – the only variant that fits | 104k int8 weights = 114 KB (flash), and the largest activation (16 × 28 × 28 int8 = 12.5 KB) fits in SRAM. The int8 baseline (0.97 MB) and the pruned int8 model (0.47 MB) exceed typical MCU flash. It must be *static* quantization: MCU runtimes such as TFLite Micro execute fixed-scale int8 kernels and cannot compute activation ranges at run time. |

### 3.6 Project milestone (step 6)

The project (real-time traffic-sign recognition on GTSRB, see `lab06/proposal.md`) now has its own folder [`project/`](../project/README.md), committed with:

1. **The data pipeline, structured like the Lab 4 pipeline.**
   - *Ingest* (`project/src/ingest.py`): manifest with SHA-256 per image and a dataset fingerprint.
   - *Validate* (`validate.py`): 15 checks.
   - *Preprocess* (`preprocess.py`): track-wise split, ROI crop, 32 × 32, normalisation from the training split only.
   - A *data card* (`project/data_card.md`).
2. **A trained baseline:** `project/models/baseline_resnet.pt`, a ResNet teacher with 2,713,547 parameters trained for 12 epochs (`train_baseline.py`).
3. **`project/metrics.json`**, written by `evaluate.py`.

| Metric | Baseline | Proposal target | Met? |
|---|---|---|---|
| Test accuracy (12,630 images) | **0.9925** | ≥ 0.97 | ✅ |
| Macro-F1 | **0.9884** | ≥ 0.95 | ✅ |
| Worst-class recall | 0.822 (class 21 "Double curve") | ≥ 0.85 | ❌ |
| Latency p95, batch 1, 1 thread, ONNX Runtime | **1.98 ms** (PyTorch 4.79 ms) | ≤ 50 ms | ✅ |
| Size of the .onnx file | 10.35 MB | ≤ 5 MB | ❌ |

Findings of this milestone:
- **The validation step found a real problem in the benchmark itself:** 8 test images are byte-identical to training images. They are reported, and the accuracy without them is the same (0.9925).
- **The split is by sign track.** Validation uses 147 sign tracks that never appear in training. A random image split would have put near-identical frames of the same physical sign on both sides.
- **Two targets are missed, as the proposal expected.** The teacher is accurate but 2× too large, which is exactly what the planned distillation + int8 step (this lab's techniques) has to fix. In Lab 8, distillation × int8 gave 34× compression; applying it to a 10.4 MB teacher would land far below 5 MB. The second gap is recall on a few small warning-triangle pictograms, to be addressed with class-balanced sampling.

## 4. Conclusions

1. **8-bit quantization is almost free for accuracy, but only if done the right way.**
   - Weight error: SQNR 33–42 dB at 8 bits, with per-channel scales better by 4–6 dB.
   - Accuracy: the fully static int8 model lost only 0.15 points.
   - Below 8 bits the error grows 4× per bit; at 2 bits the network is erased because 99 % of the weights round to zero.
2. **The type of quantization must match the model.** Dynamic quantization made the CNN 3.1× smaller but not faster, because PyTorch applies it only to Linear layers while 87 % of the work is in convolutions. Static quantization converts the convolutions too and gave 2.2–2.7× speed-ups.
3. **Calibration data is part of the model.** The same quantized network lost 0.15 points with representative calibration images, 5.8 points with darker images and 21 points when calibration skipped the normalisation step. Calibration ranges must come from the deployment distribution, with its extremes, and through the exact preprocessing used at inference.
4. **Export must be verified, and the runtime matters as much as the precision.** All ONNX exports matched PyTorch within 1e-5 (requirement 1e-4) with identical predictions. ONNX Runtime ran the same fp32 models 2.5–4.2× faster than PyTorch eager. The int8 student in ORT was 9× faster than the fp32 baseline in PyTorch.
5. **The compression methods combine:** pruning × int8 = 8× smaller at no accuracy cost, distillation × int8 = 34× smaller at −1.5 points. The deployment target decides the variant: pruned + int8 for Cloud and Edge, where accuracy is worth a few hundred KB; distilled + int8 for Mobile and for TinyML, where only it fits.
