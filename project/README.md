# Individual Project – Real-Time Traffic-Sign Recognition (GTSRB)

**Student:** Fatih Alkan (79731)  **Course:** Machine Learning [CYI5SE039CY]
**Proposal:** [lab06/proposal.md](../lab06/proposal.md) · one-page PDF in [lab06/](../lab06/AlkanFatih_79731_MachineLearning_IndividualProjectProposal.pdf)

Goal: a 43-class traffic-sign classifier for a low-cost, offline driver-assistance camera. It must reach **≥ 97 % test accuracy** under the deployment constraints **latency ≤ 50 ms (p95, batch 1, 1 CPU thread)** and **model size ≤ 5 MB**. Planned optimisation: knowledge distillation of a ResNet teacher into a compact student, then int8 post-training quantization with ONNX export; structured pruning is the fallback.

## Status

| Milestone | Lab | Status |
|---|---|---|
| Proposal (topic, dataset, metric, constraints, optimisation) | 6 | ✅ submitted |
| **Data pipeline, trained baseline, `metrics.json`** | **8** | ✅ this commit |
| Distilled student + int8 quantization, ONNX, constraint check | next labs | planned |
| Benchmark protocol, serving (FastAPI), final report | next labs | planned |

## Milestone 1 results (Lab 8, step 6) – [`metrics.json`](metrics.json)

| Metric | Baseline ResNet | Target | Met? |
|---|---|---|---|
| Test accuracy (12,630 official test images) | **99.25 %** (95 errors) | ≥ 97 % | ✅ |
| Macro-F1 | **0.988** | ≥ 0.95 | ✅ |
| Worst-class recall | 0.822 (class 21 "Double curve") | ≥ 0.85 | ❌ |
| Latency p95, batch 1, 1 thread (ONNX Runtime) | **1.98 ms** (PyTorch: 4.79 ms) | ≤ 50 ms | ✅ |
| Model size (.onnx) | 10.35 MB | ≤ 5 MB | ❌ (expected for the teacher) |
| Parameters / FLOPs per image | 2,713,547 / 203 M | – | – |
| Validation accuracy (unseen sign tracks) | 99.82 % | – | – |

The baseline is accurate and already far below the latency budget on the measurement machine. As planned, it is **too large (10.4 MB > 5 MB)**, which is the motivation for distillation and int8 quantization in the next milestone. The only quality target it misses is the recall of the rarest, visually hardest classes: "Double curve" (16 of 90 images wrong), "Bumpy road" and "Beware of ice/snow" are warning triangles with small, similar pictograms. Class-balanced sampling or a 48 × 48 input is the planned remedy.

Latency was measured on a 2-vCPU cloud VM (Intel Xeon 5th Gen, AVX-512), restricted to one thread; the target device will be slower, but 1.98 ms leaves a 25× margin.

## Pipeline (same structure as the Lab 4 data pipeline)

```
python project/src/run_all.py        # ingest -> validate -> preprocess -> train -> evaluate (~30 min on 2 CPU cores)
```

| Step | Script | What it does | Outputs |
|---|---|---|---|
| Ingest | `src/ingest.py` | clones the public mirror of the official GTSRB images if `data/gtsrb` is missing; manifest with class, physical track, frame, size, ROI and SHA-256 per image; dataset fingerprint | `results/ingest_log.json` |
| Validate | `src/validate.py` | 15 checks: counts, schema, label range, label = folder, files decodable, RGB, size = annotation, size range, ROI inside the image, track completeness, duplicates, **train/test leakage**, class balance | `results/validation_report.md/.csv`, `results/class_distribution.csv/.png` |
| Preprocess | `src/preprocess.py` | **track-wise** 90/10 train/validation split per class (no physical sign on both sides), ROI crop, 32 × 32, uint8 cache, normalisation statistics from the training split only, array hashes | `results/split_summary.csv`, `results/preprocess_log.json`, `results/sample_images.png` |
| Train | `src/train_baseline.py` | ResNet teacher (2.7 M parameters); AdamW, one-cycle LR, label smoothing 0.1, rotation/scale/shift and brightness/contrast augmentation (no flips), 12 epochs; keeps the best validation checkpoint | `models/baseline_resnet.pt`, `results/training_history.csv`, `results/training_curves.png` |
| Evaluate | `src/evaluate.py` | accuracy, macro-F1, per-class metrics, confusion matrix; ONNX export checked against PyTorch; latency p50/p95/p99 with 1 thread; target check | `metrics.json`, `results/per_class_metrics.csv`, `results/confusion_matrix.png` |

Configuration: [`config.yaml`](config.yaml) · Data documentation: [`data_card.md`](data_card.md)

### Validation findings

[`results/validation_report.md`](results/validation_report.md):
- 11 of the 15 checks pass, 3 give warnings and 1 fails.
- **8 test images are byte-identical to training images** (train/test leakage in the benchmark itself; accuracy without them is unchanged at 99.25 %).
- 4 images are larger than the documented 250 px.
- One track has 29 instead of 30 frames.
- The classes are imbalanced 10.7× (210 vs 2,250 training images).
