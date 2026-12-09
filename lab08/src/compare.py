"""Step 5: combine pruning / distillation with quantization and compare all variants.

Variants (all measured in this one process, same protocol, same threads):
  baseline          BigCNN fp32
  pruned            structured pruning, 50 % of the conv filters removed, fp32
  distilled         SmallCNN student (distilled from the baseline), fp32
  dynamic quant     baseline, int8 Linear weights (dynamic activation quantization)
  static quant      baseline, int8 weights + activations (calibrated on 500 training images)
  pruned + quant    pruned model, static int8
  distilled + quant distilled student, static int8
Extra (for the deployment discussion): the distilled student quantized to int8 by ONNX
Runtime itself (QDQ format, same 500 calibration images), i.e. what an ONNX deployment runs.

Outputs: results/variants.csv, results/variants.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

import l8
from l8 import MODELS, RESULTS


def ort_int8(fp32_onnx, calib_x, out_path):
    """Static int8 quantization in ONNX Runtime (QDQ, per-channel weights)."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"image": calib_x[i:i + 1].numpy()} for i in range(len(calib_x))])

        def get_next(self):
            return next(self.it, None)

    pre = out_path.with_name(out_path.stem + "_pre.onnx")
    quant_pre_process(str(fp32_onnx), str(pre))
    quantize_static(str(pre), str(out_path), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    so = ort.SessionOptions()
    so.intra_op_num_threads = torch.get_num_threads()
    sess = ort.InferenceSession(str(out_path), so, providers=["CPUExecutionProvider"])
    return lambda x: torch.from_numpy(sess.run(None, {"image": x.numpy()})[0])


def main():
    (xtr, _), _, (xte, yte) = l8.load_tensors()
    calib = l8.calibration_set(xtr, 500)
    fp = {n: l8.load_fp32(n) for n in ["baseline", "pruned", "distilled"]}
    variants = [
        ("baseline", "fp32", fp["baseline"]),
        ("pruned", "fp32", fp["pruned"]),
        ("distilled", "fp32", fp["distilled"]),
        ("dynamic quant", "int8 Linear", l8.dynamic_quant(fp["baseline"])),
        ("static quant", "int8", l8.static_quant(fp["baseline"], calib)),
        ("pruned + quant", "int8", l8.static_quant(fp["pruned"], calib)),
        ("distilled + quant", "int8", l8.static_quant(fp["distilled"], calib)),
    ]
    rows = []
    for name, prec, m in variants:
        params = sum(p.numel() for p in fp[{"pruned": "pruned", "pruned + quant": "pruned",
                                            "distilled": "distilled", "distilled + quant": "distilled"}
                                           .get(name, "baseline")].parameters())
        rows.append({"variant": name, "precision": prec, "params": params,
                     "test_acc": l8.accuracy(m, xte, yte), "size_bytes": l8.size_bytes(m),
                     **l8.latency(m, xte), "runtime": "PyTorch " + torch.__version__})
        print(f"{name:<18} acc {rows[-1]['test_acc']:.4f}  size {rows[-1]['size_bytes'] / 2**20:.3f} MB  "
              f"b1 {rows[-1]['latency_b1_ms']:.3f} ms  b256 {rows[-1]['latency_b256_ms']:.2f} ms", flush=True)

    # extra: ONNX Runtime int8 of the distilled student (requires onnx_export.py first)
    onnx_fp32 = MODELS / "distilled.onnx"
    if onnx_fp32.exists():
        try:
            q_path = MODELS / "distilled_int8.onnx"
            run = ort_int8(onnx_fp32, calib, q_path)
            rows.append({"variant": "distilled + quant (ONNX Runtime, extra)", "precision": "int8 (QDQ)",
                         "params": sum(p.numel() for p in fp["distilled"].parameters()),
                         "test_acc": l8.accuracy(run, xte, yte), "size_bytes": q_path.stat().st_size,
                         **l8.latency(run, xte), "runtime": "ONNX Runtime " + ort.__version__})
        except Exception as e:  # noqa: BLE001
            print(f"ONNX Runtime int8 skipped: {e}")

    df = pd.DataFrame(rows)
    base = df.iloc[0]
    df["size_MB"] = df.size_bytes / 2 ** 20
    df["compression_vs_baseline"] = base.size_bytes / df.size_bytes
    df["speedup_b1"] = base.latency_b1_ms / df.latency_b1_ms
    df["speedup_b256"] = base.latency_b256_ms / df.latency_b256_ms
    df["acc_change_pp"] = 100 * (df.test_acc - base.test_acc)
    df["backend"] = torch.backends.quantized.engine
    df["threads"] = torch.get_num_threads()
    df.to_csv(RESULTS / "variants.csv", index=False, float_format="%.5g")
    print("\n" + df.drop(columns=["size_bytes"]).round(4).to_string(index=False))

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    colors = plt.cm.tab10(np.arange(len(df)))
    for ax, col, xlabel in [(axes[0], "latency_b1_ms", "latency, batch 1 (ms)"),
                            (axes[1], "latency_b256_ms", "latency, batch 256 (ms)"),
                            (axes[2], "size_MB", "size of the saved model (MB, log scale)")]:
        for (_, r), c in zip(df.iterrows(), colors):
            marker = "s" if "int8" in r.precision else "o"
            ax.scatter(r[col], r.test_acc, s=70, color=c, marker=marker, edgecolors="k", linewidths=0.5,
                       label=r.variant)
            ax.annotate(r.variant.replace(" (ONNX Runtime, extra)", " (ORT)"), (r[col], r.test_acc),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
    axes[2].set_xscale("log")
    axes[0].set_title("Accuracy vs latency (batch 1)")
    axes[1].set_title("Accuracy vs latency (batch 256)")
    axes[2].set_title("Accuracy vs size  (■ int8, ● fp32)")
    fig.tight_layout()
    fig.savefig(RESULTS / "variants.png", dpi=130)


if __name__ == "__main__":
    main()
