"""Step 4: export to ONNX with torch.onnx.export, verify the outputs, run in ONNX Runtime.

For the baseline, the pruned and the distilled fp32 model:
  1. torch.onnx.export (opset 17, dynamic batch dimension, constant folding);
  2. onnx.checker.check_model;
  3. compare the logits of PyTorch and ONNX Runtime on the 10,000 test images:
     max |difference| must be < 1e-4; the predicted classes must agree;
  4. latency in ONNX Runtime vs PyTorch eager, batch 1 and 256, same number of threads.

Outputs: models/*.onnx (not committed), results/onnx_validation.csv
"""
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

import l8
from l8 import MODELS, RESULTS

TOL = 1e-4


def export(model, path, example):
    torch.onnx.export(model, example, str(path), opset_version=17, do_constant_folding=True,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))


def ort_session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def main():
    _, _, (xte, yte) = l8.load_tensors()
    threads = torch.get_num_threads()
    rows = []
    for name in ["baseline", "pruned", "distilled"]:
        model = l8.load_fp32(name)
        path = MODELS / f"{name}.onnx"
        export(model, path, xte[:1])
        sess = ort_session(path, threads)

        def run_ort(x, s=sess):
            return torch.from_numpy(s.run(None, {"image": x.numpy()})[0])

        with torch.no_grad():
            ref = torch.cat([model(xte[i:i + 1000]) for i in range(0, len(xte), 1000)])
        out = torch.cat([run_ort(xte[i:i + 1000]) for i in range(0, len(xte), 1000)])
        diff = (ref - out).abs()
        lat_pt = l8.latency(model, xte)
        lat_ort = l8.latency(run_ort, xte)
        rows.append({
            "model": name, "onnx_file_bytes": path.stat().st_size, "opset": 17,
            "max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(),
            "within_1e-4": bool(diff.max().item() < TOL),
            "same_prediction_rate": (ref.argmax(1) == out.argmax(1)).float().mean().item(),
            "test_acc_pytorch": (ref.argmax(1) == yte).float().mean().item(),
            "test_acc_onnxruntime": (out.argmax(1) == yte).float().mean().item(),
            "pytorch_b1_ms": lat_pt["latency_b1_ms"], "onnxruntime_b1_ms": lat_ort["latency_b1_ms"],
            "pytorch_b256_ms": lat_pt["latency_b256_ms"], "onnxruntime_b256_ms": lat_ort["latency_b256_ms"],
            "threads": threads, "onnxruntime_version": ort.__version__,
        })
        r = rows[-1]
        print(f"{name:<10} max|diff| {r['max_abs_diff']:.2e}  pass={r['within_1e-4']}  "
              f"b1 {r['pytorch_b1_ms']:.3f} -> {r['onnxruntime_b1_ms']:.3f} ms  "
              f"b256 {r['pytorch_b256_ms']:.2f} -> {r['onnxruntime_b256_ms']:.2f} ms", flush=True)
    df = pd.DataFrame(rows)
    df["ort_speedup_b1"] = df.pytorch_b1_ms / df.onnxruntime_b1_ms
    df["ort_speedup_b256"] = df.pytorch_b256_ms / df.onnxruntime_b256_ms
    df.to_csv(RESULTS / "onnx_validation.csv", index=False, float_format="%.6g")
    assert df["within_1e-4"].all(), "ONNX outputs differ by more than 1e-4"
    np.set_printoptions(precision=3)


if __name__ == "__main__":
    main()
