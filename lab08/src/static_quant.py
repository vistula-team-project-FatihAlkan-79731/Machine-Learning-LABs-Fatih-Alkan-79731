"""Step 3: post-training static quantization of the baseline, calibrated on 500 random
training images, plus an experiment on *why* the calibration set must look like real data.

Static quantization fixes the activation scales ahead of time from the ranges that observers
(HistogramObserver for activations, per-channel MinMax for weights in the default fbgemm
qconfig) see during calibration. The same procedure is repeated with calibration sets that
do not represent the deployment data:
  * 500 random training images                (the correct choice)
  * 500 training images of one class (Trouser) (real images, but a narrow distribution)
  * 500 images of Gaussian noise N(0, 1)      (right shape, wrong statistics)
  * 500 all-black images                      (activations almost constant)
  * 10 random training images                 (representative but very small)
  * 500 training images at 30 % brightness     (domain shift, e.g. calibrating on night footage)
  * 500 training images without normalisation  (pipeline bug: pixels in [0, 1] instead of
                                                the normalised range used at inference)

Outputs: results/static_quant.csv, results/calibration_study.csv,
         results/calibration_ranges.csv, results/static_quant_graph.txt
"""
import pandas as pd
import torch

import l8
from l8 import RESULTS


def main():
    (xtr, ytr), _, (xte, yte) = l8.load_tensors()
    base = l8.load_fp32("baseline")
    calib = l8.calibration_set(xtr, 500)
    sq = l8.static_quant(base, calib)
    engine = torch.backends.quantized.engine
    (RESULTS / "static_quant_graph.txt").write_text(f"backend: {engine}\n\n{sq.code}\n\n{sq}\n", encoding="utf-8")

    rows = []
    for name, m in [("baseline fp32", base), ("static quant (int8, 500 random train images)", sq)]:
        rows.append({"model": name, "backend": engine if m is sq else "-",
                     "test_acc": l8.accuracy(m, xte, yte), "size_bytes": l8.size_bytes(m),
                     **l8.latency(m, xte), "threads": torch.get_num_threads()})
    df = pd.DataFrame(rows)
    df["size_MB"] = df.size_bytes / 2 ** 20
    df["speedup_b1"] = df.latency_b1_ms.iloc[0] / df.latency_b1_ms
    df["speedup_b256"] = df.latency_b256_ms.iloc[0] / df.latency_b256_ms
    df.to_csv(RESULTS / "static_quant.csv", index=False, float_format="%.5g")
    print(df.to_string(index=False))

    # ------------------------------------------------------------ calibration study
    g = torch.Generator().manual_seed(l8.SEED)
    one_class = xtr[ytr == 1][:500]                      # class 1 = Trouser
    black = torch.full_like(calib, float((0 - l8.l7.MEAN) / l8.l7.STD))   # pixel value 0 after normalisation
    sets = {
        "500 random training images": calib,
        "500 images of one class (Trouser)": one_class,
        "500 Gaussian-noise images": torch.randn(calib.shape, generator=g),
        "500 all-black images": black,
        "10 random training images": l8.calibration_set(xtr, 10),
        "500 training images at 30 % brightness": ((calib * l8.l7.STD + l8.l7.MEAN) * 0.3 - l8.l7.MEAN) / l8.l7.STD,
        "500 training images, not normalised": calib * l8.l7.STD + l8.l7.MEAN,
    }
    study, ranges = [], []
    for name, cx in sets.items():
        q = l8.static_quant(base, cx, batch=100)
        study.append({"calibration_set": name, "n_images": len(cx), "input_min": float(cx.min()),
                      "input_max": float(cx.max()), "test_acc": l8.accuracy(q, xte, yte)})
        # activation scales chosen for every quantized tensor in the graph
        for bname, buf in q.named_buffers():
            if "scale" in bname and buf.numel() == 1:
                ranges.append({"calibration_set": name, "tensor": bname, "scale": float(buf),
                               "representable_range": 255 * float(buf)})
        print(f"{name:<38} test acc {study[-1]['test_acc']:.4f}", flush=True)
    st = pd.DataFrame(study)
    st["drop_vs_fp32_pp"] = 100 * (rows[0]["test_acc"] - st.test_acc)
    st.to_csv(RESULTS / "calibration_study.csv", index=False, float_format="%.4f")
    pd.DataFrame(ranges).to_csv(RESULTS / "calibration_ranges.csv", index=False, float_format="%.6g")
    print(st.to_string(index=False))


if __name__ == "__main__":
    main()
