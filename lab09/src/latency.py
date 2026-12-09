"""Step 2: single-sample latency - p50 / p95 / p99, histogram and cold-start effects.

Launches the 5 independent runs per runtime of protocol rule 2 (fresh processes, order
alternating PyTorch / ONNX Runtime; the ORT runs are analysed in step 7), then summarises
the PyTorch runs.

Outputs: results/latency_runs.csv, results/latency_summary.csv, results/latency_histogram.png,
         results/cold_start.png
"""
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import b9
from b9 import RAW, RESULTS

RUNS = 5


def main():
    for k in range(RUNS):
        for rt in (["pytorch", "onnxruntime"] if k % 2 == 0 else ["onnxruntime", "pytorch"]):
            subprocess.run([sys.executable, "latency_run.py", rt, str(k)], check=True, cwd=b9.LAB / "src")

    runs = [json.loads((RAW / f"latency_{rt}_{k}.json").read_text()) for rt in ("pytorch", "onnxruntime")
            for k in range(RUNS)]
    df = pd.DataFrame([{k: r[k] for k in ["runtime", "run", "process_start_to_ready_ms", "first_call_ms",
                                         "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "min_ms", "max_ms"]}
                       | {"warmup_mean_ms": float(np.mean(r["warmup_ms"])),
                          "first_call_over_p50": r["first_call_ms"] / r["p50_ms"]} for r in runs])
    df.to_csv(RESULTS / "latency_runs.csv", index=False, float_format="%.5g")

    summ = []
    for rt in ("pytorch", "onnxruntime"):
        pooled = np.concatenate([r["timed_ms"] for r in runs if r["runtime"] == rt])
        d = df[df.runtime == rt]
        summ.append({"runtime": rt, "samples": len(pooled), **{f"pooled_{k}": v for k, v in b9.pct(pooled).items()},
                     "median_of_run_p50_ms": d.p50_ms.median(), "range_of_run_p50_ms": d.p50_ms.max() - d.p50_ms.min(),
                     "range_of_run_p99_ms": f"{d.p99_ms.min():.4f}-{d.p99_ms.max():.4f}",
                     "median_first_call_ms": d.first_call_ms.median(),
                     "median_process_start_to_ready_ms": d.process_start_to_ready_ms.median()})
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "latency_summary.csv", index=False, float_format="%.5g")
    print(df.round(4).to_string(index=False))
    print(summ.round(4).T.to_string())

    # histogram of all 500 PyTorch samples
    pt = np.concatenate([r["timed_ms"] for r in runs if r["runtime"] == "pytorch"])
    p = b9.pct(pt)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pt * 1000, bins=60, color="tab:blue", alpha=0.8)
    for key, c in [("p50_ms", "k"), ("p95_ms", "tab:orange"), ("p99_ms", "tab:red")]:
        ax.axvline(p[key] * 1000, color=c, ls="--", label=f"{key[:3]} = {p[key] * 1000:.1f} µs")
    ax.set_xlabel("latency per single image (µs)")
    ax.set_ylabel("count")
    ax.set_title(f"PyTorch single-sample latency, {len(pt)} calls (5 runs × 100, after 10 warm-up)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_histogram.png", dpi=130)

    # cold start: first call + warm-up sequence + steady state, per run
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, rt in zip(axes, ["pytorch", "onnxruntime"]):
        for r in [r for r in runs if r["runtime"] == rt]:
            seq = [r["first_call_ms"]] + r["warmup_ms"] + r["timed_ms"][:20]
            ax.plot(range(len(seq)), np.array(seq) * 1000, marker=".", lw=0.8, label=f"run {r['run']}")
        ax.axvspan(0.5, 10.5, color="gray", alpha=0.15, label="warm-up (excluded)")
        ax.set_yscale("log")
        ax.set_xlabel("call number (0 = first call after loading)")
        ax.set_ylabel("latency (µs, log scale)")
        ax.set_title(f"{'PyTorch' if rt == 'pytorch' else 'ONNX Runtime'}: cold start and warm-up")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "cold_start.png", dpi=130)


if __name__ == "__main__":
    main()
