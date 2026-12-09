"""Step 5: roofline-style experiment.

* Matmul n x n @ n x n (float32), n in [128, 256, 512, 1024, 2048]:
      achieved FLOP/s = 2 n^3 / median time,  arithmetic intensity = 2 n^3 / (3 * 4 n^2) = n / 6 FLOP/B
* Element-wise add c = a + b of N float32, N = 2^10 ... 2^26 (into a pre-allocated c):
      achieved bandwidth = 3 * 4 * N / median time,  arithmetic intensity = 1 / 12 FLOP/B
* The CNN itself (batch 1 and 128, from step 3) as a third point.
Warm-up 10, 100 runs (20 runs for n = 2048 and N >= 2^24), default thread count.

Published peak of the CPU of this machine (5th Gen Xeon Scalable "Emerald Rapids",
2 vCPUs @ 2.1 GHz base, AVX-512 with two FMA units per core):
      FP32 peak = cores x clock x 2 FMA units x 16 lanes x 2 FLOP = 2 x 2.1e9 x 64 = 268.8 GFLOP/s
      (up to 3.9 GHz turbo -> 499.2 GFLOP/s)
      memory    = 8 channels DDR5-5600 x 44.8 GB/s = 358.4 GB/s per socket (shared by all cores
                  of the host; a 2-vCPU slice cannot draw all of it)
Change PEAK for another machine.

Outputs: results/roofline_matmul.csv, results/roofline_add.csv, results/roofline.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import b9
from b9 import RESULTS

CORES = os.cpu_count()
PEAK = {
    "cpu": "Intel Xeon 5th Gen Scalable (Emerald Rapids), KVM guest",
    "cores": CORES,
    "base_ghz": 2.1,
    "turbo_ghz": 3.9,
    "fp32_flops_per_cycle_per_core": 64,       # 2 AVX-512 FMA units x 16 fp32 lanes x 2 FLOP
    "memory_gbs_socket": 8 * 44.8,             # 8 x DDR5-5600
}
PEAK["fp32_gflops_base"] = PEAK["cores"] * PEAK["base_ghz"] * PEAK["fp32_flops_per_cycle_per_core"]
PEAK["fp32_gflops_turbo"] = PEAK["cores"] * PEAK["turbo_ghz"] * PEAK["fp32_flops_per_cycle_per_core"]
PEAK["ridge_point_flop_per_byte"] = PEAK["fp32_gflops_base"] / PEAK["memory_gbs_socket"]


def cnn_bytes():
    """Compulsory memory traffic of one CNN forward pass (bytes): weights + every tensor
    written once and read once (input, conv/relu/pool outputs, logits)."""
    acts = [1 * 28 * 28, 16 * 28 * 28, 16 * 28 * 28, 16 * 14 * 14, 32 * 14 * 14, 32 * 14 * 14, 32 * 7 * 7, 10]
    return 4 * (20_490 + 2 * sum(acts))


def main():
    b9.set_seeds()
    mm = []
    for n in [128, 256, 512, 1024, 2048]:
        a, b = torch.randn(n, n), torch.randn(n, n)
        c = torch.empty(n, n)
        _, t = b9.time_calls(lambda _: torch.mm(a, b, out=c), None, reps=20 if n >= 2048 else 100)
        med = np.median(t) / 1e3
        gflops = 2 * n ** 3 / med / 1e9
        mm.append({"n": n, "p50_ms": med * 1e3, "achieved_gflops": gflops, "arith_intensity_flop_per_byte": n / 6,
                   "fraction_of_peak_base": gflops / PEAK["fp32_gflops_base"],
                   "fraction_of_peak_turbo": gflops / PEAK["fp32_gflops_turbo"]})
        print(f"matmul n={n}: {med * 1e3:.3f} ms, {gflops:.1f} GFLOP/s", flush=True)
    mm = pd.DataFrame(mm)

    ad = []
    for e in range(10, 27, 2):
        N = 2 ** e
        a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
        _, t = b9.time_calls(lambda _: torch.add(a, b, out=c), None, reps=20 if N >= 2 ** 24 else 100)
        med = np.median(t) / 1e3
        gbs = 3 * 4 * N / med / 1e9
        ad.append({"N": N, "log2_N": e, "working_set_MB": 12 * N / 2 ** 20, "p50_ms": med * 1e3,
                   "achieved_gbs": gbs, "achieved_gflops": N / med / 1e9, "arith_intensity_flop_per_byte": 1 / 12,
                   "fraction_of_socket_bandwidth": gbs / PEAK["memory_gbs_socket"]})
        print(f"add N=2^{e} ({12 * N / 2**20:.2f} MB): {med * 1e3:.4f} ms, {gbs:.1f} GB/s", flush=True)
        del a, b, c
    ad = pd.DataFrame(ad)

    classify = lambda ai: "compute-bound" if ai > PEAK["ridge_point_flop_per_byte"] else "memory-bound"  # noqa: E731
    mm["roofline_class"] = mm.arith_intensity_flop_per_byte.map(classify)
    ad["roofline_class"] = ad.arith_intensity_flop_per_byte.map(classify)
    mm.to_csv(RESULTS / "roofline_matmul.csv", index=False, float_format="%.5g")
    ad.to_csv(RESULTS / "roofline_add.csv", index=False, float_format="%.5g")
    b9.save_json(PEAK | {"measured_best_matmul_gflops": float(mm.achieved_gflops.max()),
                         "measured_dram_add_gbs": float(ad[ad.working_set_MB > 256].achieved_gbs.median()),
                         "measured_best_add_gbs": float(ad.achieved_gbs.max())}, RESULTS / "roofline_peak.json")
    print(mm.round(3).to_string(index=False))
    print(ad.round(3).to_string(index=False))

    # CNN points (from the throughput sweep of step 3)
    thr = pd.read_csv(RESULTS / "throughput.csv")
    cnn_ai = b9.FLOPS_PER_IMAGE / cnn_bytes()

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ai = np.logspace(-2, 3, 300)
    dram_meas = float(ad[ad.working_set_MB > 256].achieved_gbs.median())
    ax.plot(ai, np.minimum(PEAK["fp32_gflops_base"], ai * PEAK["memory_gbs_socket"]), "k-", lw=1.5,
            label=f"published roof: {PEAK['fp32_gflops_base']:.0f} GFLOP/s (base), {PEAK['memory_gbs_socket']:.0f} GB/s (socket)")
    ax.plot(ai, np.minimum(PEAK["fp32_gflops_turbo"], ai * PEAK["memory_gbs_socket"]), "k:", lw=1,
            label=f"turbo compute roof {PEAK['fp32_gflops_turbo']:.0f} GFLOP/s")
    ax.plot(ai, np.minimum(PEAK["fp32_gflops_base"], ai * dram_meas), "--", color="tab:gray", lw=1,
            label=f"measured DRAM bandwidth of this VM ≈ {dram_meas:.0f} GB/s")
    ax.scatter(mm.arith_intensity_flop_per_byte, mm.achieved_gflops, s=60, color="tab:blue", zorder=3,
               label="matmul n×n (measured)")
    for r in mm.itertuples():
        ax.annotate(f"n={r.n}", (r.arith_intensity_flop_per_byte, r.achieved_gflops), xytext=(5, -10),
                    textcoords="offset points", fontsize=7)
    sel = ad[ad.log2_N.isin([14, 20, 26])]
    ax.scatter(sel.arith_intensity_flop_per_byte, sel.achieved_gflops, s=60, color="tab:orange", zorder=3,
               label="element-wise add (measured)")
    for r in sel.itertuples():
        ax.annotate(f"N=2^{r.log2_N} ({r.working_set_MB:.1f} MB)", (r.arith_intensity_flop_per_byte, r.achieved_gflops),
                    xytext=(6, -3), textcoords="offset points", fontsize=7)
    for b, m in [(1, "^"), (128, "v")]:
        g = float(thr[thr.batch == b].achieved_gflops.iloc[0])
        ax.scatter(cnn_ai, g, s=70, marker=m, color="tab:green", zorder=3, label=f"CNN inference, batch {b}")
    ax.axvline(PEAK["ridge_point_flop_per_byte"], color="tab:red", ls=":", lw=1)
    ax.text(PEAK["ridge_point_flop_per_byte"] * 1.1, 0.02, f"ridge ≈ {PEAK['ridge_point_flop_per_byte']:.2f} FLOP/B",
            color="tab:red", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1000)
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title(f"Roofline, {CORES} vCPUs, float32")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=130)


if __name__ == "__main__":
    main()
