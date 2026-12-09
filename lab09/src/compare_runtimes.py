"""Step 7: PyTorch vs ONNX Runtime under the same protocol (rule 9).

Uses the 5 + 5 independent runs written by latency.py (fresh processes, alternating order,
warm-up 10, 100 timed calls each, same image, same threads).

Decision rule (from protocol.md, fixed before measuring): the runtimes are called different
only if
  (a) |difference of the medians of the per-run p50| > run-to-run range of BOTH runtimes, and
  (b) a two-sided Mann-Whitney U test on the per-run p50 values gives p < 0.05.
A 95 % bootstrap confidence interval of the ratio of medians (resampling the 100 calls inside
each run, then the runs) is also reported.

Outputs: results/runtime_comparison.csv, results/runtime_comparison.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import b9
from b9 import RAW, RESULTS

RUNS = 5


def load(rt):
    return [json.loads((RAW / f"latency_{rt}_{k}.json").read_text()) for k in range(RUNS)]


def boot_ratio(a_runs, b_runs, n=5000, seed=b9.SEED):
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        ra = [np.median(rng.choice(r, len(r))) for r in (a_runs[j] for j in rng.integers(0, len(a_runs), len(a_runs)))]
        rb = [np.median(rng.choice(r, len(r))) for r in (b_runs[j] for j in rng.integers(0, len(b_runs), len(b_runs)))]
        out[i] = np.median(ra) / np.median(rb)
    return np.percentile(out, [2.5, 97.5])


def main():
    pt, ox = load("pytorch"), load("onnxruntime")
    pt_p50 = np.array([r["p50_ms"] for r in pt])
    ox_p50 = np.array([r["p50_ms"] for r in ox])
    med_pt, med_ox = np.median(pt_p50), np.median(ox_p50)
    range_pt, range_ox = np.ptp(pt_p50), np.ptp(ox_p50)
    diff = med_pt - med_ox
    u = mannwhitneyu(pt_p50, ox_p50, alternative="two-sided")
    lo, hi = boot_ratio([np.array(r["timed_ms"]) for r in pt], [np.array(r["timed_ms"]) for r in ox])
    crit_a = abs(diff) > max(range_pt, range_ox)
    crit_b = u.pvalue < 0.05
    rows = [{"runtime": "PyTorch (eager, inference_mode)", "runs": RUNS, "median_of_run_p50_ms": med_pt,
             "run_p50_min_ms": pt_p50.min(), "run_p50_max_ms": pt_p50.max(), "run_to_run_range_ms": range_pt,
             "median_of_run_p99_ms": float(np.median([r["p99_ms"] for r in pt]))},
            {"runtime": "ONNX Runtime (CPU EP, ORT_ENABLE_ALL)", "runs": RUNS, "median_of_run_p50_ms": med_ox,
             "run_p50_min_ms": ox_p50.min(), "run_p50_max_ms": ox_p50.max(), "run_to_run_range_ms": range_ox,
             "median_of_run_p99_ms": float(np.median([r["p99_ms"] for r in ox]))}]
    df = pd.DataFrame(rows)
    df["difference_pt_minus_ort_ms"] = diff
    df["ratio_pt_over_ort"] = med_pt / med_ox
    df["ratio_95ci_low"], df["ratio_95ci_high"] = lo, hi
    df["mann_whitney_U"], df["mann_whitney_p"] = u.statistic, u.pvalue
    df["exceeds_run_to_run_variation"] = crit_a
    df["significant_p_lt_0.05"] = crit_b
    df["verdict"] = ("different" if (crit_a and crit_b) else "not distinguishable under the protocol")
    df.to_csv(RESULTS / "runtime_comparison.csv", index=False, float_format="%.6g")
    print(df.T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for k, (a, b) in enumerate(zip(pt, ox)):
        ax.scatter([k - 0.1] * len(a["timed_ms"]), np.array(a["timed_ms"]) * 1000, s=4, alpha=0.3, color="tab:blue")
        ax.scatter([k + 0.1] * len(b["timed_ms"]), np.array(b["timed_ms"]) * 1000, s=4, alpha=0.3, color="tab:orange")
    ax.plot(range(RUNS), pt_p50 * 1000, "o-", color="tab:blue", label="PyTorch, run p50")
    ax.plot(range(RUNS), ox_p50 * 1000, "s-", color="tab:orange", label="ONNX Runtime, run p50")
    ax.set_yscale("log")
    ax.set_xticks(range(RUNS))
    ax.set_xlabel("independent run (fresh process)")
    ax.set_ylabel("single-sample latency (µs, log)")
    ax.set_title("All 2 × 500 timed calls and the per-run medians")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    allpt = np.concatenate([r["timed_ms"] for r in pt]) * 1000
    allox = np.concatenate([r["timed_ms"] for r in ox]) * 1000
    bins = np.logspace(np.log10(min(allpt.min(), allox.min())), np.log10(max(allpt.max(), allox.max())), 70)
    ax.hist(allpt, bins=bins, alpha=0.6, label=f"PyTorch, p50 {np.median(allpt):.1f} µs")
    ax.hist(allox, bins=bins, alpha=0.6, label=f"ONNX Runtime, p50 {np.median(allox):.1f} µs")
    ax.set_xscale("log")
    ax.set_xlabel("latency (µs, log)")
    ax.set_title(f"ratio PyTorch / ORT = {med_pt / med_ox:.2f} (95 % CI {lo:.2f}-{hi:.2f}), "
                 f"Mann-Whitney p = {u.pvalue:.3f}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "runtime_comparison.png", dpi=130)


if __name__ == "__main__":
    main()
