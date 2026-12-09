"""Step 4: vary the CPU thread count [1, 2, 4, 8, max] and compare the speed-up with the
ideal linear speed-up. Measured at batch 1 (the protocol workload) and batch 128.

Each thread count runs in a fresh process (torch's thread pool is sized once per process),
warm-up 10, 100 timed runs. Values above the number of logical CPUs are oversubscription.

Outputs: results/threads.csv, results/threads.png
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import b9
from b9 import RAW, RESULTS

CODE = """
import json, sys, torch
import b9
t = int(sys.argv[1]); torch.set_num_threads(t); b9.set_seeds()
_, _, (xte, _) = b9.load_tensors(); m = b9.load_cnn(); out = {}
for b in (1, 128):
    _, s = b9.time_calls(m, xte[:b].contiguous()); out[b] = b9.pct(s)
print(json.dumps({"threads": torch.get_num_threads(), "res": out}))
"""


def main():
    mx = os.cpu_count()
    counts = sorted(set([1, 2, 4, 8, mx]))
    rows = []
    for t in counts:
        r = subprocess.run([sys.executable, "-c", CODE, str(t)], capture_output=True, text=True, check=True,
                           cwd=b9.LAB / "src")
        d = json.loads(r.stdout.strip().splitlines()[-1])
        (RAW / f"threads_{t}.json").write_text(json.dumps(d), encoding="utf-8")
        for b, p in d["res"].items():
            rows.append({"threads": t, "batch": int(b), "oversubscribed": t > mx, **p})
        print(f"threads {t}: b1 {d['res']['1']['p50_ms']:.4f} ms, b128 {d['res']['128']['p50_ms']:.3f} ms", flush=True)
    df = pd.DataFrame(rows)
    base = df[df.threads == 1].set_index("batch").p50_ms
    df["speedup"] = df.batch.map(base) / df.p50_ms
    df["ideal_speedup"] = df.threads.clip(upper=None)
    df["parallel_efficiency"] = df.speedup / df.threads
    df["logical_cpus"] = mx
    df.to_csv(RESULTS / "threads.csv", index=False, float_format="%.5g")
    print(df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for b, m in [(1, "o-"), (128, "s-")]:
        d = df[df.batch == b]
        ax.plot(d.threads, d.speedup, m, label=f"measured, batch {b}")
    ax.plot(counts, counts, "k--", lw=1, label="ideal (linear)")
    ax.axvline(mx, color="tab:red", ls=":", label=f"{mx} logical CPUs")
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [str(c) for c in counts])
    ax.set_xlabel("PyTorch intra-op threads")
    ax.set_ylabel("speed-up vs 1 thread")
    ax.set_title("Thread scaling of CNN inference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "threads.png", dpi=130)


if __name__ == "__main__":
    main()
