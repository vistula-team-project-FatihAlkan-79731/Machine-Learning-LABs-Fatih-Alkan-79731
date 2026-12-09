"""Step 3: throughput against batch size [1, 2, 4, 8, 16, 32, 64, 128] (warm-up 10, 100 runs each).

"Stops improving" = the smallest batch size b after which every further doubling raises the
throughput by less than 10 % (a single flat step followed by more gains does not count).

Outputs: results/throughput.csv, results/throughput.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

import b9
from b9 import RESULTS

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]


def main():
    b9.set_seeds()
    _, _, (xte, _) = b9.load_tensors()
    model = b9.load_cnn()
    rows = []
    for b in BATCHES:
        x = xte[:b].contiguous()
        _, t = b9.time_calls(model, x)
        p = b9.pct(t)
        rows.append({"batch": b, **p, "throughput_img_s": b / (p["p50_ms"] / 1e3),
                     "latency_per_image_ms": p["p50_ms"] / b,
                     "achieved_gflops": b * b9.FLOPS_PER_IMAGE / (p["p50_ms"] / 1e3) / 1e9})
        print(f"batch {b:>3}: p50 {p['p50_ms']:.4f} ms, {rows[-1]['throughput_img_s']:,.0f} img/s", flush=True)
    df = pd.DataFrame(rows)
    df["gain_vs_previous"] = df.throughput_img_s / df.throughput_img_s.shift(1)
    plateau = None   # first batch whose doubling, and every later doubling, gains < 10 %
    for i in range(1, len(df)):
        if (df.gain_vs_previous.iloc[i:] < 1.10).all():
            plateau = int(df.batch.iloc[i])
            break
    df["stops_improving_after_batch"] = plateau // 2 if plateau else None
    df["threads"] = torch.get_num_threads()
    df.to_csv(RESULTS / "throughput.csv", index=False, float_format="%.5g")
    print(df.round(3).to_string(index=False))
    print(f"throughput stops improving (< 10 % per doubling) after batch {plateau // 2 if plateau else None}")

    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot(df.batch, df.throughput_img_s, "o-", color="tab:blue", label="throughput (images/s)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(BATCHES, [str(b) for b in BATCHES])
    ax1.set_xlabel("batch size")
    ax1.set_ylabel("throughput (images / s)", color="tab:blue")
    if plateau:
        ax1.axvline(plateau / 2, color="gray", ls=":", label=f"doubling beyond batch {int(plateau) // 2} gains < 10 %")
    ax2 = ax1.twinx()
    ax2.plot(df.batch, df.p50_ms, "s--", color="tab:red", label="p50 latency per batch (ms)")
    ax2.set_ylabel("p50 latency of one batch (ms)", color="tab:red")
    ax2.set_yscale("log")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.set_title(f"Throughput vs batch size (PyTorch, {torch.get_num_threads()} threads)")
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput.png", dpi=130)


if __name__ == "__main__":
    main()
