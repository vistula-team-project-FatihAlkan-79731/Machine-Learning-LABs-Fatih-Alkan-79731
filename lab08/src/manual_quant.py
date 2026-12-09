"""Step 1: quantize weight tensors by hand at 8, 4 and 2 bits, per tensor and per channel.

Symmetric quantization, zero-point 0:
    q_max = 2^(b-1) - 1            (127 for 8 bit, 7 for 4 bit, 1 for 2 bit)
    scale = max|W| / q_max         (over the whole tensor, or per output channel)
    q     = clamp(round(W / scale), -q_max, q_max)     -> stored as int8
    W_hat = q * scale              (dequantized / reconstructed weights)
Errors: MSE, max |W - W_hat|, SQNR = 10 log10( sum W^2 / sum (W - W_hat)^2 ) in dB,
and the share of weights that become exactly 0.

Two tensors of the trained baseline are analysed in detail: conv2.weight (64 x 32 x 3 x 3)
and fc1.weight (144 x 6272, 90 % of all parameters). To see what the error means for the
model, every Conv2d/Linear weight of the network is then replaced by its reconstruction
(activations stay float32) and the test accuracy is measured.

Outputs: results/manual_quant.csv, results/manual_quant_accuracy.csv,
         results/manual_quant.png, results/manual_quant_example.txt
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

import l8
from l8 import RESULTS

BITS = [8, 4, 2]


def quantize(w, bits, per_channel):
    """Return (int8 codes, scale, reconstruction) of a weight tensor."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel:  # one scale per output channel (dim 0)
        amax = w.abs().flatten(1).max(dim=1).values.clamp_min(1e-12)
        scale = (amax / qmax).view(-1, *([1] * (w.dim() - 1)))
    else:
        scale = (w.abs().max().clamp_min(1e-12) / qmax)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale, q.float() * scale


def errors(w, w_hat):
    err = w - w_hat
    return {"mse": err.pow(2).mean().item(), "max_abs_err": err.abs().max().item(),
            "sqnr_db": 10 * np.log10(w.pow(2).sum().item() / max(err.pow(2).sum().item(), 1e-30))}


def main():
    _, _, (xte, yte) = l8.load_tensors()
    base = l8.load_fp32("baseline")
    tensors = {"conv2.weight": base.conv2.weight.detach(), "fc1.weight": base.fc1.weight.detach()}

    rows = []
    for name, w in tensors.items():
        for bits in BITS:
            for pc in (False, True):
                q, scale, w_hat = quantize(w, bits, pc)
                rows.append({"tensor": name, "shape": "x".join(map(str, w.shape)), "bits": bits,
                             "granularity": "per-channel" if pc else "per-tensor",
                             "levels_used": int(q.unique().numel()),
                             "zero_fraction": float((q == 0).float().mean()),
                             "scale_min": float(scale.min()), "scale_max": float(scale.max()),
                             **errors(w, w_hat)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "manual_quant.csv", index=False, float_format="%.6g")
    print(df.round(6).to_string(index=False))

    # worked example: the first 6 weights of conv2, 8 bit per tensor
    w = tensors["conv2.weight"]
    q, scale, w_hat = quantize(w, 8, False)
    lines = [f"conv2.weight: max|W| = {w.abs().max():.6f}, scale = max|W|/127 = {float(scale):.8f}, zero-point 0",
             f"{'W':>12} {'W/scale':>10} {'q (int8)':>9} {'q*scale':>12} {'error':>12}"]
    for v, qq, r in zip(w.flatten()[:6], q.flatten()[:6], w_hat.flatten()[:6]):
        lines.append(f"{v.item():12.6f} {v.item() / float(scale):10.3f} {qq.item():9d} {r.item():12.6f} "
                     f"{(v - r).item():12.2e}")
    (RESULTS / "manual_quant_example.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # effect on accuracy: fake-quantize every Conv2d/Linear weight of the model
    acc_rows = [{"bits": 32, "granularity": "fp32 (reference)", "test_acc": l8.evaluate(base, xte, yte)}]
    for bits in BITS:
        for pc in (False, True):
            m = copy.deepcopy(base)
            with torch.no_grad():
                for mod in m.modules():
                    if isinstance(mod, (nn.Conv2d, nn.Linear)):
                        mod.weight.copy_(quantize(mod.weight, bits, pc)[2])
            acc_rows.append({"bits": bits, "granularity": "per-channel" if pc else "per-tensor",
                             "test_acc": l8.evaluate(m, xte, yte)})
    acc = pd.DataFrame(acc_rows)
    acc.to_csv(RESULTS / "manual_quant_accuracy.csv", index=False, float_format="%.4f")
    print(acc.to_string(index=False))

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    for name, mark in [("conv2.weight", "o"), ("fc1.weight", "s")]:
        for g, ls in [("per-tensor", "-"), ("per-channel", "--")]:
            d = df[(df.tensor == name) & (df.granularity == g)]
            ax.plot(d.bits, d.mse, marker=mark, ls=ls, label=f"{name}, {g}")
    ax.set_yscale("log")
    ax.set_xticks(BITS)
    ax.invert_xaxis()
    ax.set_xlabel("bits")
    ax.set_ylabel("MSE of reconstructed weights")
    ax.set_title("Quantization error")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    w = tensors["conv2.weight"].flatten()
    ax.hist(w.numpy(), bins=200, color="tab:gray", alpha=0.6, density=True, label="fp32 weights")
    _, scale4, _ = quantize(tensors["conv2.weight"], 4, False)
    grid = np.arange(-7, 8) * float(scale4)
    for i, g in enumerate(grid):
        ax.axvline(g, color="tab:red", lw=0.8, alpha=0.7, label="4-bit levels (per-tensor)" if i == 0 else None)
    ax.set_title("conv2.weight and the 15 levels of 4-bit symmetric quantization")
    ax.set_xlabel("weight value")
    ax.legend(fontsize=7)

    ax = axes[2]
    for g, c in [("per-tensor", "tab:blue"), ("per-channel", "tab:orange")]:
        d = acc[acc.granularity == g]
        ax.plot(d.bits, d.test_acc, "o-", color=c, label=g)
    ax.axhline(acc.test_acc.iloc[0], color="k", ls=":", label="fp32")
    ax.set_xticks(BITS)
    ax.invert_xaxis()
    ax.set_xlabel("bits (all conv/linear weights)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Weight-only quantization of the whole model")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "manual_quant.png", dpi=130)


if __name__ == "__main__":
    main()
