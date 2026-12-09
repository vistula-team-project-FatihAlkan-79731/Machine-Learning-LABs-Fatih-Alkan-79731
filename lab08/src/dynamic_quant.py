"""Step 2: post-training dynamic quantization of the baseline.

torch.ao.quantization.quantize_dynamic replaces every nn.Linear by a version with int8
weights; activations are quantized on the fly (scale computed from each batch at run time)
and the int8 matmul runs in the quantized backend: fbgemm on Intel/AMD, qnnpack on Apple
Silicon/ARM (chosen automatically, recorded in the output).

Outputs: results/dynamic_quant.csv, results/dynamic_quant_layers.txt
"""
import platform

import pandas as pd
import torch

import l8
from l8 import RESULTS


def main():
    _, _, (xte, yte) = l8.load_tensors()
    base = l8.load_fp32("baseline")
    dq = l8.dynamic_quant(base)
    engine = torch.backends.quantized.engine

    (RESULTS / "dynamic_quant_layers.txt").write_text(
        f"backend: {engine} (machine: {platform.machine()}, {platform.processor() or platform.system()})\n\n"
        f"fp32 model:\n{base}\n\ndynamically quantized model:\n{dq}\n", encoding="utf-8")

    rows = []
    for name, m in [("baseline fp32", base), ("dynamic quant (int8 Linear)", dq)]:
        rows.append({"model": name, "backend": engine if m is dq else "-",
                     "test_acc": l8.accuracy(m, xte, yte), "size_bytes": l8.size_bytes(m),
                     **l8.latency(m, xte), "threads": torch.get_num_threads()})
    df = pd.DataFrame(rows)
    df["size_MB"] = df.size_bytes / 2 ** 20
    df["speedup_b1"] = df.latency_b1_ms.iloc[0] / df.latency_b1_ms
    df["speedup_b256"] = df.latency_b256_ms.iloc[0] / df.latency_b256_ms
    df.to_csv(RESULTS / "dynamic_quant.csv", index=False, float_format="%.5g")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
