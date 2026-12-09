"""Shared helpers for Lab 8.

The fp32 models come from Lab 7 (same architectures, same data handling): the code is
imported from lab07/src so that both labs use one definition of the models and the data.
"""
import io
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
RESULTS = LAB_DIR / "results"
MODELS = LAB_DIR / "models"            # trained / exported models, not tracked by git
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab07" / "src"))
import common as l7          # noqa: E402  (Lab 7 data, training and cost helpers)
import models as l7models    # noqa: E402  (BigCNN, SmallCNN, structured_prune)

SEED = l7.SEED
load_tensors = l7.load_tensors
set_seeds = l7.set_seeds
evaluate = l7.evaluate
BigCNN, SmallCNN = l7models.BigCNN, l7models.SmallCNN


def quant_backend():
    """fbgemm (x86 Intel/AMD) or qnnpack (ARM, e.g. Apple Silicon), as the lab manual asks."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    engine = "qnnpack" if arm else "fbgemm"
    if engine not in torch.backends.quantized.supported_engines:
        engine = torch.backends.quantized.supported_engines[0]
    torch.backends.quantized.engine = engine
    return engine


def load_fp32(name):
    """baseline | pruned | distilled -> fp32 model in eval mode (trained by prepare_models.py)."""
    state = torch.load(MODELS / f"{name}.pt", weights_only=True)
    if name == "distilled":
        m = SmallCNN()
    else:
        ch = tuple(state[f"conv{i}.weight"].shape[0] for i in (1, 2, 3))
        m = BigCNN(channels=ch)
    m.load_state_dict(state)
    return m.eval()


def size_bytes(model):
    """Bytes of the serialized state_dict (what would be shipped)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def time_ms(fn, x, warmup, reps):
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(x)
            t.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(t), t


def latency(fn, x_test):
    """Median latency (ms) at batch 1 (20 warm-up, 300 runs) and batch 256 (5 warm-up, 30 runs)."""
    b1, _ = time_ms(fn, x_test[:1], 20, 300)
    b256, _ = time_ms(fn, x_test[:256], 5, 30)
    return {"latency_b1_ms": b1, "latency_b256_ms": b256}


@torch.no_grad()
def accuracy(fn, x, y, batch=1000):
    correct = 0
    for i in range(0, len(x), batch):
        correct += (fn(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(x)


# ---------------------------------------------------------------- quantized variants
def dynamic_quant(model):
    """Post-training dynamic quantization: int8 weights for nn.Linear, activations quantized
    on the fly per batch. Conv2d is not supported by dynamic quantization and stays fp32."""
    import copy

    from torch.ao.quantization import quantize_dynamic

    quant_backend()
    return quantize_dynamic(copy.deepcopy(model).eval(), {torch.nn.Linear}, dtype=torch.qint8)


def calibration_set(x_train, n=500, seed=SEED):
    """n random training images (seeded), as the lab manual asks."""
    g = torch.Generator().manual_seed(seed)
    return x_train[torch.randperm(len(x_train), generator=g)[:n]]


def static_quant(model, calib_x, batch=100):
    """Post-training static quantization with FX graph mode: Conv+ReLU / Linear+ReLU are fused,
    observers record activation ranges on the calibration images, then weights and activations
    become int8 (per-channel weight scales, per-tensor activation scales)."""
    import copy

    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    engine = quant_backend()
    m = copy.deepcopy(model).eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(engine), example_inputs=(calib_x[:1],))
    with torch.no_grad():
        for i in range(0, len(calib_x), batch):
            prepared(calib_x[i:i + batch])
    return convert_fx(prepared)
