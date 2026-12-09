"""Shared helpers for Lab 9: the Fashion-MNIST CNN, data, timing and the environment record."""
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

SEED = 42
WARMUP, REPS = 10, 100
LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
RESULTS = LAB / "results"
RAW = RESULTS / "raw"
MODELS = LAB / "models"            # trained CNN and its ONNX export, not tracked by git
for d in (RESULTS, RAW, MODELS):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab07" / "src"))
from common import load_tensors  # noqa: E402  (Fashion-MNIST as normalised tensors, 55k/5k/10k)


class CNN(nn.Module):
    """The Fashion-MNIST CNN of Labs 3 and 6 (20,490 parameters)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 10))

    def forward(self, x):
        return self.net(x)


FLOPS_PER_IMAGE = 2 * (9 * 1 * 16 * 28 * 28 + 9 * 16 * 32 * 14 * 14 + 32 * 7 * 7 * 10)


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cnn():
    m = CNN()
    m.load_state_dict(torch.load(MODELS / "cnn.pt", weights_only=True))
    return m.eval()


def ort_session(threads=None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads or torch.get_num_threads()
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(MODELS / "cnn.onnx"), so, providers=["CPUExecutionProvider"])


def time_calls(fn, x, warmup=WARMUP, reps=REPS):
    """Return (warm-up times, timed times) in milliseconds, perf_counter_ns around each call."""
    def one():
        t0 = time.perf_counter_ns()
        fn(x)
        return (time.perf_counter_ns() - t0) / 1e6
    with torch.inference_mode():
        w = [one() for _ in range(warmup)]
        t = [one() for _ in range(reps)]
    return np.array(w), np.array(t)


def pct(t):
    t = np.asarray(t)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)), "mean_ms": float(t.mean()), "std_ms": float(t.std(ddof=1)),
            "min_ms": float(t.min()), "max_ms": float(t.max())}


def load_average():
    try:
        return os.getloadavg()
    except (AttributeError, OSError):   # Windows
        return None


def environment():
    import onnxruntime

    cpu = platform.processor()
    try:
        if platform.system() == "Linux":
            cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
        elif platform.system() == "Windows":
            cpu = subprocess.run(["powershell", "-NoProfile", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout.strip() or cpu
    except Exception:  # noqa: BLE001
        pass
    import psutil

    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "power_plugged": None if bat is None else bat.power_plugged, "load_average": load_average(),
            "virtualised": "hypervisor" in open("/proc/cpuinfo").read() if platform.system() == "Linux" else None}


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
