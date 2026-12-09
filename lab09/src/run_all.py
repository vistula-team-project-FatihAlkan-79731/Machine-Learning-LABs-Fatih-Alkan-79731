"""Run Lab 9 in the order of protocol.md (the protocol itself was committed before measuring)."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = [
    "print_versions.py",
    "train_cnn.py",          # the fixed workload + the tracked training run (step 6)
    "latency.py",            # step 2 (+ the ONNX Runtime runs used in step 7)
    "throughput.py",         # step 3
    "threads.py",            # step 4
    "roofline.py",           # step 5
    "energy.py",             # step 6
    "compare_runtimes.py",   # step 7
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / step)], check=True, cwd=SRC)
