"""Run every step of Lab 8 in order, then the project milestone (step 6)."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
PROJECT = SRC.parents[1] / "project" / "src"
STEPS = [
    (SRC, "print_versions.py"),
    (SRC, "prepare_models.py"),   # fp32 baseline, pruned, distilled (Lab 7 recipes)
    (SRC, "manual_quant.py"),     # step 1
    (SRC, "dynamic_quant.py"),    # step 2
    (SRC, "static_quant.py"),     # step 3
    (SRC, "onnx_export.py"),      # step 4
    (SRC, "compare.py"),          # step 5
    (PROJECT, "run_all.py"),      # step 6: project data pipeline, baseline, metrics.json
]

if __name__ == "__main__":
    for folder, step in STEPS:
        print(f"\n=== {folder.name}/{step} ===", flush=True)
        subprocess.run([sys.executable, str(folder / step)], check=True, cwd=folder)
