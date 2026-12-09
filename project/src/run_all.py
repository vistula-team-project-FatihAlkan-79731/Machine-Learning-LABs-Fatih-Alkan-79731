"""Run the project pipeline: ingest -> validate -> preprocess -> train baseline -> evaluate."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["ingest.py", "validate.py", "preprocess.py", "train_baseline.py", "evaluate.py"]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / step)], check=True, cwd=SRC)
