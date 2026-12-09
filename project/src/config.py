"""Paths and the YAML configuration of the project (same pattern as Labs 4 and 6)."""
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
RESULTS = PROJECT / "results"
MODELS = PROJECT / "models"
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

with open(PROJECT / "config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

DATA = ROOT / CFG["data"]["root"]
CACHE = ROOT / CFG["data"]["cache"]
SEED = CFG["seed"]


def set_seeds(seed=SEED):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sign_names():
    import pandas as pd

    p = DATA / "signnames.csv"
    if p.exists():
        return dict(pd.read_csv(p).values)
    return {i: str(i) for i in range(CFG["data"]["num_classes"])}
