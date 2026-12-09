"""Step 3 of the data pipeline: track-wise split and preprocessing (as in Lab 4).

* Split: for every class, 10 % of its physical sign tracks (at least one) go to validation,
  chosen with seed 42. All ~30 frames of a track stay together, so validation never contains
  a near-copy of a training image (frames of one track are almost identical).
* Image: crop the annotated sign ROI (coordinates are inclusive), convert to RGB, resize to
  32 x 32 (bilinear), keep as uint8. Normalisation uses the per-channel mean/std of the
  training split only (no information from validation or test).
* Everything is cached in data/gtsrb_cache/gtsrb_32.npz; the hashes of the arrays are logged.

Outputs: results/split_summary.csv, results/preprocess_log.json, results/sample_images.png
"""
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import CACHE, CFG, DATA, RESULTS, SEED, sign_names

SIZE = CFG["data"]["image_size"]


def track_split(train):
    rng = np.random.default_rng(SEED)
    val_tracks = set()
    for c, d in train.groupby("class_id"):
        tracks = np.sort(d.track.unique())
        k = max(1, math.ceil(CFG["data"]["val_fraction"] * len(tracks)))
        val_tracks |= {(c, int(t)) for t in rng.choice(tracks, size=k, replace=False)}
    is_val = [(c, t) in val_tracks for c, t in zip(train.class_id, train.track)]
    return np.array(is_val)


def load(rows):
    x = np.empty((len(rows), SIZE, SIZE, 3), dtype=np.uint8)
    for i, r in enumerate(rows.itertuples()):
        with Image.open(DATA / r.path) as im:
            im = im.convert("RGB")
            if CFG["data"]["roi_crop"]:
                im = im.crop((r.roi_x1, r.roi_y1, r.roi_x2 + 1, r.roi_y2 + 1))
            x[i] = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR))
    return x


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    m = pd.read_csv(CACHE / "manifest.csv")
    train = m[m.split == "train"].reset_index(drop=True)
    test = m[m.split == "test"].reset_index(drop=True)
    is_val = track_split(train)
    parts = {"train": train[~is_val], "val": train[is_val], "test": test}

    arrays, rows = {}, []
    for name, d in parts.items():
        x = load(d)
        arrays[f"x_{name}"] = x
        arrays[f"y_{name}"] = d.class_id.to_numpy(np.int64)
        arrays[f"track_{name}"] = d.track.to_numpy(np.int64)
        rows.append({"split": name, "images": len(d), "tracks": d.groupby(["class_id", "track"]).ngroups
                     if name != "test" else 0, "classes": d.class_id.nunique(),
                     "min_class_count": d.class_id.value_counts().min(),
                     "max_class_count": d.class_id.value_counts().max()})
        print(f"{name}: {len(d):,} images", flush=True)

    tr_keys = set(zip(parts["train"].class_id, parts["train"].track))
    va_keys = set(zip(parts["val"].class_id, parts["val"].track))
    assert not tr_keys & va_keys, "a track is in train and validation"

    xt = arrays["x_train"].astype(np.float64) / 255
    mean, std = xt.mean(axis=(0, 1, 2)), xt.std(axis=(0, 1, 2))
    np.savez(CACHE / f"gtsrb_{SIZE}.npz", mean=mean, std=std, **arrays)

    pd.DataFrame(rows).to_csv(RESULTS / "split_summary.csv", index=False)
    log = {"image_size": SIZE, "roi_crop": CFG["data"]["roi_crop"], "split": "by physical track, per class",
           "val_fraction_of_tracks": CFG["data"]["val_fraction"], "seed": SEED,
           "tracks_shared_between_train_and_val": 0,
           "train_mean_rgb": [round(float(v), 4) for v in mean], "train_std_rgb": [round(float(v), 4) for v in std],
           "array_sha256": {k: sha(v) for k, v in arrays.items() if k.startswith(("x_", "y_"))}}
    (RESULTS / "preprocess_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({k: log[k] for k in ["train_mean_rgb", "train_std_rgb"]}))

    # a grid of one preprocessed example per class
    names = sign_names()
    fig, axes = plt.subplots(4, 11, figsize=(14, 5.6))
    y = arrays["y_train"]
    for ax, c in zip(axes.flat, range(44)):
        ax.axis("off")
        if c < CFG["data"]["num_classes"]:
            ax.imshow(arrays["x_train"][np.flatnonzero(y == c)[15]])
            ax.set_title(f"{c}: {names.get(c, '')[:14]}", fontsize=6)
    fig.suptitle(f"Preprocessed inputs ({SIZE}x{SIZE}, ROI crop), one training example per class")
    fig.tight_layout()
    fig.savefig(RESULTS / "sample_images.png", dpi=110)


if __name__ == "__main__":
    main()
