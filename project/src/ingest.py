"""Step 1 of the data pipeline: ingestion (as in Lab 4). Reads the raw data and does not change it.

* If data/gtsrb does not exist, the public mirror of the official GTSRB images (Train/, Test/,
  Train.csv, Test.csv; 39,209 + 12,630 images, 43 classes) is cloned with git.
* A manifest with one row per image is built: split, path, class, physical sign track,
  frame, image size, sign ROI and the SHA-256 of the file bytes.
* A dataset fingerprint (SHA-256 over all file hashes in a fixed order) identifies exactly
  which data a model was trained on.

Outputs: data/gtsrb_cache/manifest.csv (not committed), results/ingest_log.json
"""
import hashlib
import json
import subprocess

import pandas as pd

from config import CACHE, CFG, DATA, RESULTS


def ensure_data():
    if (DATA / "Train.csv").exists():
        return "existing folder"
    DATA.parent.mkdir(parents=True, exist_ok=True)
    print(f"cloning {CFG['data']['mirror']} into {DATA} (about 300 MB) ...", flush=True)
    subprocess.run(["git", "clone", "--depth", "1", CFG["data"]["mirror"], str(DATA)], check=True)
    return "cloned from mirror"


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest():
    frames = []
    for split, csv in [("train", "Train.csv"), ("test", "Test.csv")]:
        df = pd.read_csv(DATA / csv)
        df.columns = ["width", "height", "roi_x1", "roi_y1", "roi_x2", "roi_y2", "class_id", "path"]
        df.insert(0, "split", split)
        if split == "train":   # Train/<class>/<class>_<track>_<frame>.png
            parts = df.path.str.extract(r"(\d+)_(\d+)_(\d+)\.png$").astype(int)
            df["track"] = parts[1]
            df["frame"] = parts[2]
            df["folder_class"] = df.path.str.extract(r"Train/(\d+)/")[0].astype(int)
        else:                  # test images are single frames without track information
            df["track"], df["frame"], df["folder_class"] = -1, -1, -1
        frames.append(df)
    m = pd.concat(frames, ignore_index=True)
    m["sha256"] = [file_sha256(DATA / p) for p in m.path]
    return m


def main():
    how = ensure_data()
    m = build_manifest()
    CACHE.mkdir(parents=True, exist_ok=True)
    m.to_csv(CACHE / "manifest.csv", index=False, lineterminator="\n")
    fingerprint = hashlib.sha256("".join(m.sort_values("path").sha256).encode()).hexdigest()
    log = {
        "source": CFG["data"]["mirror"], "how": how,
        "images": {"train": int((m.split == "train").sum()), "test": int((m.split == "test").sum())},
        "classes": int(m.class_id.nunique()),
        "train_tracks": int(m[m.split == "train"].groupby(["class_id", "track"]).ngroups),
        "train_csv_sha256": file_sha256(DATA / "Train.csv"),
        "test_csv_sha256": file_sha256(DATA / "Test.csv"),
        "dataset_fingerprint_sha256": fingerprint,
    }
    (RESULTS / "ingest_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
