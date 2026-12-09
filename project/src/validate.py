"""Step 2 of the data pipeline: validation checks (as in Lab 4). Nothing is dropped here;
every check is reported with PASS / WARN / FAIL.

Outputs: results/validation_report.csv, results/validation_report.md,
         results/class_distribution.csv, results/class_distribution.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from config import CACHE, CFG, DATA, RESULTS, sign_names


def main():
    m = pd.read_csv(CACHE / "manifest.csv")
    v = CFG["validation"]
    n_cls = CFG["data"]["num_classes"]
    rows = []

    def add(check, status, violations, detail):
        rows.append({"check": check, "status": status, "violations": int(violations), "detail": detail})

    tr, te = m[m.split == "train"], m[m.split == "test"]
    add("count: train images", "PASS" if len(tr) == v["expected_train"] else "FAIL",
        abs(len(tr) - v["expected_train"]), f"{len(tr):,} (expected {v['expected_train']:,})")
    add("count: test images", "PASS" if len(te) == v["expected_test"] else "FAIL",
        abs(len(te) - v["expected_test"]), f"{len(te):,} (expected {v['expected_test']:,})")
    nulls = int(m.drop(columns=["track", "frame", "folder_class"]).isna().sum().sum())
    add("schema: no missing values", "PASS" if nulls == 0 else "FAIL", nulls, "all annotation fields filled")

    for name, d in [("train", tr), ("test", te)]:
        bad = int((~d.class_id.between(0, n_cls - 1)).sum())
        missing = sorted(set(range(n_cls)) - set(d.class_id))
        add(f"label range 0-{n_cls - 1} ({name})", "PASS" if bad == 0 and not missing else "FAIL",
            bad + len(missing), f"{d.class_id.nunique()} classes present; missing {missing}")
    mism = int((tr.class_id != tr.folder_class).sum())
    add("label = folder name (train)", "PASS" if mism == 0 else "FAIL", mism, "CSV label vs Train/<class>/ folder")

    # files: exist, decodable header, RGB, size equals the annotation
    missing_files, wrong_size, not_rgb = 0, 0, 0
    for p, w, h in zip(m.path, m.width, m.height):
        f = DATA / p
        if not f.exists():
            missing_files += 1
            continue
        with Image.open(f) as im:
            wrong_size += im.size != (w, h)
            not_rgb += im.mode != "RGB"
    add("files exist and open", "PASS" if missing_files == 0 else "FAIL", missing_files, "PIL header read of every image")
    add("image mode RGB", "PASS" if not_rgb == 0 else "WARN", not_rgb, "converted to RGB in preprocessing if not")
    add("image size = annotation", "PASS" if wrong_size == 0 else "FAIL", wrong_size, "width/height in CSV vs file")

    side = m[["width", "height"]].min(axis=1)
    big = m[["width", "height"]].max(axis=1)
    out = int(((side < v["min_side_px"]) | (big > v["max_side_px"])).sum())
    add(f"size range {v['min_side_px']}-{v['max_side_px']} px", "PASS" if out == 0 else "WARN", out,
        f"observed {int(side.min())}-{int(big.max())} px")
    roi_bad = int(((m.roi_x1 < 0) | (m.roi_y1 < 0) | (m.roi_x2 >= m.width) | (m.roi_y2 >= m.height)
                   | (m.roi_x1 >= m.roi_x2) | (m.roi_y1 >= m.roi_y2)).sum())
    add("ROI inside the image", "PASS" if roi_bad == 0 else "FAIL", roi_bad, "0 <= x1 < x2 < width, same for y")

    frames = tr.groupby(["class_id", "track"]).size()
    odd = frames[frames != 30]
    add("tracks have 30 frames", "PASS" if odd.empty else "WARN", len(odd),
        f"{len(frames):,} tracks; incomplete: {[(int(c), int(t), int(n)) for (c, t), n in odd.items()]}")

    dup_tr = int(tr.sha256.duplicated().sum())
    add("exact duplicates within train", "PASS" if dup_tr == 0 else "WARN", dup_tr, "identical file bytes")
    leak = int(te.sha256.isin(set(tr.sha256)).sum())
    add("test images identical to a train image", "PASS" if leak == 0 else "FAIL", leak, "train/test leakage")

    counts = pd.DataFrame({"train": tr.class_id.value_counts(), "test": te.class_id.value_counts()}).sort_index()
    names = sign_names()
    counts.insert(0, "sign", [names.get(i, str(i)) for i in counts.index])
    counts.index.name = "class_id"
    ratio = counts.train.max() / counts.train.min()
    add("class balance (train max/min)", "WARN" if ratio > 5 else "PASS", 0,
        f"{counts.train.max()} / {counts.train.min()} = {ratio:.1f}x; handled by macro-F1 and worst-class recall")
    counts.to_csv(RESULTS / "class_distribution.csv")

    rep = pd.DataFrame(rows)
    rep.to_csv(RESULTS / "validation_report.csv", index=False)
    lines = ["| Check | Status | Violations | Detail |", "|---|---|---|---|"]
    lines += [f"| {r.check} | {r.status} | {r.violations} | {r.detail} |" for r in rep.itertuples()]
    (RESULTS / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.bar(counts.index - 0.2, counts.train, width=0.4, label="train (39,209)")
    ax.bar(counts.index + 0.2, counts.test, width=0.4, label="test (12,630)")
    ax.set_xticks(counts.index)
    ax.set_xlabel("class id")
    ax.set_ylabel("images")
    ax.set_title(f"GTSRB class distribution (train max/min = {ratio:.1f}x)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "class_distribution.png", dpi=120)


if __name__ == "__main__":
    main()
