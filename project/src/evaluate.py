"""Evaluate the trained baseline on the official GTSRB test set and write metrics.json.

Quality: top-1 accuracy, macro-F1, worst-class recall, per-class precision/recall/F1 and the
confusion matrix; accuracy is also reported without the 8 test images that are byte-identical
to a training image (found by validate.py).
Cost, measured as the proposal defines it: parameters, FLOPs, size of the saved state_dict and
of the exported .onnx file, latency of single images (batch 1) with 1 CPU thread
(20 warm-up + 500 timed runs, p50 / p95 / p99) in PyTorch and in ONNX Runtime.
Every proposal target is marked as met or not met.

Outputs: project/metrics.json, results/per_class_metrics.csv, results/confusion_matrix.png,
         models/baseline_resnet.onnx (not committed)
"""
import json
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from config import CACHE, CFG, MODELS, PROJECT, RESULTS, sign_names
from model import ResNetTeacher, count_flops
from train_baseline import predict

E = CFG["evaluation"]


def percentiles(fn, x, warmup, runs):
    for _ in range(warmup):
        fn(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.array(t)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)), "mean_ms": float(t.mean())}


def main():
    npz = np.load(CACHE / f"gtsrb_{CFG['data']['image_size']}.npz")
    mean = torch.tensor(npz["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(npz["std"], dtype=torch.float32).view(1, 3, 1, 1)
    xte = torch.from_numpy(npz["x_test"]).permute(0, 3, 1, 2).contiguous()
    yte = npz["y_test"]
    xva = torch.from_numpy(npz["x_val"]).permute(0, 3, 1, 2).contiguous()
    yva = npz["y_val"]

    model = ResNetTeacher(CFG["data"]["num_classes"], CFG["model"]["widths"], CFG["model"]["blocks"])
    model.load_state_dict(torch.load(MODELS / "baseline_resnet.pt", weights_only=True))
    model.eval()
    pred = predict(model, xte, mean, std).argmax(1).numpy()
    val_acc = float((predict(model, xva, mean, std).argmax(1).numpy() == yva).mean())

    names = sign_names()
    rep = classification_report(yte, pred, output_dict=True, zero_division=0)
    per_class = pd.DataFrame([{"class_id": c, "sign": names.get(c, str(c)), "precision": rep[str(c)]["precision"],
                               "recall": rep[str(c)]["recall"], "f1": rep[str(c)]["f1-score"],
                               "support": int(rep[str(c)]["support"])} for c in range(CFG["data"]["num_classes"])])
    per_class.to_csv(RESULTS / "per_class_metrics.csv", index=False, float_format="%.4f")
    worst = per_class.sort_values("recall").iloc[0]

    # test images that are byte-identical to a training image (see validate.py)
    m = pd.read_csv(CACHE / "manifest.csv")
    tr_hash = set(m[m.split == "train"].sha256)
    leak = m[m.split == "test"].sha256.isin(tr_hash).to_numpy()

    # cost
    pt_file = MODELS / "baseline_resnet.pt"
    onnx_file = MODELS / "baseline_resnet.onnx"
    x1 = ((xte[:1].float() / 255 - mean) / std)
    torch.onnx.export(model, x1, str(onnx_file), opset_version=17, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(onnx_file)))
    so = ort.SessionOptions()
    so.intra_op_num_threads = E["latency_threads"]
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_file), so, providers=["CPUExecutionProvider"])
    onnx_diff = float(np.abs(sess.run(None, {"image": x1.numpy()})[0] - model(x1).detach().numpy()).max())

    threads_before = torch.get_num_threads()
    torch.set_num_threads(E["latency_threads"])
    with torch.no_grad():
        lat_pt = percentiles(model, x1, E["latency_warmup"], E["latency_runs"])
    torch.set_num_threads(threads_before)
    lat_ort = percentiles(lambda x: sess.run(None, {"image": x}), x1.numpy(), E["latency_warmup"], E["latency_runs"])

    acc = float((pred == yte).mean())
    macro_f1 = float(f1_score(yte, pred, average="macro"))
    size_mb = onnx_file.stat().st_size / 2 ** 20
    tg = CFG["targets"]
    metrics = {
        "model": "ResNetTeacher (baseline / teacher)",
        "dataset": {"name": "GTSRB", "test_images": int(len(yte)),
                    "fingerprint_sha256": json.loads((RESULTS / "ingest_log.json").read_text())["dataset_fingerprint_sha256"]},
        "quality": {"test_accuracy": acc, "macro_f1": macro_f1, "weighted_f1": float(f1_score(yte, pred, average="weighted")),
                    "worst_class_recall": float(worst.recall), "worst_class": f"{int(worst.class_id)} {worst.sign}",
                    "val_accuracy_unseen_tracks": val_acc,
                    "test_accuracy_without_8_train_duplicates": float((pred[~leak] == yte[~leak]).mean()),
                    "test_errors": int((pred != yte).sum())},
        "cost": {"parameters": int(sum(p.numel() for p in model.parameters())), "flops_per_image": count_flops(model),
                 "state_dict_mb": pt_file.stat().st_size / 2 ** 20, "onnx_mb": size_mb,
                 "onnx_max_abs_diff_vs_pytorch": onnx_diff,
                 "latency_1_thread_pytorch_ms": lat_pt, "latency_1_thread_onnxruntime_ms": lat_ort},
        "targets": {
            "test_accuracy >= 0.97": acc >= tg["test_accuracy"],
            "macro_f1 >= 0.95": macro_f1 >= tg["macro_f1"],
            "worst_class_recall >= 0.85": float(worst.recall) >= tg["worst_class_recall"],
            "latency_p95 <= 50 ms (ONNX Runtime, 1 thread)": lat_ort["p95_ms"] <= tg["latency_p95_ms"],
            "size <= 5 MB (onnx file)": size_mb <= tg["size_mb"],
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "onnxruntime": ort.__version__, "machine": platform.machine(),
                        "processor": platform.processor() or platform.uname().processor},
    }
    (PROJECT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    cm = confusion_matrix(yte, pred, normalize="true")
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(f"GTSRB test confusion matrix (row-normalised), accuracy {acc:.4f}")
    ax.set_xticks(range(0, 43, 2))
    ax.set_yticks(range(0, 43, 2))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=120)


if __name__ == "__main__":
    main()
