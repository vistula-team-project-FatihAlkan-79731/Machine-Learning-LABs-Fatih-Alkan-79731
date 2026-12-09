"""Train the baseline / teacher ResNet on the preprocessed GTSRB arrays.

AdamW (lr 2e-3, weight decay 5e-4), one-cycle LR schedule, label smoothing 0.1, batch 128,
12 epochs. Augmentation on every training batch (no flips - they change the meaning of
several signs): random rotation +-10 deg, scale +-10 %, translation +-8 % (one affine warp per
image), brightness and contrast jitter +-25 %. The checkpoint with the best validation
accuracy is kept.

Outputs: models/baseline_resnet.pt (state_dict, committed), results/training_history.csv,
         results/training_curves.png
"""
import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import CACHE, CFG, MODELS, RESULTS, set_seeds
from model import ResNetTeacher

T = CFG["training"]
A = T["augment"]


def load_split(npz, name, mean, std):
    x = torch.from_numpy(npz[f"x_{name}"]).permute(0, 3, 1, 2).contiguous()        # uint8 N,3,H,W
    return x, torch.from_numpy(npz[f"y_{name}"]), mean, std


def to_input(x_uint8, mean, std):
    return (x_uint8.float() / 255 - mean) / std


def augment(x, g):
    """x: float images in [0, 1], shape N,3,H,W."""
    n = x.size(0)
    ang = (torch.rand(n, generator=g) * 2 - 1) * math.radians(A["rotate_deg"])
    sc = 1 + (torch.rand(n, generator=g) * 2 - 1) * A["scale"]
    tx, ty = [(torch.rand(n, generator=g) * 2 - 1) * A["translate"] * 2 for _ in range(2)]
    theta = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                         torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = 1 + (torch.rand(n, 1, 1, 1, generator=g) * 2 - 1) * A["brightness"]
    c = 1 + (torch.rand(n, 1, 1, 1, generator=g) * 2 - 1) * A["contrast"]
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * c + m * b).clamp(0, 1)


@torch.no_grad()
def predict(model, x_uint8, mean, std, batch=500):
    model.eval()
    return torch.cat([model(to_input(x_uint8[i:i + batch], mean, std)) for i in range(0, len(x_uint8), batch)])


def main():
    set_seeds()
    npz = np.load(CACHE / f"gtsrb_{CFG['data']['image_size']}.npz")
    mean = torch.tensor(npz["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(npz["std"], dtype=torch.float32).view(1, 3, 1, 1)
    xtr, ytr, _, _ = load_split(npz, "train", mean, std)
    xva, yva, _, _ = load_split(npz, "val", mean, std)

    model = ResNetTeacher(CFG["data"]["num_classes"], CFG["model"]["widths"], CFG["model"]["blocks"])
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    steps = math.ceil(len(xtr) / T["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T["lr"], epochs=T["epochs"], steps_per_epoch=steps)
    g = torch.Generator().manual_seed(CFG["seed"])
    hist, best, total = [], -1.0, 0.0
    for epoch in range(1, T["epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(xtr), generator=g)
        loss_sum = correct = 0
        for i in range(0, len(xtr), T["batch_size"]):
            idx = perm[i:i + T["batch_size"]]
            x = augment(xtr[idx].float() / 255, g)
            x = (x - mean) / std
            out = model(x)
            loss = F.cross_entropy(out, ytr[idx], label_smoothing=T["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (out.argmax(1) == ytr[idx]).sum().item()
        dt = time.perf_counter() - t0
        total += dt
        val_logits = predict(model, xva, mean, std)
        val_loss = F.cross_entropy(val_logits, yva).item()
        val_acc = (val_logits.argmax(1) == yva).float().mean().item()
        hist.append({"epoch": epoch, "lr_end": sched.get_last_lr()[0], "train_loss": loss_sum / len(xtr),
                     "train_acc": correct / len(xtr), "val_loss": val_loss, "val_acc": val_acc, "epoch_time_s": dt})
        print(f"epoch {epoch:>2}: train loss {loss_sum / len(xtr):.4f}  train acc {correct / len(xtr):.4f}  "
              f"val loss {val_loss:.4f}  val acc {val_acc:.4f}  {dt:.0f}s", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), MODELS / "baseline_resnet.pt")
    h = pd.DataFrame(hist)
    h.to_csv(RESULTS / "training_history.csv", index=False, float_format="%.5f")
    (RESULTS / "training_summary.json").write_text(json.dumps(
        {"epochs": T["epochs"], "best_val_acc": best, "best_epoch": int(h.val_acc.idxmax() + 1),
         "train_time_s": total, "threads": torch.get_num_threads()}, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(h.epoch, h.train_loss, "o-", label="train (augmented, label smoothing)")
    axes[0].plot(h.epoch, h.val_loss, "s-", label="validation")
    axes[0].set_ylabel("loss")
    axes[1].plot(h.epoch, h.train_acc, "o-", label="train (augmented)")
    axes[1].plot(h.epoch, h.val_acc, "s-", label="validation (unseen tracks)")
    axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Baseline ResNet on GTSRB")
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=120)


if __name__ == "__main__":
    main()
