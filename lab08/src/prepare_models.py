"""Step 0: train the three fp32 models that Lab 8 quantizes (same recipes as Lab 7).

  baseline  - BigCNN, 997,434 parameters, 10 epochs, Adam 1e-3
  pruned    - baseline with 50 % of the conv filters removed by L2 norm (structured, so the
              network is really smaller), 3 fine-tuning epochs at lr 3e-4. Lab 7 showed that
              only structured pruning gives a real CPU speed-up, so this is the pruned variant.
  distilled - SmallCNN student, 103,750 parameters, 10 epochs, distilled from the baseline with
              T = 4, alpha = 0.5 and KL(p_teacher || p_student) (the direction that was better
              in every seed in Lab 7)

Models already present in lab08/models are reused. Output: results/fp32_models.csv
"""
import pandas as pd
import torch

import l8
from l8 import MODELS, RESULTS, BigCNN, SmallCNN, l7, l7models

import distill  # lab07/src/distill.py (on the path through l8)


def main():
    train_d, val_d, test_d = l8.load_tensors()
    rows = []

    if not (MODELS / "baseline.pt").exists():
        l8.set_seeds()
        base = BigCNN()
        hist, t = l7.train(base, train_d, val_d, 10, tag="baseline")
        torch.save(base.state_dict(), MODELS / "baseline.pt")
        rows.append({"model": "baseline", "train_time_s": t})
    base = l8.load_fp32("baseline")

    if not (MODELS / "pruned.pt").exists():
        l8.set_seeds()
        small, ch = l7models.structured_prune(base, 0.5)
        hist, t = l7.train(small, train_d, val_d, 3, lr=3e-4, tag="pruned 50% filters")
        torch.save(small.state_dict(), MODELS / "pruned.pt")
        rows.append({"model": "pruned", "train_time_s": t})

    if not (MODELS / "distilled.pt").exists():
        xtr, ytr = train_d
        t_logits = l7.predict_logits(base, xtr)
        l8.set_seeds()
        student = SmallCNN()
        hist, t = l7.train(student, (xtr, ytr, t_logits), val_d, 10, loss_fn=distill.kd_loss("hinton"),
                           tag="distilled student")
        torch.save(student.state_dict(), MODELS / "distilled.pt")
        rows.append({"model": "distilled", "train_time_s": t})

    times = {r["model"]: r["train_time_s"] for r in rows}
    out = []
    for name in ["baseline", "pruned", "distilled"]:
        m = l8.load_fp32(name)
        out.append({"model": name, "params": l7.count_params(m), "size_bytes": l8.size_bytes(m),
                    "test_acc": l8.evaluate(m, *test_d), "train_time_s": times.get(name)})
    df = pd.DataFrame(out)
    if (RESULTS / "fp32_models.csv").exists() and not rows:
        return
    df.to_csv(RESULTS / "fp32_models.csv", index=False, float_format="%.5f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
