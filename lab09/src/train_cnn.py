"""Train the Fashion-MNIST CNN once (5 epochs) under CodeCarbon and export it to ONNX.

This is the "one training run" of step 6; the weights are the fixed workload of all other
steps. Outputs: models/cnn.pt, models/cnn.onnx (not committed), results/energy_training.json,
results/environment.json
"""
import time

import numpy as np
import onnx
import torch
import torch.nn.functional as F

import b9
from b9 import MODELS, RESULTS

EPOCHS, BATCH, LR = 5, 128, 1e-3


def tracker():
    from codecarbon import OfflineEmissionsTracker

    return OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="error",
                                   measure_power_secs=1)


def main():
    b9.save_json(b9.environment(), RESULTS / "environment.json")
    (xtr, ytr), _, (xte, yte) = b9.load_tensors()
    b9.set_seeds()
    model = b9.CNN()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(b9.SEED)

    tr = tracker()
    tr.start()
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(f"epoch {epoch}: last batch loss {loss.item():.4f}", flush=True)
    seconds = time.perf_counter() - t0
    tr.stop()
    d = tr.final_emissions_data

    model.eval()
    with torch.no_grad():
        acc = (model(xte).argmax(1) == yte).float().mean().item()
    torch.save(model.state_dict(), MODELS / "cnn.pt")

    torch.onnx.export(model, xte[:1], str(MODELS / "cnn.onnx"), opset_version=17, input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(MODELS / "cnn.onnx")))
    sess = b9.ort_session()
    with torch.no_grad():
        diff = float(np.abs(sess.run(None, {"image": xte[:1000].numpy()})[0] - model(xte[:1000]).numpy()).max())

    out = {"run": "training", "epochs": EPOCHS, "images_processed": EPOCHS * len(xtr), "duration_s": seconds,
           "energy_kwh": d.energy_consumed, "cpu_energy_kwh": d.cpu_energy, "ram_energy_kwh": d.ram_energy,
           "emissions_kg_co2eq": d.emissions, "cpu_power_w": d.cpu_power, "ram_power_w": d.ram_power,
           "carbon_intensity_g_per_kwh": 1000 * d.emissions / d.energy_consumed if d.energy_consumed else None,
           "country": d.country_name, "tracking_mode": getattr(tr, "_tracking_mode", None),
           "cpu_model_seen_by_codecarbon": d.cpu_model, "test_accuracy": acc,
           "onnx_max_abs_diff_vs_pytorch": diff, "onnx_within_1e-4": diff < 1e-4}
    b9.save_json(out, RESULTS / "energy_training.json")
    print(out)


if __name__ == "__main__":
    main()
