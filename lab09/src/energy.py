"""Step 6: energy and carbon of one training run and one inference run (CodeCarbon).

The training run was tracked by train_cnn.py (5 epochs, 275,000 images processed).
Here one inference run is tracked: all 10,000 test images, one image per call (the
latency workload of this protocol), PyTorch, default threads.

Why these are estimates (written into the CSV and the report):
  * CodeCarbon measures power only where the hardware exposes counters (Intel RAPL on Linux,
    Intel Power Gadget / RAPL on Windows/macOS, NVML for GPUs). Inside a virtual machine RAPL is
    not available, so CPU power is a model: TDP of the detected CPU (or a default) x CPU load.
  * RAM power is a fixed rule of thumb (W per GB), not a measurement.
  * Carbon = energy x average grid intensity of the country (Poland) - not the real-time mix,
    and no embodied (manufacturing) emissions are included.

Outputs: results/energy.csv, results/energy_inference.json
"""
import json
import time

import pandas as pd
import torch

import b9
from b9 import RESULTS


def main():
    from codecarbon import OfflineEmissionsTracker

    _, _, (xte, _) = b9.load_tensors()
    model = b9.load_cnn()
    tr = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="error", measure_power_secs=1)
    cpu_mode = [getattr(h, "_mode", None) for h in getattr(tr, "_hardware", []) if type(h).__name__ == "CPU"]
    tr.start()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(len(xte)):
            model(xte[i:i + 1])
    seconds = time.perf_counter() - t0
    tr.stop()
    d = tr.final_emissions_data
    inf = {"run": "inference", "images_processed": len(xte), "duration_s": seconds, "energy_kwh": d.energy_consumed,
           "cpu_energy_kwh": d.cpu_energy, "ram_energy_kwh": d.ram_energy, "emissions_kg_co2eq": d.emissions,
           "cpu_power_w": d.cpu_power, "ram_power_w": d.ram_power,
           "carbon_intensity_g_per_kwh": 1000 * d.emissions / d.energy_consumed if d.energy_consumed else None,
           "country": d.country_name, "codecarbon_cpu_mode": cpu_mode[0] if cpu_mode else None,
           "cpu_model_seen_by_codecarbon": d.cpu_model}
    b9.save_json(inf, RESULTS / "energy_inference.json")

    trn = json.loads((RESULTS / "energy_training.json").read_text())
    rows = []
    for r in (trn, inf):
        rows.append({"run": r["run"], "images_processed": r["images_processed"], "duration_s": r["duration_s"],
                     "energy_kwh": r["energy_kwh"], "energy_wh": 1000 * r["energy_kwh"],
                     "cpu_power_w": r["cpu_power_w"], "ram_power_w": r["ram_power_w"],
                     "emissions_g_co2eq": 1000 * r["emissions_kg_co2eq"],
                     "energy_wh_per_1000_images": 1000 * r["energy_kwh"] / r["images_processed"] * 1000,
                     "emissions_mg_per_image": 1e6 * r["emissions_kg_co2eq"] / r["images_processed"]})
    df = pd.DataFrame(rows)
    df["note"] = "estimate: CPU power modelled (no RAPL in VM), RAM power rule of thumb, average grid intensity"
    df.to_csv(RESULTS / "energy.csv", index=False, float_format="%.6g")
    print(df.drop(columns="note").to_string(index=False))
    print(inf)


if __name__ == "__main__":
    main()
