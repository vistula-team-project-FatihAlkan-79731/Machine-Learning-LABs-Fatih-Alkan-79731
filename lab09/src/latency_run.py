"""One independent single-sample latency run in a fresh process (protocol rules 1-3).

    python latency_run.py pytorch 0      python latency_run.py onnxruntime 0

Records: process start -> model ready time, the very first (cold) call, the 10 warm-up calls
and the 100 timed calls, for test image 0. Output: results/raw/latency_<runtime>_<run>.json
"""
import sys
import time

T_START = time.perf_counter_ns()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import b9  # noqa: E402
from b9 import RAW  # noqa: E402


def main(runtime, run):
    b9.set_seeds()
    _, _, (xte, _) = b9.load_tensors()
    x = xte[:1].contiguous()
    if runtime == "pytorch":
        model = b9.load_cnn()
        fn = model
    else:
        sess = b9.ort_session()
        x = x.numpy()
        fn = lambda a: sess.run(None, {"image": a})  # noqa: E731
    t_ready = time.perf_counter_ns()
    with torch.inference_mode():
        t0 = time.perf_counter_ns()
        fn(x)
        cold = (time.perf_counter_ns() - t0) / 1e6
    warm, timed = b9.time_calls(fn, x)
    b9.save_json({"runtime": runtime, "run": run, "load_average_before": b9.load_average(),
                  "process_start_to_ready_ms": (t_ready - T_START) / 1e6, "first_call_ms": cold,
                  "warmup_ms": warm.tolist(), "timed_ms": timed.tolist(), **b9.pct(timed),
                  "threads": torch.get_num_threads()}, RAW / f"latency_{runtime}_{run}.json")
    print(f"{runtime:<12} run {run}: first call {cold:.3f} ms, p50 {np.percentile(timed, 50):.4f} ms, "
          f"p99 {np.percentile(timed, 99):.4f} ms", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
