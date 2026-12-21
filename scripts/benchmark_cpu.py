import argparse
import json
import platform

import torch

from rps.benchmark.cpu_timing import time_measure
from rps.config import OUTPUTS_DIR, weights_path
from rps.models.factory import build_model
from rps.viz.plots import plot_timings


def main():
    p = argparse.ArgumentParser(description="Сравнение времени инференса на CPU")
    p.add_argument("--models", nargs="+", default=["Simple", "ShuffleNet"])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--runs", type=int, default=50)
    args = p.parse_args()

    results = {}
    print(f"{'model':<12}{'batchsize':>4}{'ms/batch':>10}{'std':>14}")
    for name in args.models:
        model = build_model(name, pretrained=False)
        model.load_state_dict(
            torch.load(weights_path(name), map_location="cpu", weights_only=True))
        for bs in args.batch_sizes:
            r = time_measure(model, batch_size=bs, n_runs=args.runs,
                                    num_threads=args.threads)
            results[f"{name}_bs{bs}"] = r
            print(f"{name:<12}{bs:>4} {r['mean'] * 1000}"
                  f"{r['std'] * 1000:>14.2f}")

    meta = {"cpu": platform.processor() or platform.machine(),
            "torch": torch.__version__, "threads": args.threads}
    (OUTPUTS_DIR / "timings.json").write_text(
        json.dumps({"_env": meta, **results}, indent=2))

    for bs in args.batch_sizes:
        subset = {k.rsplit("_bs", 1)[0]: v for k, v in results.items()
                  if k.endswith(f"_bs{bs}")}
        plot_timings(subset, OUTPUTS_DIR / f"timings_bs{bs}.png",
                     title=f"CPU inference, batch={bs}")


if __name__ == "__main__":
    main()
