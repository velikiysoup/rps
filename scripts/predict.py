import argparse
from pathlib import Path

import torch

from rps.config import get_device, weights_path
from rps.data.splits import load_classes
from rps.engine.predict import predict_paths
from rps.models.factory import build_model

EXTS = {".png", ".jpg", ".jpeg"}


def collect_paths(inputs):
    paths = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(item)
    return paths


def main():
    ap = argparse.ArgumentParser(description="Инференс на изображениях")
    ap.add_argument("inputs", nargs="+", help="файлы или папки с изображениями")
    ap.add_argument("--model", default="ShuffleNet",
                    choices=["Simple", "ShuffleNet", "SqueezeNet"])
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max_inputs", type=int, default=6)
    args = ap.parse_args()

    device = get_device()
    class_names = load_classes()
    model = build_model(args.model, pretrained=False, num_classes=len(class_names))
    model.load_state_dict(
        torch.load(weights_path(args.model), map_location=device, weights_only=True))

    paths = collect_paths(args.inputs)
    if len(paths) > args.max_inputs:
        paths = paths[:args.max_inputs]
    probs = predict_paths(model, paths, device)

    for path, pr in zip(paths, probs):
        top = pr.argsort()[::-1][: args.topk]
        line = ", ".join(f"{class_names[i]} {pr[i]:.1%}" for i in top)
        print(f"{path}: {line}")


if __name__ == "__main__":
    main()
