import argparse
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")           # сохраняем в файл, окно не нужно
import matplotlib.pyplot as plt
import torch

from rps.config import DATA_DIR, OUTPUTS_DIR, get_device, weights_path
from rps.data.splits import load_classes
from rps.data.transforms import get_transform
from rps.explain.gradcam import get_target_layer, show_gradcam_grid
from rps.models.factory import build_model
from rps.data.splits import make_splits
from rps.data.dataset import collect_images, sample_from_files
IMG_EXTS = {".png", ".jpg", ".jpeg"}


def main():
    ap = argparse.ArgumentParser(description="Сетка Grad-CAM")
    ap.add_argument("--models", nargs="+", default=["Simple", "ShuffleNet"],
                    choices=["Simple", "ShuffleNet"])
    ap.add_argument("--images", nargs="*", default=None,
                    help="пути к картинкам; если не заданы, берутся случайные из датасета")
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--target-class", default=None,
                    help="имя класса; по умолчанию класс с максимальной вероятностью")
    ap.add_argument("--ncols", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=6,
                help="максимум картинок при передаче папки")
    args = ap.parse_args()

    device = get_device()
    class_names = load_classes()
    if args.images:
        paths = collect_images(args.images, limit=args.limit)
    else:
        _, val_files, class_names = make_splits(seed=args.seed)
        paths = sample_from_files(val_files, class_names, args.per_class, args.seed)

    for name in args.models:
        model = build_model(name, pretrained=False, num_classes=len(class_names))
        model.load_state_dict(
            torch.load(weights_path(name), map_location=device, weights_only=True))
        model.to(device).eval()

        fig = show_gradcam_grid(
            model=model,
            image_paths=paths,
            target_layers=[get_target_layer(model, name)],
            class_names=class_names,
            target_class=args.target_class,
            transform=get_transform("test"),
            device=device,
            colormap=cv2.COLORMAP_JET,
            ncols=args.ncols,
        )
        out = OUTPUTS_DIR / f"gradcam_{name}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Сохранено: {out}")


if __name__ == "__main__":
    main()
