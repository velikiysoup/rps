import argparse
import json
import random

import numpy as np
import torch

from rps.config import OUTPUTS_DIR, get_device, load_config
from rps.data.dataset import CustomDataset
from rps.data.splits import make_splits
from rps.engine.train import train
from rps.models.factory import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    cfg = load_config()
    model_cfgs = cfg["train"]["models"]
    p = argparse.ArgumentParser(description="Обучение моделей rock-paper-scissors")
    p.add_argument("--models", nargs="+", default=list(model_cfgs),
                   choices=list(model_cfgs))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=cfg["train"]["batch_size"])
    p.add_argument("--lr", type=float, default=cfg["train"]["lr"])
    p.add_argument("--seed", type=int, default=cfg["seed"])
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    train_files, val_files, class_names = make_splits(seed=args.seed)
    train_ds = CustomDataset(train_files, "train", class_names)
    val_ds = CustomDataset(val_files, "val", class_names)
    print(f"train={len(train_ds)} val={len(val_ds)} classes={class_names}")

    for name in args.models:
        print(f"\n=== {name} ===")
        model = build_model(name, pretrained=(name != "Simple"),
                            num_classes=len(class_names)).to(device)
        epochs = args.epochs or cfg["train"]["models"][name]["epochs"]
        history = train(
            model=model,
            model_name=name,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        out = OUTPUTS_DIR / f"history_{name}.json"
        out.write_text(json.dumps(
            [[float(v) for v in row] for row in history]))
        print(f"История сохранена: {out}")


if __name__ == "__main__":
    main()
