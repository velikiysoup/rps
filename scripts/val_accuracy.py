import argparse
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss

from rps.config import OUTPUTS_DIR, get_device, load_config, weights_path
from rps.data.dataset import CustomDataset
from rps.data.splits import make_splits
from rps.engine.train import eval_epoch
from rps.models.factory import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    cfg = load_config()
    model_cfgs = cfg["train"]["models"]
    p = argparse.ArgumentParser(description="Val accuracy rock-paper-scissors")
    p.add_argument("--models", nargs="+", default=list(model_cfgs),
                   choices=list(model_cfgs))
    p.add_argument("--batch-size", type=int, default=cfg["train"]["batch_size"])
    p.add_argument("--seed", type=int, default=cfg["seed"])
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    train_files, val_files, class_names = make_splits(seed=args.seed)
    val_ds = CustomDataset(val_files, "val", class_names)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    print(f"val={len(val_ds)} classes={class_names}")

    for name in args.models:
        print(f"\n=== {name} ===")
        model = build_model(name, pretrained=False,
                            num_classes=len(class_names)).to(device)
        model.load_state_dict(
            torch.load(weights_path(name), map_location=device, weights_only=True))
        model.to(device).eval()
        criterion = CrossEntropyLoss()
        _, acc = eval_epoch(model, val_loader, criterion, device)
        print(f"{name} has accuracy on val part: {acc}")
        


if __name__ == "__main__":
    main()
