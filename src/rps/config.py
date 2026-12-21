from pathlib import Path
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
WEIGHTS_DIR = ROOT / "weights"
OUTPUTS_DIR = ROOT / "outputs"

for d in (WEIGHTS_DIR, OUTPUTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ['paper', 'rock', 'scissors']
RESCALE_SIZE = (300, 200)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def load_config(path: Path | str = ROOT / "configs" / "default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def weights_path(model_name: str) -> Path:
    return WEIGHTS_DIR / f"{model_name}.pth"

