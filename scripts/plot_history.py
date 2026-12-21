import json
from rps.config import OUTPUTS_DIR
from rps.viz.plots import plot_history

histories = {
    p.stem.replace("history_", ""): json.loads(p.read_text())
    for p in sorted(OUTPUTS_DIR.glob("history_*.json"))
}
plot_history(histories, OUTPUTS_DIR / "training_curves.png")
