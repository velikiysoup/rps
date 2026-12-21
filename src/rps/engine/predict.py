import numpy as np
import torch
from rps.data.dataset import load_image
from rps.data.transforms import get_transform

def predict(model, test_loader):
    with torch.no_grad():
        logits = []
        model.eval()

        for inputs in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs).cpu()
            logits.append(outputs)

    probs = nn.functional.softmax(torch.cat(logits), dim=-1).numpy()
    return probs

@torch.inference_mode()
def predict_paths(model, paths, device):
    model.eval().to(device)
    tf = get_transform("test")
    x = torch.stack([tf(load_image(p)) for p in paths]).to(device)
    return torch.softmax(model(x), dim=1).cpu().numpy()
