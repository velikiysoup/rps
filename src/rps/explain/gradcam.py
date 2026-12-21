from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from rps.config import RESCALE_SIZE
from rps.data.transforms import get_transform
from rps.data.dataset import load_image

def get_target_layer(model, name):
    return model.conv5[0]

def show_gradcam_grid(
    model,
    image_paths,
    target_layers,
    class_names,
    target_class,
    transform,
    device='cpu',
    colormap='jet',
    ncols=4,
    show=False,
):
    """Показывает сетку Grad-CAM для списка изображений."""
    model.eval()
    model.to(device)
    n = len(image_paths)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(ncols * 5, nrows * 3))
    axes = np.array(axes).reshape(nrows, ncols * 2)

    if isinstance(target_class, str):
        target_class = class_names.index(target_class)
    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    for i, path in enumerate(image_paths):
        r, c = divmod(i, ncols)
        c *= 2

        image = load_image(path).convert('RGB')
        rgb_img = np.array(image) / 255.0
        input_tensor = transform(image).unsqueeze(0).to(device)

        with GradCAM(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
        vis = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, colormap=colormap)

        with torch.no_grad():
            probs = torch.softmax(model(input_tensor), dim=1)[0].cpu()
        pred_idx = probs.argmax().item()

        axes[r, c].imshow(rgb_img)
        axes[r, c].set_title(f"{Path(path).name}", fontsize=8)
        axes[r, c].axis('off')

        axes[r, c + 1].imshow(vis)
        axes[r, c + 1].set_title(
            f"{class_names[pred_idx]} ({probs[pred_idx]:.1%})", fontsize=8
        )
        axes[r, c + 1].axis('off')

    # Прячем пустые ячейки
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c * 2].axis('off')
        axes[r, c * 2 + 1].axis('off')

    plt.tight_layout()
    if show:
        plt.show()
    return fig
