import numpy as np
import torch

def focus_map(model, img, class_idx):
    model.eval()
    x = img.unsqueeze(0).clone().detach().requires_grad_(True)
    score = model(x)[0, class_idx]
    model.zero_grad()
    score.backward()  # Find pixel gradients for the chosen class

    heat = x.grad.detach().abs().max(dim=1)[0].squeeze(0).cpu().numpy()
    return (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)  # Scale to 0..1
