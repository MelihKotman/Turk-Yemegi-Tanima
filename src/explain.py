"""Grad-CAM: ağın karar verirken görüntünün neresine baktığını gösterir.

Referans: Selvaraju ve ark., ICCV 2017, DOI: 10.1109/ICCV.2017.74
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.acts = None
        self.grads = None
        self._h = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def close(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.model(x)
            idx = int(out.argmax(1)) if class_idx is None else class_idx
            out[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam -= cam.min()
        return cam / (cam.max() + 1e-8)


def overlay_heatmap(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3]
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    mix = (1 - alpha) * base + alpha * heat
    return Image.fromarray(np.uint8(np.clip(mix, 0, 1) * 255))
