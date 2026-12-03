import os

import cv2
import numpy as np
import torch

from .classical_lowlight import clahe_baseline, clahe_bilateral_proposed
from .zerodce_calibrated import DCENet

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_WEIGHT = os.path.join(_BASE_DIR, "weights", "zerodce_calibrated.pth")
_MODEL_CACHE = None


def enhance_lowlight(img_bgr: np.ndarray, method: str = "zerodce") -> np.ndarray:
    """
    Unified low-light enhancement public interface
    Input : img_bgr (H, W, 3) uint8 BGR
    Output: out_bgr (H, W, 3) uint8 BGR
    """
    if method == "clahe_baseline":
        return clahe_baseline(img_bgr)
    if method == "clahe":
        return clahe_bilateral_proposed(img_bgr)

    global _MODEL_CACHE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _MODEL_CACHE is None:
        model = DCENet().to(device)
        model.load_state_dict(torch.load(_DEFAULT_WEIGHT, map_location=device))
        model.eval()
        _MODEL_CACHE = model

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor_in = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        out = _MODEL_CACHE(tensor_in)
        enhanced = out[0] if isinstance(out, tuple) else out

    out_rgb = (
        enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255.0
    ).astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
