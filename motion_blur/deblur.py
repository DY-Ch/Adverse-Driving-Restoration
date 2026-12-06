"""Po-Chung's motion-deblur module (integration entry point).

    deblur_image(img_bgr, method="wiener_patch")  # classical, no weights needed
    deblur_image(img_bgr, method="wg_nafnet")     # needs weights/wg_nafnet.pth

I/O contract: (H, W, 3) uint8 BGR in, (H, W, 3) uint8 BGR out.
"""
import json
import os

import cv2
import numpy as np

from .wiener import WienerParams, wiener_patchwise

_DIR = os.path.dirname(os.path.abspath(__file__))
_WG_CKPT = os.path.join(_DIR, "weights", "wg_nafnet.pth")
_PARAMS = None
_NET = None


def _params() -> WienerParams:
    global _PARAMS
    if _PARAMS is None:
        with open(os.path.join(_DIR, "wiener.json")) as f:
            _PARAMS = WienerParams.from_dict(json.load(f))
    return _PARAMS


def _to_u8_bgr(rgb01: np.ndarray) -> np.ndarray:
    u8 = np.clip(rgb01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)


def deblur_image(img_bgr: np.ndarray, method: str = "wiener_patch", tile: int = 512) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    pr = wiener_patchwise(rgb, _params())
    if method == "wiener_patch":
        return _to_u8_bgr(pr.restored)
    if method != "wg_nafnet":
        raise ValueError(f"unknown method {method!r}")

    if not os.path.isfile(_WG_CKPT):
        raise FileNotFoundError(
            f"{_WG_CKPT} not found. Train it (see README, 'Optional: WG-NAFNet') or use method='wiener_patch'.")
    import torch
    from .nafnet import build_wg_nafnet, pick_device, wg_nafnet_infer

    global _NET
    dev = pick_device()
    if _NET is None:
        _NET = build_wg_nafnet(64, ckpt=_WG_CKPT).eval().to(dev).enable_tlc()
    with torch.no_grad():
        out = wg_nafnet_infer(_NET, rgb, pr.restored, pr.confidence, dev, tile)
    return _to_u8_bgr(out)
