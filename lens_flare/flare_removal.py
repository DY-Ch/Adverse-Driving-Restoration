"""Chin-Ying's lens-flare removal module (integration entry point).

    remove_flare(img_bgr)                               # default: Flare7K++ Uformer
    remove_flare(img_bgr, method="telea")               # classical baseline
    remove_flare(img_bgr, method="flare_aware_telea")   # classical, flare-aware mask
    remove_flare(img_bgr, method="flare7kpp_region")    # Uformer fine-tuned with region-weighted loss

The default can also be switched without code changes, e.g.
    LENS_FLARE_METHOD=flare_aware_telea python run_cascade_pipeline.py --dataset both

I/O contract: (H, W, 3) uint8 BGR in, (H, W, 3) uint8 BGR out.

Model weights are not committed (team rule for files > 50 MB). They are
downloaded from Google Drive into lens_flare/weights/ on first use, or
manually with:  python -m lens_flare.download_weights
"""
import os

import cv2
import numpy as np

from .classical import flare_aware_telea, telea_baseline

METHODS = ("flare7kpp", "flare7kpp_region", "telea", "flare_aware_telea")
DEFAULT_METHOD = os.environ.get("LENS_FLARE_METHOD", "flare7kpp")

_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(_DIR, "weights")
# name -> (local file, Google Drive file id, whether the Drive file is a zip archive)
CHECKPOINTS = {
    # Released Flare7K++ checkpoint (Dai et al., NeurIPS 2022 / TPAMI), link from github.com/ykdai/Flare7K
    "flare7kpp": ("flare7kpp.pth", "17AX9BJ-GS0in9Ey7vw3BVPISm67Rpzho", True),
    # Flare7K++ fine-tuned with the region-weighted loss
    "flare7kpp_region": ("flare7kpp_region.pth", "1GLtP3QKqtSXiKU1w5kPIc1Yah03pjChG", False),
}
_MODELS = {}


def remove_flare(img_bgr: np.ndarray, method: str = DEFAULT_METHOD) -> np.ndarray:
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError(f"expected (H, W, 3) uint8 BGR, got {img_bgr.shape} {img_bgr.dtype}")
    if method == "telea":
        return telea_baseline(img_bgr)
    if method == "flare_aware_telea":
        return flare_aware_telea(img_bgr)
    if method in CHECKPOINTS:
        return _uformer_remove(img_bgr, method)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


# ------------------------------------------------------------------ Uformer --
def _device():
    import torch
    forced = os.environ.get("LENS_FLARE_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load(method):
    if method in _MODELS:
        return _MODELS[method]
    path = ensure_weights(method)
    import torch
    from .uformer_arch import Uformer

    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "params_ema" in state:
        state = state["params_ema"]
    elif isinstance(state, dict) and "params" in state:
        state = state["params"]
    net = Uformer(img_size=512, img_ch=3, output_ch=6)
    net.load_state_dict(state)
    dev = _device()
    _MODELS[method] = (net.eval().to(dev), dev)
    return _MODELS[method]


def _uformer_remove(img_bgr, method):
    """Flare7K++ large-image inference (same procedure as Flare7K's test_large.py --flare7kpp):
    run the network on 512-px windows of the image resized to a 512-px short side, blend the
    overlapping windows, then transfer the predicted flare back to full resolution."""
    import torch
    from PIL import Image, ImageChops

    net, dev = _load(method)
    merge = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    small = _resize_short(merge, 512)
    x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0).permute(2, 0, 1)
    with torch.no_grad():
        out = _windowed(net, x, dev)
    deflare = out[:3].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    deflare = Image.fromarray((deflare * 255).astype(np.uint8))
    flare = ImageChops.difference(merge.resize(deflare.size), deflare)
    result = ImageChops.difference(merge, flare.resize(merge.size, resample=Image.BICUBIC))
    return cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR)


def _resize_short(img, target):
    w, h = img.size
    if w < h:
        return img.resize((target, int(target / (w / h))))
    return img.resize((int(target * (w / h)), target))


def _windowed(net, x, dev, size=512, step=256):
    import torch

    _, H, W = x.shape
    horizontal = W > size
    length = W if horizontal else H
    segments, ends = [], []
    for end in range(size, length + step, step):
        end = min(end, length)
        ends.append(end)
        crop = x[:, :, end - size:end] if horizontal else x[:, end - size:end, :]
        segments.append(net(crop.unsqueeze(0).to(dev)).squeeze(0))
    overlaps = [0] + [prev - cur + size for prev, cur in zip(ends[:-1], ends[1:])]
    for i in range(1, len(segments)):
        ov = overlaps[i]
        alpha = torch.linspace(0, 1, steps=ov, device=dev)
        if horizontal:
            a = alpha.view(1, 1, -1)
            segments[i][:, :, :ov] = a * segments[i][:, :, :ov] + (1 - a) * segments[i - 1][:, :, -ov:]
        else:
            a = alpha.view(1, -1, 1)
            segments[i][:, :ov, :] = a * segments[i][:, :ov, :] + (1 - a) * segments[i - 1][:, -ov:, :]
    if horizontal:
        parts = [s[:, :, :-ov] for s, ov in zip(segments[:-1], overlaps[1:])] + [segments[-1]]
        return torch.cat(parts, dim=2)
    parts = [s[:, :-ov, :] for s, ov in zip(segments[:-1], overlaps[1:])] + [segments[-1]]
    return torch.cat(parts, dim=1)


# ------------------------------------------------------------------ weights --
def ensure_weights(method: str) -> str:
    fname, drive_id, is_zip = CHECKPOINTS[method]
    path = os.path.join(WEIGHTS_DIR, fname)
    if os.path.isfile(path):
        return path
    if not drive_id:
        raise FileNotFoundError(
            f"{path} not found and no download link is configured for {method!r}. "
            f"Place the checkpoint there manually, or use method='flare7kpp'.")
    _download(drive_id, path, is_zip)
    return path


def _fetch(url, dst):
    """Download url -> dst. Uses certifi's CA bundle when available and falls back to curl
    (python.org builds on macOS often ship without system certificates)."""
    import shutil
    import ssl
    import subprocess
    import urllib.request

    try:
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = None
        with urllib.request.urlopen(url, timeout=120, context=ctx) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except Exception:  # noqa: BLE001
        if shutil.which("curl") is None:
            raise
        subprocess.run(["curl", "-fsSL", "-o", dst, url], check=True)


def _download(drive_id, path, is_zip):
    import shutil
    import zipfile

    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"
    tmp = path + ".part"
    print(f"[lens_flare] downloading {os.path.basename(path)} ...")
    try:
        _fetch(url, tmp)
        if is_zip:
            with zipfile.ZipFile(tmp) as z:
                member = next(m for m in z.namelist() if m.endswith(".pth"))
                with z.open(member) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            os.remove(tmp)
        else:
            os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(
            f"Download failed ({e}). Open https://drive.google.com/file/d/{drive_id}/view in a browser, "
            f"download it{' and extract the .pth file' if is_zip else ''}, and save it as {path}") from e
