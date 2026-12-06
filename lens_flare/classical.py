"""Classical lens-flare removal: Telea (2004) fast-marching inpainting.

Two variants, both BGR uint8 in -> BGR uint8 out:

- ``telea_baseline``: inpaint every near-saturated pixel (global luminance
  threshold), the standard way Telea inpainting is applied to flare.
- ``flare_aware_telea``: build a flare-specific mask (bright flare region,
  cleaned with opening/closing and dilated, plus faint ghost blobs along the
  light-source -> optical-center line) and keep the saturated light-source
  cores out of the mask so headlights / street lights / signals are preserved.

Thresholds accept an absolute 8-bit value (``200``) or a per-image percentile
(``"p99.5"``). Pixel sizes are defined for a 512-px short side and scaled to the
input resolution.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np


# ---------------------------------------------------------------- baseline --
def telea_mask(img_bgr: np.ndarray, thresh: int = 240, dilate: int = 5, min_area: int = 4) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = np.where(gray >= thresh, 255, 0).astype(np.uint8)
    mask = _remove_small(mask, min_area)
    if dilate > 0:
        mask = cv2.dilate(mask, _disk(dilate))
    return mask


def telea_baseline(img_bgr: np.ndarray, radius: float = 3) -> np.ndarray:
    return cv2.inpaint(img_bgr, telea_mask(img_bgr), radius, cv2.INPAINT_TELEA)


# ------------------------------------------------------------- flare-aware --
@dataclass
class FlareAwareParams:
    flare_thresh: object = 200      # bright flare candidates
    open: float = 1                 # morphology radii (px @ 512)
    close: float = 3
    flare_dilate: float = 4
    core_thresh: object = 250       # saturated light-source cores (kept)
    core_margin: float = 2
    core_min_area: float = 4
    max_sources: int = 8
    ghost_thresh: object = 120      # faint reflective ghosts
    ghost_band: float = 6
    ghost_tmin: float = 0.3         # p(t) = source + t * (center - source); t = 2 is the mirror point
    ghost_tmax: float = 2.3
    ghost_min_area: float = 6
    ghost_max_area: float = 800
    ghost_dilate: float = 2
    center: tuple = None            # optical center (x, y); default = image center (assumption)
    radius: float = 3               # Telea inpaint radius (px @ 512)
    autoscale: bool = True


def flare_aware_mask(img_bgr: np.ndarray, p: FlareAwareParams = FlareAwareParams()) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    s = min(h, w) / 512.0 if p.autoscale else 1.0
    lum = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    t_flare, t_core, t_ghost = (_thresh(t, lum) for t in (p.flare_thresh, p.core_thresh, p.ghost_thresh))

    # 1-3: flare region, cleaned and dilated
    flare = np.where(lum >= t_flare, 255, 0).astype(np.uint8)
    flare = cv2.morphologyEx(flare, cv2.MORPH_OPEN, _disk(p.open * s))
    flare = cv2.morphologyEx(flare, cv2.MORPH_CLOSE, _disk(p.close * s))
    flare = cv2.dilate(flare, _disk(p.flare_dilate * s))

    # light-source cores (protected)
    cores = _remove_small(np.where(lum >= t_core, 255, 0).astype(np.uint8), max(1, int(p.core_min_area * s * s)))
    n, _, stats, cents = cv2.connectedComponentsWithStats(cores, connectivity=8)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[: p.max_sources] + 1
    sources = [tuple(cents[i]) for i in order]
    protect = cv2.dilate(cores, _disk(p.core_margin * s))

    # 4: ghosts along the source -> optical-center line
    cx, cy = p.center if p.center else (w / 2.0, h / 2.0)
    band = np.zeros((h, w), np.uint8)
    for sx, sy in sources:
        p0 = (int(round(sx + p.ghost_tmin * (cx - sx))), int(round(sy + p.ghost_tmin * (cy - sy))))
        p1 = (int(round(sx + p.ghost_tmax * (cx - sx))), int(round(sy + p.ghost_tmax * (cy - sy))))
        cv2.line(band, p0, p1, 255, max(1, int(round(2 * p.ghost_band * s))))
    ghost = np.where((lum >= t_ghost) & (band > 0) & (flare == 0) & (protect == 0), 255, 0).astype(np.uint8)
    ghost = cv2.morphologyEx(ghost, cv2.MORPH_OPEN, _disk(p.open * s))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(ghost, connectivity=8)
    area = st2[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n2, bool)
    keep[1:] = (area >= p.ghost_min_area * s * s) & (area <= p.ghost_max_area * s * s)
    ghost = cv2.dilate(np.where(keep[lab2], 255, 0).astype(np.uint8), _disk(p.ghost_dilate * s))

    # 5: combine, keep cores out
    return cv2.bitwise_and(cv2.bitwise_or(flare, ghost), cv2.bitwise_not(protect))


def flare_aware_telea(img_bgr: np.ndarray, p: FlareAwareParams = FlareAwareParams(), **overrides) -> np.ndarray:
    if overrides:
        p = replace(p, **overrides)
    s = min(img_bgr.shape[:2]) / 512.0 if p.autoscale else 1.0
    return cv2.inpaint(img_bgr, flare_aware_mask(img_bgr, p), p.radius * s, cv2.INPAINT_TELEA)


# ----------------------------------------------------------------- helpers --
def _thresh(spec, lum):
    if isinstance(spec, str) and spec.strip().lower().startswith("p"):
        return float(np.percentile(lum, float(spec.strip()[1:])))
    return float(spec)


def _disk(r):
    r = max(int(round(r)), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _remove_small(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)
