import os

import cv2
import numpy as np


def resize_to_target(
    img: np.ndarray, target_w: int = 1440, target_h: int = 1080
) -> np.ndarray:
    """Center-crop while preserving a 4:3 aspect ratio and resize to 1440x1080 to avoid distortion"""
    h, w = img.shape[:2]
    target_ratio = target_w / target_h
    curr_ratio = w / h

    if curr_ratio > target_ratio:
        new_w = int(h * target_ratio)
        start_x = (w - new_w) // 2
        img = img[:, start_x : start_x + new_w]
    elif curr_ratio < target_ratio:
        new_h = int(w / target_ratio)
        start_y = (h - new_h) // 2
        img = img[start_y : start_y + new_h, :]

    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


def apply_low_light(img_float: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Step 1: Simulate nighttime low light and nonlinear dynamic range compression"""
    gamma = rng.uniform(1.85, 2.35)
    gain = rng.uniform(0.18, 0.28)
    dark = np.power(np.clip(img_float, 0.0, 1.0), gamma) * gain

    # Simulate subtle nighttime streetlight/ambient color temperature shift (BGR)
    wb_shift = np.array(
        [rng.uniform(0.92, 1.05), rng.uniform(0.96, 1.02), rng.uniform(0.95, 1.08)],
        dtype=np.float32,
    )
    return np.clip(dark * wb_shift, 0.0, 1.0)


def generate_procedural_flare(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Built-in physical optical flare generator (bright core + diffraction spikes + symmetric axial chromatic ghosting)"""
    flare = np.zeros((h, w, 3), dtype=np.float32)
    y_grid, x_grid = np.ogrid[:h, :w]

    # Place light source in upper-middle frame (simulating oncoming headlights or streetlights)
    lx = rng.uniform(0.20 * w, 0.80 * w)
    ly = rng.uniform(0.15 * h, 0.45 * h)

    # Randomly choose warm yellow streetlight or cool white LED headlight tint (BGR)
    if rng.random() < 0.5:
        tint = np.array([0.65, 0.88, 1.00], dtype=np.float32)  # Warm yellow light
    else:
        tint = np.array([1.00, 0.94, 0.85], dtype=np.float32)  # Cool white light

    dist_sq = (x_grid - lx) ** 2 + (y_grid - ly) ** 2

    # 1. Multi-layer glow (Core + Halo)
    core = np.exp(-dist_sq / (2.0 * (0.018 * w) ** 2)) * 1.4
    halo = np.exp(-dist_sq / (2.0 * (0.085 * w) ** 2)) * 0.45
    flare += (core + halo)[..., None] * tint

    # 2. Lens aperture diffraction spikes (6 rays)
    spikes = np.zeros((h, w), dtype=np.float32)
    base_angle = rng.uniform(0, np.pi / 3)
    spike_len = rng.uniform(0.22 * w, 0.35 * w)
    for k in range(6):
        theta = base_angle + k * (np.pi / 3)
        x2 = int(lx + spike_len * np.cos(theta))
        y2 = int(ly + spike_len * np.sin(theta))
        cv2.line(
            spikes, (int(lx), int(ly)), (x2, y2), 1.0, thickness=2, lineType=cv2.LINE_AA
        )
    spikes = cv2.GaussianBlur(spikes, (0, 0), sigmaX=3.5)
    radial_decay = np.exp(-dist_sq / (2.0 * (0.14 * w) ** 2))
    flare += (spikes * radial_decay * 0.85)[..., None] * tint

    # 3. Symmetric chromatic lens ghosting across the image center
    cx, cy = w / 2.0, h / 2.0
    ghost_colors = [
        np.array([0.8, 0.4, 0.9], dtype=np.float32),
        np.array([0.4, 0.9, 0.6], dtype=np.float32),
        np.array([0.9, 0.7, 0.3], dtype=np.float32),
    ]
    for idx, t in enumerate([0.45, 0.85, 1.25]):
        gx = cx + t * (cx - lx)
        gy = cy + t * (cy - ly)
        radius = rng.uniform(0.015 * w, 0.035 * w)
        g_dist = np.sqrt((x_grid - gx) ** 2 + (y_grid - gy) ** 2)
        ring = np.exp(-((g_dist - radius * 0.7) ** 2) / (2.0 * (radius * 0.35) ** 2))
        flare += (ring * 0.18)[..., None] * ghost_colors[idx % len(ghost_colors)]

    return np.clip(flare, 0.0, 1.0)


def add_lens_flare(
    img_float: np.ndarray, flare_files: list, rng: np.random.Generator
) -> np.ndarray:
    """Step 2: Composite real Flare7K layers or physically generated flare (Screen / Additive blending)"""
    h, w = img_float.shape[:2]
    if flare_files:
        fpath = flare_files[rng.integers(0, len(flare_files))]
        flare_img = cv2.imread(fpath)
        flare_img = (
            cv2.resize(flare_img, (w, h), interpolation=cv2.INTER_LINEAR).astype(
                np.float32
            )
            / 255.0
        )
        if rng.random() < 0.5:
            flare_img = cv2.flip(flare_img, 1)
        flare_layer = flare_img * rng.uniform(0.65, 0.95)
    else:
        flare_layer = generate_procedural_flare(h, w, rng)

    # Screen blending avoids hard highlight clipping distortion
    blended = 1.0 - (1.0 - img_float) * (1.0 - np.clip(flare_layer, 0.0, 1.0))
    return np.clip(blended, 0.0, 1.0)


def apply_motion_blur(img_float: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Step 3: Apply directional linear motion blur from vehicle or handheld movement"""
    ksize = int(rng.integers(15, 29))
    if ksize % 2 == 0:
        ksize += 1
    angle_deg = rng.uniform(
        -15.0, 15.0
    )  # Dominant driving and horizontal translation angle

    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    center = ksize // 2
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad) * center
    dy = np.sin(rad) * center

    p1 = (int(round(center - dx)), int(round(center - dy)))
    p2 = (int(round(center + dx)), int(round(center + dy)))
    cv2.line(kernel, p1, p2, 1.0, thickness=1, lineType=cv2.LINE_AA)
    kernel /= max(kernel.sum(), 1e-6)

    blurred = cv2.filter2D(img_float, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    return np.clip(blurred, 0.0, 1.0)


def add_sensor_noise(img_float: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Step 4: Simulate CMOS sensor Poisson shot noise + Gaussian readout noise"""
    shot_peak = rng.uniform(90.0, 150.0)
    noisy = (
        rng.poisson(np.clip(img_float, 0.0, 1.0) * shot_peak).astype(np.float32)
        / shot_peak
    )
    read_sigma = rng.uniform(0.012, 0.022)
    noisy += rng.normal(0.0, read_sigma, size=img_float.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_dir = os.path.join(root_dir, "custom_dataset", "compound_synth")
    raw_dir = os.path.join(base_dir, "raw_clean")
    flare_dir = os.path.join(base_dir, "flare_templates")
    high_dir = os.path.join(base_dir, "high")
    low_dir = os.path.join(base_dir, "low")

    for d in [raw_dir, flare_dir, high_dir, low_dir]:
        os.makedirs(d, exist_ok=True)

    valid_exts = (".jpg", ".jpeg", ".png")
    raw_files = sorted(
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if f.lower().endswith(valid_exts)
    )

    if not raw_files:
        print(
            f"No clean daytime source images found! Please place daytime street images in:\n  {raw_dir}"
        )
        return

    flare_files = sorted(
        os.path.join(flare_dir, f)
        for f in os.listdir(flare_dir)
        if f.lower().endswith(valid_exts)
    )

    # Clear previous outputs to prevent stale files
    for out_dir in (high_dir, low_dir):
        for old_f in os.listdir(out_dir):
            if old_f.lower().endswith(valid_exts):
                os.remove(os.path.join(out_dir, old_f))

    mode_str = (
        f"external flare layers ({len(flare_files)} images)"
        if flare_files
        else "built-in physical spike + ghost generator"
    )
    print(
        f"Starting semi-synthetic triple-degradation dataset generation for {len(raw_files)} source images | Flare source: {mode_str}"
    )

    rng = np.random.default_rng(seed=253)

    for idx, fpath in enumerate(raw_files, start=1):
        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            continue

        gt_bgr = resize_to_target(img_bgr, target_w=1440, target_h=1080)
        gt_float = gt_bgr.astype(np.float32) / 255.0

        # Physical forward degradation pipeline: low light -> lens flare -> motion blur -> sensor noise
        deg = apply_low_light(gt_float, rng)
        deg = add_lens_flare(deg, flare_files, rng)
        deg = apply_motion_blur(deg, rng)
        deg = add_sensor_noise(deg, rng)

        deg_bgr = (deg * 255.0).round().astype(np.uint8)

        out_name = f"synth_{idx:02d}.jpg"
        cv2.imwrite(
            os.path.join(high_dir, out_name), gt_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        cv2.imwrite(
            os.path.join(low_dir, out_name), deg_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

    print(
        f"Synthesis complete! Saved to:\n  GT       : {high_dir}\n  Degraded : {low_dir}"
    )


if __name__ == "__main__":
    main()
