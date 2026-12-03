import cv2
import numpy as np


def clahe_baseline(
    img_bgr: np.ndarray, clip_limit: float = 2.0, grid_size: tuple = (8, 8)
) -> np.ndarray:
    """
    Baseline 1: Standard CIELAB CLAHE (performs histogram equalization only on the L* channel without post-processing denoising)
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l_enhanced = clahe.apply(l)

    lab_enhanced = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def clahe_bilateral_proposed(
    img_bgr: np.ndarray,
    clip_limit: float = 3.0,
    grid_size: tuple = (8, 8),
    gamma: float = 0.65,
    d: int = 7,
    sigma_color_l: float = 35.0,
    sigma_color_ab: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Step 1: Apply gentle Gamma dynamic range brightening + CLAHE local contrast enhancement on the extremely dark L* channel
    l_gamma = np.power(l.astype(np.float32) / 255.0, gamma) * 255.0
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l_clahe = clahe.apply(l_gamma.astype(np.uint8))

    # Step 2: Apply bilateral filtering to remove shadow noise while preserving edges
    l_denoised = cv2.bilateralFilter(
        l_clahe, d=d, sigmaColor=sigma_color_l, sigmaSpace=sigma_space
    )
    a_denoised = cv2.bilateralFilter(
        a, d=d, sigmaColor=sigma_color_ab, sigmaSpace=sigma_space
    )
    b_denoised = cv2.bilateralFilter(
        b, d=d, sigmaColor=sigma_color_ab, sigmaSpace=sigma_space
    )

    lab_restored = cv2.merge((l_denoised, a_denoised, b_denoised))
    return cv2.cvtColor(lab_restored, cv2.COLOR_LAB2BGR)
