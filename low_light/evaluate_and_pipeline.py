import os
import time

import cv2
import numpy as np
from classical_lowlight import clahe_baseline, clahe_bilateral_proposed
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from ultralytics import YOLO
from zerodce_calibrated import ZeroDCEInferencer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)


def _resolve_path(path: str) -> str:
    """Resolve relative paths cleanly against CWD, ROOT_DIR, or SCRIPT_DIR."""
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.normpath(path)
    root_candidate = os.path.join(ROOT_DIR, path)
    if os.path.exists(root_candidate):
        return os.path.normpath(root_candidate)
    script_candidate = os.path.join(SCRIPT_DIR, path)
    if os.path.exists(script_candidate):
        return os.path.normpath(script_candidate)
    return os.path.normpath(root_candidate)


# =========================================================================
# Standard Stage 2 Interface for Teammates (Cascaded Pipeline: Stage 1 -> Stage 2 -> Stage 3)
# =========================================================================
def run_lowlight_stage(
    img_bgr: np.ndarray,
    method: str = "calibrated_zerodce",
    zerodce_inferencer: ZeroDCEInferencer = None,
) -> np.ndarray:
    """
    Receives the BGR image from Stage 1 (Chin-Ying Lin's glare suppression output),
    performs low-light enhancement and denoising, and outputs the BGR image to Stage 3 (Po-Chung Hsieh's deblurring module).
    """
    if method == "clahe":
        return clahe_baseline(img_bgr)
    elif method == "bilateral_clahe":
        return clahe_bilateral_proposed(img_bgr)
    elif method in ["zerodce", "calibrated_zerodce"]:
        assert zerodce_inferencer is not None, (
            "A ZeroDCEInferencer with loaded weights must be passed in"
        )
        return zerodce_inferencer.enhance_bgr(img_bgr)
    else:
        raise ValueError(f"Unknown method: {method}")


# =========================================================================
# Batch Evaluation and Downstream YOLOv8m Verification
# =========================================================================
def evaluate_dataset(
    low_dir: str = "lol_dataset/eval15/low",
    high_dir: str = "lol_dataset/eval15/high",
    save_vis_dir: str = "outputs/eval15_comparisons",
    weights_base: str = "weights/zerodce_baseline.pth",
    weights_cal: str = "weights/zerodce_calibrated.pth",
    dataset_label: str = "Dataset",
):
    low_dir = _resolve_path(low_dir)
    high_dir = _resolve_path(high_dir)
    save_vis_dir = os.path.normpath(
        os.path.join(ROOT_DIR, save_vis_dir)
        if not os.path.isabs(save_vis_dir)
        else save_vis_dir
    )
    weights_base = _resolve_path(weights_base)
    weights_cal = _resolve_path(weights_cal)

    os.makedirs(save_vis_dir, exist_ok=True)
    yolo = YOLO(
        _resolve_path("yolov8m.pt")
        if os.path.exists(_resolve_path("yolov8m.pt"))
        else "yolov8m.pt"
    )
    target_classes = [0, 1, 2, 9]  # person, bicycle, car, traffic light

    methods = {
        "1_Raw_LowLight": lambda x: x,
        "2_CLAHE_Baseline": clahe_baseline,
        "3_Bilateral_CLAHE": clahe_bilateral_proposed,
    }

    if os.path.exists(weights_base):
        base_inf = ZeroDCEInferencer(weights_path=weights_base)
        methods["4_ZeroDCE_Base"] = base_inf.enhance_bgr
    else:
        print(f"[Warning] Baseline weights not found at: {weights_base}")

    if os.path.exists(weights_cal):
        cal_inf = ZeroDCEInferencer(weights_path=weights_cal)
        methods["5_ZeroDCE_Calib"] = cal_inf.enhance_bgr
    else:
        print(f"[Warning] Calibrated weights not found at: {weights_cal}")

    records = {
        name: {"PSNR": [], "SSIM": [], "FPS": [], "Detections": [], "Conf": []}
        for name in methods
    }

    valid_exts = (".jpg", ".jpeg", ".png")
    low_paths = (
        sorted(
            os.path.join(low_dir, f)
            for f in os.listdir(low_dir)
            if f.lower().endswith(valid_exts)
        )
        if os.path.isdir(low_dir)
        else []
    )

    if not low_paths:
        print(f"[Error] No images found in: {low_dir}")
        return

    print(
        f"\n>>> [{dataset_label}] Starting evaluation on {len(low_paths)} test images from {low_dir}..."
    )
    for low_path in low_paths:
        fname = os.path.basename(low_path)
        high_path = os.path.join(high_dir, fname)

        low_bgr = cv2.imread(low_path)
        gt_bgr = cv2.imread(high_path) if os.path.exists(high_path) else None

        vis_panels = []
        for name, fn in methods.items():
            t0 = time.perf_counter()
            restored = fn(low_bgr)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            records[name]["FPS"].append(1000.0 / max(elapsed_ms, 1e-5))

            if gt_bgr is not None:
                records[name]["PSNR"].append(psnr(gt_bgr, restored, data_range=255))
                records[name]["SSIM"].append(
                    ssim(gt_bgr, restored, channel_axis=2, data_range=255)
                )

            preds = yolo(restored, classes=target_classes, conf=0.25, verbose=False)[0]
            num_det = len(preds.boxes)
            avg_conf = float(preds.boxes.conf.mean()) if num_det > 0 else 0.0
            records[name]["Detections"].append(num_det)
            records[name]["Conf"].append(avg_conf)

            annotated = preds.plot()
            cv2.putText(
                annotated,
                name,
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 255),
                2,
            )
            vis_panels.append(annotated)

        if gt_bgr is not None:
            gt_labeled = gt_bgr.copy()
            cv2.putText(
                gt_labeled,
                "6_Ground_Truth",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2,
            )
            vis_panels.append(gt_labeled)

        combined_vis = np.hstack(vis_panels)
        cv2.imwrite(os.path.join(save_vis_dir, f"compare_{fname}"), combined_vis)

    print(f"\n[{dataset_label}] Results Summary")
    print("=" * 82)
    print(
        f"{'Method':<22} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'FPS':<8} | {'Total Det':<10} | {'Avg Conf':<8}"
    )
    print("-" * 82)
    for name, vals in records.items():
        mean_psnr = f"{np.mean(vals['PSNR']):.2f}" if vals["PSNR"] else "N/A"
        mean_ssim = f"{np.mean(vals['SSIM']):.4f}" if vals["SSIM"] else "N/A"
        mean_fps = f"{np.mean(vals['FPS']):.1f}"
        tot_det = f"{np.sum(vals['Detections'])}"
        mean_conf = f"{np.mean(vals['Conf']):.3f}"
        print(
            f"{name:<22} | {mean_psnr:<10} | {mean_ssim:<8} | {mean_fps:<8} | {tot_det:<10} | {mean_conf:<8}"
        )
    print("=" * 82)
    print(f"Visual comparison images saved to: {save_vis_dir}{os.sep}")


if __name__ == "__main__":
    # 1. Public Benchmark: LOL-eval15 (15 indoor/outdoor paired images)
    evaluate_dataset(
        low_dir="lol_dataset/eval15/low",
        high_dir="lol_dataset/eval15/high",
        save_vis_dir="outputs/eval15_comparisons",
        dataset_label="Public Benchmark: LOL-eval15",
    )

    # 2. Custom Real-World Nighttime Driving Dataset (20 paired 1440x1080 images)
    evaluate_dataset(
        low_dir="custom_dataset/low_light_paired/low_1080p",
        high_dir="custom_dataset/low_light_paired/high_1080p",
        save_vis_dir="outputs/custom_lowlight_comparisons",
        dataset_label="Custom Nighttime Paired (1440x1080)",
    )
