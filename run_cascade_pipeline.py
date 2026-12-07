import os
import time

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from ultralytics import YOLO

from low_light.interface import enhance_lowlight

from lens_flare.flare_removal import remove_flare
from motion_blur.deblur import deblur_image


DEBLUR_METHOD = "wg_nafnet"  # or "wiener_patch" (no weights needed)


def estimate_noise_sigma(img_bgr: np.ndarray) -> float:
    """Immerkaer (1996) fast 3x3 Laplacian estimator for uncorrelated pixel noise std."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    h, w = gray.shape
    return float(
        np.sum(np.abs(cv2.filter2D(gray, -1, kernel)))
        * np.sqrt(0.5 * np.pi)
        / (6.0 * max((w - 2) * (h - 2), 1))
    )


def run_cascade(
    img_bgr: np.ndarray,
    order: tuple = ("flare", "lowlight", "deblur"),
    flare_method: str | None = None,
    lowlight_method: str = "zerodce",
    deblur_method: str = DEBLUR_METHOD,
    noise_gate_thresh: float = 5.0,
) -> np.ndarray:
    """Chain the three restoration modules in the specified order (supports ablation experiments)."""
    out = img_bgr.copy()
    for step in order:
        if step == "flare":
            out = (
                remove_flare(out)
                if flare_method is None
                else remove_flare(out, method=flare_method)
            )
        elif step == "lowlight":
            out = enhance_lowlight(out, method=lowlight_method)
        elif step == "deblur":
            # Prevent WG-NAFNet SimpleGate+TLC activation blow-up on extreme high-frequency synthetic shot noise
            if (
                deblur_method == "wg_nafnet"
                and estimate_noise_sigma(out) > noise_gate_thresh
            ):
                out = cv2.GaussianBlur(out, (5, 5), 1.0)
            out = deblur_image(out, method=deblur_method)
    return out


def evaluate_pipeline(
    low_dir: str = "custom_dataset/compound_all3/low",
    high_dir: str = "custom_dataset/compound_all3/none",
    save_vis_dir: str = "outputs/cascade_eval",
    mode: str = "default",
):
    low_dir = os.path.normpath(low_dir)
    high_dir = os.path.normpath(high_dir)
    save_vis_dir = os.path.normpath(save_vis_dir)

    os.makedirs(save_vis_dir, exist_ok=True)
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
        print(f"No test images found: {low_dir}")
        return

    has_gt = os.path.isdir(high_dir)
    high_paths = [
        os.path.join(high_dir, os.path.basename(lp)) if has_gt else None
        for lp in low_paths
    ]
    if has_gt:
        has_gt = all(os.path.isfile(hp) for hp in high_paths)

    yolo = YOLO("yolov8m.pt")
    road_classes = [
        0,
        1,
        2,
        3,
        5,
        7,
        9,
        11,
    ]  # person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign

    pipelines = {
        "1_Raw_Input": lambda x: x,
        "2_LowLight_Only": lambda x: enhance_lowlight(x, method="zerodce"),
        "3_Cascade_FlareFirst": lambda x: run_cascade(
            x, order=("flare", "lowlight", "deblur")
        ),
        "4_Cascade_LightFirst": lambda x: run_cascade(
            x, order=("lowlight", "flare", "deblur")
        ),
    }
    if mode == "full":
        pipelines["5_Cascade_Classical"] = lambda x: run_cascade(
            x,
            order=("flare", "lowlight", "deblur"),
            flare_method="flare_aware_telea",
            lowlight_method="clahe",
            deblur_method="wiener_patch",
        )
        pipelines["6_Cascade_DeblurFirst"] = lambda x: run_cascade(
            x, order=("deblur", "flare", "lowlight")
        )

    stats = {
        name: {"psnr": [], "ssim": [], "time": [], "dets": 0, "confs": []}
        for name in pipelines
    }

    print(
        f"Running evaluation on {len(low_paths)} images from {low_dir} (GT available: {has_gt})..."
    )
    for lp, hp in zip(low_paths, high_paths):
        img_low = cv2.imread(lp)
        img_gt = cv2.imread(hp) if (has_gt and hp is not None) else None
        fname = os.path.basename(lp)
        vis_panels = []

        for name, fn in pipelines.items():
            t0 = time.perf_counter()
            out = fn(img_low)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            stats[name]["time"].append(elapsed)

            if img_gt is not None:
                stats[name]["psnr"].append(compute_psnr(img_gt, out, data_range=255))
                stats[name]["ssim"].append(
                    compute_ssim(img_gt, out, channel_axis=2, data_range=255)
                )

            res = yolo(out, classes=road_classes, verbose=False)[0]
            stats[name]["dets"] += len(res.boxes)
            if len(res.boxes) > 0:
                stats[name]["confs"].extend(res.boxes.conf.cpu().numpy().tolist())

            annotated = res.plot()
            cv2.putText(
                annotated,
                f"{name} (Dets: {len(res.boxes)})",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                2,
            )
            vis_panels.append(annotated)

        cols = 3 if len(vis_panels) > 4 else 2
        rows = [
            np.hstack(vis_panels[i : i + cols])
            for i in range(0, len(vis_panels), cols)
        ]
        cv2.imwrite(
            os.path.join(save_vis_dir, f"vis_{fname}"),
            np.vstack(rows),
        )

    print("\n" + "=" * 84)
    print(
        f"{'Pipeline':<22} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'FPS':<8} | {'Total Det':<10} | {'Avg Conf':<8}"
    )
    print("-" * 84)
    for name, s in stats.items():
        psnr_str = f"{np.mean(s['psnr']):.2f}" if s["psnr"] else "N/A"
        ssim_str = f"{np.mean(s['ssim']):.4f}" if s["ssim"] else "N/A"
        fps_str = f"{1.0 / np.mean(s['time']):.1f}"
        conf_str = f"{np.mean(s['confs']):.3f}" if s["confs"] else "0.000"
        print(
            f"{name:<22} | {psnr_str:<10} | {ssim_str:<8} | {fps_str:<8} | {s['dets']:<10} | {conf_str:<8}"
        )
    print("=" * 84)
    print(f"Visual comparisons saved to: {save_vis_dir}{os.sep}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate Adverse Driving Restoration Pipeline"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="real",
        choices=["real", "synth", "both"],
        help="Select dataset: real (real nighttime photos), synth (semi-synthetic pairs), both (run both)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="default",
        choices=["default", "full"],
        help="default: 4 pipelines (2x2); full: adds Classical cascade & DeblurFirst order ablation (2x3)",
    )
    args = parser.parse_args()

    if args.dataset in ("real", "both"):
        evaluate_pipeline(
            low_dir="custom_dataset/compound_all3/low",
            high_dir="custom_dataset/compound_all3/none",
            save_vis_dir="outputs/cascade_eval",
            mode=args.mode,
        )

    if args.dataset in ("synth", "both"):
        evaluate_pipeline(
            low_dir="custom_dataset/compound_synth/low",
            high_dir="custom_dataset/compound_synth/high",
            save_vis_dir="outputs/synth_eval",
            mode=args.mode,
        )
