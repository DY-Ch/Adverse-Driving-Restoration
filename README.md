# Adverse-Driving-Restoration

**Robust Visual Perception Under Adverse Conditions: Mitigating Low-Light, Motion Blur, and Lens Flare Artifacts**  
*UCSD ECE 253 (Fundamentals of Digital Image Processing) — Final Project*

## Overview
Standard autonomous driving perception pipelines degrade severely under nighttime adverse conditions where **lens flare**, **motion blur**, and **extreme low-light sensor noise** co-occur. This repository implements a modular image restoration pipeline comparing classical image processing baselines against deep learning models for each isolated artifact, followed by a sequential cascade (`Flare Removal → Low-Light Enhancement → Motion Deblurring`) evaluated on both image fidelity (**PSNR / SSIM**) and downstream object detection (**YOLOv8m**).

### Team Modules
| Artifact | Owner | Classical Baseline | Deep Learning Model | Directory |
| :--- | :--- | :--- | :--- | :--- |
| **Lens Flare** | Chin-Ying | Morphological / Frequency Filtering | Flare7K-based Network | `lens_flare/` |
| **Low-Light & Noise** | Dong-Yue Chang | Gamma + CIELAB CLAHE + Bilateral Filter | Highlight-Calibrated Zero-DCE | `low_light/` |
| **Motion Blur** | Po-Chung | Wiener / Richardson-Lucy Deconvolution | NAFNet / DeblurGAN-v2 | `motion_blur/` |

---

## Repository Structure
```text
Adverse-Driving-Restoration/
├── README.md
├── .gitignore
├── run_cascade_pipeline.py         # End-to-end cascade & YOLOv8m benchmark script
├── custom_dataset/                 # Self-collected 1440x1080 test datasets
│   ├── low_light_paired/           # 20 paired nocturnal scenes (low_1080p / high_1080p)
│   ├── compound_all3/              # 20 real handheld nocturnal compound frames (no GT)
│   └── compound_synth/             # 20 semi-synthetic paired compound frames (high / low)
├── scripts/                        # Data preprocessing & synthesis utilities
│   ├── extract_frames.py
│   └── resize_custom_data.py
├── lens_flare/                     # Chin-Ying's workspace
├── low_light/                      # Dong-Yue's workspace
│   ├── classical_lowlight.py
│   ├── zerodce_calibrated.py
│   ├── train_zerodce.py
│   ├── interface.py
│   └── weights/
└── motion_blur/                    # Po-Chung's workspace
```
## Environment Setup
```bash
conda create -n py311 python=3.11 -y
conda activate py311
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install opencv-python scikit-image ultralytics numpy matplotlib
```

## Module Integration Contract (For Teammates)
To ensure seamless integration into `run_cascade_pipeline.py`, each module must expose a single inference function inside its own folder following this exact I/O signature:

- Input: `img_bgr` — `np.ndarray` of shape `(H, W, 3)`, dtype `uint8`, **BGR** channel order (standard `cv2.imread` format).

- Output: `out_bgr` — `np.ndarray` of shape `(H, W, 3)`, dtype `uint8`, **BGR** channel order.

### Required function signatures:
1. `lens_flare/flare_removal.py`: `def remove_flare(img_bgr: np.ndarray) -> np.ndarray:`

2. `low_light/interface.py`: `def enhance_lowlight(img_bgr: np.ndarray, method: str = "zerodce") -> np.ndarray:` (Implemented)

3. `motion_blur/deblur.py`: `def deblur_image(img_bgr: np.ndarray) -> np.ndarray:`

## Running the Cascaded Evaluation
From the repository root directory:
```bash
python run_cascade_pipeline.py
```
The script automatically benchmarks PSNR, SSIM (when ground truth is present), inference FPS, and YOLOv8m road-object detections (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `traffic light`, `stop sign`), saving visual comparison grids to `outputs/`.

## Git Collaboration Guidelines
1. **Pull Before Coding:** Always run `git pull` (or click the VS Code Sync icon) before starting work.
2. **Stay in Your Module Folder:** Only edit files inside your assigned directory (`lens_flare/`, `low_light/`, or `motion_blur/`) to avoid merge conflicts.
3. **Large Model Weights (>50 MB):** GitHub rejects files over 100 MB. Do not commit large `.pth` or `.ckpt` checkpoints; upload them to Google Drive and share the download link here.# Adverse-Driving-Restoration

**Robust Visual Perception Under Adverse Conditions: Mitigating Low-Light, Motion Blur, and Lens Flare Artifacts**  
*UCSD ECE 253 (Fundamentals of Digital Image Processing) — Final Project*

## Overview
Standard autonomous driving perception pipelines degrade severely under nighttime adverse conditions where **lens flare**, **motion blur**, and **extreme low-light sensor noise** co-occur. This repository implements a modular image restoration pipeline comparing classical image processing baselines against deep learning models for each isolated artifact, followed by a sequential cascade (`Flare Removal → Low-Light Enhancement → Motion Deblurring`) evaluated on both image fidelity (**PSNR / SSIM**) and downstream object detection (**YOLOv8m**).

### Team Modules
| Artifact | Owner | Classical Baseline | Deep Learning Model | Directory |
| :--- | :--- | :--- | :--- | :--- |
| **Lens Flare** | Chin-Ying | Morphological / Frequency Filtering | Flare7K-based Network | `lens_flare/` |
| **Low-Light & Noise** | Dong-Yue Chang | Gamma + CIELAB CLAHE + Bilateral Filter | Highlight-Calibrated Zero-DCE | `low_light/` |
| **Motion Blur** | Po-Chung | Wiener / Richardson-Lucy Deconvolution | NAFNet / DeblurGAN-v2 | `motion_blur/` |

---

## Repository Structure
```text
Adverse-Driving-Restoration/
├── README.md
├── .gitignore
├── run_cascade_pipeline.py         # End-to-end cascade & YOLOv8m benchmark script
├── custom_dataset/                 # Self-collected 1440x1080 test datasets
│   ├── low_light_paired/           # 20 paired nocturnal scenes (low_1080p / high_1080p)
│   ├── compound_all3/              # 20 real handheld nocturnal compound frames (no GT)
│   └── compound_synth/             # 20 semi-synthetic paired compound frames (high / low)
├── scripts/                        # Data preprocessing & synthesis utilities
│   ├── extract_frames.py
│   └── resize_custom_data.py
├── lens_flare/                     # Chin-Ying's workspace
├── low_light/                      # Dong-Yue's workspace
│   ├── classical_lowlight.py
│   ├── zerodce_calibrated.py
│   ├── train_zerodce.py
│   ├── interface.py
│   └── weights/
└── motion_blur/                    # Po-Chung's workspace
```
## Environment Setup
```bash
conda create -n py311 python=3.11 -y
conda activate py311
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install opencv-python scikit-image ultralytics numpy matplotlib
```

## Module Integration Contract (For Teammates)
To ensure seamless integration into `run_cascade_pipeline.py`, each module must expose a single inference function inside its own folder following this exact I/O signature:

- Input: `img_bgr` — `np.ndarray` of shape `(H, W, 3)`, dtype `uint8`, **BGR** channel order (standard `cv2.imread` format).

- Output: `out_bgr` — `np.ndarray` of shape `(H, W, 3)`, dtype `uint8`, **BGR** channel order.

### Required function signatures:
1. `lens_flare/flare_removal.py`: `def remove_flare(img_bgr: np.ndarray) -> np.ndarray:`

2. `low_light/interface.py`: `def enhance_lowlight(img_bgr: np.ndarray, method: str = "zerodce") -> np.ndarray:` (Implemented)

3. `motion_blur/deblur.py`: `def deblur_image(img_bgr: np.ndarray) -> np.ndarray:`

## Running the Cascaded Evaluation
From the repository root directory:
```bash
python run_cascade_pipeline.py
```
The script automatically benchmarks PSNR, SSIM (when ground truth is present), inference FPS, and YOLOv8m road-object detections (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `traffic light`, `stop sign`), saving visual comparison grids to `outputs/`.

## Git Collaboration Guidelines
1. **Pull Before Coding:** Always run `git pull` (or click the VS Code Sync icon) before starting work.
2. **Stay in Your Module Folder:** Only edit files inside your assigned directory (`lens_flare/`, `low_light/`, or `motion_blur/`) to avoid merge conflicts.
3. **Large Model Weights (>50 MB):** GitHub rejects files over 100 MB. Do not commit large `.pth` or `.ckpt` checkpoints; upload them to Google Drive and share the download link here.
