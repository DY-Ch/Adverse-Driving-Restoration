# Lens Flare Removal (`lens_flare/`)

Entry point (team I/O contract — BGR `uint8` in, BGR `uint8` out):

```python
from lens_flare.flare_removal import remove_flare
out = remove_flare(img_bgr)                              # default: Flare7K++ Uformer
out = remove_flare(img_bgr, method="flare_aware_telea")  # any method below
```

| `method` | Type | Description |
| :--- | :--- | :--- |
| `telea` | Classical | Telea (2004) fast-marching inpainting of near-saturated pixels (global luminance threshold 240) |
| `flare_aware_telea` | Classical | Flare-specific mask (flare region + ghosts on the light-source / optical-center line) with light-source cores excluded, then Telea inpainting |
| `flare7kpp` (default) | Learning | Released Flare7K++ Uformer (Dai et al.) |
| `flare7kpp_region` | Learning | Flare7K++ Uformer fine-tuned with an added region-weighted L1 loss (flare and light-source regions up-weighted) |

Switch the method for the whole cascade without editing code:

```bash
LENS_FLARE_METHOD=flare_aware_telea python run_cascade_pipeline.py --dataset both
```

## Setup

The learning-based methods need `torch` and `einops` (`pip install einops`). Weights are not
committed; `flare7kpp` is downloaded from Google Drive into `lens_flare/weights/` on first use, or:

```bash
python -m lens_flare.download_weights
```

GPU is used when available (override with `LENS_FLARE_DEVICE=cpu`). Large images are processed
like Flare7K's `test_large.py`: the network runs on 512-px windows of the image resized to a
512-px short side, and the predicted flare is transferred back to full resolution.

## Results on the Flare7K++ real test set (100 pairs)

| Method | PSNR | SSIM | LPIPS ↓ | G-PSNR | S-PSNR | Light-PSNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input (no removal) | 22.56 | 0.857 | 0.112 | 19.56 | 13.10 | 25.71 |
| `telea` | 20.80 | 0.835 | 0.141 | 17.92 | 13.10 | 14.18 |
| `flare_aware_telea` | 21.04 | 0.825 | 0.152 | 17.95 | 13.37 | 22.81 |
| `flare7kpp` | 27.66 | 0.895 | 0.068 | 23.98 | 22.68 | 24.53 |
| `flare7kpp_region` | 27.51 | 0.898 | 0.069 | 24.13 | 23.18 | 24.37 |

G-PSNR / S-PSNR / Light-PSNR: PSNR inside the glare, streak and light-source regions of the
Flare7K++ test masks.

## Credits

`uformer_arch.py` is adapted from [Flare7K](https://github.com/ykdai/Flare7K) (S-Lab License 1.0,
non-commercial use); the `flare7kpp` checkpoint is the one released by the Flare7K authors.
