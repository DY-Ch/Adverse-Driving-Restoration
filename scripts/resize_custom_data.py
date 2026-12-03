import glob
import os

import cv2


def prepare_paired_dataset(
    src_low_dir: str = "custom_dataset/low_light_paired/low",
    src_high_dir: str = "custom_dataset/low_light_paired/high",
    dst_low_dir: str = "custom_dataset/low_light_paired/low_1080p",
    dst_high_dir: str = "custom_dataset/low_light_paired/high_1080p",
    long_edge: int = 1440,  # Proportionally scale down 4032x3024 (4:3) to 1440x1080
):
    os.makedirs(dst_low_dir, exist_ok=True)
    os.makedirs(dst_high_dir, exist_ok=True)

    low_files = sorted(glob.glob(os.path.join(src_low_dir, "*.*")))
    high_files = sorted(glob.glob(os.path.join(src_high_dir, "*.*")))

    if len(low_files) != len(high_files):
        print(
            f"Warning: The number of low ({len(low_files)}) and high ({len(high_files)}) images do not match!"
        )
        return

    for idx, (lp, hp) in enumerate(zip(low_files, high_files), start=1):
        img_low = cv2.imread(lp)
        img_high = cv2.imread(hp)

        if img_low is None or img_high is None:
            print(
                f"Unable to read file (if .HEIC, please convert to .jpg first): {lp} or {hp}"
            )
            continue

        # Scale proportionally based on original aspect ratio: landscape to 1440x1080, portrait to 1080x1440
        h, w = img_low.shape[:2]
        if w >= h:
            new_w, new_h = long_edge, int(round(long_edge * h / w))
        else:
            new_h, new_w = long_edge, int(round(long_edge * w / h))

        low_resized = cv2.resize(img_low, (new_w, new_h), interpolation=cv2.INTER_AREA)
        high_resized = cv2.resize(
            img_high, (new_w, new_h), interpolation=cv2.INTER_AREA
        )

        fname = f"{idx:02d}.jpg"
        cv2.imwrite(os.path.join(dst_low_dir, fname), low_resized)
        cv2.imwrite(os.path.join(dst_high_dir, fname), high_resized)

    print(
        f"Processing complete! A total of {len(low_files)} image pairs have been resized to {new_w}x{new_h} and saved in low_1080p / high_1080p"
    )


if __name__ == "__main__":
    prepare_paired_dataset()
