import glob
import os

import cv2
import numpy as np


def extract_mov_frames(
    video_dir: str = "custom_dataset/raw_videos",
    output_dir: str = "custom_dataset/compound_all3/candidates",
    num_frames: int = 100,
    target_size: tuple = (
        1920,
        1080,
    ),  # Standardized to 1080p resolution as specified in Proposal 4.3
):
    # Automatically search for .mov or .mp4 files in the directory (case-insensitive)
    video_files = []
    for ext in ("*.mov", "*.MOV", "*.mp4", "*.MP4"):
        video_files.extend(glob.glob(os.path.join(video_dir, ext)))

    if not video_files:
        print(f"No video files found in {video_dir}/, please check the file location.")
        return

    video_path = video_files[0]
    print(f"Reading video: {video_path}")

    os.makedirs(output_dir, exist_ok=True)

    # Remove old files
    for old_file in glob.glob(os.path.join(output_dir, "cand_*.png")):
        os.remove(old_file)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(
            "Failed to open video, please check if the file is corrupted or the codec is unsupported."
        )
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Total frames: {total_frames} | FPS: {fps:.1f}")

    # Skip the first and last 10% (heavy shaking during takeoff/acceleration and stopping), uniformly sample num_frames
    start_idx = int(total_frames * 0.1)
    end_idx = int(total_frames * 0.9)
    indices = np.linspace(start_idx, end_idx, num_frames, dtype=int)

    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Resize landscape videos to 1920x1080; scale portrait videos proportionally to a height of 1080
            h, w = frame.shape[:2]
            if w >= h and (w, h) != target_size:
                frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            elif h > w and h != 1080:
                new_w = int(w * (1080 / h))
                frame = cv2.resize(frame, (new_w, 1080), interpolation=cv2.INTER_AREA)

            # (cand_001.png ~ cand_100.png)
            out_path = os.path.join(output_dir, f"cand_{saved + 1:03d}.png")
            cv2.imwrite(out_path, frame)
            saved += 1

    cap.release()
    print(f"Extraction complete! Saved {saved} candidate frames to: {output_dir}/")


if __name__ == "__main__":
    extract_mov_frames(num_frames=100)
