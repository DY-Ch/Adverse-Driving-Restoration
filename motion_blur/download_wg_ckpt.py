"""Download the pre-trained WG-NAFNet checkpoint (272 MB) into motion_blur/weights/wg_nafnet.pth.

  python -m motion_blur.download_wg_ckpt
  python -m motion_blur.download_wg_ckpt --id <google-drive-file-id>   # override the default

If the download is blocked (Drive quota), open the printed 'view' link in a browser and save
the file as motion_blur/weights/wg_nafnet.pth.
"""
import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GDRIVE_ID = "1_BSEqnlSLZV_0kEFnjCSYW5bdmS2pggf"  # from https://drive.google.com/file/d/<ID>/view
DST = ROOT / "weights" / "wg_nafnet.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default=GDRIVE_ID)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.id.startswith("PASTE_"):
        sys.exit("No Drive file id set: edit GDRIVE_ID in motion_blur/download_wg_ckpt.py or pass --id.")
    view = f"https://drive.google.com/file/d/{args.id}/view"
    if DST.exists() and not args.force:
        print(f"{DST} already exists (use --force to re-download)")
    else:
        DST.parent.mkdir(exist_ok=True)
        url = f"https://drive.usercontent.google.com/download?id={args.id}&export=download&confirm=t"
        tmp = DST.with_suffix(".part")
        print("downloading wg_nafnet.pth ...")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            sys.exit(f"download failed ({e}). Get it manually: {view} -> {DST}")
        if tmp.stat().st_size < 1_000_000:  # got an HTML quota page instead of the file
            tmp.unlink()
            sys.exit(f"Drive refused the download. Get it manually: {view} -> {DST}")
        tmp.rename(DST)
    from .nafnet import build_wg_nafnet
    build_wg_nafnet(64, ckpt=str(DST))  # strict key check
    print(f"OK: {DST} loads into WG-NAFNet-width64")


if __name__ == "__main__":
    main()
