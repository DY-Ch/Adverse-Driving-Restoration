"""Download lens-flare model weights into lens_flare/weights/.

  python -m lens_flare.download_weights                  # Flare7K++ (default model)
  python -m lens_flare.download_weights --method flare7kpp_region
"""
import argparse

from .flare_removal import CHECKPOINTS, ensure_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="flare7kpp", choices=sorted(CHECKPOINTS))
    print("saved:", ensure_weights(ap.parse_args().method))


if __name__ == "__main__":
    main()
