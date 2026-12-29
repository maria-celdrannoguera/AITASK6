"""Legacy resize sanity check on the 5 sample images."""

import csv
import numpy as np
from PIL import Image
from pathlib import Path

try:
    from .metrics import psnr, ssim
except ImportError:
    from metrics import psnr, ssim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
OUT_PATH = PROJECT_ROOT / "results" / "legacy" / "resize_results.csv"
IMAGES = ["test", "city", "animal", "person", "object"]


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "PSNR", "SSIM"])
        for name in IMAGES:
            original = Image.open(SAMPLES_DIR / f"{name}.png").convert("RGB").resize((256, 256))
            resized = original.resize((512, 512)).resize((256, 256))
            p = psnr(np.array(original), np.array(resized))
            s = ssim(np.array(original), np.array(resized))
            writer.writerow([name, p, s])
            print(name, p, s)


if __name__ == "__main__":
    main()
