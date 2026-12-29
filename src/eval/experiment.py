"""Legacy diffusion-attack distortion evaluation (precomputed sample PNGs)."""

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
ATTACKS_DIR = SAMPLES_DIR / "diffusion_attacks"
OUT_PATH = PROJECT_ROOT / "results" / "legacy" / "experiment_results.csv"

IMAGES = ["test", "city", "animal", "person", "object"]
STRENGTHS = [0.1, 0.3, 0.5, 0.7]


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image", "Attack", "Strength", "PSNR", "SSIM"])
        for name in IMAGES:
            original = Image.open(SAMPLES_DIR / f"{name}.png").convert("RGB")
            original = np.array(original.resize((256, 256)))
            for strength in STRENGTHS:
                attacked = Image.open(ATTACKS_DIR / f"{name}_attack_{strength}.png")
                attacked = np.array(attacked.convert("RGB"))
                p = psnr(original, attacked)
                s = ssim(original, attacked)
                writer.writerow([name, "Diffusion", strength, p, s])
                print(name, strength, p, s)


if __name__ == "__main__":
    main()
