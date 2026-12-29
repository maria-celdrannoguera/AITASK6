import csv
import os
import sys
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.eval.metrics import ber, psnr, ssim
from src.models.wrapper import NeuralWatermarker

IMAGES = ["test", "city", "animal", "person", "object"]


def jpeg_attack(img_np, quality=70):
    from io import BytesIO
    buf = BytesIO()
    Image.fromarray(img_np).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def resize_attack(img_np):
    pil = Image.fromarray(img_np).resize((512, 512)).resize((256, 256))
    return np.array(pil)


def noise_attack(img_np, sigma=8.0, seed=42):
    rng = np.random.default_rng(seed)
    noisy = img_np.astype(np.float32) + rng.normal(0, sigma, img_np.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def run_evaluation(checkpoint_path, out_csv):
    wm = NeuralWatermarker(checkpoint_path=checkpoint_path)
    rng = np.random.default_rng(42)

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Scenario", "PSNR", "SSIM", "BER"])

        for name in IMAGES:
            orig = Image.open(os.path.join(ROOT_DIR, "data", "samples", f"{name}.png")).convert("RGB")
            orig_np = np.array(orig.resize((256, 256)))
            msg = rng.integers(0, 2, size=32)

            encoded = wm.encode(orig_np, msg)
            rec = wm.decode(encoded)
            writer.writerow([name, "Clean (1x)", f"{psnr(orig_np, encoded):.2f}", f"{ssim(orig_np, encoded):.4f}", f"{ber(msg, rec):.4f}"])

            att_res = resize_attack(encoded)
            rec_res = wm.decode(att_res)
            writer.writerow([name, "Resize 512", f"{psnr(orig_np, att_res):.2f}", f"{ssim(orig_np, att_res):.4f}", f"{ber(msg, rec_res):.4f}"])

            att_jpg = jpeg_attack(encoded, quality=70)
            rec_jpg = wm.decode(att_jpg)
            writer.writerow([name, "JPEG Q70", f"{psnr(orig_np, att_jpg):.2f}", f"{ssim(orig_np, att_jpg):.4f}", f"{ber(msg, rec_jpg):.4f}"])

            att_noi = noise_attack(encoded)
            rec_noi = wm.decode(att_noi)
            writer.writerow([name, "Gaussian Noise", f"{psnr(orig_np, att_noi):.2f}", f"{ssim(orig_np, att_noi):.4f}", f"{ber(msg, rec_noi):.4f}"])

            seq_img = orig_np.copy()
            last_msg = msg
            for _ in range(3):
                last_msg = rng.integers(0, 2, size=32)
                seq_img = wm.encode(seq_img, last_msg)
            rec_seq = wm.decode(seq_img)
            writer.writerow([name, "Sequential (3x)", f"{psnr(orig_np, seq_img):.2f}", f"{ssim(orig_np, seq_img):.4f}", f"{ber(last_msg, rec_seq):.4f}"])

    print(f"Results saved in: {out_csv}")


if __name__ == "__main__":
    ckpt = os.path.join(ROOT_DIR, "checkpoints", "hidden_sequential_v3.pth")
    csv_out = os.path.join(ROOT_DIR, "results", "legacy", "neural_eval_results.csv")
    run_evaluation(ckpt, csv_out)
