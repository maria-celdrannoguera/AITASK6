import os
import glob
import numpy as np
from PIL import Image
import torch

try:
    from .hidden_net import HiDDeNWatermarker
except ImportError:
    from hidden_net import HiDDeNWatermarker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "hidden_clean_v1.pth")
SAMPLE_OUT_PATH = os.path.join(PROJECT_ROOT, "results", "legacy", "sample_watermarked.png")


def verify():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HiDDeNWatermarker(message_length=32, hidden_channels=64).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    all_imgs = sorted(glob.glob(os.path.join(DATA_DIR, "*.png")))
    base_imgs = [p for p in all_imgs if "attack_" not in os.path.basename(p)]

    torch.manual_seed(42)

    with torch.no_grad():
        for idx, path in enumerate(base_imgs):
            arr = np.array(Image.open(path).convert("RGB").resize((256, 256)),
                           dtype=np.float32) / 255.0
            img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
            msg = torch.randint(0, 2, (1, 32), device=device).float()

            watermarked = model.encode(img, msg)
            decoded = model.decode(watermarked)

            mse = torch.mean((img - watermarked) ** 2).item()
            psnr = 10.0 * torch.log10(torch.tensor(1.0 / max(mse, 1e-10))).item()
            ber = (decoded != msg).float().mean().item()

            print(f"{os.path.basename(path):<12} | PSNR: {psnr:6.2f} dB | BER: {ber:.4f}")

            if idx == 0:
                os.makedirs(os.path.dirname(SAMPLE_OUT_PATH), exist_ok=True)
                arr_out = (watermarked.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0)
                Image.fromarray(np.clip(arr_out, 0, 255).astype(np.uint8)).save(SAMPLE_OUT_PATH)

    print(f"\nExample image save in: {SAMPLE_OUT_PATH}")


if __name__ == "__main__":
    verify()