import os
import glob
from PIL import Image
import torch
from torchvision import transforms
from torchvision.utils import save_image

from hidden_net import HiDDeNWatermarker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "hidden_clean_v1.pth")
SAMPLE_OUT_PATH = os.path.join(BASE_DIR, "checkpoints", "sample_watermarked.png")


def verify():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HiDDeNWatermarker(message_length=32, hidden_channels=64).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    all_imgs = sorted(glob.glob(os.path.join(DATA_DIR, "*.png")))
    base_imgs = [p for p in all_imgs if "attack_" not in os.path.basename(p)]

    torch.manual_seed(42)

    with torch.no_grad():
        for idx, path in enumerate(base_imgs):
            img = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            msg = torch.randint(0, 2, (1, 32), device=device).float()

            watermarked = model.encode(img, msg)
            decoded = model.decode(watermarked)

            mse = torch.mean((img - watermarked) ** 2).item()
            psnr = 10.0 * torch.log10(torch.tensor(1.0 / max(mse, 1e-10))).item()
            ber = (decoded != msg).float().mean().item()

            print(f"{os.path.basename(path):<12} | PSNR: {psnr:6.2f} dB | BER: {ber:.4f}")

            if idx == 0:
                save_image(watermarked, SAMPLE_OUT_PATH)

    print(f"\nExample image save in: {SAMPLE_OUT_PATH}")


if __name__ == "__main__":
    verify()