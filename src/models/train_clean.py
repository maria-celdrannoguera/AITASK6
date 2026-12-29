import os
import glob
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

try:
    from .hidden_net import HiDDeNWatermarker
except ImportError:
    from hidden_net import HiDDeNWatermarker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")


def load_gpu_images(folder, device, img_size=256):
    all_imgs = (
        glob.glob(os.path.join(folder, "*.png"))
        + glob.glob(os.path.join(folder, "*.jpg"))
        + glob.glob(os.path.join(folder, "*.jpeg"))
    )
    paths = sorted([p for p in all_imgs if "attack_" not in os.path.basename(p)])
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")

    tensors = []
    for p in paths:
        arr = np.array(Image.open(p).convert("RGB").resize((img_size, img_size)),
                       dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return paths, torch.stack(tensors).to(device)


def sample_batch(base_tensors, batch_size=16):
    n = base_tensors.size(0)
    idx = torch.randint(0, n, (batch_size,), device=base_tensors.device)
    batch = base_tensors[idx]
    if random.random() < 0.5:
        batch = torch.flip(batch, dims=[3])
    if random.random() < 0.25:
        batch = torch.flip(batch, dims=[2])
    return batch


def calculate_psnr(mse_val):
    if mse_val <= 1e-10:
        return 100.0
    return 10.0 * torch.log10(torch.tensor(1.0 / mse_val)).item()


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training in: {device}")

    paths, base_tensors = load_gpu_images(DATA_DIR, device, img_size=256)
    print(f"Images loaded: {len(paths)} ({[os.path.basename(p) for p in paths]})")

    model = HiDDeNWatermarker(message_length=32, hidden_channels=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    epochs = 25
    steps_per_epoch = 80
    img_weight = 0.0
    prev_ber = 1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_ber, total_mse = 0.0, 0.0

        if prev_ber < 0.03:
            img_weight = min(35.0, img_weight + 2.5)

        for _ in range(steps_per_epoch):
            images = sample_batch(base_tensors, batch_size=16)
            messages = torch.randint(0, 2, (images.size(0), 32), device=device).float()

            encoded = model.encode(images, messages)
            logits = model.decoder(encoded)

            loss_img = mse_loss(encoded, images)
            loss_msg = bce_loss(logits, messages)
            loss = img_weight * loss_img + 1.0 * loss_msg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = (torch.sigmoid(logits) > 0.5).float()
            ber = (preds != messages).float().mean().item()
            total_ber += ber
            total_mse += loss_img.item()

        avg_mse = total_mse / steps_per_epoch
        avg_ber = total_ber / steps_per_epoch
        avg_psnr = calculate_psnr(avg_mse)
        prev_ber = avg_ber

        print(
            f"Epoch {epoch:02d}/{epochs:02d} (w={img_weight:.1f}) | "
            f"MSE: {avg_mse:.6f} | PSNR: {avg_psnr:.2f} dB | BER: {avg_ber:.4f}"
        )

    save_path = os.path.join(CHECKPOINT_DIR, "hidden_clean_v1.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\nSaved in: {save_path}")


if __name__ == "__main__":
    train()
