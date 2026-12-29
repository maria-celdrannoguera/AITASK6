import argparse
import os
import glob
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from .hidden_net import HiDDeNWatermarker
    from .noise_layers import DifferentiableNoiseLayer
except ImportError:
    from hidden_net import HiDDeNWatermarker
    from noise_layers import DifferentiableNoiseLayer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")


class WatermarkDataset(Dataset):
    def __init__(self, folder, img_size=256):
        all_imgs = (
            glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)
            + glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True)
            + glob.glob(os.path.join(folder, "**", "*.jpeg"), recursive=True)
        )
        self.paths = sorted(
            [p for p in all_imgs if "attack_" not in os.path.basename(p)]
        )
        self.img_size = img_size
        self.fallback = not self.paths
        if self.fallback:
            print(f"[dataset] No images found in {folder} -> using synthetic fallback")

    def __len__(self):
        return max(len(self.paths) * 80, 640)

    def __getitem__(self, idx):
        if self.fallback:
            rng = np.random.default_rng(idx + 123)
            arr = rng.random((self.img_size, self.img_size, 3), dtype=np.float32)
            return torch.from_numpy(arr).permute(2, 0, 1)
        img_path = self.paths[idx % len(self.paths)]
        img = Image.open(img_path).convert("RGB").resize((self.img_size, self.img_size))
        arr = np.array(img, dtype=np.float32) / 255.0
        if random.random() < 0.5:
            arr = arr[:, ::-1, :]
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)


def calculate_psnr(mse_val):
    if mse_val <= 1e-10:
        return 100.0
    return 10.0 * torch.log10(torch.tensor(1.0 / mse_val)).item()


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Max Sequential Steps: {args.max_seq} | Attacks: {args.use_attacks}")

    dataset = WatermarkDataset(args.data_dir, img_size=256)
    print(f"Base images found: {len(dataset.paths)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = HiDDeNWatermarker(message_length=32, hidden_channels=64).to(device)
    if args.pretrained and os.path.exists(args.pretrained):
        model.load_state_dict(torch.load(args.pretrained, map_location=device))
        print(f"Previous weights loaded from: {args.pretrained}")

    noise_layer = DifferentiableNoiseLayer(enabled=args.use_attacks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_ber, total_mse = 0.0, 0.0

        for images in loader:
            images = images.to(device)
            b = images.size(0)

            seq_steps = random.randint(1, args.max_seq)
            watermarked = images
            target_msg = None

            for _ in range(seq_steps):
                target_msg = torch.randint(0, 2, (b, 32), device=device).float()
                watermarked = model.encode(watermarked, target_msg)

            attacked = noise_layer(watermarked)
            logits = model.decoder(attacked)

            loss_img = mse_loss(watermarked, images)
            loss_msg = bce_loss(logits, target_msg)
            loss = args.img_weight * loss_img + 1.0 * loss_msg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = (torch.sigmoid(logits) > 0.5).float()
            ber = (preds != target_msg).float().mean().item()
            total_ber += ber
            total_mse += loss_img.item()

        avg_mse = total_mse / len(loader)
        avg_ber = total_ber / len(loader)
        avg_psnr = calculate_psnr(avg_mse)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"MSE: {avg_mse:.6f} | PSNR: {avg_psnr:.2f} dB | BER: {avg_ber:.4f}"
        )

    save_path = os.path.join(CHECKPOINT_DIR, args.output_name)
    torch.save(model.state_dict(), save_path)
    print(f"\nCheckpoint save in: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_seq", type=int, default=3)
    parser.add_argument("--img_weight", type=float, default=5.0)
    parser.add_argument("--use_attacks", action="store_true")
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--output_name", type=str, default="hidden_sequential_v3.pth")
    args = parser.parse_args()
    train(args)
