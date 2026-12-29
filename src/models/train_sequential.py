"""Train the keyed sequential neural watermarking model.

Core objective (star requirement):
    img_1 = Encoder(img_0, msg_1, key=0)
    img_1' = light_attack(img_1)                 # optional light intermediate attack
    img_2 = Encoder(img_1', msg_2, key=1)
    img_2' = final_attack(img_2)                 # JPEG/noise/crop/resize/filter/regen
    loss prioritizes decoding msg_1 from img_2' with key=0, and also measures
    msg_2 from img_2' with key=1 to monitor the invisibility/trade-off.
Optional 3rd cycle is trained with probability ``--seq3_prob``.

Dataset: uses data/coco_subset split train/val if available, otherwise falls
back to local data/*.png or procedural synthetic images.  No torchvision or
diffusers dependency is required.

Usage:
    python src/models/train_sequential.py --epochs 6 --steps_per_epoch 40 --batch_size 4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from .sequential_net import KeyedWatermarkerNet
    from .noise_layers import DifferentiableNoiseLayer
except ImportError:
    from sequential_net import KeyedWatermarkerNet
    from noise_layers import DifferentiableNoiseLayer

CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "coco_subset")


def _make_synthetic(idx: int, img_size: int) -> Image.Image:
    """Simple procedural image used when no dataset is available."""
    rng = np.random.default_rng(1000 + idx)
    h = w = img_size
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    c0, c1 = rng.uniform(0.1, 0.9, 2)
    base = rng.uniform(0.15, 0.75, 3)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[..., c] = base[c] + 0.25 * np.sin(2 * np.pi * (rng.uniform(0.5, 2.5) * xx
                                                           + rng.uniform(0.5, 2.5) * yy)
                                                    + rng.uniform(0, 6.28))
    # random rectangles / circles for edges and texture
    for _ in range(12):
        if rng.random() < 0.5:
            x0, y0 = rng.integers(0, w), rng.integers(0, h)
            x1, y1 = min(w, x0 + rng.integers(8, 90)), min(h, y0 + rng.integers(8, 90))
            arr[y0:y1, x0:x1] = rng.uniform(0, 1, 3)
        else:
            cx, cy = rng.integers(0, w), rng.integers(0, h)
            r = rng.integers(6, 45)
            mask = (xx * w - cx) ** 2 + (yy * h - cy) ** 2 < r ** 2
            arr[mask] = rng.uniform(0, 1, 3)
    arr = np.clip(arr + rng.normal(0, 0.03, arr.shape), 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))


class SequentialImageDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, split: str = "train", img_size: int = 256,
                 max_images: int = 200, seed: int = 42):
        self.img_size = img_size
        self.paths = []
        root = Path(data_dir)
        split_file = root / "splits" / f"{split}.txt"
        if split_file.exists():
            for line in split_file.read_text().splitlines():
                line = line.strip()
                if not line or "_attack_" in os.path.basename(line):
                    continue
                p = root / line
                if p.exists():
                    self.paths.append(str(p))
        if not self.paths and root.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                self.paths += glob.glob(str(root / "**" / ext), recursive=True)
        if not self.paths:
            local_data = os.path.join(PROJECT_ROOT, "data", "samples")
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                self.paths += glob.glob(os.path.join(local_data, ext))
        self.paths = sorted([p for p in self.paths
                             if "_attack_" not in os.path.basename(p)
                             and not os.path.basename(p).startswith("sample_")])
        rng = random.Random(seed)
        rng.shuffle(self.paths)
        if max_images and len(self.paths) > max_images:
            self.paths = self.paths[:max_images]
        self.fallback = len(self.paths) == 0
        if self.fallback:
            print("[dataset] No images found -> using procedural synthetic fallback")
        else:
            print(f"[dataset] {len(self.paths)} images from {data_dir} (split={split})")

    def __len__(self):
        return max(len(self.paths), 64)

    def _load(self, idx: int) -> torch.Tensor:
        if self.fallback:
            pil = _make_synthetic(idx + random.randint(0, 10_000), self.img_size)
        else:
            path = self.paths[idx % len(self.paths)]
            pil = Image.open(path).convert("RGB")
            # random crop then resize for mild augmentation
            w, h = pil.size
            s = random.uniform(0.75, 1.0)
            cw, ch = max(16, int(w * s)), max(16, int(h * s))
            x0 = random.randint(0, max(0, w - cw))
            y0 = random.randint(0, max(0, h - ch))
            pil = pil.crop((x0, y0, x0 + cw, y0 + ch)).resize(
                (self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        if random.random() < 0.5:
            arr = arr[:, ::-1, :]
        if random.random() < 0.25:
            arr = arr[::-1, :, :]
        # mild photometric jitter
        gain = random.uniform(0.9, 1.1)
        bias = random.uniform(-0.04, 0.04)
        arr = np.clip(arr * gain + bias, 0.0, 1.0)
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)

    def __getitem__(self, idx):
        return self._load(idx)


def _rand_resize(x: torch.Tensor, factor: float) -> torch.Tensor:
    h, w = x.shape[-2:]
    small = F.interpolate(x, size=(max(8, int(round(h * factor))),
                                   max(8, int(round(w * factor)))),
                          mode="bilinear", align_corners=False)
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def _rand_crop_resize(x: torch.Tensor, keep: float) -> torch.Tensor:
    h, w = x.shape[-2:]
    ch, cw = max(8, int(round(h * keep))), max(8, int(round(w * keep)))
    top = random.randint(0, max(0, h - ch))
    left = random.randint(0, max(0, w - cw))
    crop = x[:, :, top:top + ch, left:left + cw]
    return F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False)


def light_attack(x: torch.Tensor, noise_layer: DifferentiableNoiseLayer) -> torch.Tensor:
    """Light intermediate attack between sequential insertions (keeps msg1)."""
    r = random.random()
    if r < 0.35:
        return x
    if r < 0.55:
        return torch.clamp(x + torch.randn_like(x) * random.uniform(0.004, 0.018), 0.0, 1.0)
    if r < 0.72:
        return noise_layer.gaussian_blur(x)
    if r < 0.88:
        return _rand_resize(x, random.uniform(0.75, 0.9))
    return noise_layer.diff_jpeg(x)


def final_attack(x: torch.Tensor, noise_layer: DifferentiableNoiseLayer) -> torch.Tensor:
    """Final robust attack mixture (JPEG/noise/crop/resize/filter/regeneration)."""
    r = random.random()

    def regen() -> torch.Tensor:
        y = _rand_resize(x, random.uniform(0.6, 0.8))
        y = noise_layer.gaussian_blur(y)
        y = torch.clamp(y * random.uniform(1.04, 1.12) - 0.04, 0.0, 1.0)
        return torch.clamp(y + torch.randn_like(y) * 0.01, 0.0, 1.0)

    if r < 0.15:
        return x
    if r < 0.35:
        return noise_layer.gaussian_noise(x)
    if r < 0.50:
        return noise_layer.gaussian_blur(x)
    if r < 0.66:
        return _rand_resize(x, random.uniform(0.5, 0.8))
    if r < 0.76:
        return _rand_crop_resize(x, random.uniform(0.85, 0.95))
    if r < 0.90:
        return noise_layer.diff_jpeg(x)
    return regen()


def psnr_from_mse(mse: float) -> float:
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * torch.log10(torch.tensor(1.0 / mse)).item())


@torch.no_grad()
def quick_eval(model: KeyedWatermarkerNet, dataset: SequentialImageDataset,
               device, batch_size: int = 2):
    """Small clean sequential check after each epoch."""
    model.eval()
    images = torch.stack([dataset[i] for i in range(min(batch_size, len(dataset)))]).to(device)
    b = images.shape[0]
    msg1 = torch.randint(0, 2, (b, model.message_length), device=device).float()
    msg2 = torch.randint(0, 2, (b, model.message_length), device=device).float()
    img1 = model.encode(images, msg1, key=0)
    img2 = model.encode(img1, msg2, key=1)
    acc1 = (model.decode(img2, key=0) == msg1).float().mean().item()
    acc2 = (model.decode(img2, key=1) == msg2).float().mean().item()
    psnr = psnr_from_mse(F.mse_loss(img2, images).item())
    model.train()
    return psnr, acc1, acc2


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if args.device else
        ("cuda" if torch.cuda.is_available() else
         ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
    )
    print(f"Device: {device} | epochs={args.epochs} steps/epoch={args.steps_per_epoch} "
          f"batch={args.batch_size} lr={args.lr}")

    dataset = SequentialImageDataset(
        args.data_dir, split=args.split, img_size=args.img_size,
        max_images=args.max_images, seed=args.seed)
    model = KeyedWatermarkerNet(message_length=32, num_keys=3, amplitude=0.10).to(device)
    if args.pretrained and os.path.exists(args.pretrained):
        state = torch.load(args.pretrained, map_location=device)
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        model.load_state_dict(state, strict=False)
        print(f"Loaded pretrained weights: {args.pretrained}")

    noise_layer = DifferentiableNoiseLayer(enabled=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = dict(loss=0.0, mse=0.0, psnr=0.0, acc1=0.0, acc2=0.0, acc3=0.0)

        for step in range(args.steps_per_epoch):
            idxs = [random.randrange(len(dataset)) for _ in range(args.batch_size)]
            images = torch.stack([dataset[i] for i in idxs]).to(device)
            b = images.shape[0]
            msg1 = torch.randint(0, 2, (b, 32), device=device).float()
            msg2 = torch.randint(0, 2, (b, 32), device=device).float()

            # --- Star sequence: Enc(msg1) -> light attack -> Enc(msg2) -> final attack
            img1 = model.encode(images, msg1, key=0)
            img1_att = light_attack(img1, noise_layer) if random.random() < 0.6 else img1
            img2 = model.encode(img1_att, msg2, key=1)
            img2_att = final_attack(img2, noise_layer)

            logits1 = model.decode_logits(img2_att, key=0)   # PRIMARY target
            logits2 = model.decode_logits(img2_att, key=1)
            logits1_anchor = model.decode_logits(img1, key=0)

            loss_msg1 = bce(logits1, msg1)
            loss_msg2 = bce(logits2, msg2)
            loss_anchor = bce(logits1_anchor, msg1)
            loss_mse = 0.5 * (F.mse_loss(img1, images) + F.mse_loss(img2, images))
            loss = (args.img_weight * loss_mse
                    + 1.0 * loss_msg1
                    + args.msg2_weight * loss_msg2
                    + 0.35 * loss_anchor)

            with torch.no_grad():
                acc1 = (torch.sigmoid(logits1) > 0.5).float().eq(msg1).float().mean().item()
                acc2 = (torch.sigmoid(logits2) > 0.5).float().eq(msg2).float().mean().item()
            acc3 = 0.0

            # --- Optional 3rd sequential cycle (msg3 on top, still read msg1 first)
            if random.random() < args.seq3_prob:
                msg3 = torch.randint(0, 2, (b, 32), device=device).float()
                img3 = model.encode(img2, msg3, key=2)
                img3_att = final_attack(img3, noise_layer)
                logits1_3 = model.decode_logits(img3_att, key=0)
                logits2_3 = model.decode_logits(img3_att, key=1)
                logits3_3 = model.decode_logits(img3_att, key=2)
                loss = (loss
                        + 0.8 * bce(logits1_3, msg1)
                        + 0.25 * bce(logits2_3, msg2)
                        + 0.25 * bce(logits3_3, msg3)
                        + 0.25 * args.img_weight * F.mse_loss(img3, images))
                with torch.no_grad():
                    acc3 = (torch.sigmoid(logits1_3) > 0.5).float().eq(msg1).float().mean().item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            with torch.no_grad():
                mse = F.mse_loss(img2, images).item()
            sums["loss"] += loss.item()
            sums["mse"] += mse
            sums["psnr"] += psnr_from_mse(mse)
            sums["acc1"] += acc1
            sums["acc2"] += acc2
            sums["acc3"] += acc3

        n = args.steps_per_epoch
        row = {k: round(v / n, 4) for k, v in sums.items()}
        row["epoch"] = epoch
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | loss {row['loss']:.4f} | "
              f"PSNR {row['psnr']:.2f} dB | Acc(msg1|img2) {row['acc1']:.3f} | "
              f"Acc(msg2|img2) {row['acc2']:.3f} | Acc3(msg1) {row['acc3']:.3f}")

    save_path = args.output_path or os.path.join(CHECKPOINT_DIR, args.output_name)
    torch.save(model.state_dict(), save_path)
    meta = {
        "checkpoint": save_path,
        "device": str(device),
        "args": vars(args),
        "history": history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.splitext(save_path)[0] + "_train_log.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nCheckpoint saved: {save_path}")
    print(f"Train log saved: {os.path.splitext(save_path)[0]}_train_log.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps_per_epoch", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_weight", type=float, default=2.0)
    parser.add_argument("--msg2_weight", type=float, default=0.35,
                        help="secondary weight for msg2 vs primary msg1")
    parser.add_argument("--seq3_prob", type=float, default=0.2)
    parser.add_argument("--max_images", type=int, default=200)
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--output_name", type=str, default="keyed_sequential_v1.pth")
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()
    train(args)
