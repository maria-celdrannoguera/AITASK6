"""Keyed sequential watermarking network.

Design (pragmatic, avoids the "second watermark overwrites the first" collapse):

* Each watermark slot has its own key (0, 1, 2).  For every key we derive a
  deterministic bank of zero-mean, unit-norm pseudo-random tile patterns.
* Embedding for key k adds ``amplitude * sum_m signed(msg_m) * pattern[k, tile, m]``
  on every 16x16 tile plus a small CNN refinement residual (zero-init).
* Decoding with key k is a keyed matched filter (same patterns) followed by a
  compact key-conditioned CNN logit offset (zero-init).  The matched filter is
  keyed, so patterns of other keys/bits are uncorrelated: embedding key 1 does
  not erase key 0, which is what lets us read msg_1 after msg_2/msg_3.
* The CNN parts keep the architecture a compact Encoder/Decoder (requirement 2)
  while the deterministic orthogonal spread-spectrum subspace makes the
  sequential requirement robust even before/without full training.

Images are expected to be tensors in [0, 1] of shape (B, 3, H, W) with H, W
multiples of the tile size (16 by default, e.g. 256x256).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_PATTERN_CACHE: dict = {}


def _make_patterns(num_keys: int, message_length: int, tile: int,
                   max_tiles: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # [K, num_tiles, M, 3, T, T]
    p = torch.randn(num_keys, max_tiles, message_length, 3, tile, tile,
                    generator=g, dtype=torch.float32)
    # Remove per-channel tile mean so image brightness / constant areas do not
    # bias the matched filter.
    p = p - p.mean(dim=(-2, -1), keepdim=True)
    flat = p.reshape(*p.shape[:-3], -1)
    p = p / flat.norm(dim=-1).clamp_min(1e-8).view(*p.shape[:-3], 1, 1, 1)
    return p.contiguous()


def get_patterns(num_keys: int, message_length: int, tile: int,
                 max_tiles: int, seed: int, device, dtype=torch.float32) -> torch.Tensor:
    key = (num_keys, message_length, tile, max_tiles, seed, str(device), str(dtype))
    pat = _PATTERN_CACHE.get(key)
    if pat is None:
        pat = _make_patterns(num_keys, message_length, tile, max_tiles, seed)
        pat = pat.to(device=device, dtype=dtype)
        _PATTERN_CACHE[key] = pat
    return pat


def _normalize_key(key, batch: int, device) -> torch.Tensor:
    if isinstance(key, torch.Tensor):
        if key.dim() == 0:
            return key.long().to(device).view(1).expand(batch)
        return key.long().to(device).reshape(-1).expand(batch) if key.numel() == 1 else key.long().to(device).reshape(batch)
    return torch.full((batch,), int(key), dtype=torch.long, device=device)


def _tile_carrier(image: torch.Tensor, message: torch.Tensor, key,
                  patterns: torch.Tensor, tile: int) -> torch.Tensor:
    """Spread message bits over tiles for each sample's key."""
    b, _, h, w = image.shape
    signed = message.float() * 2.0 - 1.0  # 0/1 -> -1/+1
    keys = _normalize_key(key, b, image.device)
    nt_h, nt_w = h // tile, w // tile
    nt = nt_h * nt_w
    out = image.new_zeros((b, 3, h, w))
    for k in torch.unique(keys):
        idx = (keys == k).nonzero(as_tuple=False).squeeze(1)
        pat = patterns[int(k), :nt]  # [nt, M, 3, T, T]
        c = torch.einsum("bm,tmchw->btchw", signed[idx], pat)
        c = c.reshape(idx.numel(), nt_h, nt_w, 3, tile, tile)
        c = c.permute(0, 3, 1, 4, 2, 5).reshape(idx.numel(), 3, h, w)
        out[idx] = c
    return out


class KeyedEncoder(nn.Module):
    def __init__(self, message_length: int = 32, num_keys: int = 3,
                 tile: int = 16, max_tiles: int = 256,
                 amplitude: float = 0.10, hidden_channels: int = 16,
                 seed: int = 2024):
        super().__init__()
        self.message_length = message_length
        self.num_keys = num_keys
        self.tile = tile
        self.max_tiles = max_tiles
        self.amplitude = amplitude
        self.seed = seed

        # Compact CNN refinement on top of the keyed spread-spectrum carrier.
        self.refine = nn.Sequential(
            nn.Conv2d(6, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, 3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, image: torch.Tensor, message: torch.Tensor, key=0) -> torch.Tensor:
        b, _, h, w = image.shape
        tile = self.tile
        pad_h = (tile - h % tile) % tile
        pad_w = (tile - w % tile) % tile
        x = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else image
        x = x.clamp(0.0, 1.0)
        hh, ww = x.shape[-2:]
        patterns = get_patterns(self.num_keys, self.message_length, tile,
                                self.max_tiles, self.seed, x.device, x.dtype)
        carrier = _tile_carrier(x, message, key, patterns, tile)
        refinement = 0.005 * torch.tanh(self.refine(torch.cat([x, carrier], dim=1)))
        out = torch.clamp(x + self.amplitude * carrier + refinement, 0.0, 1.0)
        return out[:, :, :h, :w]


class KeyedDecoder(nn.Module):
    def __init__(self, message_length: int = 32, num_keys: int = 3,
                 tile: int = 16, max_tiles: int = 256,
                 amplitude: float = 0.10, hidden_channels: int = 32,
                 seed: int = 2024):
        super().__init__()
        self.message_length = message_length
        self.num_keys = num_keys
        self.tile = tile
        self.max_tiles = max_tiles
        self.amplitude = amplitude
        self.seed = seed

        # Auxiliary key-conditioned CNN head (residual logit correction).
        self.refine = nn.Sequential(
            nn.Conv2d(3 + num_keys, hidden_channels, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, message_length),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def matched_filter(self, image: torch.Tensor, key=0) -> torch.Tensor:
        b, _, h, w = image.shape
        tile = self.tile
        pad_h = (tile - h % tile) % tile
        pad_w = (tile - w % tile) % tile
        x = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else image
        H, W = x.shape[-2:]
        nt_h, nt_w = H // tile, W // tile
        nt = nt_h * nt_w
        tiles = x.reshape(b, 3, nt_h, tile, nt_w, tile)
        tiles = tiles.permute(0, 2, 4, 1, 3, 5).reshape(b, nt, 3 * tile * tile)

        patterns = get_patterns(self.num_keys, self.message_length, tile,
                                self.max_tiles, self.seed, x.device, x.dtype)
        keys = _normalize_key(key, b, x.device)
        corr = x.new_zeros((b, self.message_length))
        for k in torch.unique(keys):
            idx = (keys == k).nonzero(as_tuple=False).squeeze(1)
            pat = patterns[int(k), :nt].reshape(nt, self.message_length, -1)
            corr[idx] = torch.einsum("btd,tmd->bm", tiles[idx], pat)
        # Normalize so a clean watermark gives roughly +/- amplitude*nt -> +/-1.
        return corr / (self.amplitude * nt)

    def forward(self, image: torch.Tensor, key=0) -> torch.Tensor:
        b, _, h, w = image.shape
        keys = _normalize_key(key, b, image.device)
        corr = self.matched_filter(image, keys)
        key_oh = F.one_hot(keys, self.num_keys).float()
        key_oh = key_oh[:, :, None, None].expand(-1, -1, h, w)
        cnn_delta = self.refine(torch.cat([image, key_oh], dim=1))
        return 4.0 * corr + cnn_delta


class KeyedWatermarkerNet(nn.Module):
    """Compact keyed Encoder/Decoder pair for sequential watermarking."""

    def __init__(self, message_length: int = 32, num_keys: int = 3,
                 tile: int = 16, max_tiles: int = 256,
                 amplitude: float = 0.10, seed: int = 2024):
        super().__init__()
        self.message_length = message_length
        self.num_keys = num_keys
        self.tile = tile
        self.max_tiles = max_tiles
        self.amplitude = amplitude
        self.seed = seed
        self.encoder = KeyedEncoder(message_length, num_keys, tile, max_tiles,
                                    amplitude, seed=seed)
        self.decoder = KeyedDecoder(message_length, num_keys, tile, max_tiles,
                                    amplitude, seed=seed)

    def encode(self, image: torch.Tensor, message: torch.Tensor, key=0) -> torch.Tensor:
        return self.encoder(image, message, key=key)

    def decode_logits(self, image: torch.Tensor, key=0) -> torch.Tensor:
        return self.decoder(image, key=key)

    def decode(self, image: torch.Tensor, key=0) -> torch.Tensor:
        return (self.decode_logits(image, key=key) > 0).float()
