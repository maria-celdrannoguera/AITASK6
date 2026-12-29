"""Unified RGB classical/lightweight attacks for evaluation and demo.

All functions take and return RGB uint8 arrays of shape (H, W, 3), 256x256.
No GPU or heavy dependency is required; the diffusion regeneration attack is
optional and falls back to a lightweight signal-processing regeneration.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _as_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    arr = img.astype(np.float32)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def jpeg_attack(img: np.ndarray, quality: int = 50, subsampling: str = "444") -> np.ndarray:
    img = _as_uint8(img)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if subsampling == "444":
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                   cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, buf = cv2.imencode(".jpg", bgr, params)
    if not ok:
        raise RuntimeError("JPEG encode failed")
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def noise_attack(img: np.ndarray, sigma: float = 8.0, seed: int = 42) -> np.ndarray:
    img = _as_uint8(img)
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def crop_resize_attack(img: np.ndarray, keep_ratio: float = 0.9,
                       seed: int = 42) -> np.ndarray:
    img = _as_uint8(img)
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    ch, cw = max(1, round(h * keep_ratio)), max(1, round(w * keep_ratio))
    top = int(rng.integers(0, h - ch + 1)) if h > ch else 0
    left = int(rng.integers(0, w - cw + 1)) if w > cw else 0
    crop = img[top:top + ch, left:left + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)


def scale_attack(img: np.ndarray, factor: float = 0.5) -> np.ndarray:
    img = _as_uint8(img)
    h, w = img.shape[:2]
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    small = cv2.resize(img, size,
                       interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def filter_attack(img: np.ndarray, kind: str = "gaussian",
                  sigma: float = 1.0, kernel_size: int = 5,
                  strength: float = 0.6) -> np.ndarray:
    img = _as_uint8(img)
    if kind == "gaussian":
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
    if kind == "median":
        return cv2.medianBlur(img, kernel_size)
    if kind == "sharpen":
        blurred = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32)
        out = img.astype(np.float32) * (1 + strength) - blurred * strength
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown filter kind: {kind}")


def regeneration_attack(img: np.ndarray, strength: float = 0.35,
                        seed: int = 42) -> np.ndarray:
    """Lightweight editing/regeneration fallback (no diffusion model needed).

    Simulates an img2img-style regeneration: downsample/upsample, smoothing,
    mild contrast/brightness shift, then re-sharpening.  Deterministic and fast.
    """
    img = _as_uint8(img)
    h, w = img.shape[:2]
    s = float(np.clip(strength, 0.0, 1.0))
    factor = 1.0 - 0.35 * s
    small = cv2.resize(img, (max(1, round(w * factor)), max(1, round(h * factor))),
                       interpolation=cv2.INTER_AREA)
    regen = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    if s > 0:
        k = 3 if s < 0.6 else 5
        regen = cv2.GaussianBlur(regen, (k, k), 0.4 + 1.2 * s)
        regen = regen * (1.0 + 0.12 * s) - 255.0 * 0.04 * s
        blurred = cv2.GaussianBlur(regen, (0, 0), 1.0)
        regen = regen + 0.35 * s * (regen - blurred)
    rng = np.random.default_rng(seed)
    regen = regen + rng.normal(0.0, 1.0 + 1.5 * s, regen.shape)
    return np.clip(np.round(regen), 0, 255).astype(np.uint8)


def diffusion_available() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch
        return torch.cuda.is_available() or (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except Exception:
        return False


def regeneration_attack_auto(img: np.ndarray, strength: float = 0.35,
                             seed: int = 42, allow_diffusion: bool = False) -> np.ndarray:
    """Fallback-first regeneration attack.

    Uses the lightweight fallback.  If ``allow_diffusion`` is True and
    diffusers + GPU are available, a Stable Diffusion img2img pass is attempted
    and falls back silently on any error.
    """
    if allow_diffusion and diffusion_available():
        try:
            from .generative import diffuse_regenerate
            return diffuse_regenerate(img, strength=strength, seed=seed)
        except Exception as exc:  # pragma: no cover - optional heavy path
            print(f"[attacks] diffusion regeneration unavailable, using fallback: {exc}")
    return regeneration_attack(img, strength=strength, seed=seed)


# Registry used by evaluate.py / demo.py.  Each entry: label -> (fn, kwargs)
def get_attack_specs() -> List[Tuple[str, str, Callable[[np.ndarray, int], np.ndarray]]]:
    """Return (attack_name, param_text, callable(img, seed)) triples."""
    specs: List[Tuple[str, str, Callable[[np.ndarray, int], np.ndarray]]] = [
        ("clean", "none", lambda x, s: _as_uint8(x)),
        ("jpeg_q75", "quality=75", lambda x, s: jpeg_attack(x, 75)),
        ("jpeg_q50", "quality=50", lambda x, s: jpeg_attack(x, 50)),
        ("jpeg_q30", "quality=30", lambda x, s: jpeg_attack(x, 30)),
        ("noise_s5", "sigma=5", lambda x, s: noise_attack(x, 5.0, s)),
        ("noise_s10", "sigma=10", lambda x, s: noise_attack(x, 10.0, s)),
        ("crop_keep90", "keep_ratio=0.90", lambda x, s: crop_resize_attack(x, 0.9, s)),
        ("crop_keep70", "keep_ratio=0.70", lambda x, s: crop_resize_attack(x, 0.7, s)),
        ("scale_050", "factor=0.50", lambda x, s: scale_attack(x, 0.5)),
        ("blur_gauss", "kind=gaussian;sigma=1.0;ksize=5",
         lambda x, s: filter_attack(x, "gaussian", sigma=1.0, kernel_size=5)),
        ("median_5", "kind=median;ksize=5",
         lambda x, s: filter_attack(x, "median", kernel_size=5)),
        ("sharpen", "kind=sharpen;sigma=1.0;strength=0.6",
         lambda x, s: filter_attack(x, "sharpen", sigma=1.0, strength=0.6)),
        ("regen_light", "fallback;strength=0.35",
         lambda x, s: regeneration_attack_auto(x, strength=0.35, seed=s)),
    ]
    return specs
