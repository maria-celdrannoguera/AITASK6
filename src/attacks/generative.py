"""Optional diffusion-based regeneration attack (Stable Diffusion img2img).

This module is optional and degrades gracefully: if diffusers or a GPU is not
available, callers should use ``attacks.pipeline.regeneration_attack`` (the
lightweight fallback).  Running this file directly regenerates the precomputed
sample attacks in ``data/`` when the environment allows it.

Usage:
    python src/attacks/generative.py
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

_PIPE = None


def _load_pipe():
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=dtype,
    )
    if device == "cuda":
        pipe = pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    _PIPE = pipe
    return pipe


def diffuse_regenerate(img_rgb: np.ndarray, strength: float = 0.35,
                       seed: int = 42, prompt: str = "") -> np.ndarray:
    """Regenerate an RGB uint8 image with Stable Diffusion img2img."""
    import torch

    pipe = _load_pipe()
    h, w = img_rgb.shape[:2]
    pil = Image.fromarray(img_rgb).resize((512, 512))
    generator = torch.Generator("cuda" if torch.cuda.is_available() else "cpu")
    generator.manual_seed(int(seed))
    result = pipe(
        prompt=prompt,
        image=pil,
        strength=float(strength),
        guidance_scale=1.0,
        num_inference_steps=50,
        generator=generator,
    ).images[0]
    result = result.resize((w, h))
    return np.array(result.convert("RGB"), dtype=np.uint8)


def main():
    images = ["test", "city", "animal", "person", "object"]
    strengths = [0.1, 0.3, 0.5, 0.7]
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    samples_dir = os.path.join(project_root, "data", "samples")
    out_dir = os.path.join(samples_dir, "diffusion_attacks")
    os.makedirs(out_dir, exist_ok=True)
    for name in images:
        image = Image.open(os.path.join(samples_dir, name + ".png")).convert("RGB")
        image = np.array(image.resize((256, 256)))
        for strength in strengths:
            out = diffuse_regenerate(image, strength=strength, seed=42)
            Image.fromarray(out).save(
                os.path.join(out_dir, f"{name}_attack_{strength}.png")
            )
            print(name, "Attack completed:", strength)


if __name__ == "__main__":
    main()
