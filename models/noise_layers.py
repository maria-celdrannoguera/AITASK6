import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffJPEG(nn.Module):
    def __init__(self, quality_range=(55, 85)):
        super().__init__()
        self.quality_range = quality_range

        dct = torch.zeros((8, 8), dtype=torch.float32)
        for u in range(8):
            alpha = math.sqrt(1.0 / 8.0) if u == 0 else math.sqrt(2.0 / 8.0)
            for v in range(8):
                dct[u, v] = alpha * math.cos(((2 * v + 1) * u * math.pi) / 16.0)
        self.register_buffer("dct_mat", dct)

        q_luma = torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ], dtype=torch.float32)
        self.register_buffer("q_luma", q_luma)

        q_chroma = torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ], dtype=torch.float32)
        self.register_buffer("q_chroma", q_chroma)

    def _dct_quantize(self, ch, q_mat, scale):
        b, _, h, w = ch.shape
        q = torch.clamp((q_mat * scale + 50.0) / 100.0, min=1.0).view(1, 1, 1, 1, 8, 8)

        patches = (ch * 255.0 - 128.0).unfold(2, 8, 8).unfold(3, 8, 8)
        dct_coeffs = torch.matmul(self.dct_mat, torch.matmul(patches, self.dct_mat.t()))
        scaled = dct_coeffs / q
        quantized = scaled + (torch.round(scaled) - scaled).detach()
        dequantized = quantized * q

        rec_patches = torch.matmul(self.dct_mat.t(), torch.matmul(dequantized, self.dct_mat))
        rec = rec_patches.permute(0, 1, 2, 4, 3, 5).contiguous().view(b, 1, h, w)
        return (rec + 128.0) / 255.0

    def forward(self, x):
        _, _, h, w = x.shape
        quality = random.randint(*self.quality_range)
        scale = (5000.0 / quality) if quality < 50 else (200.0 - 2.0 * quality)

        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5

        cb_sub = F.avg_pool2d(cb, kernel_size=2, stride=2)
        cr_sub = F.avg_pool2d(cr, kernel_size=2, stride=2)

        y_rec = self._dct_quantize(y, self.q_luma, scale)
        cb_rec = self._dct_quantize(cb_sub, self.q_chroma, scale)
        cr_rec = self._dct_quantize(cr_sub, self.q_chroma, scale)

        cb_up = F.interpolate(cb_rec, size=(h, w), mode="bilinear", align_corners=False)
        cr_up = F.interpolate(cr_rec, size=(h, w), mode="bilinear", align_corners=False)

        r_out = y_rec + 1.402 * (cr_up - 0.5)
        g_out = y_rec - 0.344136 * (cb_up - 0.5) - 0.714136 * (cr_up - 0.5)
        b_out = y_rec + 1.772 * (cb_up - 0.5)

        return torch.clamp(torch.cat([r_out, g_out, b_out], dim=1), 0.0, 1.0)


class DifferentiableNoiseLayer(nn.Module):
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.diff_jpeg = DiffJPEG(quality_range=(55, 85))

        kernel = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ) / 16.0
        self.register_buffer("blur_kernel", kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def gaussian_noise(self, x):
        sigma = random.uniform(0.01, 0.035)
        return torch.clamp(x + torch.randn_like(x) * sigma, 0.0, 1.0)

    def gaussian_blur(self, x):
        return F.conv2d(x, self.blur_kernel, padding=1, groups=3)

    def diffusion_resize_sim(self, x):
        _, _, h, w = x.shape
        up = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        return F.interpolate(up, size=(h, w), mode="bilinear", align_corners=False)

    def forward(self, x):
        if not self.enabled:
            return x

        attacks = [
            lambda img: img,
            self.gaussian_noise,
            self.gaussian_blur,
            self.diffusion_resize_sim,
            self.diff_jpeg,
        ]
        chosen = random.choices(attacks, weights=[0.15, 0.15, 0.10, 0.15, 0.45], k=1)[0]
        return chosen(x)
