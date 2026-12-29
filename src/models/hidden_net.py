import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, message_length=32, hidden_channels=48):
        super().__init__()
        self.message_length = message_length

        # Base espacial 16x16 de media cero con amplitud inicial visible para arrancar el Decoder
        self.carrier_basis = nn.Parameter(
            torch.randn(message_length, 3, 16, 16) * 0.08
        )

        self.layers = nn.Sequential(
            ConvBNReLU(6, hidden_channels),
            ConvBNReLU(hidden_channels, hidden_channels),
            ConvBNReLU(hidden_channels, hidden_channels),
        )
        self.final_layer = nn.Conv2d(hidden_channels + 6, 3, kernel_size=1)
        nn.init.normal_(self.final_layer.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.final_layer.bias)

    def forward(self, image, message):
        b, _, h, w = image.shape
        msg_signed = message * 2.0 - 1.0

        basis_zm = self.carrier_basis - self.carrier_basis.mean(dim=(-2, -1), keepdim=True)
        tile_16 = torch.einsum("bm,mchw->bchw", msg_signed, basis_zm)
        carrier = tile_16.repeat(1, 1, (h + 15) // 16, (w + 15) // 16)[:, :, :h, :w]

        concat_in = torch.cat([image, carrier], dim=1)
        features = self.layers(concat_in)
        adaptive_residual = self.final_layer(torch.cat([features, concat_in], dim=1))

        delta = 0.25 * torch.tanh(carrier + adaptive_residual)
        return torch.clamp(image + delta, 0.0, 1.0)


class Decoder(nn.Module):
    def __init__(self, message_length=32, hidden_channels=64):
        super().__init__()
        # 4 reducciones stride=2 (256 -> 16) alineadas con el periodo 16x16, sin InstanceNorm2d
        self.layers = nn.Sequential(
            nn.Conv2d(9, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_channels * 2 * 16),
            nn.Linear(hidden_channels * 2 * 16, message_length),
        )

    def forward(self, watermarked_image):
        hp3 = watermarked_image - F.avg_pool2d(
            watermarked_image, kernel_size=3, stride=1, padding=1
        )
        hp5 = watermarked_image - F.avg_pool2d(
            watermarked_image, kernel_size=5, stride=1, padding=2
        )
        x = torch.cat([hp3, hp5, watermarked_image], dim=1)
        x = self.layers(x)
        x = x.view(x.size(0), -1)
        return self.head(x)


class HiDDeNWatermarker(nn.Module):
    def __init__(self, message_length=32, hidden_channels=64):
        super().__init__()
        self.encoder = Encoder(message_length, hidden_channels=48)
        self.decoder = Decoder(message_length, hidden_channels=hidden_channels)

    def encode(self, image, message):
        return self.encoder(image, message)

    def decode(self, watermarked_image):
        logits = self.decoder(watermarked_image)
        return (torch.sigmoid(logits) > 0.5).float()
