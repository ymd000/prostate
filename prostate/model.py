"""U-Net baseline and an upsampling decoder for frozen GigaPath-Flash tokens."""

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, normalization: str = "group"):
        if normalization not in ("group", "none"):
            raise ValueError("normalization must be group or none")
        layers = []
        groups = min(8, max(1, out_channels // 2))
        while out_channels % groups:
            groups -= 1
        for channels in (in_channels, out_channels):
            layers.append(nn.Conv2d(channels, out_channels, 3, padding=1))
            if normalization == "group":
                layers.append(nn.GroupNorm(groups, out_channels))
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class UNet(nn.Module):
    def __init__(self, num_classes: int = 5, base_channels: int = 32, normalization: str = "group"):
        super().__init__()
        if num_classes < 2 or base_channels < 1:
            raise ValueError("num_classes >= 2 and base_channels >= 1 are required")
        channels = [base_channels * 2**level for level in range(5)]
        self.encoders = nn.ModuleList(
            DoubleConv(in_channels, out_channels, normalization)
            for in_channels, out_channels in zip([3, *channels[:-1]], channels, strict=True)
        )
        self.pool = nn.MaxPool2d(2)
        self.upsamples = nn.ModuleList(
            nn.ConvTranspose2d(channels[level + 1], channels[level], 2, stride=2)
            for level in reversed(range(4))
        )
        self.decoders = nn.ModuleList(
            DoubleConv(channels[level] * 2, channels[level], normalization)
            for level in reversed(range(4))
        )
        self.head = nn.Conv2d(base_channels, num_classes, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skips = []
        features = image
        for level, encoder in enumerate(self.encoders):
            if level:
                features = self.pool(features)
            features = encoder(features)
            skips.append(features)
        for upsample, decoder, skip in zip(
            self.upsamples, self.decoders, reversed(skips[:-1]), strict=True
        ):
            features = upsample(features)
            if features.shape[-2:] != skip.shape[-2:]:
                features = F.interpolate(
                    features, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            features = decoder(torch.cat((skip, features), dim=1))
        return self.head(features)


class TokenDecoder(nn.Module):
    """Upsampling decoder for frozen spatial tokens, including UNI2's 14px tokens.

    Input:  (B, token_dim, rows, columns)
    Output: (B, num_classes, rows * token_size, columns * token_size)
    Defaults preserve the existing 384-channel, 16px GigaPath decoder.
    """

    TOKEN_DIM = 384

    def __init__(
        self,
        num_classes: int = 5,
        base_channels: int = 32,
        normalization: str = "group",
        token_dim: int = 384,
        token_size: int = 16,
    ):
        super().__init__()
        if num_classes < 2 or min(base_channels, token_dim, token_size) < 1:
            raise ValueError("num_classes >= 2 and positive channel/token sizes are required")
        self.token_size = token_size
        # channel schedule: token_dim → 256 → 128 → 64 → 32
        channels = [base_channels * 2**i for i in range(4)]  # [32, 64, 128, 256]
        in_ch = [token_dim] + list(reversed(channels[1:]))
        out_ch = list(reversed(channels))  # [256, 128, 64, 32]
        self.upsamples = nn.ModuleList(
            nn.ConvTranspose2d(ic, oc, 2, stride=2) for ic, oc in zip(in_ch, out_ch)
        )
        self.decoders = nn.ModuleList(DoubleConv(oc, oc, normalization) for oc in out_ch)
        self.head = nn.Conv2d(channels[0], num_classes, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, TOKEN_DIM, grid, grid)
        x = tokens
        for upsample, decoder in zip(self.upsamples, self.decoders):
            x = decoder(upsample(x))
        logits = self.head(x)
        if self.token_size != 16:
            logits = F.interpolate(
                logits,
                size=(tokens.shape[-2] * self.token_size, tokens.shape[-1] * self.token_size),
                mode="bilinear",
                align_corners=False,
            )
        return logits
