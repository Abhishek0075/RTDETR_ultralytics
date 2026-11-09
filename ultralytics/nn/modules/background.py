"""Lightweight context encoder for foreground-background RT-DETR."""

import torch
import torch.nn as nn


class BackgroundEncoder(nn.Module):
    """Encode shallow backbone features into a compact context feature map."""

    def __init__(self, in_channels: int = 128, hidden_channels: int = 256):
        super().__init__()
        print("BackgroundEncoder init called.")
        self.in_channels = in_channels

        self.encoder = nn.Sequential(
            # Project layer-1 features into a shared feature space.
            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),

            # Local context aggregation.
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),

            # P2 stride 4 -> context stride 16 for 640x640 input.
            nn.AvgPool2d(kernel_size=4, stride=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected BCHW feature tensor, got shape {tuple(x.shape)}"
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"got {x.shape[1]}. Check the model scale and YAML."
            )

        return self.encoder(x)