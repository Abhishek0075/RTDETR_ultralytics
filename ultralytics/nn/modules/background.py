"""Receptive-Field Context & Background Attention Modules for RT-DETR."""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from einops import rearrange
except ImportError:
    rearrange = None


class SE(nn.Module):
    """Squeeze-and-Excitation Channel Attention module."""

    def __init__(self, in_channel: int, ratio: int = 16):
        super().__init__()
        reduced = max(1, in_channel // ratio) if in_channel >= ratio else ratio
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(in_channel, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, in_channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        y = self.gap(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return y


class RFCBAMConv(nn.Module):
    """Receptive-Field Attention Convolution with CBAM (RFCBAMConv).

    Combines Channel Attention (SE) and Receptive Field Attention (RFA)
    with kernel-window spatial unfolding and folding convolution.
    """

    def __init__(self, in_channel: int, out_channel: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        assert kernel_size % 2 != 0, "the kernel_size must be odd."
        self.kernel_size = kernel_size
        k = kernel_size

        self.generate = nn.Sequential(
            nn.Conv2d(
                in_channel,
                in_channel * (k**2),
                kernel_size=k,
                padding=k // 2,
                stride=stride,
                groups=in_channel,
                bias=False,
            ),
            nn.BatchNorm2d(in_channel * (k**2)),
            nn.ReLU(inplace=True),
        )

        self.se = SE(in_channel)
        self.get_weight = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid(),
        )

        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=k, stride=k),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        channel_attention = self.se(x)
        generate_feature = self.generate(x)

        h, w = generate_feature.shape[2:]
        k = self.kernel_size

        # Unfold receptive field across spatial grid: [B, C*k^2, H, W] -> [B, C, H*k, W*k]
        if rearrange is not None:
            generate_feature = generate_feature.view(b, c, k**2, h, w)
            generate_feature = rearrange(
                generate_feature,
                "b c (n1 n2) h w -> b c (h n1) (w n2)",
                n1=k,
                n2=k,
            )
        else:
            generate_feature = (
                generate_feature.view(b, c, k, k, h, w)
                .permute(0, 1, 4, 2, 5, 3)
                .contiguous()
                .view(b, c, h * k, w * k)
            )

        unfold_feature = generate_feature * channel_attention
        max_feature, _ = torch.max(generate_feature, dim=1, keepdim=True)
        mean_feature = torch.mean(generate_feature, dim=1, keepdim=True)
        receptive_field_attention = self.get_weight(torch.cat((max_feature, mean_feature), dim=1))
        conv_data = unfold_feature * receptive_field_attention
        return self.conv(conv_data)


class BackgroundAttentionModule(nn.Module):
    """Background Attention Module (BAM) from the paper:

    Structure:
        Conv2d 3x3 -> [RFCBAMConv] x 4 -> (optional pooling)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        num_blocks: int = 4,
        downsample: bool = True,
        hidden_channels: int | None = None,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = hidden_channels if hidden_channels is not None else in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Initial 3x3 Conv
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # 4x RFCBAMConv Block stack
        self.blocks = nn.Sequential(
            *[
                RFCBAMConv(out_channels, out_channels, kernel_size=3, stride=1)
                for _ in range(num_blocks)
            ]
        )

        # Optional pooling (used when downsampling P2 stride 4 to context stride 16)
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4) if downsample else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected BCHW feature tensor, got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )
        x = self.stem(x)
        x = self.blocks(x)
        return self.pool(x)


# Backward-compatible alias
BackgroundEncoder = BackgroundAttentionModule

class BackgroundFeatureFusion(nn.Module):
    """Fuse projected P4 features with BAM background context."""

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("Expected [p4_feature, background_feature].")

        p4, background = x

        if p4.shape != background.shape:
            raise ValueError(
                f"Feature shapes must match: P4={p4.shape}, "
                f"background={background.shape}"
            )

        return p4 + background
        
