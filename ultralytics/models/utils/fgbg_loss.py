# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Foreground/background losses applied to the Background Attention Module (BAM) feature map."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def boxes_to_fg_mask(
    bboxes: torch.Tensor, batch_idx: torch.Tensor, batch_size: int, height: int, width: int
) -> torch.Tensor:
    """Rasterize ground-truth boxes into a foreground mask at feature resolution.

    Box edges are floored/ceiled outward, so every box covers at least one cell even when it is smaller than the
    feature stride.

    Args:
        bboxes (torch.Tensor): Normalized xywh boxes with shape (N, 4).
        batch_idx (torch.Tensor): Image index of each box with shape (N,).
        batch_size (int): Number of images B.
        height (int): Feature map height H.
        width (int): Feature map width W.

    Returns:
        (torch.Tensor): Float mask with shape (B, 1, H, W); 1 inside any box, 0 elsewhere.
    """
    mask = torch.zeros(batch_size, 1, height, width, device=bboxes.device)
    for (cx, cy, w, h), b in zip(bboxes.tolist(), batch_idx.view(-1).long().tolist()):
        x1 = max(0, min(width, math.floor((cx - w / 2) * width)))
        y1 = max(0, min(height, math.floor((cy - h / 2) * height)))
        x2 = max(0, min(width, math.ceil((cx + w / 2) * width)))
        y2 = max(0, min(height, math.ceil((cy + h / 2) * height)))
        if x2 > x1 and y2 > y1:
            mask[b, 0, y1:y2, x1:x2] = 1.0
    return mask


def ring_mask(fg: torch.Tensor, width: int = 2) -> torch.Tensor:
    """Return background cells within `width` cells of the foreground.

    Args:
        fg (torch.Tensor): Foreground mask with shape (B, 1, H, W).
        width (int): Ring width in cells.

    Returns:
        (torch.Tensor): Boolean mask with shape (B, 1, H, W).
    """
    dilated = F.max_pool2d(fg.float(), kernel_size=2 * width + 1, stride=1, padding=width)
    return (dilated > 0) & (fg <= 0)
