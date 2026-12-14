# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Foreground/background losses applied to the Background Attention Module (BAM) feature map."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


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


def balanced_bce(logits: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy averaged separately over foreground and background cells, then over the two.

    Args:
        logits (torch.Tensor): Foreground logits with shape (B, 1, H, W).
        fg (torch.Tensor): Foreground mask (target) with shape (B, 1, H, W).

    Returns:
        (torch.Tensor): Scalar loss, insensitive to the foreground/background area ratio.
    """
    fg = fg.float()
    loss = F.binary_cross_entropy_with_logits(logits.float(), fg, reduction="none")
    bg = 1.0 - fg
    return 0.5 * ((loss * fg).sum() / fg.sum().clamp_min(1) + (loss * bg).sum() / bg.sum().clamp_min(1))


class FgBgPrototypeNCELoss(nn.Module):
    """Foreground-prototype InfoNCE on a dense feature map, with hard background negatives.

    Each foreground cell is an anchor. Its single positive is the mean foreground prototype of the other images in the
    batch (its own image's prototype if no other image has foreground). Negatives are background cells pooled over the
    batch: a ring around each object, the background cells most similar to the positive, and random background cells.
    """

    def __init__(
        self,
        temperature: float = 0.1,
        max_anchors: int = 256,
        neg_per_image: int = 64,
        hard_frac: float = 0.5,
        ring_width: int = 2,
    ):
        """Initialize the loss.

        Args:
            temperature (float): Softmax temperature.
            max_anchors (int): Maximum foreground anchors per batch.
            neg_per_image (int): Hard plus random background negatives per image (ring cells capped to the same number).
            hard_frac (float): Fraction of `neg_per_image` chosen as the most positive-like background cells.
            ring_width (int): Width in cells of the background ring around each object.
        """
        super().__init__()
        self.temperature = temperature
        self.max_anchors = max_anchors
        self.neg_per_image = neg_per_image
        self.n_hard = int(hard_frac * neg_per_image)
        self.ring_width = ring_width

    def forward(self, z: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
        """Compute the loss.

        Args:
            z (torch.Tensor): Embeddings with shape (B, D, H, W).
            fg (torch.Tensor): Foreground mask with shape (B, 1, H, W).

        Returns:
            (torch.Tensor): Scalar fp32 loss; 0 when the batch has no foreground or no background cell.
        """
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = F.normalize(z.float(), dim=1).permute(0, 2, 3, 1)  # B, H, W, D
            is_fg = fg[:, 0] > 0
            is_bg = ~is_fg
            if not is_fg.any() or not is_bg.any():
                return z.sum() * 0.0

            # Per-image foreground prototypes and the positive each image's anchors are pulled to
            has_fg = is_fg.flatten(1).any(1).float()  # B
            count = is_fg.flatten(1).sum(1).clamp_min(1)
            proto = F.normalize((z * is_fg[..., None]).flatten(1, 2).sum(1) / count[:, None], dim=-1)  # B, D
            proto = proto * has_fg[:, None]
            n_other = has_fg.sum() - has_fg
            others = (proto.sum(0, keepdim=True) - proto) / n_other.clamp_min(1)[:, None]
            pos = F.normalize(torch.where(n_other[:, None] > 0, others, proto), dim=-1)  # B, D

            # Anchors: foreground cells, subsampled
            b_idx, y_idx, x_idx = is_fg.nonzero(as_tuple=True)
            if b_idx.numel() > self.max_anchors:
                keep = torch.randperm(b_idx.numel(), device=z.device)[: self.max_anchors]
                b_idx, y_idx, x_idx = b_idx[keep], y_idx[keep], x_idx[keep]
            anchors = z[b_idx, y_idx, x_idx]  # A, D

            # Negatives: ring + hard + random background cells per image, pooled over the batch
            ring = ring_mask(fg, self.ring_width)[:, 0].flatten(1)
            bg_flat = is_bg.flatten(1)
            z_flat = z.flatten(1, 2)  # B, HW, D
            negatives = []
            for b in range(z.shape[0]):
                chosen = torch.zeros_like(bg_flat[b])
                ring_idx = ring[b].nonzero().squeeze(1)
                chosen[ring_idx[torch.randperm(ring_idx.numel(), device=z.device)[: self.neg_per_image]]] = True
                with torch.no_grad():
                    sim = (z_flat[b] @ pos[b]).masked_fill(~bg_flat[b] | chosen, float("-inf"))
                    n_hard = min(self.n_hard, int(torch.isfinite(sim).sum()))
                    chosen[sim.topk(n_hard).indices] = True
                rest = (bg_flat[b] & ~chosen).nonzero().squeeze(1)
                n_rand = self.neg_per_image - n_hard
                chosen[rest[torch.randperm(rest.numel(), device=z.device)[:n_rand]]] = True
                negatives.append(z_flat[b][chosen])
            negatives = torch.cat(negatives)  # K, D

            logits = torch.cat([(anchors * pos[b_idx]).sum(-1, keepdim=True), anchors @ negatives.T], 1)
            target = torch.zeros(len(anchors), dtype=torch.long, device=z.device)
            return F.cross_entropy(logits / self.temperature, target)
