"""RT-DETR with box-complement background supervision."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.nn.modules import BackgroundAttentionModule


class BackgroundRTDETRDetectionModel(RTDETRDetectionModel):
    """RT-DETR with an auxiliary background prediction branch.

    The background encoder architecture is configurable via YAML keys:
        bam_in_channels  (int, default 128): channels of P2 (layer 1) feature map.
        bam_out_channels (int, default 256): context feature channels fed to background_head.
        bam_num_blocks   (int, default 4):   number of RFCBAMConv blocks.

    Example YAML snippet:
        bam_in_channels: 128
        bam_out_channels: 256
        bam_num_blocks: 4
    """

    def __init__(
        self,
        cfg="rtdetr-l.yaml",
        ch=3,
        nc=None,
        verbose=True,
    ):
        super().__init__(
            cfg=cfg,
            ch=ch,
            nc=nc,
            verbose=verbose,
        )

        if not hasattr(self, "nc") or self.nc is None:
            self.nc = getattr(
                self.model[-1],
                "nc",
                self.yaml.get("nc", 80),
            )

        # Read BAM configuration from YAML (or use defaults)
        bam_in  = self.yaml.get("bam_in_channels", 128)
        bam_out = self.yaml.get("bam_out_channels", 256)
        bam_n   = self.yaml.get("bam_num_blocks",   4)

        # Ensure layer 1 feature map is retained in y[1] for background encoder
        if 1 not in self.save:
            self.save.append(1)
            self.save.sort()

        # Background Attention Module: Conv3x3 -> [RFCBAMConv] x bam_num_blocks -> AvgPool4x4
        self.background_encoder = BackgroundAttentionModule(
            in_channels=bam_in,
            out_channels=bam_out,
            num_blocks=bam_n,
            downsample=True,
        )

        # Predict background probability: [B, bam_out, 40, 40] -> [B, 1, 40, 40]
        self.background_head = nn.Conv2d(
            bam_out,
            1,
            kernel_size=1,
        )

        self.background_context = None
        self.background_logits = None

        # Auxiliary loss contribution (scaled to match detection loss magnitude).
        self.bg_loss_weight = 1.0

    def predict(
        self,
        x,
        profile=False,
        batch=None,
        augment=False,
        embed=None,
    ):
        """Run RT-DETR with background-aware feature attention."""
        if embed is not None or augment:
            return super().predict(
                x,
                profile=profile,
                batch=batch,
                augment=augment,
                embed=embed,
            )

        # Clear previous forward-pass values.
        self.background_context = None
        self.background_logits = None

        y, dt = [], []
        for m in self.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)
            y.append(x if m.i in self.save else None)

        # Compute background branch directly from layer 1 features (y[1])
        if y[1] is None:
            raise RuntimeError("Layer 1 features were not saved. Check self.save list.")

        self.background_context = self.background_encoder(y[1])
        self.background_logits = self.background_head(self.background_context)

        # Make logits available to the decoder
        decoder = self.model[-1]
        decoder.background_logits = self.background_logits

        try:
            predictions = decoder([y[j] for j in decoder.f], batch)
        finally:
            decoder.background_logits = None

        return predictions

    @staticmethod
    def make_background_target(
        batch,
        height,
        width,
        device,
    ):
        """
        Create a box-complement background target.

        1 = outside all ground-truth boxes.
        0 = inside a ground-truth box.

        This is a geometric box-complement proxy, not semantic
        background ground truth.
        """

        images = batch["img"]
        batch_size = images.shape[0]

        target = torch.ones(
            (batch_size, 1, height, width),
            device=device,
            dtype=torch.float32,
        )

        boxes = batch["bboxes"].to(
            device=device,
            dtype=torch.float32,
        )

        batch_idx = batch["batch_idx"].to(
            device=device,
        ).view(-1).long()

        if boxes.numel() == 0:
            return target

        if boxes.ndim != 2 or boxes.shape[-1] != 4:
            raise ValueError(
                f"Expected bboxes with shape [N, 4], "
                f"got {tuple(boxes.shape)}"
            )

        if boxes.shape[0] != batch_idx.numel():
            raise ValueError(
                "bboxes and batch_idx must have equal lengths."
            )

        # Normalized xywh -> normalized xyxy.
        cx, cy, bw, bh = boxes.unbind(dim=1)

        x1 = (cx - bw / 2).clamp(0, 1)
        y1 = (cy - bh / 2).clamp(0, 1)
        x2 = (cx + bw / 2).clamp(0, 1)
        y2 = (cy + bh / 2).clamp(0, 1)

        for i in range(boxes.shape[0]):
            image_id = int(batch_idx[i].item())

            if image_id < 0 or image_id >= batch_size:
                raise ValueError(
                    f"Invalid batch_idx value: {image_id}"
                )

            left = max(
                0,
                min(width, int(torch.floor(x1[i] * width).item())),
            )
            top = max(
                0,
                min(height, int(torch.floor(y1[i] * height).item())),
            )
            right = max(
                0,
                min(width, int(torch.ceil(x2[i] * width).item())),
            )
            bottom = max(
                0,
                min(height, int(torch.ceil(y2[i] * height).item())),
            )

            if right > left and bottom > top:
                target[
                    image_id,
                    0,
                    top:bottom,
                    left:right,
                ] = 0.0

        return target

    @staticmethod
    def balanced_background_loss(logits, target):
        """Balance the foreground and background pixel contributions."""

        loss = F.binary_cross_entropy_with_logits(
            logits,
            target,
            reduction="none",
        )

        foreground = (target == 0).float()
        background = (target == 1).float()

        fg_loss = (
            (loss * foreground).sum()
            / foreground.sum().clamp_min(1)
        )

        bg_loss = (
            (loss * background).sum()
            / background.sum().clamp_min(1)
        )

        return 0.5 * (fg_loss + bg_loss)

    def loss(self, batch, preds=None):
        """Original RT-DETR loss plus auxiliary background loss."""

        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        img = batch["img"]
        bs = img.shape[0]

        batch_idx = batch["batch_idx"]

        gt_groups = [
            (batch_idx == i).sum().item()
            for i in range(bs)
        ]

        targets = {
            "cls": batch["cls"].to(
                img.device,
                dtype=torch.long,
            ).view(-1),

            "bboxes": batch["bboxes"].to(img.device),

            "batch_idx": batch_idx.to(
                img.device,
                dtype=torch.long,
            ).view(-1),

            "gt_groups": gt_groups,
        }

        if preds is None:
            preds = self.predict(
                img,
                batch=targets,
            )

        # Original RT-DETR detection loss.
        detection_loss, loss_items = super().loss(
            batch,
            preds,
        )

        if self.background_logits is None:
            raise RuntimeError(
                "Background logits were not generated."
            )

        # Create background target at prediction resolution.
        target = self.make_background_target(
            batch,
            height=self.background_logits.shape[-2],
            width=self.background_logits.shape[-1],
            device=self.background_logits.device,
        )

        # Auxiliary background loss.
        auxiliary_loss = self.balanced_background_loss(
            self.background_logits,
            target,
        )

        total_loss = (
            detection_loss
            + self.bg_loss_weight * auxiliary_loss
        )

        loss_items["background_loss"] = auxiliary_loss.detach()

        return total_loss, loss_items
