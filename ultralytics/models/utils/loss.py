# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.loss import FocalLoss, VarifocalLoss
from ultralytics.utils.metrics import bbox_iou

from .ops import HungarianMatcher


class InfoNCELoss(nn.Module):
    """
    Class-aware foreground-background InfoNCE loss.

    Supports both single-class and multi-class
    object detection.

    Positives:
        Same-class matched foreground queries.

    Negatives:
        Different-class foreground queries and
        unmatched background queries.
    """

    def __init__(self, temperature=0.07):
        super().__init__()

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive"
            )

        self.temperature = temperature

    def forward(self, foreground, background, labels):

        n_fg = foreground.shape[0]
        n_bg = background.shape[0]

        labels = labels.reshape(-1).to(
            device=foreground.device,
            dtype=torch.long
        )

        if n_fg < 2:
            return foreground.float().sum() * 0.0

        # Disable AMP for numerical stability
        with torch.autocast(
            device_type=foreground.device.type,
            enabled=False
        ):

            # Normalize foreground embeddings
            foreground = F.normalize(
                foreground.float(),
                p=2,
                dim=-1
            )

            # Normalize background embeddings
            background = F.normalize(
                background.float(),
                p=2,
                dim=-1
            )

            # Foreground-to-foreground similarity
            fg_logits = (
                foreground @ foreground.T
            ) / self.temperature

            # Foreground-to-background similarity
            bg_logits = (
                foreground @ background.T
            ) / self.temperature

            # Exclude self-comparisons
            self_mask = torch.eye(
                n_fg,
                dtype=torch.bool,
                device=foreground.device
            )

            # Identify same-class foreground pairs
            same_class = (
                labels[:, None] == labels[None, :]
            )

            # Positive pairs
            positive_mask = (
                same_class & ~self_mask
            )

            # Different-class foreground negatives
            negative_mask = ~same_class

            # Anchors must have at least one positive
            has_positive = positive_mask.any(dim=1)

            # Negatives can come from either
            # foreground or background
            has_negative = (
                negative_mask.any(dim=1)
                | (n_bg > 0)
            )

            valid = has_positive & has_negative

            if not valid.any():
                return foreground.sum() * 0.0

            # Mask self-similarity
            fg_logits = fg_logits.masked_fill(
                self_mask,
                float("-inf")
            )

            # Combine all candidate similarities
            all_logits = torch.cat(
                [fg_logits, bg_logits],
                dim=1
            )

            # Stable log denominator
            log_denominator = torch.logsumexp(
                all_logits,
                dim=1,
                keepdim=True
            )

            # Foreground log probabilities
            log_prob = fg_logits - log_denominator

            # Retain only positive pairs
            positive_log_prob = log_prob.masked_fill(
                ~positive_mask,
                0.0
            )

            # Number of positives per anchor
            positive_count = positive_mask.sum(
                dim=1
            ).clamp_min(1)

            # Multi-positive InfoNCE
            loss = -(
                positive_log_prob.sum(dim=1)
                / positive_count
            )

            # Average over valid anchors
            return loss[valid].mean()


class DETRLoss(nn.Module):
    """DETR (DEtection TRansformer) Loss class for calculating various loss components.

    This class computes classification loss, bounding box loss, GIoU loss, and optionally auxiliary losses for the DETR
    object detection model.

    Attributes:
        nc (int): Number of classes.
        loss_gain (dict[str, float]): Coefficients for different loss components.
        aux_loss (bool): Whether to compute auxiliary losses.
        use_uni_match (bool): Whether to use a fixed layer for auxiliary branch label assignment.
        uni_match_ind (int): Index of fixed layer to use if use_uni_match is True.
        matcher (HungarianMatcher): Object to compute matching cost and indices.
        fl (FocalLoss | None): Focal Loss object if use_fl is True, otherwise None.
        vfl (VarifocalLoss | None): Varifocal Loss object if use_vfl is True, otherwise None.
        device (torch.device): Device on which tensors are stored.
    """

    def __init__(
        self,
        nc: int = 80,
        loss_gain: dict[str, float] | None = None,
        aux_loss: bool = True,
        use_fl: bool = True,
        use_vfl: bool = False,
        use_uni_match: bool = False,
        uni_match_ind: int = 0,
        gamma: float = 1.5,
        alpha: float = 0.25,
    ):
        """Initialize DETR loss function with customizable components and gains.

        Uses default loss_gain if not provided. Initializes HungarianMatcher with preset cost gains. Supports auxiliary
        losses and various loss types.

        Args:
            nc (int): Number of classes.
            loss_gain (dict[str, float], optional): Coefficients for different loss components.
            aux_loss (bool): Whether to use auxiliary losses from each decoder layer.
            use_fl (bool): Whether to use FocalLoss.
            use_vfl (bool): Whether to use VarifocalLoss.
            use_uni_match (bool): Whether to use fixed layer for auxiliary branch label assignment.
            uni_match_ind (int): Index of fixed layer for uni_match.
            gamma (float): The focusing parameter that controls how much the loss focuses on hard-to-classify examples.
            alpha (float): The balancing factor used to address class imbalance.
        """
        super().__init__()

        if loss_gain is None:
            loss_gain = {"class": 1, "bbox": 5, "giou": 2}
        self.nc = nc
        self.matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2})
        self.loss_gain = loss_gain
        self.aux_loss = aux_loss
        self.fl = FocalLoss(gamma, alpha) if use_fl else None
        self.vfl = VarifocalLoss(gamma, alpha) if use_vfl else None

        self.use_uni_match = use_uni_match
        self.uni_match_ind = uni_match_ind
        self.device = None

    def _get_loss_class(
        self, pred_scores: torch.Tensor, targets: torch.Tensor, gt_scores: torch.Tensor, num_gts: int, postfix: str = ""
    ) -> dict[str, torch.Tensor]:
        """Compute classification loss based on predictions, target values, and ground truth scores.

        Args:
            pred_scores (torch.Tensor): Predicted class scores with shape (B, N, C).
            targets (torch.Tensor): Target class indices with shape (B, N).
            gt_scores (torch.Tensor): Ground truth confidence scores with shape (B, N).
            num_gts (int): Number of ground truth objects.
            postfix (str, optional): String to append to the loss name for identification in multi-loss scenarios.

        Returns:
            (dict[str, torch.Tensor]): Dictionary containing classification loss value.

        Notes:
            The function supports different classification loss types:
            - Varifocal Loss (if self.fl and self.vfl are not None and num_gts > 0)
            - Focal Loss (if self.fl is not None)
            - BCE Loss (default fallback)
        """
        # Logits: [b, query, num_classes], gt_class: list[[n, 1]]
        name_class = f"loss_class{postfix}"
        bs, nq = pred_scores.shape[:2]
        # one_hot = F.one_hot(targets, self.nc + 1)[..., :-1]  # (bs, num_queries, num_classes)
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1]
        gt_scores = gt_scores.view(bs, nq, 1) * one_hot

        if self.fl:
            if num_gts and self.vfl:
                loss_cls = self.vfl(pred_scores, gt_scores, one_hot)
            else:
                loss_cls = self.fl(pred_scores, one_hot.float())
            loss_cls /= max(num_gts, 1) / nq
        else:
            loss_cls = nn.BCEWithLogitsLoss(reduction="none")(pred_scores, gt_scores).mean(1).sum()  # YOLO CLS loss

        return {name_class: loss_cls.squeeze() * self.loss_gain["class"]}

    def _get_loss_bbox(
        self, pred_bboxes: torch.Tensor, gt_bboxes: torch.Tensor, postfix: str = ""
    ) -> dict[str, torch.Tensor]:
        """Compute bounding box and GIoU losses for predicted and ground truth bounding boxes.

        Args:
            pred_bboxes (torch.Tensor): Predicted bounding boxes with shape (N, 4).
            gt_bboxes (torch.Tensor): Ground truth bounding boxes with shape (N, 4).
            postfix (str, optional): String to append to the loss names for identification in multi-loss scenarios.

        Returns:
            (dict[str, torch.Tensor]): Dictionary containing:
                - loss_bbox{postfix}: L1 loss between predicted and ground truth boxes, scaled by the bbox loss gain.
                - loss_giou{postfix}: GIoU loss between predicted and ground truth boxes, scaled by the giou loss gain.

        Notes:
            If no ground truth boxes are provided (empty list), zero-valued tensors are returned for both losses.
        """
        # Boxes: [b, query, 4], gt_bbox: list[[n, 4]]
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"

        loss = {}
        if len(gt_bboxes) == 0:
            # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            loss[name_bbox] = pred_bboxes[..., :0].sum()
            loss[name_giou] = pred_bboxes[..., :0].sum()
            return loss

        loss[name_bbox] = self.loss_gain["bbox"] * F.l1_loss(pred_bboxes, gt_bboxes, reduction="sum") / len(gt_bboxes)
        loss[name_giou] = 1.0 - bbox_iou(pred_bboxes, gt_bboxes, xywh=True, GIoU=True)
        loss[name_giou] = loss[name_giou].sum() / len(gt_bboxes)
        loss[name_giou] = self.loss_gain["giou"] * loss[name_giou]
        return {k: v.squeeze() for k, v in loss.items()}

    def _get_loss_aux(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
        match_indices: list[tuple] | None = None,
        postfix: str = "",
    ) -> dict[str, torch.Tensor]:
        """Get auxiliary losses for intermediate decoder layers.

        Args:
            pred_bboxes (torch.Tensor): Predicted bounding boxes from auxiliary layers.
            pred_scores (torch.Tensor): Predicted scores from auxiliary layers.
            gt_bboxes (torch.Tensor): Ground truth bounding boxes.
            gt_cls (torch.Tensor): Ground truth classes.
            gt_groups (list[int]): Number of ground truths per image.
            match_indices (list[tuple], optional): Pre-computed matching indices.
            postfix (str, optional): String to append to loss names.

        Returns:
            (dict[str, torch.Tensor]): Dictionary of auxiliary losses.
        """
        loss = torch.zeros(3, device=pred_bboxes.device)  # class, bbox, giou
        if match_indices is None and self.use_uni_match:
            match_indices = self.matcher(
                pred_bboxes[self.uni_match_ind],
                pred_scores[self.uni_match_ind],
                gt_bboxes,
                gt_cls,
                gt_groups,
            )
        for aux_bboxes, aux_scores in zip(pred_bboxes, pred_scores):
            loss_ = self._get_loss(
                aux_bboxes, aux_scores, gt_bboxes, gt_cls, gt_groups, postfix=postfix, match_indices=match_indices
            )
            loss[0] += loss_[f"loss_class{postfix}"]
            loss[1] += loss_[f"loss_bbox{postfix}"]
            loss[2] += loss_[f"loss_giou{postfix}"]

        return {
            f"loss_class_aux{postfix}": loss[0],
            f"loss_bbox_aux{postfix}": loss[1],
            f"loss_giou_aux{postfix}": loss[2],
        }

    @staticmethod
    def _get_index(match_indices: list[tuple]) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Extract batch indices, source indices, and destination indices from match indices.

        Args:
            match_indices (list[tuple]): List of tuples containing matched indices.

        Returns:
            batch_idx (tuple[torch.Tensor, torch.Tensor]): Tuple containing (batch_idx, src_idx).
            dst_idx (torch.Tensor): Destination indices.
        """
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(match_indices)])
        src_idx = torch.cat([src for (src, _) in match_indices])
        dst_idx = torch.cat([dst for (_, dst) in match_indices])
        return (batch_idx, src_idx), dst_idx

    def _get_loss(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
        postfix: str = "",
        match_indices: list[tuple] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Calculate losses for a single prediction layer.

        Args:
            pred_bboxes (torch.Tensor): Predicted bounding boxes.
            pred_scores (torch.Tensor): Predicted class scores.
            gt_bboxes (torch.Tensor): Ground truth bounding boxes.
            gt_cls (torch.Tensor): Ground truth classes.
            gt_groups (list[int]): Number of ground truths per image.
            postfix (str, optional): String to append to loss names.
            match_indices (list[tuple], optional): Pre-computed matching indices.

        Returns:
            (dict[str, torch.Tensor]): Dictionary of losses.
        """
        if match_indices is None:
            match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)

        idx, gt_idx = self._get_index(match_indices)
        pred_bboxes, gt_bboxes = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device)
        if len(gt_bboxes):
            gt_scores[idx] = bbox_iou(pred_bboxes.detach(), gt_bboxes, xywh=True).squeeze(-1)

        return {
            **self._get_loss_class(pred_scores, targets, gt_scores, len(gt_bboxes), postfix),
            **self._get_loss_bbox(pred_bboxes, gt_bboxes, postfix),
        }

    def forward(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        batch: dict[str, Any],
        postfix: str = "",
        match_indices: list[tuple] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Calculate loss for predicted bounding boxes and scores.

        Args:
            pred_bboxes (torch.Tensor): Predicted bounding boxes, shape (L, B, N, 4).
            pred_scores (torch.Tensor): Predicted class scores, shape (L, B, N, C).
            batch (dict[str, Any]): Batch information containing cls, bboxes, and gt_groups.
            postfix (str, optional): Postfix for loss names.
            match_indices (list[tuple], optional): Pre-computed matching indices, e.g. for denoising queries.

        Returns:
            (dict[str, torch.Tensor]): Computed losses, including main and auxiliary (if enabled).

        Notes:
            Uses last elements of pred_bboxes and pred_scores for main loss, and the rest for auxiliary losses if
            self.aux_loss is True.
        """
        self.device = pred_bboxes.device
        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]

        total_loss = self._get_loss(
            pred_bboxes[-1], pred_scores[-1], gt_bboxes, gt_cls, gt_groups, postfix=postfix, match_indices=match_indices
        )

        if self.aux_loss:
            total_loss.update(
                self._get_loss_aux(
                    pred_bboxes[:-1], pred_scores[:-1], gt_bboxes, gt_cls, gt_groups, match_indices, postfix
                )
            )

        return total_loss


class RTDETRDetectionLoss(DETRLoss):
    """Real-Time DEtection TRansformer (RT-DETR) Detection Loss class that extends the DETRLoss.

    This class computes the detection loss for the RT-DETR model, which includes the standard detection loss as well as
    an additional denoising training loss when provided with denoising metadata.
    """

    def __init__(
        self,
        *args,
        infonce_weight=0.1,
        temperature=0.07,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.infonce_weight = infonce_weight

        self.infonce = InfoNCELoss(
            temperature=temperature
        )


    def _get_infonce_loss(
        self,
        query_features,
        batch,
        match_indices
    ):
        """
        Extract matched foreground embeddings,
        foreground class labels, and unmatched
        background embeddings.
        """

        foreground_features = []
        background_features = []
        foreground_labels = []

        device = query_features.device

        num_queries = query_features.shape[1]

        gt_cls = batch["cls"].reshape(-1).to(
            device=device,
            dtype=torch.long
        )

        # Maximum background negatives per image
        max_negatives = 64

        for i, (query_idx, gt_idx) in enumerate(
            match_indices
        ):

            query_idx = query_idx.to(
                device=device,
                dtype=torch.long
            )

            gt_idx = gt_idx.to(
                device=device,
                dtype=torch.long
            )

            # ------------------------------------
            # 1. Collect foreground query features
            # ------------------------------------

            if query_idx.numel() > 0:

                foreground_features.append(
                    query_features[i, query_idx]
                )

                foreground_labels.append(
                    gt_cls[gt_idx]
                )

            # ------------------------------------
            # 2. Identify background queries
            # ------------------------------------

            background_mask = torch.ones(
                num_queries,
                dtype=torch.bool,
                device=device
            )

            background_mask[query_idx] = False

            bg_idx = torch.where(
                background_mask
            )[0]

            # ------------------------------------
            # 3. Sample background negatives
            # ------------------------------------

            if bg_idx.numel() > max_negatives:

                perm = torch.randperm(
                    bg_idx.numel(),
                    device=device
                )[:max_negatives]

                bg_idx = bg_idx[perm]

            if bg_idx.numel() > 0:

                background_features.append(
                    query_features[i, bg_idx]
                )

        # No foreground objects in this batch
        if not foreground_features:

            return query_features.float().sum() * 0.0

        # Combine foreground embeddings
        foreground = torch.cat(
            foreground_features,
            dim=0
        )

        # Combine foreground class labels
        labels = torch.cat(
            foreground_labels,
            dim=0
        )

        # Combine background embeddings
        if background_features:

            background = torch.cat(
                background_features,
                dim=0
            )

        else:

            background = foreground.new_empty(
                (0, foreground.shape[-1])
            )

        # Calculate generalized InfoNCE
        loss = self.infonce(
            foreground,
            background,
            labels
        )

        return loss


    def forward(
        self,
        preds,
        batch,
        dn_bboxes=None,
        dn_scores=None,
        dn_meta=None,
        query_features=None
    ):
        pred_bboxes, pred_scores = preds

        # Reuse final-layer Hungarian matching
        main_match_indices = None

        use_infonce = (
            query_features is not None
            and self.infonce_weight > 0
        )

        if use_infonce:
            with torch.no_grad():
                main_match_indices = self.matcher(
                    pred_bboxes[-1],
                    pred_scores[-1],
                    batch["bboxes"],
                    batch["cls"],
                    batch["gt_groups"]
                )

        # Preserve original detection and auxiliary loss.
        # See note below regarding matching.
        total_loss = super().forward(
            pred_bboxes,
            pred_scores,
            batch
        )

        # Existing denoising loss
        if dn_meta is not None:

            dn_pos_idx = dn_meta["dn_pos_idx"]
            dn_num_group = dn_meta["dn_num_group"]

            assert len(batch["gt_groups"]) == len(
                dn_pos_idx
            )

            dn_match_indices = self.get_dn_match_indices(
                dn_pos_idx,
                dn_num_group,
                dn_meta["dn_gt_idx"]
            )

            dn_loss = super().forward(
                dn_bboxes,
                dn_scores,
                batch,
                postfix="_dn",
                match_indices=dn_match_indices
            )

            total_loss.update(dn_loss)

        else:
            total_loss.update({
                f"{k}_dn": torch.tensor(
                    0.0, device=self.device
                )
                for k in total_loss
            })

        # New InfoNCE loss
        if use_infonce:

            loss_nce = self._get_infonce_loss(
                query_features,
                batch,
                main_match_indices
            )

            total_loss["loss_infonce"] = (
                self.infonce_weight * loss_nce
            )

        else:
            total_loss["loss_infonce"] = (
                pred_scores[..., :0].sum()
            )

        return total_loss


    @staticmethod
    def get_dn_match_indices(
        dn_pos_idx: list[torch.Tensor], dn_num_group: int, dn_gt_idx: list[torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Get match indices for denoising.

        Args:
            dn_pos_idx (list[torch.Tensor]): List of tensors containing positive indices for denoising.
            dn_num_group (int): Number of denoising groups.
            dn_gt_idx (list[torch.Tensor]): Ground truth index each image's denoising queries reconstruct.

        Returns:
            (list[tuple[torch.Tensor, torch.Tensor]]): List of tuples containing matched indices for denoising.
        """
        dn_match_indices = []
        for i, gt_idx in enumerate(dn_gt_idx):
            gt_idx = gt_idx.repeat(dn_num_group)
            assert len(dn_pos_idx[i]) == len(gt_idx), (
                f"Expected the same length, but got {len(dn_pos_idx[i])} and {len(gt_idx)} respectively."
            )
            dn_match_indices.append((dn_pos_idx[i], gt_idx))
        return dn_match_indices
