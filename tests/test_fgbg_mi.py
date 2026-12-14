# Tests for the BAM foreground/background mutual-information losses.

import copy
from pathlib import Path

import torch
import yaml

from ultralytics.models.utils.fgbg_loss import FgBgPrototypeNCELoss, balanced_bce, boxes_to_fg_mask, ring_mask
from ultralytics.nn.tasks import RTDETRDetectionModel

BAM_YAML = Path(__file__).parents[1] / "ultralytics/cfg/models/rt-detr/rtdetr-resnet50-bam.yaml"


def test_mask_box_covers_expected_cells():
    m = boxes_to_fg_mask(torch.tensor([[0.5, 0.5, 0.5, 0.5]]), torch.tensor([0]), 2, 8, 8)
    assert m.shape == (2, 1, 8, 8)
    assert m[0, 0, 2:6, 2:6].eq(1).all() and m[0].sum() == 16
    assert m[1].sum() == 0


def test_mask_tiny_box_marks_one_cell():
    m = boxes_to_fg_mask(torch.tensor([[0.51, 0.51, 0.004, 0.004]]), torch.tensor([0]), 1, 40, 40)
    assert m.sum() >= 1


def test_mask_empty_targets_all_background():
    m = boxes_to_fg_mask(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), 3, 5, 5)
    assert m.shape == (3, 1, 5, 5) and m.sum() == 0


def test_ring_excludes_fg_and_surrounds_it():
    fg = torch.zeros(1, 1, 9, 9)
    fg[0, 0, 4, 4] = 1
    r = ring_mask(fg, width=1)
    assert r.dtype == torch.bool
    assert not r[0, 0, 4, 4] and r.sum() == 8


def _fg(b=2, h=8, w=8):
    fg = torch.zeros(b, 1, h, w)
    fg[:, :, 3:5, 3:5] = 1
    return fg


def test_nce_finite_positive_and_grad():
    z = torch.randn(2, 16, 8, 8, requires_grad=True)
    loss = FgBgPrototypeNCELoss()(z, _fg())
    loss.backward()
    assert torch.isfinite(loss) and loss > 0 and z.grad.abs().sum() > 0


def test_nce_separated_lower_than_mixed():
    torch.manual_seed(0)
    fg = _fg()
    z_sep = torch.cat([fg, 1 - fg], 1)  # fg cells (1, 0), bg cells (0, 1)
    crit = FgBgPrototypeNCELoss()
    assert crit(z_sep, fg) < crit(torch.randn(2, 2, 8, 8), fg)


def test_nce_no_foreground_is_zero_and_finite():
    z = torch.randn(2, 16, 8, 8, requires_grad=True)
    loss = FgBgPrototypeNCELoss()(z, torch.zeros(2, 1, 8, 8))
    loss.backward()
    assert loss.item() == 0.0 and z.grad is not None


def test_nce_single_fg_image_uses_own_prototype():
    fg = _fg()
    fg[1] = 0
    loss = FgBgPrototypeNCELoss()(torch.randn(2, 16, 8, 8), fg)
    assert torch.isfinite(loss) and loss > 0


def test_nce_half_input_finite():
    loss = FgBgPrototypeNCELoss()(torch.randn(2, 16, 8, 8).half(), _fg())
    assert torch.isfinite(loss) and loss.dtype == torch.float32


def test_balanced_bce_ignores_class_imbalance():
    fg = _fg()
    logits = torch.where(fg > 0, 5.0, -5.0)
    assert balanced_bce(logits, fg) < 0.01 and balanced_bce(-logits, fg) > 4


def _model(**keys):
    cfg = yaml.safe_load(BAM_YAML.read_text())
    cfg.update(dict(bam_layer=5, **keys))
    m = RTDETRDetectionModel(cfg, nc=1, verbose=False)
    m.nc = 1  # set by the trainer (set_model_attributes) in real training
    return m


def _batch(bs=2, s=128):
    return {
        "img": torch.rand(bs, 3, s, s),
        "cls": torch.zeros(2, 1),
        "batch_idx": torch.tensor([0.0, 1.0]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.3, 0.3, 0.05, 0.05]]),
    }


def test_bam_nce_trains_bam_params():
    m = _model(bam_nce_weight=1.0).train()
    b = _batch()
    m.predict(b["img"])  # stores the BAM feature for _bam_losses
    terms = m._bam_losses({"bboxes": b["bboxes"], "batch_idx": b["batch_idx"].long()}, 2, b["img"])
    terms["bam_nce_loss"].backward()  # the NCE term alone, without the detection losses
    assert terms["bam_nce_loss"] > 0
    assert m.model[5].stem[0].weight.grad.abs().sum() > 0


def test_eval_loss_has_same_keys():
    m = _model(bam_nce_weight=1.0, bam_bce_weight=1.0)
    _, train_items = m.train().loss(_batch())
    with torch.no_grad():
        _, val_items = m.eval().loss(_batch())
    assert set(train_items) == set(val_items) and val_items["bam_nce_loss"] == 0


def test_zero_weights_give_zero_terms():
    _, items = _model().train().loss(_batch())
    assert items["bam_nce_loss"] == 0 and items["bam_bce_loss"] == 0


def test_model_deepcopies_after_train_step():
    m = _model(bam_nce_weight=1.0, bam_bce_weight=1.0).train()
    loss, _ = m.loss(_batch())
    loss.backward()
    copy.deepcopy(m)  # ModelEMA(model) does this in the trainer's NaN recovery
