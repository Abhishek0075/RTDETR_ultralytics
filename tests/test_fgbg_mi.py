# Tests for the BAM foreground/background mutual-information losses.

import torch

from ultralytics.models.utils.fgbg_loss import boxes_to_fg_mask, ring_mask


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
