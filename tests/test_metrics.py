"""Dice / IoU must behave as defined: 1 for perfect overlap, ~0 for none."""
import numpy as np
import pytest

from busbra.metrics import dice_coef, dice_iou_per_image


def square_mask(top, left, size=8, img=32):
    m = np.zeros((img, img, 1), dtype=np.float32)
    m[top : top + size, left : left + size] = 1
    return m


def test_perfect_overlap_scores_one():
    y = square_mask(4, 4)[None]
    dice, iou = dice_iou_per_image(y, y)
    assert dice[0] == pytest.approx(1.0)
    assert iou[0] == pytest.approx(1.0)


def test_no_overlap_scores_near_zero():
    y_true = square_mask(0, 0)[None]
    y_pred = square_mask(20, 20)[None]
    dice, iou = dice_iou_per_image(y_true, y_pred)
    assert dice[0] < 0.01
    assert iou[0] < 0.01


def test_half_overlap_matches_formula():
    # Two 8x8 squares shifted by 4 columns share 32 of 64 pixels each.
    y_true = square_mask(0, 0)[None]
    y_pred = square_mask(0, 4)[None]
    dice, iou = dice_iou_per_image(y_true, y_pred)
    assert dice[0] == pytest.approx((2 * 32 + 1) / (64 + 64 + 1))
    assert iou[0] == pytest.approx((32 + 1) / (96 + 1))


def test_one_score_per_image():
    batch = np.stack([square_mask(0, 0), square_mask(10, 10), square_mask(20, 20)])
    dice, iou = dice_iou_per_image(batch, batch)
    assert dice.shape == (3,) and iou.shape == (3,)


def test_soft_dice_agrees_with_hard_dice_on_binary_masks():
    y_true = square_mask(0, 0)[None]
    y_pred = square_mask(0, 4)[None]
    hard, _ = dice_iou_per_image(y_true, y_pred)
    soft = float(dice_coef(y_true, y_pred))
    assert soft == pytest.approx(hard[0], abs=1e-6)
