"""Segmentation loss and metrics.

Accuracy is misleading here: the tumor is often <10% of the image, so predicting
"background everywhere" already scores ~90%. Dice and IoU only reward overlap
with the tumor itself.
"""
import numpy as np
import tensorflow as tf

SMOOTH = 1.0


def dice_coef(y_true, y_pred):
    """Soft Dice on a batch: 2|A∩B| / (|A| + |B|)."""
    y_true = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_pred = tf.reshape(y_pred, [tf.shape(y_pred)[0], -1])
    inter = tf.reduce_sum(y_true * y_pred, axis=1)
    total = tf.reduce_sum(y_true, axis=1) + tf.reduce_sum(y_pred, axis=1)
    return tf.reduce_mean((2.0 * inter + SMOOTH) / (total + SMOOTH))


def bce_dice_loss(y_true, y_pred):
    """Binary cross-entropy (per-pixel) + Dice loss (overlap): a common, stable mix."""
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + (1.0 - dice_coef(y_true, y_pred))


def dice_iou_per_image(y_true, y_pred_bin):
    """Hard Dice and IoU for each image (numpy, thresholded predictions)."""
    t = y_true.reshape(len(y_true), -1).astype(bool)
    p = y_pred_bin.reshape(len(y_pred_bin), -1).astype(bool)
    inter = (t & p).sum(1)
    union = (t | p).sum(1)
    dice = (2 * inter + SMOOTH) / (t.sum(1) + p.sum(1) + SMOOTH)
    iou = (inter + SMOOTH) / (union + SMOOTH)
    return dice, iou
