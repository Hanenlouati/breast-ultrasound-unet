"""Run a trained model on one image (used by the web app)."""
import numpy as np
import tensorflow as tf
from PIL import Image

from busbra.config import IMG_SIZE


def load_model(path):
    # compile=False: the custom loss is only needed for training.
    return tf.keras.models.load_model(path, compile=False)


def segment(model, image, threshold=0.5):
    """PIL image (any size, any mode) -> (binary mask at original size, probability map)."""
    gray = image.convert("L")
    x = np.asarray(gray.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    prob = model.predict(x[None, ..., None], verbose=0)[0, ..., 0]
    prob_full = np.asarray(
        Image.fromarray((prob * 255).astype(np.uint8)).resize(gray.size, Image.BILINEAR), dtype=np.float32
    ) / 255.0
    return prob_full >= threshold, prob_full


def overlay(image, mask, color=(255, 60, 60), alpha=0.45):
    """Draw the mask in color on top of the grayscale image."""
    base = np.asarray(image.convert("L").convert("RGB"), dtype=np.float32)
    tint = np.zeros_like(base)
    tint[:] = color
    out = np.where(mask[..., None], (1 - alpha) * base + alpha * tint, base)
    return Image.fromarray(out.astype(np.uint8))
