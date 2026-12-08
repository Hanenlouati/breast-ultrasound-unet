"""The U-Net and the inference helper return what the app expects."""
import numpy as np
from PIL import Image

from busbra.inference import overlay, segment
from busbra.model import build_unet


def small_unet():
    # Few filters: same architecture, fast enough for CI.
    return build_unet(img_size=128, base_filters=4)


def test_unet_output_is_one_probability_per_pixel():
    model = small_unet()
    out = model.predict(np.random.rand(2, 128, 128, 1).astype(np.float32), verbose=0)
    assert out.shape == (2, 128, 128, 1)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_segment_returns_mask_at_original_size():
    model = small_unet()
    image = Image.fromarray((np.random.rand(150, 200) * 255).astype(np.uint8))
    mask, prob = segment(model, image)
    assert mask.shape == (150, 200) and mask.dtype == bool
    assert prob.shape == (150, 200)


def test_overlay_keeps_image_size_and_is_rgb():
    image = Image.fromarray((np.random.rand(60, 80) * 255).astype(np.uint8))
    mask = np.zeros((60, 80), dtype=bool)
    mask[10:30, 10:30] = True
    out = overlay(image, mask)
    assert out.size == (80, 60) and out.mode == "RGB"
