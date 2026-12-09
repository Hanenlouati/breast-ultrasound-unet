"""The CNN classifier returns one probability per image, and the ONNX copy matches Keras."""
from pathlib import Path

import numpy as np
import pytest

from busbra.classifier import build_cnn

ROOT = Path(__file__).parent.parent
KERAS = ROOT / "models" / "cnn_busbra.keras"
ONNX = ROOT / "web" / "cnn_busbra.onnx"


def small_cnn(**kw):
    # Few filters: same architecture, fast enough for CI.
    return build_cnn(img_size=128, depth=3, base_filters=4, dense_units=8, **kw)


def test_output_is_one_probability_per_image():
    model = small_cnn()
    out = model.predict(np.random.rand(3, 128, 128, 1).astype(np.float32), verbose=0)
    assert out.shape == (3, 1)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_augmentation_and_dropout_are_off_at_inference():
    model = small_cnn(augment=True, dropout=0.5)
    x = np.random.rand(2, 128, 128, 1).astype(np.float32)
    first = model.predict(x, verbose=0)
    second = model.predict(x, verbose=0)
    assert np.allclose(first, second)


def test_global_average_pooling_uses_fewer_weights_than_flatten():
    assert small_cnn(gap=True).count_params() < small_cnn(gap=False).count_params()


def is_real_file(path):
    # Without Git LFS, the file is a tiny text pointer instead of the model.
    return path.exists() and path.stat().st_size > 100_000


@pytest.mark.skipif(not (is_real_file(KERAS) and is_real_file(ONNX)), reason="model files not downloaded (Git LFS)")
def test_onnx_matches_keras():
    ort = pytest.importorskip("onnxruntime")
    import tensorflow as tf

    model = tf.keras.models.load_model(KERAS, compile=False)
    session = ort.InferenceSession(str(ONNX))
    x = np.random.default_rng(0).random((2, 128, 128, 1), dtype=np.float32)
    keras_out = model.predict(x, verbose=0)
    onnx_out = session.run(None, {session.get_inputs()[0].name: x})[0]
    assert np.abs(onnx_out - keras_out).max() < 1e-4
