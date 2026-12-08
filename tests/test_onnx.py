"""The in-browser demo runs the ONNX file: it must give the same output as the Keras model."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
KERAS = ROOT / "models" / "unet_busbra.keras"
ONNX = ROOT / "web" / "unet_busbra.onnx"


def is_real_file(path):
    # Without Git LFS, the file is a tiny text pointer instead of the model.
    return path.exists() and path.stat().st_size > 1_000_000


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
