"""Convert the trained Keras model to ONNX for the in-browser demo (web/).

Usage:  python export_onnx.py
Needs:  pip install tf2onnx onnx==1.17.0 onnxruntime   (onnx 1.17 matches TensorFlow 2.18's ml_dtypes)
"""
import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

from pathlib import Path

KERAS_PATH = "models/unet_busbra.keras"
ONNX_PATH = "web/unet_busbra.onnx"

model = tf.keras.models.load_model(KERAS_PATH, compile=False)
spec = (tf.TensorSpec((None, 128, 128, 1), tf.float32, name="image"),)


@tf.function(input_signature=spec)
def forward(x):
    return model(x, training=False)


Path(ONNX_PATH).parent.mkdir(exist_ok=True)
tf2onnx.convert.from_function(forward, input_signature=spec, opset=17, output_path=ONNX_PATH)

# Sanity check: ONNX and Keras must give the same probabilities.
x = np.random.default_rng(0).random((3, 128, 128, 1), dtype=np.float32)
session = ort.InferenceSession(ONNX_PATH)
onnx_out = session.run(None, {session.get_inputs()[0].name: x})[0]
keras_out = model.predict(x, verbose=0)
print(f"Saved {ONNX_PATH}; max difference vs Keras: {np.abs(onnx_out - keras_out).max():.2e}")
