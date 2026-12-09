"""Convert the trained CNN classifier to ONNX for the in-browser demo (web/).

Usage:  python export_classifier_onnx.py      (after scripts/train_classifier.py --stage final)

The augmentation layers are inactive at inference (training=False), so the exported graph is
just the convolutions and the classification head. Also writes web/classifier.json with the
decision threshold (chosen on the validation set) and the test scores shown in the demo.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

KERAS_PATH = "models/cnn_busbra.keras"
ONNX_PATH = "web/cnn_busbra.onnx"
METRICS = Path("reports/classifier/metrics.json")

model = tf.keras.models.load_model(KERAS_PATH, compile=False)
spec = (tf.TensorSpec((None, 128, 128, 1), tf.float32, name="image"),)


@tf.function(input_signature=spec)
def forward(x):
    return model(x, training=False)


tf2onnx.convert.from_function(forward, input_signature=spec, opset=17, output_path=ONNX_PATH)

x = np.random.default_rng(0).random((3, 128, 128, 1), dtype=np.float32)
session = ort.InferenceSession(ONNX_PATH)
onnx_out = session.run(None, {session.get_inputs()[0].name: x})[0]
keras_out = model.predict(x, verbose=0)
print(f"Saved {ONNX_PATH}; max difference vs Keras: {np.abs(onnx_out - keras_out).max():.2e}")

m = json.loads(METRICS.read_text())
info = {"threshold": m["at_val_youden"]["threshold"], "test_auc": m["test_auc"],
        "test_auc_95ci": m["test_auc_95ci"], "sensitivity": m["at_val_youden"]["sensitivity"],
        "specificity": m["at_val_youden"]["specificity"], "n_test_images": m["n_test_images"]}
Path("web/classifier.json").write_text(json.dumps(info, indent=1))
print("Saved web/classifier.json:", info)
