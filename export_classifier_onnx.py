"""Convert the trained CNN classifier to ONNX for the in-browser demo (web/).

Usage:  python export_classifier_onnx.py                   (transfer-learning model, the one in the demo)
        python export_classifier_onnx.py --model scratch    (CNN trained from scratch)

The augmentation layers are inactive at inference (training=False), so the exported graph is
just the convolutions and the classification head. Also writes web/classifier.json with the
decision threshold (chosen on the validation set) and the test scores shown in the demo.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

MODELS = {"transfer": ("models/cnn_transfer.keras", "reports/transfer/metrics.json"),
          "scratch": ("models/cnn_busbra.keras", "reports/classifier/metrics.json")}
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=MODELS, default="transfer")
KERAS_PATH, metrics_path = MODELS[ap.parse_args().model]
METRICS = Path(metrics_path)
ONNX_PATH = "web/cnn_busbra.onnx"

model = tf.keras.models.load_model(KERAS_PATH, compile=False)
SIZE = model.input_shape[1]  # 128 for the scratch CNN, 224 for EfficientNet
spec = (tf.TensorSpec((None, SIZE, SIZE, 1), tf.float32, name="image"),)


@tf.function(input_signature=spec)
def forward(x):
    return model(x, training=False)


tf2onnx.convert.from_function(forward, input_signature=spec, opset=17, output_path=ONNX_PATH)

# EfficientNet's built-in input normalization (ImageNet mean/variance) is stored as Keras variables
# that tf2onnx turns into graph *inputs*. Freeze them into the graph as constants instead.
norm = [layer for sub in model.layers if hasattr(sub, "layers") and sub.name.startswith("efficientnet")
        for layer in sub.layers if layer.name == "normalization"]
if norm:
    import onnx
    from onnx import numpy_helper
    values = {"Sub/y": np.array(norm[0].mean, np.float32), "Sqrt/x": np.array(norm[0].variance, np.float32)}
    graph = onnx.load(ONNX_PATH)
    for inp in list(graph.graph.input):
        key = next((k for k in values if "normalization" in inp.name and inp.name.endswith(k + ":0")), None)
        if key:
            shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            graph.graph.initializer.append(numpy_helper.from_array(values[key].reshape(shape), inp.name))
            graph.graph.input.remove(inp)
    onnx.save(graph, ONNX_PATH)

x = np.random.default_rng(0).random((3, SIZE, SIZE, 1), dtype=np.float32)
session = ort.InferenceSession(ONNX_PATH)
onnx_out = session.run(None, {session.get_inputs()[0].name: x})[0]
keras_out = model.predict(x, verbose=0)
print(f"Saved {ONNX_PATH}; max difference vs Keras: {np.abs(onnx_out - keras_out).max():.2e}")

m = json.loads(METRICS.read_text())
info = {"threshold": m["at_val_youden"]["threshold"], "test_auc": m["test_auc"],
        "test_auc_95ci": m["test_auc_95ci"], "sensitivity": m["at_val_youden"]["sensitivity"],
        "specificity": m["at_val_youden"]["specificity"], "n_test_images": m["n_test_images"], "input_size": SIZE}
Path("web/classifier.json").write_text(json.dumps(info, indent=1))
print("Saved web/classifier.json:", info)
