"""Transfer learning: an ImageNet-pretrained EfficientNetB0 as the feature extractor.

The model takes the same input as the scratch CNN (grayscale, values in [0, 1]) and converts it
inside the graph to what EfficientNet expects (3 channels, values in [0, 255]), so the exported
ONNX model needs no extra preprocessing in the browser.

Training has two phases (scripts/train_transfer.py):
  1. feature extraction: the pretrained backbone is frozen, only the new head is trained;
  2. fine-tuning: the top of the backbone is unfrozen and trained with a small learning rate.
"""
import tensorflow as tf
from tensorflow.keras import layers

from busbra.classifier import augmentation


def build_transfer(img_size=224, dropout=0.3, augment=True, weights="imagenet"):
    inputs = layers.Input((img_size, img_size, 1))
    x = augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(255.0)(x)                 # EfficientNet normalizes 0-255 input itself
    x = layers.Concatenate()([x, x, x])            # grayscale -> 3 identical channels
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights,
                                                input_shape=(img_size, img_size, 3))
    base.trainable = False
    # training=False keeps the backbone's batch-norm statistics fixed, also while fine-tuning:
    # recommended for small datasets (the ImageNet statistics are more reliable than ours).
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_malignant")(x)
    return tf.keras.Model(inputs, outputs, name="effnet_classifier"), base


def unfreeze_top(base, from_block):
    """Make the backbone trainable from block `from_block` (e.g. 'block6a') upwards, except batch norm."""
    base.trainable = True
    trainable = False
    for layer in base.layers:
        if layer.name.startswith(from_block):
            trainable = True
        layer.trainable = trainable and not isinstance(layer, layers.BatchNormalization)
