"""U-Net for binary segmentation (tumor vs. background).

Architecture follows Ronneberger et al. (2015): an encoder that halves the image and
doubles the filters at each step, a decoder that does the reverse, and skip
connections that pass encoder features straight to the matching decoder step.
"""
import tensorflow as tf
from tensorflow.keras import layers


def double_conv(x, filters, dropout=0.0):
    """Two 3x3 convolutions (+ batch norm + ReLU), optionally followed by dropout."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    return x


def build_unet(img_size=128, channels=1, base_filters=32, depth=4):
    inputs = layers.Input((img_size, img_size, channels))

    # Encoder: keep each block's output for the skip connections.
    skips, x = [], inputs
    for level in range(depth):
        x = double_conv(x, base_filters * 2**level, dropout=0.3 if level == depth - 1 else 0.0)
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)

    # Bottleneck (lowest resolution, most filters).
    x = double_conv(x, base_filters * 2**depth, dropout=0.3)

    # Decoder: upsample, concatenate the matching skip, convolve.
    for level in reversed(range(depth)):
        x = layers.Conv2DTranspose(base_filters * 2**level, 3, strides=2, padding="same")(x)
        x = layers.concatenate([x, skips[level]])
        x = double_conv(x, base_filters * 2**level)

    # One output channel: probability that each pixel is tumor.
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="unet")
