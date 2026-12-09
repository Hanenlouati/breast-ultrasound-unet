"""CNN that classifies a breast ultrasound image as benign or malignant.

The feature extractor reuses the U-Net encoder design (src/busbra/model.py): blocks of
3x3 convolutions that halve the image and double the filters. A classification head
(global average pooling -> dense -> sigmoid) replaces the decoder.

Every regularizer is a switch, so the experiments can add them one at a time and show
their effect on over/underfitting (scripts/train_classifier.py).
"""
import tensorflow as tf
from tensorflow.keras import layers, regularizers


def conv_block(x, filters, convs=2, batchnorm=True, l2=0.0):
    reg = regularizers.l2(l2) if l2 else None
    for _ in range(convs):
        x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal",
                          use_bias=not batchnorm, kernel_regularizer=reg)(x)
        if batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return layers.MaxPooling2D(2)(x)


def augmentation():
    """Random changes applied only during training (Keras layers are inactive at inference)."""
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),          # about +-18 degrees
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.1, value_range=(0, 1)),
    ], name="augmentation")


def build_cnn(img_size=128, depth=4, base_filters=32, convs_per_block=2, dense_units=128,
              dropout=0.0, batchnorm=True, l2=0.0, augment=False, gap=True):
    inputs = layers.Input((img_size, img_size, 1))
    x = augmentation()(inputs) if augment else inputs
    for level in range(depth):
        x = conv_block(x, base_filters * 2**level, convs_per_block, batchnorm, l2)
    # GAP keeps one number per filter (few weights); Flatten keeps every position (many weights, overfits more).
    x = layers.GlobalAveragePooling2D()(x) if gap else layers.Flatten()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu",
                     kernel_regularizer=regularizers.l2(l2) if l2 else None)(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_malignant")(x)
    return tf.keras.Model(inputs, outputs, name="cnn_classifier")
