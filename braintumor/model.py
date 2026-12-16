import tensorflow as tf
from tensorflow.keras import layers

from .data import IMG_SIZE


def build_model(num_classes, backbone="mobilenet"):
    """Build a classifier.

    backbone="mobilenet": transfer learning from ImageNet weights (best for small datasets;
    weights are downloaded on first use).
    backbone="cnn": a small CNN trained from scratch (no download).
    """
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.1)(x)

    if backbone == "mobilenet":
        base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3))
        base.trainable = False
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 expects [-1, 1]
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
    elif backbone == "cnn":
        x = layers.Rescaling(1 / 255)(x)
        for filters in (32, 64, 128):
            x = layers.Conv2D(filters, 3, activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(64, activation="relu")(x)
    else:
        raise ValueError("backbone must be 'mobilenet' or 'cnn'")

    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
