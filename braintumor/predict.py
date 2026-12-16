"""Predict one image:  python -m braintumor.predict path/to/mri.jpg"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from .data import IMG_SIZE


def load_model(model_dir="models"):
    d = Path(model_dir)
    model = tf.keras.models.load_model(d / "model.keras")
    class_names = json.loads((d / "class_names.json").read_text())
    return model, class_names


def predict_image(model, class_names, image):
    """image: file path or PIL image. Returns {class_name: probability}."""
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    arr = np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype="float32")[None]
    probs = model.predict(arr, verbose=0)[0]
    return {c: float(p) for c, p in zip(class_names, probs)}


if __name__ == "__main__":
    model, names = load_model()
    result = predict_image(model, names, sys.argv[1])
    for name, p in sorted(result.items(), key=lambda kv: -kv[1]):
        print(f"{name}: {p:.1%}")
