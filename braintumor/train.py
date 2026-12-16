"""Train and evaluate:  python -m braintumor.train --data-dir data --epochs 15"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from .data import load_splits
from .model import build_model


def evaluate(model, test_ds, class_names, report_dir):
    y_true, y_pred = [], []
    for images, labels in test_ds:
        y_true += labels.numpy().tolist()
        y_pred += np.argmax(model.predict(images, verbose=0), axis=1).tolist()
    report = classification_report(y_true, y_pred, labels=range(len(class_names)), target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title("Confusion matrix (test set)")
    plt.savefig(report_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    metrics = {"test_images": len(y_true), "test_accuracy": report["accuracy"], "per_class": {c: report[c] for c in class_names}}
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(classification_report(y_true, y_pred, labels=range(len(class_names)), target_names=class_names, zero_division=0))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--model", choices=["mobilenet", "cnn"], default="mobilenet")
    p.add_argument("--out", default="models")
    p.add_argument("--reports", default="reports")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    tf.keras.utils.set_random_seed(a.seed)
    out, reports = Path(a.out), Path(a.reports)
    out.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)

    train, val, test, class_names = load_splits(a.data_dir, a.batch_size, a.seed)
    print("Classes:", class_names)
    model = build_model(len(class_names), a.model)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    hist = model.fit(train, validation_data=val, epochs=a.epochs, callbacks=[stop])

    model.save(out / "model.keras")
    (out / "class_names.json").write_text(json.dumps(class_names))

    for key, label in [("accuracy", "Accuracy"), ("loss", "Loss")]:
        plt.plot(hist.history[key], label="train")
        plt.plot(hist.history["val_" + key], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel(label)
        plt.legend()
        plt.savefig(reports / f"{key}_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    metrics = evaluate(model, test, class_names, reports)
    print(f"Test accuracy: {metrics['test_accuracy']:.3f} on {metrics['test_images']} images")


if __name__ == "__main__":
    main()
