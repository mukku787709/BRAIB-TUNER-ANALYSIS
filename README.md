# Brain Tumor Detection

Classifies brain MRI images with a TensorFlow/Keras model. Trains on folders of labeled images, reports accuracy, precision, recall and a confusion matrix on a held-out test set, and includes a Streamlit demo for single-image predictions.

> **Educational project. Not a medical device and not a diagnosis.**

## Dataset

Use a public MRI dataset from Kaggle, for example:

- *Brain MRI Images for Brain Tumor Detection* (two classes: `yes` / `no`)
- *Brain Tumor Classification (MRI)* (four classes: glioma, meningioma, pituitary, no tumor)

Arrange the images with one folder per class:

```
data/
  yes/  img1.jpg ...
  no/   img2.jpg ...
```

Class names are read from the folder names, so two-class and multi-class data both work. The data is split once into 70% train, 15% validation and 15% test using a fixed seed.

## Setup and training

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m braintumor.train --data-dir data --epochs 15
```

Options: `--model mobilenet` (default, transfer learning from ImageNet, downloads weights on first run) or `--model cnn` (small CNN from scratch), plus `--batch-size`, `--seed`, `--out`, `--reports`.

Outputs: `models/model.keras`, `models/class_names.json`, and in `reports/`: `metrics.json`, `confusion_matrix.png`, `accuracy_curve.png`, `loss_curve.png`.

## Predict

```bash
python -m braintumor.predict path/to/scan.jpg
streamlit run app.py
```

## Results

Fill this in from your own run (`reports/metrics.json`). Report **test-set** accuracy, not training or validation accuracy.

| Model | Test images | Test accuracy |
|---|---|---|
| MobileNetV2 (transfer learning) | _your number_ | _your number_ |

## How it works

1. `braintumor/data.py` loads images at 224x224 and makes the train/val/test split.
2. `braintumor/model.py` adds light augmentation (flip, small rotation, zoom), then either a frozen MobileNetV2 base or a small CNN, followed by dropout and a softmax layer.
3. `braintumor/train.py` trains with early stopping on validation loss, then evaluates once on the test set.
4. `braintumor/predict.py` and `app.py` load the saved model for inference.

## Caveats

- Some public datasets contain augmented copies of the same scan. If copies land in both train and test, accuracy looks better than it really is. Check for duplicates in your data.
- Small datasets give noisy results. Run several seeds before quoting a number.
- Models trained on one scanner or hospital often perform worse on another.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The test trains for a few epochs on generated toy images (not real MRI) to confirm training, evaluation and prediction work end to end.

## Ideas to extend

Grad-CAM heatmaps to show which regions drive a prediction, fine-tuning the top MobileNet layers, k-fold cross-validation, and a comparison against other backbones.
# BRAIB-TUNER-ANALYSIS
