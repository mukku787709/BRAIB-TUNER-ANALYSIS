import json
import subprocess
import sys


def test_train_evaluate_predict_on_toy_data(tmp_path):
    data, models, reports = tmp_path / "d", tmp_path / "m", tmp_path / "r"
    subprocess.run([sys.executable, "scripts/make_synthetic_data.py", str(data)], check=True)
    subprocess.run(
        [sys.executable, "-m", "braintumor.train", "--data-dir", str(data), "--epochs", "3", "--model", "cnn",
         "--out", str(models), "--reports", str(reports), "--batch-size", "16"],
        check=True,
    )
    metrics = json.loads((reports / "metrics.json").read_text())
    assert metrics["test_images"] > 0
    assert (reports / "confusion_matrix.png").exists()

    from braintumor.predict import load_model, predict_image

    model, names = load_model(str(models))
    probs = predict_image(model, names, str(next((data / "yes").glob("*.jpg"))))
    assert set(probs) == {"no", "yes"}
    assert abs(sum(probs.values()) - 1) < 1e-3
