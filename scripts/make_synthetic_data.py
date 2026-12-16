"""Create a toy dataset to check that the pipeline runs end to end.

These are NOT MRI scans. Do not report accuracy from this data.
    python scripts/make_synthetic_data.py data_toy
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_toy")
rng = np.random.default_rng(0)
for cls in ("no", "yes"):
    (out / cls).mkdir(parents=True, exist_ok=True)
    for i in range(60):
        arr = rng.normal(90, 25, (224, 224)).clip(0, 255).astype("uint8")
        img = Image.fromarray(arr).convert("RGB")
        if cls == "yes":
            x, y, r = rng.integers(60, 164, 2).tolist() + [int(rng.integers(14, 30))]
            ImageDraw.Draw(img).ellipse([x - r, y - r, x + r, y + r], fill=(235, 235, 235))
        img.save(out / cls / f"{i}.jpg")
print("Wrote toy data to", out)
