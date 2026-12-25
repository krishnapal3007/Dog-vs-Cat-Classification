"""Inference engine for PetVision AI (Cats vs Dogs SVM Classifier)."""

from __future__ import annotations

import io
import math
import os
import time
from typing import Any

import joblib
import numpy as np
from PIL import Image


IMG_SIZE = 64


class PetEngine:
    """Loads the trained LinearSVC model once and classifies uploaded or sample images."""

    def __init__(self, base_dir: str = ".") -> None:
        self.base_dir = base_dir
        self.model = joblib.load(os.path.join(base_dir, "cat_dog_svm_model.pkl"))

    def get_info(self) -> dict[str, Any]:
        return {
            "model_type": type(self.model).__name__,
            "input_shape": f"{IMG_SIZE}x{IMG_SIZE} RGB/BGR (12,288 features)",
            "classes": ["Cat", "Dog"],
            "reported_accuracy": "54% (LinearSVC Baseline)",
        }

    def list_samples(self, limit_per_group: int = 4) -> list[dict[str, str]]:
        samples: list[dict[str, str]] = []
        groups = [
            ("Cat Sample", "Dataset/train/cats"),
            ("Dog Sample", "Dataset/train/dogs"),
            ("Test Sample", "Dataset/test1"),
        ]
        for label, rel_dir in groups:
            full_dir = os.path.join(self.base_dir, rel_dir)
            if not os.path.isdir(full_dir):
                continue
            files = sorted(
                f for f in os.listdir(full_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            )[:limit_per_group]
            for fname in files:
                samples.append({
                    "label": label,
                    "path": f"{rel_dir}/{fname}",
                    "name": fname,
                })
        return samples

    def _predict_pil(self, img: Image.Image) -> dict[str, Any]:
        start = time.perf_counter()
        orig_size = f"{img.width}x{img.height}"
        resized = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.uint8)
        # Convert RGB -> BGR to match OpenCV training pipeline
        bgr = arr[:, :, ::-1]
        vec = bgr.flatten().reshape(1, -1)

        pred = int(self.model.predict(vec)[0])
        margin = float(self.model.decision_function(vec)[0])
        # Smooth logistic mapping of SVM decision margin to probability-like confidence
        dog_prob = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, margin))))
        dog_pct = round(dog_prob * 100.0, 2)
        cat_pct = round((1.0 - dog_prob) * 100.0, 2)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "prediction": "Dog" if pred == 1 else "Cat",
            "emoji": "🐶" if pred == 1 else "🐱",
            "cat_probability": cat_pct,
            "dog_probability": dog_pct,
            "decision_margin": round(margin, 4),
            "original_size": orig_size,
            "latency_ms": elapsed_ms,
        }

    def predict_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return self._predict_pil(img)

    def predict_path(self, rel_path: str) -> dict[str, Any]:
        safe_path = os.path.normpath(os.path.join(self.base_dir, rel_path))
        base_abs = os.path.abspath(self.base_dir)
        if not os.path.abspath(safe_path).startswith(base_abs) or not os.path.isfile(safe_path):
            raise FileNotFoundError("Sample image not found.")
        with Image.open(safe_path) as img:
            return self._predict_pil(img)
