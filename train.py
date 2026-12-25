"""Training script for Cats vs Dogs Image Classification using LinearSVC."""

from __future__ import annotations

import argparse
import os
import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


IMG_SIZE = 64
CATEGORIES = ["cats", "dogs"]


def load_image_vector(img_path: str) -> np.ndarray:
    with Image.open(img_path) as img:
        rgb = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8)
        # Match OpenCV BGR channel order expected by the trained model
        bgr = arr[:, :, ::-1]
        return bgr.flatten()


def train_model(dataset_path: str = "Dataset/train", max_per_class: int = 2000, output_dir: str = ".") -> None:
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset directory not found at '{dataset_path}'")

    data = []
    labels = []

    for label, category in enumerate(CATEGORIES):
        folder = os.path.join(dataset_path, category)
        if not os.path.isdir(folder):
            continue
        count = 0
        for fname in os.listdir(folder):
            if count >= max_per_class:
                break
            fpath = os.path.join(folder, fname)
            try:
                data.append(load_image_vector(fpath))
                labels.append(label)
                count += 1
            except Exception:
                continue

    X = np.array(data)
    y = np.array(labels)
    print(f"Loaded {len(X)} images.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LinearSVC(random_state=42, max_iter=5000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "cat_dog_svm_model.pkl"))
    print("Saved cat_dog_svm_model.pkl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cats vs Dogs SVM classifier.")
    parser.add_argument("--dataset", default="Dataset/train", help="Path to Dataset/train directory")
    parser.add_argument("--max-per-class", type=int, default=2000, help="Max images per class")
    parser.add_argument("--output-dir", default=".", help="Output directory for model file")
    args = parser.parse_args()
    train_model(args.dataset, args.max_per_class, args.output_dir)


if __name__ == "__main__":
    main()
