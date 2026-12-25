"""Flask web server for PetVision AI (Cats vs Dogs SVM Classifier)."""

from __future__ import annotations

import os
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from pet_engine import PetEngine


app = Flask(__name__)
engine = PetEngine(base_dir=".")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/info", methods=["GET"])
def info():
    return jsonify(engine.get_info())


@app.route("/api/samples", methods=["GET"])
def samples():
    return jsonify({"samples": engine.list_samples(limit_per_group=3)})


@app.route("/dataset-img/<path:rel_path>")
def serve_dataset_image(rel_path: str):
    dataset_dir = os.path.abspath("Dataset")
    clean_rel = rel_path.replace("Dataset/", "", 1)
    full = os.path.abspath(os.path.join(dataset_dir, clean_rel))
    if not full.startswith(dataset_dir) or not os.path.isfile(full):
        abort(404)
    return send_from_directory(os.path.dirname(full), os.path.basename(full))


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Please upload an image file."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400
    try:
        return jsonify(engine.predict_bytes(file.read()))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/predict-sample", methods=["POST"])
def predict_sample():
    data = request.get_json(silent=True) or {}
    rel_path = str(data.get("path", "")).strip()
    if not rel_path:
        return jsonify({"error": "Sample path is required."}), 400
    try:
        return jsonify(engine.predict_path(rel_path))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5004, debug=True, use_reloader=False)
