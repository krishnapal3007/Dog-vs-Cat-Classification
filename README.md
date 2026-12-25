# PetVision AI — Cats vs Dogs SVM Image Classification

An interactive **Cats vs Dogs Image Classifier** built with **Linear Support Vector Machine (LinearSVC)** and **Flask**, allowing drag-and-drop image uploads and one-click testing on dataset samples.

## Project Structure

- `app.py` — Flask web server and REST API (`/`, `/api/info`, `/api/samples`, `/api/predict`, `/api/predict-sample`)
- `pet_engine.py` — Inference engine with 64x64 image preprocessing, SVM decision margin scoring, and sample gallery loader
- `train.py` — Standalone Python training script (replaces Jupyter notebook)
- `templates/index.html` — Interactive PetVision AI web UI
- `cat_dog_svm_model.pkl` — Pre-trained LinearSVC model

## Quick Start

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```

Open `http://127.0.0.1:5004` in your browser (or press **F5** in VS Code).
