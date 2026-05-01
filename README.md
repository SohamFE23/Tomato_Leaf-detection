# 🍅 Tomato Leaf Disease Detector

A Flask web app that uses your ResNet model (`tomato_best_model`) to classify tomato leaf diseases,
estimate the damaged area, and return your uploaded image with the disease label burned directly onto it.

---

## Project Structure

```
tomato_disease_app/
├── app.py                  # Flask app – routes & CV pipeline
├── model_utils.py          # Model loading & inference
├── train.py                # Training script (ResNet50V2)
├── requirements.txt
├── tomato_best_model/      # ← PUT YOUR MODEL HERE
│   ├── best_tomato_model.keras   (or .h5 / SavedModel directory)
│   └── class_names.txt           (optional – one class per line)
├── static/
│   ├── style.css
│   └── uploads/            # auto-created at runtime
└── templates/
    ├── index.html
    └── result.html
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your model
Copy your trained model into the `tomato_best_model/` folder.

**Supported formats:**
- `tomato_best_model/best_tomato_model.keras`  ← preferred
- `tomato_best_model/best_tomato_model.h5`
- `tomato_best_model/` as a TensorFlow SavedModel directory

### 3. (Optional) Add class names
If your model was trained on classes in a custom order, create:
```
tomato_best_model/class_names.txt
```
with one class name per line, in the same order used during training. Example:
```
Bacterial Spot
Early Blight
Late Blight
Leaf Mold
Septoria Leaf Spot
Spider Mites
Target Spot
Tomato Mosaic Virus
Tomato Yellow Leaf Curl Virus
Healthy
```
If this file is absent, the default 10-class order is used.

### 4. Run the app
```bash
python app.py
```
Then open **http://127.0.0.1:5000** in your browser.

---

## What the result page shows

| Output | Description |
|--------|-------------|
| **Annotated Result** | Your original image with disease name + confidence overlaid as a banner |
| **Original Upload** | The unmodified photo you uploaded |
| **Affected Area Highlight** | CV heatmap marking the diseased pixels in red |
| **Stats panel** | Affected %, Healthy %, Confidence %, Severity rating |

---

## Retraining

Place leaf images in `dataset/<ClassName>/` folders then run:
```bash
python train.py
```
The best checkpoint is saved to `tomato_best_model/best_tomato_model.keras` automatically.

---

## Notes
- If the model file is missing the app falls back to a heuristic classifier (no TF required).
- Uploaded images and generated heatmaps are stored in `static/uploads/` – you can clear this folder periodically.
