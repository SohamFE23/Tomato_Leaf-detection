from pathlib import Path

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except Exception:
    tf = None


# Default class names – overridden at load time if the model folder
# contains a class_names.txt (one name per line, in training order).
DEFAULT_CLASS_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl Virus",
    "Healthy",
]

_class_names: list[str] = DEFAULT_CLASS_NAMES[:]


def _load_class_names(model_path: Path) -> list[str]:
    """Try to load class names from a text file next to (or inside) the model."""
    candidates = [
        model_path.parent / "class_names.txt",
        model_path / "class_names.txt",       # if model_path is a directory
        Path(__file__).parent / "class_names.txt",
    ]
    for p in candidates:
        if p.exists():
            names = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
            if names:
                return names
    return DEFAULT_CLASS_NAMES[:]


def load_prediction_model(model_path: Path):
    global _class_names
    if tf is None:
        return None

    path = Path(model_path)

    # Try .keras / .h5 file first, then SavedModel directory
    if path.is_file() and path.suffix in {".keras", ".h5"}:
        try:
            model = tf.keras.models.load_model(str(path))
            _class_names = _load_class_names(path)
            return model
        except Exception as e:
            print(f"[model_utils] Could not load model file {path}: {e}")
            return None

    if path.is_dir():
        # Look for a .keras / .h5 inside the directory
        for ext in ("*.keras", "*.h5"):
            matches = list(path.glob(ext))
            if matches:
                try:
                    model = tf.keras.models.load_model(str(matches[0]))
                    _class_names = _load_class_names(matches[0])
                    return model
                except Exception as e:
                    print(f"[model_utils] Could not load {matches[0]}: {e}")

        # Try loading the directory itself as a SavedModel
        try:
            model = tf.keras.models.load_model(str(path))
            _class_names = _load_class_names(path)
            return model
        except Exception as e:
            print(f"[model_utils] Could not load SavedModel at {path}: {e}")

    return None


def preprocess_image(image_path: Path, size=(224, 224)) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = image.resize(size)
    array = np.asarray(image).astype("float32") / 255.0
    return np.expand_dims(array, axis=0)


def severity_from_percent(affected_percent: float) -> str:
    if affected_percent < 10:
        return "Low"
    if affected_percent < 25:
        return "Moderate"
    if affected_percent < 45:
        return "High"
    return "Critical"


def fallback_prediction(affected_percent: float) -> dict:
    if affected_percent < 6:
        label, confidence = "Healthy", 78.0
    elif affected_percent < 18:
        label, confidence = "Leaf Mold", 66.0
    elif affected_percent < 32:
        label, confidence = "Early Blight", 71.0
    else:
        label, confidence = "Late Blight", 83.0

    return {
        "label": label,
        "confidence": confidence,
        "severity": severity_from_percent(affected_percent),
    }


def predict_disease_label(model, image_path: Path, affected_percent: float) -> dict:
    if model is None:
        print("[model_utils] No model loaded – using fallback heuristic.")
        return fallback_prediction(affected_percent)

    try:
        image = preprocess_image(image_path)
        prediction = model.predict(image, verbose=0)[0]
        best_index = int(np.argmax(prediction))
        confidence = round(float(prediction[best_index]) * 100, 2)
        label = _class_names[best_index] if best_index < len(_class_names) else f"Class {best_index}"
    except Exception as e:
        print(f"[model_utils] Prediction failed: {e} – using fallback.")
        return fallback_prediction(affected_percent)

    return {
        "label": label,
        "confidence": confidence,
        "severity": severity_from_percent(affected_percent),
    }
