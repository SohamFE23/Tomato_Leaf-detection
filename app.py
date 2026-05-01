from pathlib import Path
import uuid

import cv2
import numpy as np
from flask import Flask, render_template, request, url_for
from PIL import Image

from model_utils import load_prediction_model, predict_disease_label

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
MODEL_DIR = BASE_DIR / "tomato_best_model"

# Support both .keras and SavedModel directory format
MODEL_PATH = None
for candidate in [
    MODEL_DIR / "best_tomato_model.keras",
    MODEL_DIR / "best_tomato_model.h5",
    MODEL_DIR,  # SavedModel directory itself
]:
    if candidate.exists():
        MODEL_PATH = candidate
        break

if MODEL_PATH is None:
    MODEL_PATH = MODEL_DIR  # fallback – will gracefully degrade

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

app = Flask(__name__)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def analyze_leaf_damage(image_path: Path) -> dict:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError("Unable to read the uploaded image.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_green = np.array([25, 35, 25])
    upper_green = np.array([95, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)

    if cv2.countNonZero(leaf_mask) < image_bgr.shape[0] * image_bgr.shape[1] * 0.08:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, leaf_mask = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY_INV)

    leaf_mask = cv2.morphologyEx(
        leaf_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2
    )

    lower_yellow = np.array([12, 45, 45])
    upper_yellow = np.array([40, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_brown = np.array([5, 35, 20])
    upper_brown = np.array([20, 255, 210])
    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)

    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 80])
    dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)

    affected_mask = cv2.bitwise_or(yellow_mask, brown_mask)
    affected_mask = cv2.bitwise_or(affected_mask, dark_mask)
    affected_mask = cv2.bitwise_and(affected_mask, leaf_mask)
    affected_mask = cv2.morphologyEx(
        affected_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1
    )

    leaf_pixels = max(cv2.countNonZero(leaf_mask), 1)
    affected_pixels = cv2.countNonZero(affected_mask)
    affected_percent = round((affected_pixels / leaf_pixels) * 100, 2)
    healthy_percent = round(max(0.0, 100 - affected_percent), 2)

    # --- Heatmap overlay ---
    overlay = image_rgb.copy()
    overlay[affected_mask > 0] = [255, 99, 71]
    blended = cv2.addWeighted(image_rgb, 0.72, overlay, 0.28, 0)

    heatmap_name = f"heatmap_{uuid.uuid4().hex}.png"
    heatmap_path = UPLOAD_DIR / heatmap_name
    Image.fromarray(blended).save(heatmap_path)

    # --- Annotated image with label overlay (drawn after prediction) ---
    return {
        "affected_percent": affected_percent,
        "healthy_percent": healthy_percent,
        "heatmap_filename": heatmap_name,
        "image_rgb": image_rgb,        # pass for later annotation
        "orig_filename_stem": image_path.stem,
    }


def annotate_image_with_label(image_rgb: np.ndarray, label: str, confidence: float, severity: str) -> str:
    """Draw disease name + confidence badge on top of the uploaded image and save it."""
    annotated = image_rgb.copy()
    h, w = annotated.shape[:2]

    # Semi-transparent banner at the bottom
    banner_h = max(60, h // 8)
    banner = annotated[h - banner_h:h, :].copy()
    dark_bg = np.zeros_like(banner)
    blended_banner = cv2.addWeighted(banner, 0.35, dark_bg, 0.65, 0)
    annotated[h - banner_h:h, :] = blended_banner

    # Text settings
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.6, w / 900)
    thickness = max(1, int(w / 500))

    # Disease name
    text_label = f"{label}"
    text_conf = f"{confidence:.1f}% confidence  |  {severity} severity"

    # Center the label text
    (lw, lh), _ = cv2.getTextSize(text_label, font, font_scale * 1.15, thickness + 1)
    lx = max(10, (w - lw) // 2)
    ly = h - banner_h + lh + 10

    # Shadow
    cv2.putText(annotated, text_label, (lx + 2, ly + 2), font, font_scale * 1.15,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    # Main text – bright green-yellow
    cv2.putText(annotated, text_label, (lx, ly), font, font_scale * 1.15,
                (167, 255, 71), thickness + 1, cv2.LINE_AA)

    # Sub-line: confidence + severity
    font_scale2 = font_scale * 0.72
    (sw, sh), _ = cv2.getTextSize(text_conf, font, font_scale2, thickness)
    sx = max(10, (w - sw) // 2)
    sy = ly + sh + 10

    cv2.putText(annotated, text_conf, (sx + 1, sy + 1), font, font_scale2,
                (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(annotated, text_conf, (sx, sy), font, font_scale2,
                (200, 230, 200), thickness, cv2.LINE_AA)

    annotated_name = f"annotated_{uuid.uuid4().hex}.png"
    annotated_path = UPLOAD_DIR / annotated_name
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(annotated_path), annotated_bgr)
    return annotated_name


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("leaf_image")
    if file is None or file.filename == "":
        return render_template("index.html", error="Please upload a tomato leaf image.")

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Supported formats are PNG, JPG, JPEG, and WEBP.",
        )

    filename = f"{uuid.uuid4().hex}{Path(file.filename).suffix.lower()}"
    saved_path = UPLOAD_DIR / filename
    file.save(saved_path)

    try:
        analysis = analyze_leaf_damage(saved_path)
    except Exception as e:
        return render_template("index.html", error=f"Image analysis failed: {e}")

    model = load_prediction_model(MODEL_PATH)
    disease_result = predict_disease_label(model, saved_path, analysis["affected_percent"])

    # Annotate the uploaded image with disease label
    annotated_name = annotate_image_with_label(
        analysis["image_rgb"],
        disease_result["label"],
        disease_result["confidence"],
        disease_result["severity"],
    )

    return render_template(
        "result.html",
        uploaded_image=url_for("static", filename=f"uploads/{filename}"),
        annotated_image=url_for("static", filename=f"uploads/{annotated_name}"),
        heatmap_image=url_for("static", filename=f"uploads/{analysis['heatmap_filename']}"),
        disease_name=disease_result["label"],
        confidence=disease_result["confidence"],
        affected_percent=analysis["affected_percent"],
        healthy_percent=analysis["healthy_percent"],
        severity=disease_result["severity"],
    )


if __name__ == "__main__":
    app.run(debug=True)
