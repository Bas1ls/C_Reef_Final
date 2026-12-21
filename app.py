"""
Coral Reef Detection - Flask Backend
======================================
Connects the frontend to both trained models.

Folder structure expected:
  app.py
  infer_species_gradcam.py
  infer_health.py
  species_model_resnet50_best.pt
  health_model_best.pth
  templates/
    index.html
  static/
    uploads/       <- temp uploaded images
    heatmaps/      <- generated heatmap overlays

Run locally:
  pip install flask torch torchvision pillow numpy grad-cam
  python app.py
  open http://localhost:5000
"""

import os
import uuid
import base64
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

# (keep existing imports)
TESTING_IMAGES_DIR = Path(__file__).resolve().parent / "Testing Images"

# import inference functions from your existing scripts
from infer_health import load_health_model, run_health_inference
from infer_species_gradcam import load_species_model, run_gradcam_inference
from infer_yolo import load_yolo_model, run_yolo_inference

app = Flask(__name__)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = Path("static/uploads")
HEATMAP_FOLDER = Path("static/heatmaps")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
HEATMAP_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# ---------------------------------------------------------------------------
# SPECIES INFO DATABASE
# simple dict - keyed by class label, shown in result card
# ---------------------------------------------------------------------------
SPECIES_INFO = {
    "acropora": {
        "common_name": "Acropora Coral",
        "description": "One of the most common reef-building corals. Fast-growing branching or table-like structure. Highly sensitive to bleaching.",
        "conservation": "Near Threatened",
        "bleaching_risk": "High",
    },
    "algae": {
        "common_name": "Algae",
        "description": "General algae growth on the reef. Some algae is natural, but overgrowth often indicates poor water quality or coral decline.",
        "conservation": "N/A",
        "bleaching_risk": "N/A",
    },
    "broken_coral_rubble": {
        "common_name": "Broken Coral Rubble",
        "description": "Fragments of dead or broken coral. Can result from storms, human activity, or bleaching events. May be recolonized over time.",
        "conservation": "N/A",
        "bleaching_risk": "N/A",
    },
    "crustose_coralline_algae": {
        "common_name": "Crustose Coralline Algae (CCA)",
        "description": "Pink/purple encrusting algae that grows on reef surfaces. Important for reef structure and acts as a settlement cue for coral larvae.",
        "conservation": "N/A",
        "bleaching_risk": "Low",
    },
    "dead_coral": {
        "common_name": "Dead Coral",
        "description": "Coral skeleton with no living tissue. May be covered by algae. Indicates past bleaching, disease, or physical damage.",
        "conservation": "N/A",
        "bleaching_risk": "N/A",
    },
    "macroalgae": {
        "common_name": "Macroalgae",
        "description": "Large leafy algae that can outcompete coral for space. Often increases following disturbances that reduce coral cover.",
        "conservation": "N/A",
        "bleaching_risk": "N/A",
    },
    "millepora": {
        "common_name": "Fire Coral",
        "description": "Yellowish branching coral-like organism. Technically a hydrozoan, not a true coral. Can cause skin irritation on contact.",
        "conservation": "Vulnerable",
        "bleaching_risk": "High",
    },
    "montastraea": {
        "common_name": "Montastraea Coral",
        "description": "Massive boulder-forming coral. Slow growing but resilient. Important framework builder on Caribbean and Indo-Pacific reefs.",
        "conservation": "Least Concern",
        "bleaching_risk": "Moderate",
    },
    "montipora": {
        "common_name": "Montipora Coral",
        "description": "Encrusting or plating coral with fine texture. One of the most species-rich coral genera. Sensitive to sedimentation.",
        "conservation": "Near Threatened",
        "bleaching_risk": "High",
    },
    "pavona": {
        "common_name": "Pavona Coral",
        "description": "Encrusting coral with a distinctive wavy or ridged surface. Found across Indo-Pacific reefs. Moderately tolerant of conditions.",
        "conservation": "Least Concern",
        "bleaching_risk": "Moderate",
    },
    "pocillopora": {
        "common_name": "Pocillopora Coral",
        "description": "Branching coral with a bumpy cauliflower-like texture. Common on shallow reefs. Important habitat for fish and invertebrates.",
        "conservation": "Near Threatened",
        "bleaching_risk": "High",
    },
    "porites": {
        "common_name": "Porites Coral",
        "description": "Massive boulder coral, one of the most resilient coral genera. Slow growing and long-lived. Moderate bleaching resistance.",
        "conservation": "Least Concern",
        "bleaching_risk": "Moderate",
    },
    "sand": {
        "common_name": "Sand / Substrate",
        "description": "Sandy reef substrate between coral structures. Natural part of reef ecosystems, home to various invertebrates.",
        "conservation": "N/A",
        "bleaching_risk": "N/A",
    },
    "turf": {
        "common_name": "Turf Algae",
        "description": "Short dense algae forming a mat on reef surfaces. Can colonize dead coral rapidly and inhibit coral recruitment.",
        "conservation": "N/A",
        "bleaching_risk": "N/A",
    },
}

# ---------------------------------------------------------------------------
# LOAD MODELS ONCE AT STARTUP
# ---------------------------------------------------------------------------
print("Loading models...")
species_model, species_classes = load_species_model()
health_model, health_classes = load_health_model()
yolo_model = load_yolo_model()
print("Models loaded. Ready.")


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(path: Path) -> str:
    """Convert an image file to base64 string for embedding in JSON response."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def cleanup_old_files():
    """Keep upload/heatmap folders clean - delete files older than current session."""
    for folder in [UPLOAD_FOLDER, HEATMAP_FOLDER]:
        for f in folder.iterdir():
            if f.is_file():
                f.unlink()


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/sample-image/<path:filename>")
def sample_image(filename):
    """Serve sample images from Testing Images directory for the demo buttons."""
    return send_from_directory(TESTING_IMAGES_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    # validate upload
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "File type not supported. Upload a JPG or PNG."}), 400

    # save uploaded image with a unique name to avoid conflicts
    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    image_path = UPLOAD_FOLDER / unique_name
    file.save(image_path)

    try:
        # --- Health classification ---
        health_result = run_health_inference(str(image_path))

        # --- Species Grad-CAM ---
        species_result = run_gradcam_inference(
            str(image_path),
            save_overlays=True,       # save heatmap for display in UI
            full_composition=False,   # top-3 only for speed
        )

        # --- Species info lookup ---
        dominant = species_result["dominant_class"]
        confidence = species_result["dominant_confidence"]

        # if macroalgae predicted with low-medium confidence,
        # fall back to second prediction
        if dominant == "macroalgae" and confidence < 0.65:
            if len(species_result["top_predictions"]) > 1:
                second = species_result["top_predictions"][1]
                dominant = second["class"]
                species_result["dominant_class"] = dominant

        info = SPECIES_INFO.get(dominant, {
            "common_name": dominant.replace("_", " ").title(),
            "description": "No additional information available for this class.",
            "conservation": "Unknown",
            "bleaching_risk": "Unknown",
        })

        # --- Load heatmap as base64 if it was saved ---
        heatmap_b64 = None
        if species_result["overlay_paths"]:
            heatmap_path = Path(species_result["overlay_paths"][0])
            if heatmap_path.exists():
                heatmap_b64 = image_to_base64(heatmap_path)

        # --- YOLO bounding box detection (separate health detection model) ---
        yolo_result = {
            "detections": [],
            "class_counts": {},
            "total_detections": 0,
            "annotated_image_b64": None,
            "healthy_count": 0,
            "bleached_count": 0,
        }
        try:
            yolo_result = run_yolo_inference(str(image_path), model_instance=yolo_model)
        except Exception as yolo_err:
            # YOLO is additive — if it fails, still return health + species results
            print(f"[warn] YOLO inference failed: {yolo_err}")

        # Derive YOLO health diagnosis summary
        yolo_total = yolo_result.get("total_detections", 0)
        yolo_healthy = yolo_result.get("healthy_count", 0)
        yolo_bleached = yolo_result.get("bleached_count", 0)
        
        if yolo_total > 0:
            if yolo_bleached > yolo_healthy:
                yolo_dominant_condition = "Bleached Coral Dominant"
            elif yolo_healthy > yolo_bleached:
                yolo_dominant_condition = "Healthy Coral Dominant"
            else:
                yolo_dominant_condition = "Mixed Health Condition"
        else:
            yolo_dominant_condition = "No Corals Detected"

        # --- Build response ---
        response = {
            "health": {
                "label": health_result["label"],
                "confidence": round(health_result["confidence"] * 100, 1),
                "probabilities": {
                    k: round(v * 100, 1)
                    for k, v in health_result["probabilities"].items()
                },
            },
            "species": {
                "top_predictions": [
                    {
                        "class": p["class"],
                        "common_name": SPECIES_INFO.get(p["class"], {}).get(
                            "common_name", p["class"].replace("_", " ").title()
                        ),
                        "confidence": round(p["probability"] * 100, 1),
                    }
                    for p in species_result["top_predictions"]
                ],
                "dominant_class": dominant,
                "composition": species_result["composition"],
            },
            "info": info,
            "heatmap": heatmap_b64,
            # YOLO detection results — separate section for YOLO health detection
            "detection": {
                "total": yolo_total,
                "class_counts": yolo_result.get("class_counts", {}),
                "healthy_count": yolo_healthy,
                "bleached_count": yolo_bleached,
                "dominant_condition": yolo_dominant_condition,
                "detections": [
                    {
                        "class_id": d.get("class_id", 0),
                        "class": d["class"],
                        "confidence": round(d["confidence"] * 100, 1),
                        "bbox": d["bbox"],
                        "color": d["color"],
                    }
                    for d in yolo_result.get("detections", [])
                ],
                "annotated_image_b64": yolo_result.get("annotated_image_b64"),
            },
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"Inference failed: {str(e)}"}), 500

    finally:
        # clean up uploaded file and any generated heatmap files after inference
        if image_path.exists():
            image_path.unlink()
        try:
            if 'species_result' in locals() and species_result.get("overlay_paths"):
                for op in species_result["overlay_paths"]:
                    op_path = Path(op)
                    if op_path.exists():
                        op_path.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cleanup_old_files()
    app.run(debug=True, host="0.0.0.0", port=5000)
