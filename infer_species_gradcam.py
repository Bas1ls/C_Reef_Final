"""
Species Inference - Grad-CAM
==============================
Replaces the sliding-window approach with Grad-CAM (Gradient-weighted
Class Activation Mapping), which produces a smooth spatial heatmap showing
WHERE in the image each species was detected, using your existing trained
ResNet50 model with no retraining needed.

How it works:
  1. Feed the full image through ResNet50 in one forward pass
  2. Get the top predicted class (and optionally top-N classes)
  3. Use gradients flowing back through the last conv layer to build
     a heatmap showing which regions contributed most to that prediction
  4. Overlay the heatmap on the original image for visualization
  5. Threshold heatmaps per class to estimate composition breakdown

Much better than sliding window because:
  - One forward pass instead of hundreds of patch crops
  - Uses full image context, not isolated 64x64 fragments
  - Produces smooth spatial localization, not a blocky colored grid
  - Faster, and looks significantly better in a demo

Install:
  pip install grad-cam torch torchvision pillow numpy

Usage:
  python infer_species_gradcam.py --image path/to/photo.jpg

Or import run_gradcam_inference(image_path) from your web backend.
"""

import argparse
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models

# Grad-CAM library
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = Path(__file__).resolve().parent / "species_model_resnet50_bestest.pt"
MODEL_INPUT_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# How many top classes to generate heatmaps for (beyond the #1 prediction)
# e.g. TOP_N=3 means you get heatmaps for 1st, 2nd, 3rd predicted classes
TOP_N_CLASSES = 3

# Set to False during testing so no overlay images get saved to disk.
# Set to True when you want the heatmap visualizations (e.g. for your demo/report).
SAVE_OVERLAYS = False

# Fraction of the heatmap area above this threshold counts as "detected"
# for the composition breakdown (0.0-1.0, lower = more of the image counts)
HEATMAP_THRESHOLD = 0.5

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------------
def load_species_model():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        classes = checkpoint["classes"]
    else:
        raise ValueError(
            "Checkpoint format not recognised. Expected dict with "
            "'model_state_dict' and 'classes' keys - this is the format "
            "saved by train_species_resnet50.py."
        )

    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, len(classes))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    print(f"Loaded species model | {len(classes)} classes: {classes}")
    return model, classes


# ---------------------------------------------------------------------------
# GRAD-CAM INFERENCE
# ---------------------------------------------------------------------------
def preprocess_image(image_path: str):
    """Load image, return both the normalized tensor and the raw float array
    (needed by show_cam_on_image which expects values in 0-1 range)."""
    image = Image.open(image_path).convert("RGB")
    # raw float array for overlay visualization (resized to model input size)
    raw = np.array(image.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
                   dtype=np.float32) / 255.0
    tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
    return tensor, raw, image


def get_top_n_predictions(model, tensor, classes, n):
    """Run one forward pass, return top-n predicted classes + their probabilities."""
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1).squeeze(0)

    top_probs, top_indices = torch.topk(probs, k=min(n, len(classes)))
    predictions = [
        {"class": classes[idx.item()], "index": idx.item(),
         "probability": round(top_probs[i].item(), 4)}
        for i, idx in enumerate(top_indices)
    ]
    return predictions, probs


def generate_heatmap(model, tensor, class_index, target_layer):
    """Generate a Grad-CAM heatmap for a specific class."""
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(class_index)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grayscale_cam = cam(input_tensor=tensor, targets=targets)
    return grayscale_cam[0]   # shape: (H, W), values 0-1


def estimate_composition(model, tensor, classes, target_layer,
                          threshold=HEATMAP_THRESHOLD):
    """
    Estimate what percentage of the image each class covers by:
    1. Generating a Grad-CAM heatmap per class
    2. Thresholding each heatmap (pixels above threshold count as 'detected')
    3. Expressing the detected area as a % of total image area

    Note: percentages don't sum to 100% because classes can overlap spatially
    (the same pixel can be 'detected' for multiple classes) and low-confidence
    classes may detect almost nothing. This is a coverage estimate, not a
    strict partition.
    """
    composition = {}
    total_pixels = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE

    for cls_idx, cls_name in enumerate(classes):
        heatmap = generate_heatmap(model, tensor, cls_idx, target_layer)
        detected_pixels = np.sum(heatmap >= threshold)
        coverage_pct = round(100 * detected_pixels / total_pixels, 1)
        if coverage_pct > 0:
            composition[cls_name] = coverage_pct

    # sort by coverage descending
    composition = dict(sorted(composition.items(), key=lambda x: -x[1]))
    return composition


def save_heatmap_overlay(raw_image: np.ndarray, heatmap: np.ndarray,
                          class_name: str, out_path: Path):
    """Saves a heatmap overlaid on the original image."""
    visualization = show_cam_on_image(raw_image, heatmap, use_rgb=True)
    pil_img = Image.fromarray(visualization)
    pil_img.save(out_path)
    print(f"  Saved heatmap overlay -> {out_path}")


# ---------------------------------------------------------------------------
# MAIN INFERENCE FUNCTION
# ---------------------------------------------------------------------------
def run_gradcam_inference(image_path: str, save_overlays: bool = SAVE_OVERLAYS,
                           full_composition: bool = False):
    """
    Main entry point. Runs Grad-CAM inference on a full uploaded image.

    Args:
        image_path: path to the uploaded reef photo
        save_overlays: whether to save heatmap overlay images
        full_composition: if True, generates heatmaps for ALL classes
                          (slow but gives a full coverage breakdown);
                          if False, only generates for the top-N predicted classes

    Returns:
        dict with top predictions, composition estimate, and output image paths
    """
    print(f"\nRunning Grad-CAM species inference on: {image_path}")
    model, classes = load_species_model()

    # ResNet50's last conv layer - this is the standard target layer for Grad-CAM
    # It's the last layer before global average pooling, so it has the richest
    # spatial feature maps
    target_layer = model.layer4[-1]

    tensor, raw_image, original_pil = preprocess_image(image_path)

    # Step 1: top-N class predictions from a single forward pass
    predictions, all_probs = get_top_n_predictions(model, tensor, classes, TOP_N_CLASSES)

    print(f"\n--- Top {TOP_N_CLASSES} species predictions ---")
    for i, pred in enumerate(predictions):
        print(f"  {i+1}. {pred['class']}: {pred['probability']:.1%}")

    # Step 2: generate heatmap overlays for top predicted classes
    overlay_paths = []
    if save_overlays:
        stem = Path(image_path).stem
        for pred in predictions:
            heatmap = generate_heatmap(model, tensor, pred["index"], target_layer)
            out_path = Path(image_path).parent / f"{stem}_gradcam_{pred['class']}.jpg"
            save_heatmap_overlay(raw_image, heatmap, pred["class"], out_path)
            overlay_paths.append(str(out_path))

    # Step 3: composition estimate
    if full_composition:
        print("\nGenerating full composition breakdown (all classes)...")
        composition = estimate_composition(model, tensor, classes, target_layer)
    else:
        # faster: only estimate coverage for top-N classes
        composition = {}
        total_pixels = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE
        for pred in predictions:
            heatmap = generate_heatmap(model, tensor, pred["index"], target_layer)
            coverage = round(100 * np.sum(heatmap >= HEATMAP_THRESHOLD) / total_pixels, 1)
            if coverage > 0:
                composition[pred["class"]] = coverage

    print("\n--- Composition estimate (% of image area detected per class) ---")
    for cls, pct in composition.items():
        print(f"  {cls}: {pct}%")
    print("  Note: percentages don't sum to 100% - see docstring for explanation")

    result = {
        "top_predictions": predictions,
        "dominant_class": predictions[0]["class"] if predictions else None,
        "dominant_confidence": predictions[0]["probability"] if predictions else 0,
        "composition": composition,
        "overlay_paths": overlay_paths,
    }

    return result


# ---------------------------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Grad-CAM species inference on a full coral reef image."
    )
    parser.add_argument("--image", required=True, help="Path to the reef photo")
    parser.add_argument("--save-overlay", action="store_true",
                        help="Save heatmap overlay images (off by default during testing)")
    parser.add_argument("--full-composition", action="store_true",
                        help="Generate heatmaps for all 17 classes (slower but complete)")
    args = parser.parse_args()

    # --save-overlay flag explicitly turns overlays on;
    # otherwise respects the SAVE_OVERLAYS config at the top of the file
    save = args.save_overlay if args.save_overlay else SAVE_OVERLAYS
    run_gradcam_inference(
        args.image,
        save_overlays=save,
        full_composition=args.full_composition
    )