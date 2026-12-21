import argparse
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models


from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


CHECKPOINT_PATH = Path(__file__).resolve().parent / "species_model_resnet50_bestest.pt"
MODEL_INPUT_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


TOP_N_CLASSES = 3


SAVE_OVERLAYS = False


HEATMAP_THRESHOLD = 0.5

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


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


def preprocess_image(image_path: str):
    """Load image, return both the normalized tensor and the raw float array
    (needed by show_cam_on_image which expects values in 0-1 range)."""
    image = Image.open(image_path).convert("RGB")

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
    return grayscale_cam[0]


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


    composition = dict(sorted(composition.items(), key=lambda x: -x[1]))
    return composition


def save_heatmap_overlay(raw_image: np.ndarray, heatmap: np.ndarray,
                          class_name: str, out_path: Path):
    """Saves a heatmap overlaid on the original image."""
    visualization = show_cam_on_image(raw_image, heatmap, use_rgb=True)
    pil_img = Image.fromarray(visualization)
    pil_img.save(out_path)
    print(f"  Saved heatmap overlay -> {out_path}")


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


    target_layer = model.layer4[-1]

    tensor, raw_image, original_pil = preprocess_image(image_path)


    predictions, all_probs = get_top_n_predictions(model, tensor, classes, TOP_N_CLASSES)

    print(f"\n--- Top {TOP_N_CLASSES} species predictions ---")
    for i, pred in enumerate(predictions):
        print(f"  {i+1}. {pred['class']}: {pred['probability']:.1%}")


    overlay_paths = []
    if save_overlays:
        stem = Path(image_path).stem
        for pred in predictions:
            heatmap = generate_heatmap(model, tensor, pred["index"], target_layer)
            out_path = Path(image_path).parent / f"{stem}_gradcam_{pred['class']}.jpg"
            save_heatmap_overlay(raw_image, heatmap, pred["class"], out_path)
            overlay_paths.append(str(out_path))


    if full_composition:
        print("\nGenerating full composition breakdown (all classes)...")
        composition = estimate_composition(model, tensor, classes, target_layer)
    else:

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


    save = args.save_overlay if args.save_overlay else SAVE_OVERLAYS
    run_gradcam_inference(
        args.image,
        save_overlays=save,
        full_composition=args.full_composition
    )
