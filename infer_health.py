"""
Health Classifier Inference - EfficientNet-B0
================================================
Takes a full uploaded coral reef image and classifies it as
healthy or bleached using the trained EfficientNet-B0 model.

No sliding window needed - the health model was trained on whole
images, so inference is just resize -> normalize -> forward pass.

Usage:
  python infer_health.py --image path/to/photo.jpg

Or import and call run_health_inference(image_path) from other code.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models

# ---------------------------------------------------------------------------
# CONFIG - must match training settings
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = Path(__file__).resolve().parent / "efficientnet_b0_health_finetuned.pth"
MODEL_INPUT_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Expected classes in the same order as training (ImageFolder reads
# subfolders alphabetically: bleached -> 0, healthy -> 1)
# If your training produced a different order, check the class index
# mapping printed at the end of your EfficientNet training run
CLASSES = ["bleached", "healthy"]


# ---------------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------------
def load_health_model():
    """
    Loads the trained EfficientNet-B0 checkpoint.
    Tries to read the class list from the checkpoint if saved there,
    otherwise falls back to the hardcoded CLASSES list above.
    """
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    # handle both checkpoint formats:
    # format A: just the raw state dict (older save format from your training run)
    # format B: dict with 'model_state_dict' + 'classes' keys (newer format)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        classes = checkpoint.get("classes", CLASSES)
    else:
        state_dict = checkpoint
        classes = CLASSES

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, len(classes))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    print(f"Loaded health model | classes: {classes}")
    return model, classes


# ---------------------------------------------------------------------------
# INFERENCE
# ---------------------------------------------------------------------------
def run_health_inference(image_path: str):
    """
    Classifies a single image as healthy or bleached.
    Returns a dict with:
      - label: 'healthy' or 'bleached'
      - confidence: float 0-1, model's confidence in that label
      - probabilities: full {class: probability} breakdown
    """
    model, classes = load_health_model()

    image = Image.open(image_path).convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(DEVICE)  # add batch dim

    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1).squeeze(0)

    confidences = {cls: round(float(probs[i]), 4) for i, cls in enumerate(classes)}
    predicted_label = max(confidences, key=confidences.get)
    confidence = confidences[predicted_label]

    result = {
        "label": predicted_label,
        "confidence": confidence,
        "probabilities": confidences,
    }

    print(f"\n--- Health classification result ---")
    print(f"Image: {image_path}")
    print(f"Prediction: {predicted_label.upper()} (confidence: {confidence:.1%})")
    print(f"Full probabilities: {confidences}")

    return result


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Health classifier inference on a coral reef image.")
    parser.add_argument("--image", required=True, help="Path to the uploaded reef photo")
    args = parser.parse_args()

    run_health_inference(args.image)
