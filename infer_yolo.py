import argparse
import base64
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


YOLO_CHECKPOINT = Path(__file__).resolve().parent / "best.pt"
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 50
DEVICE = "cpu"


HEALTH_COLORS = {
    "Healthy Coral": "#10B981",
    "Coral Bleaching": "#F43F5E",
}

DEFAULT_PALETTE = [
    "#10B981", "#F43F5E", "#38BDF8", "#F59E0B",
    "#A855F7", "#EC4899", "#14B8A6", "#6366F1"
]

_CACHED_YOLO_MODEL = None


def load_yolo_model():
    """Load and cache the YOLOv8 model instance."""
    global _CACHED_YOLO_MODEL
    if _CACHED_YOLO_MODEL is None:
        from ultralytics import YOLO
        _CACHED_YOLO_MODEL = YOLO(str(YOLO_CHECKPOINT))
        print(f"Loaded YOLO model from {YOLO_CHECKPOINT} | classes: {_CACHED_YOLO_MODEL.names}")
    return _CACHED_YOLO_MODEL


def run_yolo_inference(image_path: str, save_annotated: bool = True, model_instance=None):
    """
    Runs YOLO detection on the uploaded image.
    Returns a dict with:
      - detections: list of {class, confidence, bbox [x1,y1,x2,y2], color}
      - annotated_image_b64: base64 encoded image with boxes drawn
      - class_counts: how many of each class was detected
      - total_detections: count of total detected bounding boxes
      - health_summary: breakdown of healthy vs bleached detections
    """
    model = model_instance if model_instance is not None else load_yolo_model()

    results = model.predict(
        source=image_path,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        verbose=False,
    )[0]

    detections = []
    class_counts = {}


    names_dict = model.names if hasattr(model, "names") else {}

    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = round(float(boxes.conf[i].item()), 4)
            x1, y1, x2, y2 = [round(float(v), 1) for v in boxes.xyxy[i].tolist()]


            cls_name = names_dict.get(cls_id, f"Class {cls_id}")


            if cls_name in HEALTH_COLORS:
                color = HEALTH_COLORS[cls_name]
            else:
                color = DEFAULT_PALETTE[cls_id % len(DEFAULT_PALETTE)]

            detections.append({
                "class_id": cls_id,
                "class": cls_name,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "color": color,
            })

            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1


    detections = sorted(detections, key=lambda x: -x["confidence"])


    healthy_count = class_counts.get("Healthy Coral", 0)
    bleached_count = class_counts.get("Coral Bleaching", 0)

    print(f"\n--- YOLO Detection Results ---")
    print(f"Total detections: {len(detections)}")
    if class_counts:
        print("Class counts:")
        for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"  {cls}: {count}")
    else:
        print("No detections above confidence threshold.")


    annotated_b64 = None
    if save_annotated:
        annotated_b64 = draw_boxes(image_path, detections)

    return {
        "detections": detections,
        "class_counts": class_counts,
        "total_detections": len(detections),
        "annotated_image_b64": annotated_b64,
        "healthy_count": healthy_count,
        "bleached_count": bleached_count,
    }


def draw_boxes(image_path: str, detections: list) -> str:
    """
    Draws bounding boxes with labels on the image.
    Returns base64 encoded annotated image for embedding in JSON response.
    """
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = det["color"]
        label = f"{det['class']} {det['confidence']:.0%}"


        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)


        text_bbox = draw.textbbox((x1, y1 - 20), label)
        draw.rectangle(
            [text_bbox[0] - 2, text_bbox[1] - 2,
             text_bbox[2] + 2, text_bbox[3] + 2],
            fill=color
        )

        draw.text((x1, y1 - 20), label, fill="white")


    import io
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO coral reef detection on a full image."
    )
    parser.add_argument("--image", required=True, help="Path to the reef photo")
    args = parser.parse_args()

    result = run_yolo_inference(args.image)
    print(f"\nDetections: {result['detections'][:3]}...")
