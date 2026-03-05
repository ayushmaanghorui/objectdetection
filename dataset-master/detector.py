"""
Object Detection module using Faster R-CNN with ResNet-50 FPN backbone.
Uses torchvision's pretrained model (trained on COCO dataset).
"""

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time

# COCO class labels (91 categories, index 0 = background)
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A",
    "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "N/A", "dining table", "N/A", "N/A", "toilet", "N/A",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Colors for bounding boxes (one per class, cycling)
BOX_COLORS = [
    "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF",
    "#FF8000", "#8000FF", "#0080FF", "#FF0080", "#80FF00", "#00FF80",
    "#FF4040", "#40FF40", "#4040FF", "#FFD700", "#FF1493", "#00CED1",
    "#FF6347", "#7B68EE", "#3CB371", "#DC143C", "#4169E1", "#32CD32",
]


class FasterRCNNDetector:
    """Faster R-CNN object detector with ResNet-50 FPN backbone."""

    def __init__(self, confidence_threshold=0.5, device=None):
        self.confidence_threshold = confidence_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Detector] Loading Faster R-CNN (ResNet-50 FPN) on {self.device}...")

        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn(weights=weights)
        self.model.to(self.device)
        self.model.eval()
        self.transforms = weights.transforms()
        print("[Detector] Model loaded successfully.")

    @torch.no_grad()
    def detect(self, image: Image.Image):
        """
        Run object detection on a PIL Image.
        Returns list of dicts: {bbox, label, score, class_name}
        """
        start = time.time()

        # Preprocess
        img_tensor = F.to_tensor(image).to(self.device)

        # Inference
        predictions = self.model([img_tensor])[0]

        elapsed = time.time() - start

        # Filter by confidence
        results = []
        for i in range(len(predictions["scores"])):
            score = predictions["scores"][i].item()
            if score < self.confidence_threshold:
                continue
            label = predictions["labels"][i].item()
            bbox = predictions["boxes"][i].tolist()  # [x1, y1, x2, y2]
            class_name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else f"class_{label}"
            results.append({
                "bbox": bbox,
                "label": label,
                "score": score,
                "class_name": class_name,
            })

        return results, elapsed

    def draw_detections(self, image: Image.Image, detections: list) -> Image.Image:
        """Draw bounding boxes and labels on the image."""
        draw_img = image.copy()
        draw = ImageDraw.Draw(draw_img)

        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except (IOError, OSError):
            font = ImageFont.load_default()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = BOX_COLORS[det["label"] % len(BOX_COLORS)]
            label_text = f'{det["class_name"]} {det["score"]:.2f}'

            # Draw box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # Draw label background
            text_bbox = draw.textbbox((x1, y1), label_text, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            draw.rectangle([x1, y1 - text_h - 4, x1 + text_w + 4, y1], fill=color)
            draw.text((x1 + 2, y1 - text_h - 2), label_text, fill="white", font=font)

        return draw_img


# Singleton instance
_detector = None


def get_detector(confidence_threshold=0.5):
    """Get or create the detector singleton."""
    global _detector
    if _detector is None or _detector.confidence_threshold != confidence_threshold:
        _detector = FasterRCNNDetector(confidence_threshold=confidence_threshold)
    return _detector
