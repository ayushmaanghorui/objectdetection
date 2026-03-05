# -*- coding: utf-8 -*-
"""
Object Detection Web App
========================
Faster R-CNN with ResNet-50 FPN backbone for COCO object detection.
Uses Gradio for the web interface.

Run:  python app.py
Then open http://localhost:7860 in your browser.
"""

import gradio as gr
import numpy as np
from PIL import Image
from pathlib import Path
import json
import os

from detector import get_detector, COCO_CLASSES
from download_samples import download_samples, SAMPLE_DIR


# ---------------------------------------------------------------------------
# 14 COCO-Tasks: task-driven object preference mapping
# Based on Sawatzky et al., "What Object Should I Use?", CVPR 2019
# category_id 1 = preferred, 0 = not preferred
# ---------------------------------------------------------------------------
TASK_DEFINITIONS = {
    1: "Sit comfortably",
    2: "Carry water",
    3: "Cut something",
    4: "Serve wine",
    5: "Place flowers",
    6: "Get potatoes out of fire",
    7: "Water a plant",
    8: "Smear butter",
    9: "Dig a hole",
    10: "Step on to reach high",
    11: "Take a photo",
    12: "Dry yourself",
    13: "Open a can/bottle",
    14: "Hit a ball",
}

# Maps COCO class names -> set of task IDs where the object is preferred
TASK_PREFERENCE_MAP = {
    "chair":          {1},
    "couch":          {1},
    "bench":          {1},
    "bed":            {1},
    "toilet":         {1},
    "cup":            {2, 4},
    "bottle":         {2, 13},
    "bowl":           {2, 5, 6},
    "wine glass":     {2, 4},
    "vase":           {2, 5, 7},
    "knife":          {3, 8},
    "scissors":       {3},
    "fork":           {3, 6, 8, 9},
    "spoon":          {6, 8, 9},
    "potted plant":   {7},
    "baseball bat":   {14},
    "tennis racket":  {14},
    "sports ball":    {14},
    "surfboard":      {},
    "skateboard":     {},
    "skis":           {},
    "snowboard":      {},
    "frisbee":        {},
    "kite":           {},
    "baseball glove": {},
    "cell phone":     {11},
    "laptop":         {11},
    "tv":             {},
    "remote":         {},
    "keyboard":       {},
    "mouse":          {},
    "microwave":      {},
    "oven":           {6},
    "toaster":        {},
    "sink":           {2, 7},
    "refrigerator":   {},
    "book":           {},
    "clock":          {},
    "hair drier":     {12},
    "toothbrush":     {},
    "teddy bear":     {},
    "umbrella":       {},
    "handbag":        {2},
    "tie":            {},
    "suitcase":       {},
    "backpack":       {},
    "person":         {},
    "bicycle":        {},
    "car":            {},
    "motorcycle":     {},
    "airplane":       {},
    "bus":            {},
    "train":          {},
    "truck":          {},
    "boat":           {},
    "traffic light":  {},
    "fire hydrant":   {},
    "stop sign":      {},
    "parking meter":  {},
    "bird":           {},
    "cat":            {},
    "dog":            {},
    "horse":          {},
    "sheep":          {},
    "cow":            {},
    "elephant":       {},
    "bear":           {},
    "zebra":          {},
    "giraffe":        {},
    "banana":         {},
    "apple":          {},
    "sandwich":       {},
    "orange":         {},
    "broccoli":       {},
    "carrot":         {},
    "hot dog":        {},
    "pizza":          {},
    "donut":          {},
    "cake":           {3, 8},
    "dining table":   {1, 10},
}


def get_task_preference(detections):
    """For each detected object, determine preferred/not-preferred for all 14 tasks."""
    rows = []
    for det in detections:
        cls = det["class_name"]
        preferred_tasks = TASK_PREFERENCE_MAP.get(cls, set())
        rows.append({
            "class_name": cls,
            "score": det["score"],
            "preferred_tasks": preferred_tasks,
        })
    return rows


def build_task_report(detections):
    """Build a markdown report showing task preference for each detected object."""
    if not detections:
        return "No objects detected. Upload an image and run detection first."

    rows = get_task_preference(detections)

    # --- Per-object summary ---
    lines = ["## Task Preference Results\n"]

    # Build header
    header = "| # | Object | Confidence |"
    sep = "|---|--------|------------|"
    for tid in range(1, 15):
        short = f"T{tid}"
        header += f" {short} |"
        sep += "----|"
    lines.append(header)
    lines.append(sep)

    for i, row in enumerate(rows, 1):
        line = f"| {i} | {row['class_name']} | {row['score']:.2f} |"
        for tid in range(1, 15):
            if tid in row["preferred_tasks"]:
                line += " **P** |"
            else:
                line += " NP |"
        lines.append(line)

    lines.append("")
    lines.append("**P** = Preferred, **NP** = Not Preferred\n")

    # --- Task legend ---
    lines.append("### Task Legend")
    lines.append("| Task | Description |")
    lines.append("|------|-------------|")
    for tid in range(1, 15):
        lines.append(f"| T{tid} | {TASK_DEFINITIONS[tid]} |")

    # --- Per-task preferred objects ---
    lines.append("\n### Preferred Objects per Task\n")
    for tid in range(1, 15):
        preferred_objs = [r["class_name"] for r in rows if tid in r["preferred_tasks"]]
        if preferred_objs:
            obj_list = ", ".join(set(preferred_objs))
            lines.append(f"- **T{tid} ({TASK_DEFINITIONS[tid]})**: {obj_list}")
        else:
            lines.append(f"- **T{tid} ({TASK_DEFINITIONS[tid]})**: _No preferred object detected_")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Detection + Task preference function
# ---------------------------------------------------------------------------
def run_task_detection(image, confidence_threshold):
    """Run detection and generate task preference report."""
    if image is None:
        return None, "No image provided."

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    detector = get_detector(confidence_threshold)
    detections, elapsed = detector.detect(image)
    result_image = detector.draw_detections(image, detections)
    report = build_task_report(detections)
    return result_image, report


def run_task_detection_sample(sample_choice, confidence_threshold):
    """Run task detection on a sample image."""
    if not sample_choice:
        return None, "Please select a sample image."
    img_path = SAMPLE_DIR / sample_choice
    if not img_path.exists():
        return None, f"Sample image not found: {img_path}"
    image = Image.open(img_path).convert("RGB")
    return run_task_detection(image, confidence_threshold)


# ---------------------------------------------------------------------------
# Detection function called by Gradio
# ---------------------------------------------------------------------------
def run_detection(image, confidence_threshold):
    """Run Faster R-CNN detection on an uploaded image."""
    if image is None:
        return None, "No image provided."

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    detector = get_detector(confidence_threshold)
    detections, elapsed = detector.detect(image)
    result_image = detector.draw_detections(image, detections)

    # Build results summary
    summary_lines = [
        f"**Faster R-CNN (ResNet-50 FPN) Detection Results**",
        f"- Device: {detector.device}",
        f"- Confidence threshold: {confidence_threshold:.2f}",
        f"- Inference time: {elapsed:.3f}s",
        f"- Objects detected: {len(detections)}",
        "",
        "| # | Class | Confidence | BBox (x1,y1,x2,y2) |",
        "|---|-------|------------|---------------------|",
    ]
    for i, det in enumerate(detections, 1):
        bbox_str = ", ".join(f"{v:.0f}" for v in det["bbox"])
        summary_lines.append(
            f"| {i} | {det['class_name']} | {det['score']:.3f} | ({bbox_str}) |"
        )

    if not detections:
        summary_lines.append("| - | No objects detected above threshold | - | - |")

    return result_image, "\n".join(summary_lines)


def run_detection_on_sample(sample_choice, confidence_threshold):
    """Run detection on a pre-downloaded sample image."""
    if not sample_choice:
        return None, "Please select a sample image."

    img_path = SAMPLE_DIR / sample_choice
    if not img_path.exists():
        return None, f"Sample image not found: {img_path}"

    image = Image.open(img_path).convert("RGB")
    return run_detection(image, confidence_threshold)


def get_sample_list():
    """List available sample images."""
    if not SAMPLE_DIR.exists():
        return []
    return sorted([f.name for f in SAMPLE_DIR.iterdir() if f.suffix in (".jpg", ".jpeg", ".png")])


def download_and_refresh():
    """Download sample images and return updated list."""
    download_samples(5)
    choices = get_sample_list()
    return gr.update(choices=choices, value=choices[0] if choices else None)


# ---------------------------------------------------------------------------
# Model architecture info
# ---------------------------------------------------------------------------
MODEL_INFO = """
## Model Architecture

### Faster R-CNN with ResNet-50 FPN

```
Input Image
    |
    v
+-------------------------+
|   ResNet-50 Backbone    |  <-- Feature extraction (conv layers)
|   (pretrained ImageNet) |
+-----------+-------------+
            | Multi-scale features
            v
+-------------------------+
|  Feature Pyramid        |  <-- FPN merges features at different
|  Network (FPN)          |      scales for detecting objects
+-----------+-------------+      of various sizes
            |
            v
+-------------------------+
|  Region Proposal        |  <-- RPN generates candidate
|  Network (RPN)          |      bounding boxes (~2000 proposals)
+-----------+-------------+
            | Region proposals
            v
+-------------------------+
|  RoI Pooling /          |  <-- Extracts fixed-size features
|  RoI Align              |      for each proposed region
+-----------+-------------+
            |
            v
+-------------------------+
|  Classification Head    |  <-- FC layers predict:
|  + BBox Regression      |      - Object class (91 COCO classes)
|                         |      - Refined bounding box
+-------------------------+
            |
            v
    Final Detections
    (class + bbox + score)
```

**Key Components:**
- **ResNet-50**: Deep residual network with 50 layers for feature extraction
- **FPN**: Feature Pyramid Network for multi-scale object detection
- **RPN**: Region Proposal Network generates candidate object regions
- **RoI Align**: Extracts fixed-size feature maps from variable-size proposals
- **Head**: Fully connected layers for final classification and box regression

**Training**: Pretrained on COCO 2017 (80 object categories, 118K training images)
"""


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------
def build_app():
    with gr.Blocks(
        title="COCO Object Detection - Faster R-CNN + ResNet-50",
    ) as app:
        gr.Markdown(
            "# Object Detection with Faster R-CNN + ResNet-50\n"
            "Upload an image or use COCO sample images to detect objects using "
            "**Faster R-CNN** with a **ResNet-50 FPN** backbone (pretrained on COCO)."
        )

        with gr.Tabs():
            # ----- Tab 1: Upload Image -----
            with gr.Tab("Upload Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        upload_input = gr.Image(
                            label="Upload an image",
                            type="numpy",
                            height=400,
                        )
                        confidence_slider = gr.Slider(
                            minimum=0.1,
                            maximum=0.99,
                            value=0.5,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        detect_btn = gr.Button("Detect Objects", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        upload_output = gr.Image(label="Detection Results", height=400)
                        upload_summary = gr.Markdown(label="Summary")

                detect_btn.click(
                    fn=run_detection,
                    inputs=[upload_input, confidence_slider],
                    outputs=[upload_output, upload_summary],
                )

            # ----- Tab 2: COCO Sample Images -----
            with gr.Tab("COCO Sample Images"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown(
                            "Download sample images from the COCO dataset "
                            "(uses image IDs from the COCO-Tasks dataset)."
                        )
                        download_btn = gr.Button("Download Sample Images", variant="secondary")
                        sample_dropdown = gr.Dropdown(
                            choices=get_sample_list(),
                            label="Select a sample image",
                            interactive=True,
                        )
                        confidence_slider_2 = gr.Slider(
                            minimum=0.1,
                            maximum=0.99,
                            value=0.5,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        detect_sample_btn = gr.Button("Detect Objects", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        sample_output = gr.Image(label="Detection Results", height=400)
                        sample_summary = gr.Markdown(label="Summary")

                download_btn.click(
                    fn=download_and_refresh,
                    outputs=[sample_dropdown],
                )
                detect_sample_btn.click(
                    fn=run_detection_on_sample,
                    inputs=[sample_dropdown, confidence_slider_2],
                    outputs=[sample_output, sample_summary],
                )

            # ----- Tab 3: Task Preference -----
            with gr.Tab("Task Preference"):
                gr.Markdown(
                    "## Task-Driven Object Preference\n"
                    "Upload an image to detect objects and see which of the **14 COCO-Tasks** "
                    "each object is **Preferred (P)** or **Not Preferred (NP)** for.\n\n"
                    "*Based on: Sawatzky et al., 'What Object Should I Use?', CVPR 2019*"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        task_image_input = gr.Image(
                            label="Upload an image",
                            type="numpy",
                            height=400,
                        )
                        task_confidence = gr.Slider(
                            minimum=0.1,
                            maximum=0.99,
                            value=0.5,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        with gr.Row():
                            task_detect_btn = gr.Button("Analyze Task Preference", variant="primary", size="lg")
                        gr.Markdown("**Or use a sample image:**")
                        task_sample_dropdown = gr.Dropdown(
                            choices=get_sample_list(),
                            label="Select a sample image",
                            interactive=True,
                        )
                        task_sample_btn = gr.Button("Analyze Sample", variant="secondary")

                    with gr.Column(scale=2):
                        task_output_image = gr.Image(label="Detected Objects", height=400)
                        task_report = gr.Markdown(label="Task Preference Report")

                task_detect_btn.click(
                    fn=run_task_detection,
                    inputs=[task_image_input, task_confidence],
                    outputs=[task_output_image, task_report],
                )
                task_sample_btn.click(
                    fn=run_task_detection_sample,
                    inputs=[task_sample_dropdown, task_confidence],
                    outputs=[task_output_image, task_report],
                )

            # ----- Tab 4: Model Architecture -----
            with gr.Tab("Model Architecture"):
                gr.Markdown(MODEL_INFO)

            # ----- Tab 5: COCO-Tasks Dataset Info -----
            with gr.Tab("Dataset Info"):
                gr.Markdown("""
## COCO-Tasks Dataset

This application uses the **COCO-Tasks** dataset, which extends COCO with task-driven annotations.

### Tasks (14 total)
The dataset defines 14 different tasks. For each task, objects in images are labeled as
"preferred" or "not preferred" based on their relevance to the task.

### Dataset Structure
```
dataset-master/
|-- annotations/           # COCO-format annotations (14 tasks x train/test)
|   |-- task_1_train.json
|   |-- task_1_test.json
|   +-- ...
|-- image_lists/           # COCO image IDs per task
|-- detections_faster.json # Pre-computed Faster R-CNN detections
|-- detections_yolo.json   # Pre-computed YOLOv2 detections
|-- detector.py            # Faster R-CNN + ResNet-50 detection module
|-- app.py                 # This web application
+-- sample_images/         # Downloaded COCO sample images
```

### Reference
> Sawatzky et al., "What Object Should I Use? - Task Driven Object Detection", CVPR 2019
""")

        gr.Markdown(
            "---\n"
            "*Powered by PyTorch & torchvision | "
            "Faster R-CNN (ResNet-50 FPN) pretrained on COCO 2017*"
        )

    return app


if __name__ == "__main__":
    print("=" * 60)
    print("  COCO Object Detection - Faster R-CNN + ResNet-50")
    print("=" * 60)
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())
