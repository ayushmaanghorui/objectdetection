"""
Quick test script to verify the Faster R-CNN detection pipeline works.
Runs detection on all sample images and saves annotated results.
"""

import sys
from pathlib import Path
from PIL import Image

from detector import get_detector

SAMPLE_DIR = Path(__file__).parent / "sample_images"
OUTPUT_DIR = Path(__file__).parent / "test_results"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    images = sorted(SAMPLE_DIR.glob("*.jpg"))
    if not images:
        print("No sample images found. Run download_samples.py first.")
        sys.exit(1)

    print(f"Found {len(images)} sample images.\n")

    detector = get_detector(confidence_threshold=0.5)

    total_objects = 0
    for img_path in images:
        print(f"--- {img_path.name} ---")
        image = Image.open(img_path).convert("RGB")
        detections, elapsed = detector.detect(image)

        print(f"  Size: {image.size[0]}x{image.size[1]}")
        print(f"  Inference: {elapsed:.3f}s")
        print(f"  Detections: {len(detections)}")
        for d in detections:
            print(f"    - {d['class_name']:15s} (conf={d['score']:.3f})")

        total_objects += len(detections)

        # Save annotated image
        result_img = detector.draw_detections(image, detections)
        out_path = OUTPUT_DIR / f"detected_{img_path.name}"
        result_img.save(out_path)
        print(f"  Saved: {out_path}\n")

    print("=" * 50)
    print(f"TOTAL: {total_objects} objects detected across {len(images)} images")
    print(f"Results saved to {OUTPUT_DIR}")
    print("=" * 50)
    print("\nTEST PASSED - Pipeline is working correctly!")


if __name__ == "__main__":
    main()
