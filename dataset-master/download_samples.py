"""
Download sample COCO images for testing the detection pipeline.
Uses image IDs from the COCO-Tasks dataset's image lists.
"""

import os
import requests
from pathlib import Path


COCO_IMG_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"
SAMPLE_DIR = Path(__file__).parent / "sample_images"


def download_image(image_id: int, output_dir: Path = SAMPLE_DIR) -> str:
    """Download a single COCO image by its ID."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{image_id:012d}.jpg"
    filepath = output_dir / filename

    if filepath.exists():
        print(f"  [skip] {filename} already exists")
        return str(filepath)

    url = COCO_IMG_URL.format(image_id)
    print(f"  [download] {url}")
    resp = requests.get(url, timeout=30)
    if resp.status_code == 200:
        filepath.write_bytes(resp.content)
        print(f"  [saved] {filepath}")
        return str(filepath)
    else:
        # Try train2017 if val2017 fails
        train_url = f"http://images.cocodataset.org/train2017/{image_id:012d}.jpg"
        print(f"  [retry] {train_url}")
        resp = requests.get(train_url, timeout=30)
        if resp.status_code == 200:
            filepath.write_bytes(resp.content)
            print(f"  [saved] {filepath}")
            return str(filepath)
        print(f"  [FAILED] Could not download image {image_id}")
        return ""


def load_image_ids(task_file: str, max_ids: int = 5) -> list:
    """Load image IDs from a task image list file."""
    ids = []
    with open(task_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(int(line))
                if len(ids) >= max_ids:
                    break
    return ids


def download_samples(num_images: int = 5) -> list:
    """Download sample images from task 1's image list."""
    task_file = Path(__file__).parent / "image_lists" / "imgIds_task_1_test.txt"
    if not task_file.exists():
        task_file = Path(__file__).parent / "image_lists" / "imgIds_task_1_train.txt"

    image_ids = load_image_ids(str(task_file), max_ids=num_images)
    print(f"Downloading {len(image_ids)} sample COCO images...")

    downloaded = []
    for img_id in image_ids:
        path = download_image(img_id)
        if path:
            downloaded.append(path)

    print(f"\nDownloaded {len(downloaded)} images to {SAMPLE_DIR}")
    return downloaded


if __name__ == "__main__":
    download_samples(5)
