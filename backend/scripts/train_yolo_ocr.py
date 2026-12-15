"""
Train a custom YOLOv8 36-class (0-9, A-Z) character recognizer for shipping
container OCR using OCR-safe augmentations (fliplr=0.0, flipud=0.0).

Usage:
    .\.venv\Scripts\python.exe scripts\train_yolo_ocr.py --epochs 120 --batch 32 --imgsz 640
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys

BACKEND_DIR = pathlib.Path(__file__).resolve().parent.parent
os.chdir(str(BACKEND_DIR))


def main():
    parser = argparse.ArgumentParser(description="Train custom YOLOv8 36-class container OCR model.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(BACKEND_DIR / "datasets" / "container_ocr_chars" / "ocr_chars.yaml"),
        help="Path to ocr_chars.yaml",
    )
    parser.add_argument("--base-model", type=str, default="yolov8s.pt", help="Base YOLOv8 weights (yolov8n.pt / yolov8s.pt / yolov8m.pt)")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0", help="CUDA GPU index (0) or 'cpu'")
    parser.add_argument("--name", type=str, default="container_ocr_chars_v1")
    args = parser.parse_args()

    data_yaml = pathlib.Path(args.data)
    if not data_yaml.is_file():
        print(f"[ERROR] Dataset YAML not found: {data_yaml}")
        print(r"Run first: .\.venv\Scripts\python.exe scripts\prepare_ocr_dataset.py")
        sys.exit(1)

    train_labels_dir = data_yaml.parent / "labels" / "train"
    label_files = list(train_labels_dir.glob("*.txt")) if train_labels_dir.is_dir() else []
    if not label_files:
        print(f"[ERROR] No YOLO label .txt files found in: {train_labels_dir}")
        print("Label the extracted crops in images/train and images/val using Roboflow / CVAT / LabelImg")
        print(f"with the 36 classes in {data_yaml.parent / 'classes.txt'} before running training.")
        sys.exit(1)

    print(f"[INFO] Found {len(label_files)} training label files in {train_labels_dir}")
    print(f"[INFO] Starting YOLOv8 OCR training (base={args.base_model}, epochs={args.epochs}, imgsz={args.imgsz}, device={args.device})")

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(BACKEND_DIR / "runs" / "ocr_train"),
        name=args.name,
        # CRITICAL OCR-SAFE AUGMENTATIONS:
        # Never flip text horizontally or vertically (would corrupt E/3, 6/9, S/Z, etc.)
        fliplr=0.0,
        flipud=0.0,
        degrees=8.0,      # Handle slight camera tilt
        translate=0.08,
        scale=0.35,
        shear=2.0,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.5,        # Handle sun glare + night IR lighting
        mosaic=0.3,
        close_mosaic=15,
        patience=30,
        workers=4,
    )

    best_weights = pathlib.Path(results.save_dir) / "weights" / "best.pt"
    target_weights = BACKEND_DIR / "models" / "ocr_chars.pt"
    if best_weights.is_file():
        target_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, target_weights)
        print("\n" + "=" * 72)
        print(f"[SUCCESS] Trained YOLOv8 OCR model saved to: {target_weights}")
        print("=" * 72)
    else:
        print(f"[WARN] Training finished, but best.pt not found at {best_weights}")


if __name__ == "__main__":
    main()
