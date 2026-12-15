"""
Prepare a clean YOLOv8 36-class (0-9, A-Z) OCR character dataset from local
confirmed gate events in backend/data/gate.db and backend/snapshots/.

Usage:
    .\.venv\Scripts\python.exe scripts\prepare_ocr_dataset.py --max-events 200 --max-per-event 6
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import random
import re
import sqlite3
import sys
from datetime import datetime

BACKEND_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

import cv2
from app.config.settings import Settings
from app.detection.yolo_detector import YoloDetector
from app.domain import Frame

CHARS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def parse_cam_id(fname: str) -> str:
    m = re.search(r'(gate-(?:in|out)-\d+)', fname.lower())
    return m.group(1) if m else 'unknown'


def write_dataset_yaml(out_dir: pathlib.Path) -> pathlib.Path:
    yaml_path = out_dir / "ocr_chars.yaml"
    lines = [
        f"path: {out_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for idx, ch in enumerate(CHARS):
        lines.append(f"  {idx}: '{ch}'")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    (out_dir / "classes.txt").write_text("\n".join(CHARS) + "\n", encoding="utf-8")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Extract container_number crops for YOLOv8 36-class OCR training.")
    parser.add_argument("--out-dir", type=str, default=str(BACKEND_DIR / "datasets" / "container_ocr_chars"))
    parser.add_argument("--max-events", type=int, default=200, help="Max confirmed gate events to scan")
    parser.add_argument("--max-per-event", type=int, default=6, help="Max images per event to scan")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    out_dir = pathlib.Path(args.out_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    yaml_path = write_dataset_yaml(out_dir)

    settings = Settings()
    print(f"[INFO] Loading YOLO detector: {settings.model_path} on {settings.model_device}")
    detector = YoloDetector(settings)

    db_path = BACKEND_DIR / "data" / "gate.db"
    snap_root = BACKEND_DIR / "snapshots"
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    events = cur.execute(
        """
        SELECT id, gate_id, container_number, iso_code_1, timestamp
        FROM gate_events
        WHERE status = 'CONFIRMED' AND container_number IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (args.max_events,),
    ).fetchall()
    con.close()

    print(f"[INFO] Found {len(events)} confirmed events in gate.db")

    manifest_rows = []
    saved_train = 0
    saved_val = 0
    seq = 0

    for ev_id, gate_id, container_num, iso_code, ts in events:
        ev_dir = snap_root / ev_id
        if not ev_dir.is_dir():
            continue

        imgs = sorted(
            p for p in ev_dir.glob("*.jpg")
            if "crop" not in p.name.lower() and "rot180" not in p.name.lower()
        )
        if not imgs:
            continue

        # Balance across cameras in this event
        by_cam: dict[str, list[pathlib.Path]] = {}
        for p in imgs:
            by_cam.setdefault(parse_cam_id(p.name), []).append(p)
        selected = []
        per_cam_cap = max(1, args.max_per_event // max(1, len(by_cam)))
        for c_imgs in by_cam.values():
            selected.extend(c_imgs[:per_cam_cap])

        split = "val" if random.random() < args.val_ratio else "train"

        for img_path in selected:
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                continue
            seq += 1
            cam_id = parse_cam_id(img_path.name)
            frame = Frame(
                camera_id=cam_id,
                image=img,
                timestamp=datetime.utcnow(),
                sequence=seq,
                source_id="dataset-prep",
            )
            dets = detector.detect(frame)
            h, w = img.shape[:2]

            num_dets = [d for d in dets if d.class_name == "container_number"]
            for idx, nd in enumerate(num_dets):
                bw = nd.bbox[2] - nd.bbox[0]
                bh = nd.bbox[3] - nd.bbox[1]
                if bw < 25 or bh < 10:
                    continue
                pad_x = max(16, int(bw * 0.12))
                pad_y = max(12, int(bh * 0.20))
                x1 = max(0, int(nd.bbox[0]) - pad_x)
                y1 = max(0, int(nd.bbox[1]) - pad_y)
                x2 = min(w, int(nd.bbox[2]) + pad_x)
                y2 = min(h, int(nd.bbox[3]) + pad_y)
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                fname = f"{container_num}_{ev_id[:8]}_{cam_id}_{seq}_{idx}.jpg"
                dst_img = out_dir / "images" / split / fname
                cv2.imwrite(str(dst_img), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

                if split == "val":
                    saved_val += 1
                else:
                    saved_train += 1

                manifest_rows.append({
                    "split": split,
                    "filename": fname,
                    "container_number": container_num,
                    "iso_code": iso_code or "",
                    "camera_id": cam_id,
                    "event_id": ev_id,
                    "crop_width": crop.shape[1],
                    "crop_height": crop.shape[0],
                })

    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "filename", "container_number", "iso_code", "camera_id", "event_id", "crop_width", "crop_height"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n" + "=" * 72)
    print(f"[DONE] Dataset prepared at: {out_dir}")
    print(f"  Train crops : {saved_train}")
    print(f"  Val crops   : {saved_val}")
    print(f"  YAML config : {yaml_path}")
    print(f"  Classes file: {out_dir / 'classes.txt'} (36 classes: 0-9, A-Z)")
    print(f"  Manifest CSV: {manifest_path}")
    print("=" * 72)
    print("\nNext step: Label the character boxes (0-9, A-Z) in Roboflow / CVAT / LabelImg")
    print("and place YOLO .txt label files in labels/train and labels/val, then run:")
    print(r"  .\.venv\Scripts\python.exe scripts\train_yolo_ocr.py")


if __name__ == "__main__":
    main()
