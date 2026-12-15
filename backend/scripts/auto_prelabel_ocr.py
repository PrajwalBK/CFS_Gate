"""
Auto-prelabel extracted container_number crops with 36-class (0-9, A-Z) YOLOv8
character bounding boxes using EasyOCR on GPU aligned against the known
ground-truth container_number in manifest.csv.

Usage:
    .\.venv\Scripts\python.exe scripts\auto_prelabel_ocr.py
"""

from __future__ import annotations

import argparse
import csv
import difflib
import os
import pathlib
import re
import sys

BACKEND_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

import cv2
import numpy as np

CHARS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CHAR_TO_ID = {ch: idx for idx, ch in enumerate(CHARS)}


def split_box_into_chars(box: list[float], text: str, img_w: int, img_h: int) -> list[tuple[int, float, float, float, float]]:
    """Split a word/line bounding box [x1, y1, x2, y2] into per-character YOLO boxes."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    bw = x2 - x1
    bh = y2 - y1
    n = len(text)
    if n <= 0 or bw < 4.0 or bh < 4.0:
        return []

    is_vertical = (bh > bw * 1.35 and n >= 2)
    out = []
    for i, ch in enumerate(text):
        cls_id = CHAR_TO_ID.get(ch)
        if cls_id is None:
            continue
        if is_vertical:
            step = bh / n
            cy1 = y1 + i * step
            cy2 = y1 + (i + 1) * step
            cx = ((x1 + x2) / 2.0) / img_w
            cy = ((cy1 + cy2) / 2.0) / img_h
            nw = bw / img_w
            nh = (step * 0.90) / img_h
        else:
            step = bw / n
            cx1 = x1 + i * step
            cx2 = x1 + (i + 1) * step
            cx = ((cx1 + cx2) / 2.0) / img_w
            cy = ((y1 + y2) / 2.0) / img_h
            nw = (step * 0.90) / img_w
            nh = bh / img_h

        cx = max(0.001, min(0.999, cx))
        cy = max(0.001, min(0.999, cy))
        nw = max(0.002, min(1.0, nw))
        nh = max(0.002, min(1.0, nh))
        out.append((cls_id, cx, cy, nw, nh))
    return out


def _best_gt_span(clean: str, gt: str) -> tuple[int, int, float] | None:
    """Find best matching span in gt (exact or fuzzy >= 0.72 similarity)."""
    if not clean:
        return None
    pos = gt.find(clean)
    if pos != -1:
        return (pos, pos + len(clean), 1.0)
    L = len(clean)
    if L < 3 or L > len(gt):
        return None
    best_pos, best_sim = -1, 0.0
    for start in range(0, len(gt) - L + 1):
        sub = gt[start:start + L]
        sim = difflib.SequenceMatcher(None, clean, sub).ratio()
        if sim > best_sim:
            best_sim = sim
            best_pos = start
    if best_sim >= 0.72:
        return (best_pos, best_pos + L, best_sim)
    return None


def align_boxes_to_gt(texts: list[str], scores: list[float], boxes: list, gt_num: str, img_w: int, img_h: int):
    """
    Match OCR word/line boxes to the known 11-char ground-truth container number.
    Always stamps the TRUE ground-truth characters onto verified matched boxes.
    """
    gt = re.sub(r"[^A-Z0-9]", "", gt_num.upper())
    if len(gt) != 11:
        return []

    items = []
    for idx, raw in enumerate(texts):
        sc = float(scores[idx]) if idx < len(scores) else 0.0
        if sc < 0.25 or idx >= len(boxes):
            continue
        clean = re.sub(r"[^A-Z0-9]", "", str(raw or "").upper())
        if not clean:
            continue
        b = boxes[idx]
        if len(b) < 4:
            continue
        items.append((clean, sc, b))

    items.sort(key=lambda it: (len(it[0]), it[1]), reverse=True)

    matched_chars = 0
    yolo_lines: list[tuple[int, float, float, float, float]] = []
    used_spans: list[tuple[int, int]] = []

    for clean, sc, b in items:
        if len(clean) in (10, 11):
            sim = difflib.SequenceMatcher(None, clean, gt[:len(clean)]).ratio()
            if sim >= 0.72:
                return split_box_into_chars(b, gt[:len(clean)], img_w, img_h)

        span = _best_gt_span(clean, gt)
        if span is None:
            continue
        pos, end, sim = span
        if any(not (end <= s or pos >= e) for s, e in used_spans):
            continue
        if (end - pos) == 1 and pos != 10:
            continue
        used_spans.append((pos, end))
        matched_chars += (end - pos)
        yolo_lines.extend(split_box_into_chars(b, gt[pos:end], img_w, img_h))

    if matched_chars >= 7:
        return yolo_lines
    return []


def predict_boxes_easyocr(reader, img: np.ndarray):
    """EasyOCR returning (texts, scores, [x1,y1,x2,y2] boxes) mapped to original crop coords."""
    h, w = img.shape[:2]
    scale = 1.0
    if h < 96:
        scale = 96.0 / float(h)
        work = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        work = img

    results = reader.readtext(work, allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    texts, scores, boxes = [], [], []
    for pts, txt, conf in results:
        xs = [float(p[0]) / scale for p in pts]
        ys = [float(p[1]) / scale for p in pts]
        texts.append(txt)
        scores.append(float(conf))
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return texts, scores, boxes


def draw_preview(img: np.ndarray, yolo_lines: list[tuple[int, float, float, float, float]], out_path: pathlib.Path):
    vis = img.copy()
    h, w = vis.shape[:2]
    for cls_id, cx, cy, nw, nh in yolo_lines:
        x1 = int((cx - nw / 2.0) * w)
        y1 = int((cy - nh / 2.0) * h)
        x2 = int((cx + nw / 2.0) * w)
        y2 = int((cy + nh / 2.0) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(vis, CHARS[cls_id], (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.imwrite(str(out_path), vis)


def main():
    parser = argparse.ArgumentParser(description="Auto-prelabel container_number crops into YOLOv8 36-class labels.")
    parser.add_argument("--dataset-dir", type=str, default=str(BACKEND_DIR / "datasets" / "container_ocr_chars"))
    parser.add_argument("--previews", type=int, default=15, help="Number of visual verification previews to save")
    args = parser.parse_args()

    ds_dir = pathlib.Path(args.dataset_dir)
    manifest_path = ds_dir / "manifest.csv"
    if not manifest_path.is_file():
        print(f"[ERROR] manifest.csv not found at {manifest_path}")
        print(r"Run first: .\.venv\Scripts\python.exe scripts\prepare_ocr_dataset.py")
        sys.exit(1)

    preview_dir = ds_dir / "prelabel_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    import easyocr
    print("[INFO] Initializing EasyOCR on GPU...")
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"[INFO] Auto-prelabeling {len(rows)} crops against ground-truth container numbers...")
    labeled_train = 0
    labeled_val = 0
    skipped = 0
    previews_saved = 0

    for idx, row in enumerate(rows, 1):
        split = row["split"]
        fname = row["filename"]
        gt_num = row["container_number"]
        img_path = ds_dir / "images" / split / fname
        if not img_path.is_file():
            continue

        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        img_h, img_w = img.shape[:2]

        try:
            texts, scores, boxes = predict_boxes_easyocr(reader, img)
            yolo_lines = align_boxes_to_gt(texts, scores, boxes, gt_num, img_w, img_h)
        except Exception:
            yolo_lines = []

        if not yolo_lines:
            skipped += 1
            continue

        lbl_path = ds_dir / "labels" / split / f"{pathlib.Path(fname).stem}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_text = "\n".join(
            f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
            for cls_id, cx, cy, nw, nh in yolo_lines
        )
        lbl_path.write_text(lbl_text + "\n", encoding="utf-8")

        if split == "val":
            labeled_val += 1
        else:
            labeled_train += 1

        if previews_saved < args.previews:
            draw_preview(img, yolo_lines, preview_dir / f"preview_{fname}")
            previews_saved += 1

        if idx % 100 == 0 or idx == len(rows):
            print(f"  [{idx}/{len(rows)}] labeled_train={labeled_train}, labeled_val={labeled_val}, skipped={skipped}")

    print("\n" + "=" * 72)
    print(f"[DONE] Auto-prelabeling complete!")
    print(f"  Labeled train : {labeled_train}")
    print(f"  Labeled val   : {labeled_val}")
    print(f"  Skipped noisy : {skipped}")
    print(f"  Check previews: {preview_dir}")
    print("=" * 72)
    print("\nYou can now run YOLOv8 OCR training:")
    print(r"  .\.venv\Scripts\python.exe scripts\train_yolo_ocr.py --base-model yolov8s.pt --epochs 120 --batch 32 --imgsz 640 --device 0")


if __name__ == "__main__":
    main()
