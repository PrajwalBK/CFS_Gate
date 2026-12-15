"""
Export confirmed container_number crops into standard PaddleOCR / PaddleX
Text Recognition (PP-OCR rec) training format with a strict 36-character
Latin alphanumeric dictionary (0-9, A-Z) — zero Chinese characters!

Usage:
    .\.venv\Scripts\python.exe scripts\prepare_ppocr_rec_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import random
import re
import shutil

BACKEND_DIR = pathlib.Path(__file__).resolve().parent.parent
os.chdir(str(BACKEND_DIR))

CHARS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def main():
    parser = argparse.ArgumentParser(description="Build PP-OCR Text Recognition dataset from manifest.csv.")
    parser.add_argument("--src-dir", type=str, default=str(BACKEND_DIR / "datasets" / "container_ocr_chars"))
    parser.add_argument("--out-dir", type=str, default=str(BACKEND_DIR / "datasets" / "ppocr_rec"))
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    src_dir = pathlib.Path(args.src_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_imgs = out_dir / "images"
    out_imgs.mkdir(parents=True, exist_ok=True)

    manifest_path = src_dir / "manifest.csv"
    if not manifest_path.is_file():
        print(f"[ERROR] manifest.csv not found at {manifest_path}")
        print(r"Run first: .\.venv\Scripts\python.exe scripts\prepare_ocr_dataset.py")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    train_lines: list[str] = []
    val_lines: list[str] = []

    for row in rows:
        fname = row["filename"]
        gt_num = re.sub(r"[^A-Z0-9]", "", (row.get("container_number") or "").upper())
        if len(gt_num) != 11:
            continue

        # Locate crop across train / val / unlabeled
        src_img = None
        for cand in (
            src_dir / "images" / "train" / fname,
            src_dir / "images" / "val" / fname,
            src_dir / "unlabeled" / fname,
        ):
            if cand.is_file():
                src_img = cand
                break
        if src_img is None:
            continue

        dst_img = out_imgs / fname
        if not dst_img.is_file():
            shutil.copy2(src_img, dst_img)

        line = f"images/{fname}\t{gt_num}"
        if row.get("split") == "val":
            val_lines.append(line)
        else:
            train_lines.append(line)

    (out_dir / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (out_dir / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    (out_dir / "container_dict.txt").write_text("\n".join(CHARS) + "\n", encoding="utf-8")

    print("=" * 72)
    print(f"[DONE] PP-OCR Recognition dataset exported to: {out_dir}")
    print(f"  train.txt          : {len(train_lines)} samples")
    print(f"  val.txt            : {len(val_lines)} samples")
    print(f"  container_dict.txt : {len(CHARS)} characters (0-9, A-Z only)")
    print("=" * 72)


if __name__ == "__main__":
    main()
