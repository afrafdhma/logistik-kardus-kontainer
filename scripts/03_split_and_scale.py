"""
03_split_and_scale.py
1. Melakukan split train/val/test TERLEBIH DAHULU berdasarkan session_group
   agar foto dari sesi/lokasi gudang yang sama tidak bocor antar split.
2. Menyisihkan foto lapangan di data/mitra/ sebagai uji akhir terpisah (test_mitra).
3. Melakukan letterbox resize ke 640x640 px (menjaga rasio aspek) dan menyesuaikan
   koordinat label YOLO sesuai skala & padding letterbox.
4. Tidak melakukan augmentasi pada tahap penyimpanan data — augmentasi
   (flip, kecerahan, rotasi kecil, mosaic) HANYA dilakukan pada split train
   saat pelatihan YOLO di 04_train_yolo.py.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml


def letterbox_with_labels(img_bgr: np.ndarray, labels: list, target: int = 640, color=(114, 114, 114)):
    """Resize dengan letterbox ke target x target px serta sesuaikan bbox YOLO ternormalisasi."""
    h0, w0 = img_bgr.shape[:2]
    scale = min(target / w0, target / h0)
    new_w = int(round(w0 * scale))
    new_h = int(round(h0 * scale))

    dw = target - new_w
    dh = target - new_h
    pad_left = int(round(dw / 2 - 0.1))
    pad_right = dw - pad_left
    pad_top = int(round(dh / 2 - 0.1))
    pad_bottom = dh - pad_top

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    boxed = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=color
    )

    new_labels = []
    for cls_id, cx, cy, bw, bh in labels:
        # Convert normalized original -> pixel -> letterbox pixel -> normalized target
        x1 = (cx - bw / 2.0) * w0 * scale + pad_left
        y1 = (cy - bh / 2.0) * h0 * scale + pad_top
        x2 = (cx + bw / 2.0) * w0 * scale + pad_left
        y2 = (cy + bh / 2.0) * h0 * scale + pad_top

        x1 = max(0.0, min(float(target), x1))
        y1 = max(0.0, min(float(target), y1))
        x2 = max(0.0, min(float(target), x2))
        y2 = max(0.0, min(float(target), y2))

        nw = (x2 - x1) / target
        nh = (y2 - y1) / target
        if nw <= 0 or nh <= 0:
            continue
        ncx = (x1 + x2) / 2.0 / target
        ncy = (y1 + y2) / 2.0 / target
        new_labels.append((cls_id, ncx, ncy, nw, nh))

    return boxed, new_labels


def split_by_session(rows: list, train_ratio: float, val_ratio: float, seed: int) -> dict:
    """Split daftar gambar berdasarkan session_group (mencegah kebocoran sesi)."""
    rng = random.Random(seed)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["session_group"]].append(r)

    groups = list(by_group.keys())
    rng.shuffle(groups)
    # Sort descending by size so greedy assignment hits target ratios closely
    groups.sort(key=lambda g: len(by_group[g]), reverse=True)

    total = len(rows)
    targets = {
        "train": total * train_ratio,
        "val": total * val_ratio,
        "test": total * max(0.0, 1.0 - train_ratio - val_ratio),
    }
    splits = {"train": [], "val": [], "test": []}

    for g in groups:
        # Pick split with largest remaining deficit
        deficits = {s: targets[s] - len(splits[s]) for s in ("train", "val", "test")}
        chosen = max(deficits, key=deficits.get)
        splits[chosen].extend(by_group[g])

    return splits


def read_yolo_labels(lbl_path: Path) -> list:
    labels = []
    if not lbl_path.exists():
        return labels
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            labels.append((int(parts[0]), *map(float, parts[1:])))
    return labels


def write_yolo_labels(lbl_path: Path, labels: list) -> None:
    with lbl_path.open("w", encoding="utf-8") as f:
        for cls_id, cx, cy, bw, bh in labels:
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def main():
    parser = argparse.ArgumentParser(description="Split per sesi + letterbox resize 640px.")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--mitra-dir", type=Path, default=Path("data/mitra"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/dataset_yolo"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta_csv = args.clean_dir / "clean_metadata.csv"
    with meta_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    # 1. Split BEFORE any resizing or augmentation
    splits = split_by_session(rows, args.train_ratio, args.val_ratio, args.seed)

    # Clear old split outputs if re-running
    for s in ("train", "val", "test"):
        (args.out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
        for old in (args.out_dir / "images" / s).glob("*"):
            old.unlink()
        for old in (args.out_dir / "labels" / s).glob("*"):
            old.unlink()

    stats = {}
    for split_name, items in splits.items():
        n_inst = 0
        sessions = sorted(set(x["session_group"] for x in items))
        for item in items:
            src_img = args.clean_dir / "images" / item["file_name"]
            src_lbl = args.clean_dir / "labels" / (Path(item["file_name"]).stem + ".txt")
            img_bgr = cv2.imread(str(src_img))
            labels = read_yolo_labels(src_lbl)
            boxed, adj_labels = letterbox_with_labels(img_bgr, labels, target=args.imgsz)
            cv2.imwrite(str(args.out_dir / "images" / split_name / item["file_name"]), boxed)
            write_yolo_labels(args.out_dir / "labels" / split_name / (Path(item["file_name"]).stem + ".txt"), adj_labels)
            n_inst += len(adj_labels)
        stats[split_name] = {
            "images": len(items),
            "instances": n_inst,
            "sessions": sessions,
        }

    # Check data/mitra/ for separate final test images (never mixed into train!)
    mitra_imgs = []
    if args.mitra_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            mitra_imgs.extend(sorted(args.mitra_dir.glob(ext)))
    stats["test_mitra_ditemukan"] = len(mitra_imgs)

    if mitra_imgs:
        out_m_img = args.out_dir / "images" / "test_mitra"
        out_m_lbl = args.out_dir / "labels" / "test_mitra"
        out_m_img.mkdir(parents=True, exist_ok=True)
        out_m_lbl.mkdir(parents=True, exist_ok=True)
        for p in mitra_imgs:
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                continue
            lbl_path = p.with_suffix(".txt")
            labels = read_yolo_labels(lbl_path)
            boxed, adj_labels = letterbox_with_labels(img_bgr, labels, target=args.imgsz)
            cv2.imwrite(str(out_m_img / p.name), boxed)
            if lbl_path.exists():
                write_yolo_labels(out_m_lbl / lbl_path.name, adj_labels)

    # Save dataset.yaml using absolute path for Ultralytics reliability
    yaml_cfg = {
        "path": str(args.out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "carton"},
    }
    yaml_path = args.out_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    # Verify zero session overlap across splits
    s_train = set(stats["train"]["sessions"])
    s_val = set(stats["val"]["sessions"])
    s_test = set(stats["test"]["sessions"])
    stats["kebocoran_sesi_antar_split"] = len((s_train & s_val) | (s_train & s_test) | (s_val & s_test))
    stats["imgsz_letterbox"] = args.imgsz

    (args.out_dir / "split_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"dataset.yaml ditulis ke: {yaml_path}")


if __name__ == "__main__":
    main()
