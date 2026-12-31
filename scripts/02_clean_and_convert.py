"""
02_clean_and_convert.py
Membersihkan dataset nyata:
1. Membuang gambar rusak / tidak dapat dibuka.
2. Membuang duplikat menggunakan perceptual hash (DCT pHash 64-bit).
3. Menggabungkan seluruh kelas menjadi satu kelas tunggal: "carton" (id 0).
4. Mengonversi anotasi COCO bbox [x, y, w, h] -> YOLO [cls cx cy w h] ternormalisasi.
5. Menyimpan sampel visual overlay bounding box untuk pemeriksaan manusia.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def compute_phash(img_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Menghitung DCT perceptual hash 64-bit (tanpa ketergantungan paket tambahan)."""
    highfreq_factor = 4
    img_size = hash_size * highfreq_factor
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size]
    # Ignore DC component when computing median
    med = np.median(dct_low.flatten()[1:])
    return (dct_low > med).flatten()


def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.count_nonzero(h1 != h2))


def draw_yolo_boxes(img_bgr: np.ndarray, labels: list) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    for cls_id, cx, cy, bw, bh in labels:
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 80), 2)
        cv2.putText(
            canvas,
            f"carton ({cls_id})",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 80),
            2,
        )
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Cleaning, deduplikasi pHash, dan konversi COCO -> YOLO.")
    parser.add_argument("--coco-json", type=Path, default=Path("data/raw/lscd/annotations/lscd_subset_coco.json"))
    parser.add_argument("--raw-img-dir", type=Path, default=Path("data/raw/lscd/images"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--phash-threshold", type=int, default=4, help="Jarak Hamming maks dianggap duplikat")
    parser.add_argument("--n-samples", type=int, default=12, help="Jumlah gambar sampel inspeksi visual")
    args = parser.parse_args()

    out_imgs = args.out_dir / "images"
    out_lbls = args.out_dir / "labels"
    out_samples = args.out_dir / "label_samples"
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_lbls.mkdir(parents=True, exist_ok=True)
    out_samples.mkdir(parents=True, exist_ok=True)

    coco = json.loads(args.coco_json.read_text(encoding="utf-8"))
    original_categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
    anns_by_img = {}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) == 1:
            continue
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    seen_hashes = []
    kept = []
    dropped_corrupt = []
    dropped_duplicate = []
    dropped_empty_bbox = 0
    total_instances = 0

    for img_meta in coco.get("images", []):
        img_path = args.raw_img_dir / img_meta["file_name"]
        if not img_path.exists():
            dropped_corrupt.append((img_meta["file_name"], "file_missing"))
            continue

        # Verify integrity with PIL + decode with OpenCV
        try:
            with Image.open(img_path) as pim:
                pim.verify()
        except Exception as exc:
            dropped_corrupt.append((img_meta["file_name"], f"pil_verify:{exc}"))
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None or img_bgr.size == 0:
            dropped_corrupt.append((img_meta["file_name"], "cv2_decode_none"))
            continue

        h, w = img_bgr.shape[:2]
        if w < 16 or h < 16:
            dropped_corrupt.append((img_meta["file_name"], f"too_small:{w}x{h}"))
            continue

        ph = compute_phash(img_bgr)
        dup_of = None
        for prev_name, prev_hash in seen_hashes:
            if hamming_distance(ph, prev_hash) <= args.phash_threshold:
                dup_of = prev_name
                break
        if dup_of is not None:
            dropped_duplicate.append((img_meta["file_name"], dup_of))
            continue
        seen_hashes.append((img_meta["file_name"], ph))

        # Convert COCO bbox [x, y, bw, bh] -> YOLO single class 0 ("carton")
        yolo_labels = []
        for ann in anns_by_img.get(img_meta["id"], []):
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                dropped_empty_bbox += 1
                continue
            bx, by, bw, bh = bbox
            if bw <= 1 or bh <= 1:
                dropped_empty_bbox += 1
                continue
            # Clamp to image boundaries
            x1 = max(0.0, float(bx))
            y1 = max(0.0, float(by))
            x2 = min(float(w), float(bx + bw))
            y2 = min(float(h), float(by + bh))
            nw = (x2 - x1) / w
            nh = (y2 - y1) / h
            if nw <= 0 or nh <= 0:
                dropped_empty_bbox += 1
                continue
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            # Merge all classes -> class 0 ("carton")
            yolo_labels.append((0, cx, cy, nw, nh))

        # Save cleaned image + YOLO label
        dst_img = out_imgs / img_meta["file_name"]
        dst_lbl = out_lbls / (Path(img_meta["file_name"]).stem + ".txt")
        cv2.imwrite(str(dst_img), img_bgr)
        with dst_lbl.open("w", encoding="utf-8") as f:
            for cls_id, cx, cy, bw, bh in yolo_labels:
                f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        total_instances += len(yolo_labels)
        kept.append(
            {
                "file_name": img_meta["file_name"],
                "original_file_name": img_meta.get("original_file_name", ""),
                "sumber": "LSCD",
                "session_group": img_meta.get("session_group", "unknown"),
                "width": w,
                "height": h,
                "n_instances": len(yolo_labels),
            }
        )

    # Save metadata CSV of cleaned images
    meta_csv = args.out_dir / "clean_metadata.csv"
    with meta_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file_name", "original_file_name", "sumber", "session_group", "width", "height", "n_instances"],
        )
        writer.writeheader()
        writer.writerows(kept)

    # Save visual inspection samples
    step = max(1, len(kept) // max(1, args.n_samples))
    sample_items = kept[::step][: args.n_samples]
    for item in sample_items:
        img_bgr = cv2.imread(str(out_imgs / item["file_name"]))
        lbl_path = out_lbls / (Path(item["file_name"]).stem + ".txt")
        labels = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                labels.append((int(parts[0]), *map(float, parts[1:])))
        vis = draw_yolo_boxes(img_bgr, labels)
        cv2.imwrite(str(out_samples / f"vis_{item['file_name']}"), vis)

    summary = {
        "kategori_asli": original_categories,
        "kelas_hasil_gabung": {0: "carton"},
        "gambar_input": len(coco.get("images", [])),
        "gambar_lolos": len(kept),
        "gambar_rusak_dibuang": len(dropped_corrupt),
        "gambar_duplikat_dibuang": len(dropped_duplicate),
        "bbox_invalid_dibuang": dropped_empty_bbox,
        "total_instance": total_instances,
        "rata_rata_instance_per_gambar": round(total_instances / len(kept), 2) if kept else 0,
        "sampel_visual": len(sample_items),
        "detail_rusak": dropped_corrupt,
        "detail_duplikat": dropped_duplicate,
    }
    (args.out_dir / "clean_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
