"""
analyze_shifted_boxes.py
1. Membuat snapshot cadangan label asli sebagai versi `v1_original` di `data/versions/v1_original/`.
2. Menganalisis pola sistematis dari temuan `possible_shifted_box` pada `step2_label_findings.csv`:
   - Rasio luas Prediksi / GT (< 0.85 = pred lebih kecil/hanya bagian terlihat; > 1.15 = pred lebih besar/gabung)
   - Rasio lebar & tinggi Pred / GT
   - Posisi kotak (dekat tepi gambar / terpotong frame?)
   - Pergeseran pusat (dx, dy)
   - Indikasi perbedaan aturan anotasi kardus tertutup (oklusi / overlap dengan GT lain)
"""

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def load_gt(lbl_path: Path, w: int, h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for i, ln in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
        parts = ln.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        boxes.append(
            {
                "line": i,
                "x1": (cx - bw / 2) * w,
                "y1": (cy - bh / 2) * h,
                "x2": (cx + bw / 2) * w,
                "y2": (cy + bh / 2) * h,
                "w": bw * w,
                "h": bh * h,
                "area": bw * bh * w * h,
                "cx": cx * w,
                "cy": cy * h,
            }
        )
    return boxes


def iou_xyxy(a, b):
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = a["area"] + b["area"] - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ds = Path("data/dataset_yolo")
    v1_dir = Path("data/versions/v1_original")
    if not v1_dir.exists():
        shutil.copytree(ds / "labels", v1_dir / "labels")
        hashes = {}
        for p in sorted((v1_dir / "labels").rglob("*.txt")):
            hashes[str(p.relative_to(v1_dir)).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
        (v1_dir / "sha256_manifest.json").write_text(
            json.dumps({"version": "v1_original", "total_label_files": len(hashes), "sha256": hashes}, indent=2),
            encoding="utf-8",
        )
        print(f"Snapshot v1_original dibuat: {len(hashes)} file label -> {v1_dir}")
    else:
        print(f"Snapshot v1_original sudah ada: {v1_dir}")

    # Analyze all possible_shifted_box cases directly with the baseline model
    findings = [
        r
        for r in csv.DictReader(Path("data/audit/step2_label_findings.csv").open("r", encoding="utf-8"))
        if r["type"] == "possible_shifted_box"
    ]
    by_img = {}
    for r in findings:
        by_img.setdefault((r["split"], r["file"]), []).append(r)

    model = YOLO("runs/lscd_v2_expanded/weights/best.pt")
    records = []
    patterns = Counter()

    for (sp, fname), _ in sorted(by_img.items()):
        p = ds / "images" / sp / fname
        lp = ds / "labels" / sp / (p.stem + ".txt")
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = load_gt(lp, w, h)
        res = model.predict(im, conf=0.50, iou=0.6, verbose=False)[0]
        if res.boxes is None:
            continue
        for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(float, xyxy)
            pr = {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w": x2 - x1,
                "h": y2 - y1,
                "area": max(1.0, (x2 - x1) * (y2 - y1)),
                "cx": (x1 + x2) / 2,
                "cy": (y1 + y2) / 2,
                "conf": float(cf),
            }
            if not gt:
                continue
            best_g = max(gt, key=lambda gb: iou_xyxy(pr, gb))
            ov = iou_xyxy(pr, best_g)
            if not (0.30 <= ov < 0.70):
                continue

            area_ratio = pr["area"] / max(1.0, best_g["area"])
            w_ratio = pr["w"] / max(1.0, best_g["w"])
            h_ratio = pr["h"] / max(1.0, best_g["h"])
            # Check if GT overlaps any OTHER GT box (proxy for occlusion)
            occluded = any(iou_xyxy(best_g, other) > 0.05 for other in gt if other["line"] != best_g["line"])
            # Check if GT touches image edge (proxy for frame-cut box)
            touches_edge = (
                best_g["x1"] <= 6 or best_g["y1"] <= 6 or best_g["x2"] >= w - 6 or best_g["y2"] >= h - 6
            )
            # Check vertical vs horizontal mismatch
            if area_ratio < 0.80:
                size_cat = "pred_lebih_kecil_dari_GT"
            elif area_ratio > 1.25:
                size_cat = "pred_lebih_besar_dari_GT"
            else:
                size_cat = "ukuran_mirip_tapi_bergeser"

            patterns[size_cat] += 1
            if occluded:
                patterns["GT_tumpang_tindih_kardus_lain_oklusi"] += 1
            if touches_edge:
                patterns["GT_menyentuh_tepi_gambar"] += 1
            if abs(w_ratio - 1.0) > abs(h_ratio - 1.0):
                patterns["selisih_dominan_lebar_horizontal"] += 1
            else:
                patterns["selisih_dominan_tinggi_vertikal"] += 1

            records.append(
                {
                    "split": sp,
                    "file": fname,
                    "iou": round(ov, 3),
                    "conf": round(pr["conf"], 3),
                    "area_ratio_pred_gt": round(area_ratio, 3),
                    "w_ratio": round(w_ratio, 3),
                    "h_ratio": round(h_ratio, 3),
                    "occluded_proxy": occluded,
                    "touches_edge": touches_edge,
                    "size_cat": size_cat,
                }
            )

    summary = {
        "total_analyzed": len(records),
        "patterns": dict(patterns),
        "median_area_ratio_pred_gt": round(float(np.median([r["area_ratio_pred_gt"] for r in records])), 3) if records else None,
        "median_w_ratio": round(float(np.median([r["w_ratio"] for r in records])), 3) if records else None,
        "median_h_ratio": round(float(np.median([r["h_ratio"] for r in records])), 3) if records else None,
        "median_iou": round(float(np.median([r["iou"] for r in records])), 3) if records else None,
        "pct_occluded_proxy": round(100.0 * sum(r["occluded_proxy"] for r in records) / len(records), 1) if records else 0.0,
        "pct_touches_edge": round(100.0 * sum(r["touches_edge"] for r in records) / len(records), 1) if records else 0.0,
        "sample_extreme_small_pred": sorted(records, key=lambda r: r["area_ratio_pred_gt"])[:5],
        "sample_extreme_large_pred": sorted(records, key=lambda r: -r["area_ratio_pred_gt"])[:5],
    }
    out = Path("data/audit/shifted_box_analysis.json")
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
