"""
05_estimate_size.py
Estimasi ukuran fisik kardus (cm) dari bounding box deteksi YOLO.

PRINSIP KETAT:
Bounding box piksel TIDAK boleh langsung ditebak menjadi cm.
Konversi piksel -> cm HANYA dilakukan jika tersedia:
  (a) Penanda ArUco (mis. DICT_4X4_50) dengan ukuran fisik diketahui (--marker-cm), ATAU
  (b) Peta kedalaman (depth map .npy dalam mm/m) + parameter intrinsik kamera (--fx, --fy).

Jika keduanya tidak tersedia pada suatu gambar, gambar tersebut ditandai
'skala_tidak_tersedia' dan tidak ditebak ukurannya.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def cm_per_pixel_from_aruco(img_bgr: np.ndarray, marker_cm: float, dict_name: str = "DICT_4X4_50"):
    """Mengembalikan (cm_per_px, n_markers) menggunakan rata-rata sisi marker ArUco terdeteksi."""
    dict_id = getattr(cv2.aruco, dict_name)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(img_bgr)
    if ids is None or len(corners) == 0:
        return None, 0

    px_sides = []
    for c in corners:
        pts = c[0]
        for i in range(4):
            p1, p2 = pts[i], pts[(i + 1) % 4]
            px_sides.append(float(np.linalg.norm(p2 - p1)))
    mean_px = float(np.mean(px_sides))
    if mean_px <= 1e-3:
        return None, 0
    return marker_cm / mean_px, len(ids)


def bbox_cm_from_depth(bbox_xyxy, depth_map_m: np.ndarray, fx: float, fy: float):
    """Konversi bbox piksel -> (lebar_cm, tinggi_cm) dari depth map (meter) dan fokus kamera."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    h, w = depth_map_m.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    roi = depth_map_m[y1:y2, x1:x2]
    valid = roi[(roi > 0.05) & np.isfinite(roi)]
    if valid.size == 0:
        return None, None
    z_m = float(np.median(valid))
    width_cm = ((x2 - x1) * z_m / fx) * 100.0
    height_cm = ((y2 - y1) * z_m / fy) * 100.0
    return width_cm, height_cm


def main():
    parser = argparse.ArgumentParser(description="Evaluasi ukuran fisik kardus (cm) dengan ArUco / Depth.")
    parser.add_argument("--weights", type=Path, default=Path("runs/baseline_lscd_100/weights/best.pt"))
    parser.add_argument("--mitra-dir", type=Path, default=Path("data/mitra"))
    parser.add_argument("--csv", type=Path, default=Path("data/mitra_ukuran.csv"))
    parser.add_argument("--marker-cm", type=float, default=10.0, help="Sisi fisik penanda ArUco (cm)")
    parser.add_argument("--aruco-dict", type=str, default="DICT_4X4_50")
    parser.add_argument("--depth-dir", type=Path, default=None, help="Opsional: folder depth map .npy (meter)")
    parser.add_argument("--fx", type=float, default=None, help="Opsional: focal length fx (piksel)")
    parser.add_argument("--fy", type=float, default=None, help="Opsional: focal length fy (piksel)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out-json", type=Path, default=Path("runs/baseline_lscd_100/size_eval.json"))
    args = parser.parse_args()

    if not args.csv.exists():
        result = {
            "status": "belum_ada_csv_mitra",
            "pesan": f"File {args.csv} tidak ditemukan. Tidak ada estimasi ukuran yang ditebak.",
            "mae_lebar_cm": None,
            "mae_tinggi_cm": None,
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    with args.csv.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("file") or "").strip()]

    if not rows:
        result = {
            "status": "data_mitra_kosong",
            "pesan": (
                "Belum ada foto lapangan & hasil meteran di data/mitra/ dan data/mitra_ukuran.csv. "
                "MAE ukuran (cm) belum dapat dihitung (dilarang menebak ukuran tanpa ArUco/depth & ground truth)."
            ),
            "jumlah_baris_csv": 0,
            "mae_lebar_cm": None,
            "mae_tinggi_cm": None,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    model = YOLO(str(args.weights))
    err_w, err_h = [], []
    details = []
    skipped_no_scale = 0
    skipped_no_det = 0

    for row in rows:
        img_path = args.mitra_dir / row["file"].strip()
        if not img_path.exists():
            details.append({"file": row["file"], "status": "file_tidak_ditemukan"})
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            details.append({"file": row["file"], "status": "gambar_rusak"})
            continue

        preds = model.predict(img_bgr, conf=args.conf, verbose=False)[0]
        if preds.boxes is None or len(preds.boxes) == 0:
            skipped_no_det += 1
            details.append({"file": row["file"], "status": "tidak_ada_deteksi_kardus"})
            continue

        # Take highest-confidence box for single-box field validation
        best_idx = int(preds.boxes.conf.argmax().item())
        xyxy = preds.boxes.xyxy[best_idx].cpu().numpy()
        bw_px = float(xyxy[2] - xyxy[0])
        bh_px = float(xyxy[3] - xyxy[1])

        pred_w_cm = pred_h_cm = None
        method = None

        # Priority 1: ArUco marker
        cm_per_px, n_markers = cm_per_pixel_from_aruco(
            img_bgr,
            marker_cm=float(row.get("aruco_cm") or args.marker_cm),
            dict_name=args.aruco_dict,
        )
        if cm_per_px is not None:
            pred_w_cm = bw_px * cm_per_px
            pred_h_cm = bh_px * cm_per_px
            method = f"aruco({n_markers})"
        # Priority 2: Depth map + camera intrinsics
        elif args.depth_dir and args.fx and args.fy:
            depth_path = args.depth_dir / (img_path.stem + ".npy")
            if depth_path.exists():
                depth_map = np.load(depth_path)
                pred_w_cm, pred_h_cm = bbox_cm_from_depth(xyxy, depth_map, args.fx, args.fy)
                if pred_w_cm is not None:
                    method = "depth_map"

        if pred_w_cm is None or pred_h_cm is None:
            skipped_no_scale += 1
            details.append({"file": row["file"], "status": "skala_tidak_tersedia_tanpa_aruco_atau_depth"})
            continue

        gt_w = float(row["lebar_cm"])
        gt_h = float(row["tinggi_cm"])
        ew = abs(pred_w_cm - gt_w)
        eh = abs(pred_h_cm - gt_h)
        err_w.append(ew)
        err_h.append(eh)
        details.append(
            {
                "file": row["file"],
                "metode": method,
                "pred_lebar_cm": round(pred_w_cm, 2),
                "gt_lebar_cm": gt_w,
                "pred_tinggi_cm": round(pred_h_cm, 2),
                "gt_tinggi_cm": gt_h,
                "abs_err_lebar_cm": round(ew, 2),
                "abs_err_tinggi_cm": round(eh, 2),
            }
        )

    result = {
        "status": "selesai",
        "jumlah_baris_csv": len(rows),
        "jumlah_dievaluasi": len(err_w),
        "dilewati_tanpa_skala": skipped_no_scale,
        "dilewati_tanpa_deteksi": skipped_no_det,
        "mae_lebar_cm": round(float(np.mean(err_w)), 2) if err_w else None,
        "mae_tinggi_cm": round(float(np.mean(err_h)), 2) if err_h else None,
        "detail": details,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
