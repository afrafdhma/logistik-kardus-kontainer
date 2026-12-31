"""
06_analyze_predictions.py
Menjalankan model YOLO yang sudah dilatih pada gambar uji (unseen) dan
menghasilkan:
1. Gambar overlay perbandingan: hijau = Ground Truth (GT), oranye = Prediksi YOLO.
2. Statistik akurasi per gambar & agregat (TP, FP, FN pada IoU >= 0.50, Precision,
   Recall, F1, serta selisih jumlah kardus GT vs Prediksi).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def load_yolo_gt_xyxy(lbl_path: Path, w: int, h: int) -> np.ndarray:
    boxes = []
    if not lbl_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        boxes.append([x1, y1, x2, y2])
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array(boxes, dtype=np.float32)


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)), dtype=np.float32)
    x1 = np.maximum(gt[:, None, 0], pred[None, :, 0])
    y1 = np.maximum(gt[:, None, 1], pred[None, :, 1])
    x2 = np.minimum(gt[:, None, 2], pred[None, :, 2])
    y2 = np.minimum(gt[:, None, 3], pred[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_gt = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    area_pr = np.maximum(0.0, pred[:, 2] - pred[:, 0]) * np.maximum(0.0, pred[:, 3] - pred[:, 1])
    union = area_gt[:, None] + area_pr[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_predictions(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5):
    """Greedy matching prediksi berurut dari confidence tertinggi."""
    if len(pred) == 0:
        return 0, 0, len(gt)
    if len(gt) == 0:
        return 0, len(pred), 0
    order = np.argsort(-scores)
    pred_sorted = pred[order]
    ious = iou_matrix(gt, pred_sorted)
    matched_gt = set()
    tp = 0
    fp = 0
    for j in range(len(pred_sorted)):
        best_i = -1
        best_iou = iou_thr
        for i in range(len(gt)):
            if i in matched_gt:
                continue
            if ious[i, j] >= best_iou:
                best_iou = ious[i, j]
                best_i = i
        if best_i >= 0:
            matched_gt.add(best_i)
            tp += 1
        else:
            fp += 1
    fn = len(gt) - len(matched_gt)
    return tp, fp, fn


def draw_comparison(img_bgr: np.ndarray, gt: np.ndarray, pred: np.ndarray, scores: np.ndarray, title: str):
    canvas = img_bgr.copy()
    # Ground truth in green
    for x1, y1, x2, y2 in gt.astype(int):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 220, 40), 2)
    # Predictions in orange
    for (x1, y1, x2, y2), sc in zip(pred.astype(int), scores):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255), 2)
        cv2.putText(
            canvas,
            f"{sc:.2f}",
            (x1 + 2, max(14, y1 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
    # Legend bar at top
    bar_h = 28
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_h), (25, 25, 25), -1)
    cv2.putText(
        canvas,
        f"{title}  |  GT(hijau)={len(gt)}  Pred(oranye)={len(pred)}",
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Analisis akurasi prediksi model YOLO pada gambar uji.")
    parser.add_argument("--weights", type=Path, default=Path("runs/baseline_lscd_100/weights/best.pt"))
    parser.add_argument("--img-dir", type=Path, default=Path("data/dataset_yolo/images/test"))
    parser.add_argument("--lbl-dir", type=Path, default=Path("data/dataset_yolo/labels/test"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/baseline_lscd_100/analysis_test"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))

    img_paths = sorted(
        p for p in args.img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    rows = []
    tot_tp = tot_fp = tot_fn = tot_gt = tot_pred = 0
    count_abs_errors = []

    for p in img_paths:
        img_bgr = cv2.imread(str(p))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        gt = load_yolo_gt_xyxy(args.lbl_dir / (p.stem + ".txt"), w, h)
        res = model.predict(img_bgr, conf=args.conf, iou=0.6, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
        else:
            pred = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)

        tp, fp, fn = match_predictions(gt, pred, scores, iou_thr=args.iou)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        cnt_err = abs(len(pred) - len(gt))

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_gt += len(gt)
        tot_pred += len(pred)
        count_abs_errors.append(cnt_err)

        rows.append(
            {
                "file": p.name,
                "gt_count": len(gt),
                "pred_count": len(pred),
                "selisih_jumlah": len(pred) - len(gt),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

        vis = draw_comparison(img_bgr, gt, pred, scores, f"TP={tp} FP={fp} FN={fn}")
        cv2.imwrite(str(args.out_dir / f"cmp_{p.name}"), vis)

    csv_path = args.out_dir / "per_image_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "gt_count", "pred_count", "selisih_jumlah", "TP", "FP", "FN", "precision", "recall", "f1"],
        )
        writer.writeheader()
        writer.writerows(rows)

    g_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    g_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    g_f1 = 2 * g_prec * g_rec / (g_prec + g_rec) if (g_prec + g_rec) > 0 else 0.0

    summary = {
        "weights": str(args.weights),
        "jumlah_gambar": len(rows),
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "total_gt": tot_gt,
        "total_pred": tot_pred,
        "total_TP": tot_tp,
        "total_FP": tot_fp,
        "total_FN": tot_fn,
        "precision": round(g_prec, 4),
        "recall": round(g_rec, 4),
        "f1": round(g_f1, 4),
        "mae_jumlah_kardus_per_foto": round(float(np.mean(count_abs_errors)), 2) if count_abs_errors else 0.0,
        "out_dir": str(args.out_dir),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nDetail per gambar:")
    for r in rows:
        print(
            f"  {r['file']:<36} GT={r['gt_count']:2d} Pred={r['pred_count']:2d} "
            f"TP={r['TP']:2d} FP={r['FP']:2d} FN={r['FN']:2d} "
            f"P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1']:.2f}"
        )


if __name__ == "__main__":
    main()
