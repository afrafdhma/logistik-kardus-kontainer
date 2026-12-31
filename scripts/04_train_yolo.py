"""
04_train_yolo.py
Melatih baseline YOLOv8n untuk deteksi kelas tunggal "carton".
Augmentasi (flip, kecerahan/hsv_v, rotasi kecil, mosaic) diterapkan HANYA pada
split train secara on-the-fly oleh Ultralytics (tidak menambah jumlah data asli).
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Latih baseline YOLOv8n deteksi kardus.")
    parser.add_argument("--data", type=Path, default=Path("data/dataset_yolo/dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", type=str, default="baseline_lscd_100")
    args = parser.parse_args()

    model = YOLO(args.model)
    train_results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        # Augmentations applied ONLY on train split:
        fliplr=0.5,
        hsv_v=0.3,     # brightness variation
        degrees=5.0,   # small rotation
        mosaic=0.8,    # mosaic augmentation
        # Disable excessive warps for box geometry preservation
        perspective=0.0,
        flipud=0.0,
        workers=2,
        seed=42,
    )

    best_pt = args.project / args.name / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt))

    val_metrics = eval_model.val(data=str(args.data.resolve()), split="val", imgsz=args.imgsz, plots=True)
    test_metrics = eval_model.val(data=str(args.data.resolve()), split="test", imgsz=args.imgsz, plots=True)

    summary = {
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "best_weights": str(best_pt),
        "augmentasi_train_only": {
            "fliplr": 0.5,
            "hsv_v": 0.3,
            "degrees": 5.0,
            "mosaic": 0.8,
        },
        "val": {
            "mAP50": round(float(val_metrics.box.map50), 4),
            "mAP50_95": round(float(val_metrics.box.map), 4),
            "precision": round(float(val_metrics.box.mp), 4),
            "recall": round(float(val_metrics.box.mr), 4),
        },
        "test": {
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
        },
    }

    out_json = args.project / args.name / "eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
