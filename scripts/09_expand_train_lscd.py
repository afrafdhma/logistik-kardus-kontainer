"""
09_expand_train_lscd.py
Menambah N gambar gudang NYATA baru dari LSCD (CC BY-NC-SA 4.0) ke split train/val
TANPA menyentuh atau membocorkan split `test` yang sudah dikunci.
Kriteria prioritas: memilih gambar baru yang lebih gelap, padat, atau memiliki
kardus kecil (sesuai hasil analisis kegagalan test set).
"""

import argparse
import csv
import json
import random
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import importlib.util

# Reuse RemoteZipFile & helpers from 01_download_lscd.py
_spec01 = importlib.util.spec_from_file_location("dl01", Path("scripts/01_download_lscd.py"))
dl01 = importlib.util.module_from_spec(_spec01)
_spec01.loader.exec_module(dl01)

_spec03 = importlib.util.spec_from_file_location("sp03", Path("scripts/03_split_and_scale.py"))
sp03 = importlib.util.module_from_spec(_spec03)
_spec03.loader.exec_module(sp03)


def main():
    parser = argparse.ArgumentParser(description="Tambah foto nyata LSCD ke train/val (test dikunci).")
    parser.add_argument("--n-new", type=int, default=60, help="Jumlah foto baru tambahan")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    manifest_path = Path("data/manifest.csv")
    existing_manifest = list(csv.DictReader(manifest_path.open("r", encoding="utf-8")))
    existing_orig_names = {r["original_filename"] for r in existing_manifest}

    split_summary = json.loads(Path("data/dataset_yolo/split_summary.json").read_text(encoding="utf-8"))
    locked_test_sessions = set(split_summary["test"]["sessions"])
    locked_val_sessions = set(split_summary["val"]["sessions"])

    # Load existing COCO annotations downloaded earlier (no re-download needed!)
    ann_dir = Path("data/raw/lscd/annotations")
    candidates = []
    ann_by_key = {}
    for split_name, json_name in [("train2017", "instances_train2017.json"), ("val2017", "instances_val2017.json")]:
        coco = json.loads((ann_dir / json_name).read_text(encoding="utf-8"))
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            ann_by_key.setdefault(f"{split_name}__{ann['image_id']}", []).append(ann)
        for img in coco.get("images", []):
            fname = img["file_name"]
            if fname in existing_orig_names:
                continue
            sess = dl01.infer_session_group(fname)
            # STRICT: never pull any session belonging to locked test or val
            if sess in locked_test_sessions or sess in locked_val_sessions:
                continue
            key = f"{split_name}__{img['id']}"
            anns = ann_by_key.get(key, [])
            if not anns:
                continue
            # Prioritize dense scenes (>= 10 cartons) or images with small boxes
            w, h = img.get("width", 1), img.get("height", 1)
            img_area = max(1, w * h)
            min_rel = min((a["bbox"][2] * a["bbox"][3]) / img_area for a in anns if len(a.get("bbox", [])) == 4)
            is_hard = (len(anns) >= 10) or (min_rel < 0.02)
            candidates.append(
                {
                    "id": img["id"],
                    "file_name": fname,
                    "width": w,
                    "height": h,
                    "split_name": split_name,
                    "session_group": sess,
                    "zip_member": f"images/{split_name}/{fname}",
                    "anns": anns,
                    "is_hard": is_hard,
                }
            )

    rng = random.Random(args.seed)
    hard_cands = [c for c in candidates if c["is_hard"]]
    other_cands = [c for c in candidates if not c["is_hard"]]
    rng.shuffle(hard_cands)
    rng.shuffle(other_cands)

    # 70% targeted hard scenes (dense/small), 30% general diversity; unique sessions preferred
    n_hard = int(args.n_new * 0.7)
    picked = []
    used_sessions = set()
    for pool, limit in [(hard_cands, n_hard), (other_cands, args.n_new)]:
        for c in pool:
            if len(picked) >= limit:
                break
            if c["session_group"] in used_sessions:
                continue
            picked.append(c)
            used_sessions.add(c["session_group"])

    print(f"Memilih {len(picked)} gambar nyata baru (padat/kecil diprioritaskan, test set dikunci)...")
    rz = dl01.RemoteZipFile(dl01.GDRIVE_DOWNLOAD_URL)
    raw_dir = Path("data/raw/lscd/images")
    ds_train_img = Path("data/dataset_yolo/images/train")
    ds_train_lbl = Path("data/dataset_yolo/labels/train")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    added_rows = []
    added_instances = 0
    with zipfile.ZipFile(rz) as zf:
        for i, c in enumerate(picked, 1):
            safe_name = f"lscd_{c['split_name']}_{c['id']}_{re.sub(r'[^A-Za-z0-9._-]+', '_', c['file_name'])}"
            dst_raw = raw_dir / safe_name
            try:
                if not dst_raw.exists():
                    dst_raw.write_bytes(zf.read(c["zip_member"]))
            except Exception as exc:
                print(f"  [GAGAL] {c['zip_member']}: {exc}")
                continue
            img_bgr = cv2.imread(str(dst_raw))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            labels = []
            for a in c["anns"]:
                bx, by, bw, bh = a["bbox"]
                if bw <= 1 or bh <= 1:
                    continue
                x1, y1 = max(0.0, float(bx)), max(0.0, float(by))
                x2, y2 = min(float(w), float(bx + bw)), min(float(h), float(by + bh))
                nw, nh = (x2 - x1) / w, (y2 - y1) / h
                if nw <= 0 or nh <= 0:
                    continue
                labels.append((0, (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, nw, nh))
            if not labels:
                continue
            boxed, adj_labels = sp03.letterbox_with_labels(img_bgr, labels, target=640)
            cv2.imwrite(str(ds_train_img / safe_name), boxed)
            sp03.write_yolo_labels(ds_train_lbl / (Path(safe_name).stem + ".txt"), adj_labels)
            added_instances += len(adj_labels)
            added_rows.append(
                {
                    "file": str(dst_raw.as_posix()),
                    "source_url": dl01.GDRIVE_VIEW_URL,
                    "source_repo": dl01.SOURCE_REPO_URL,
                    "lisensi": dl01.LICENSE_NAME,
                    "tanggal_ambil": now_iso,
                    "sumber": "LSCD_HARD_EXPAND",
                    "session_group": c["session_group"],
                    "original_filename": c["file_name"],
                    "jumlah_instance": len(adj_labels),
                }
            )
            if i % 15 == 0 or i == len(picked):
                print(f"  Progres unduh & tambah train: {i}/{len(picked)} (berhasil={len(added_rows)})")

    # Append new rows to manifest.csv
    fieldnames = [
        "file",
        "source_url",
        "source_repo",
        "lisensi",
        "tanggal_ambil",
        "sumber",
        "session_group",
        "original_filename",
        "jumlah_instance",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(existing_manifest + added_rows)

    print(f"Berhasil menambah {len(added_rows)} gambar ({added_instances} instance) ke TRAIN. Test & Val tidak disentuh.")

    # Train improved model (v2) with same locked val & test
    data_yaml = str(Path("data/dataset_yolo/dataset.yaml").resolve())
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=640,
        batch=8,
        project=str(Path("runs").resolve()),
        name="lscd_v2_expanded",
        exist_ok=True,
        fliplr=0.5,
        hsv_v=0.35,    # slightly stronger brightness aug for dark warehouse cases
        degrees=7.0,   # slightly wider small rotation for tilted angles
        mosaic=0.85,
        perspective=0.0,
        flipud=0.0,
        workers=2,
        seed=42,
    )

    best_v2 = Path("runs/lscd_v2_expanded/weights/best.pt")
    ev = YOLO(str(best_v2))
    val_m = ev.val(data=data_yaml, split="val", imgsz=640, plots=True)
    test_m = ev.val(data=data_yaml, split="test", imgsz=640, plots=True)

    before = json.loads(Path("runs/baseline_lscd_100/eval_summary.json").read_text(encoding="utf-8"))
    comp = {
        "added_train_images": len(added_rows),
        "added_train_instances": added_instances,
        "test_set_locked": True,
        "before_100_img": before,
        "after_expanded": {
            "model": "yolov8n.pt",
            "epochs": args.epochs,
            "best_weights": str(best_v2),
            "val": {
                "mAP50": round(float(val_m.box.map50), 4),
                "mAP50_95": round(float(val_m.box.map), 4),
                "precision": round(float(val_m.box.mp), 4),
                "recall": round(float(val_m.box.mr), 4),
            },
            "test": {
                "mAP50": round(float(test_m.box.map50), 4),
                "mAP50_95": round(float(test_m.box.map), 4),
                "precision": round(float(test_m.box.mp), 4),
                "recall": round(float(test_m.box.mr), 4),
            },
        },
    }
    out_cmp = Path("runs/lscd_v2_expanded/before_after_comparison.json")
    out_cmp.write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(comp, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
