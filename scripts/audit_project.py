"""
audit_project.py
LANGKAH 0 & Bagian A:
Audit menyeluruh dataset, label, duplikat (pHash), kebocoran sesi train/val/test,
model, serta metrik yang sudah ada.
Mencari:
1. File gambar/label hilang atau kosong.
2. Kotak tidak valid / terlalu kecil / area anomali / rasio ekstrem / potensi tidak pas.
3. Potensi kardus tanpa label (deteksi YOLO conf tinggi pada area tanpa GT).
4. Duplikat dekat (pHash Hamming <= 6) lintas seluruh split.
5. Kebocoran session_group antar train/val/test.
6. Klasifikasi mode kegagalan test set: gelap, padat, kecil, sudut/oklusi.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def compute_phash(img_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)[:hash_size, :hash_size]
    med = np.median(dct.flatten()[1:])
    return (dct > med).flatten()


def load_yolo_boxes(lbl_path: Path):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for i, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            boxes.append({"line": i, "invalid": True, "raw": line})
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        boxes.append(
            {
                "line": i,
                "invalid": False,
                "cls": cls_id,
                "cx": cx,
                "cy": cy,
                "bw": bw,
                "bh": bh,
                "area": bw * bh,
                "aspect": (bw / bh) if bh > 0 else 999.0,
            }
        )
    return boxes


def box_iou(a, b):
    ax1, ay1 = a["cx"] - a["bw"] / 2, a["cy"] - a["bh"] / 2
    ax2, ay2 = a["cx"] + a["bw"] / 2, a["cy"] + a["bh"] / 2
    bx1, by1 = b["cx"] - b["bw"] / 2, b["cy"] - b["bh"] / 2
    bx2, by2 = b["cx"] + b["bw"] / 2, b["cy"] + b["bh"] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    root = Path(".")
    audit_dir = root / "data" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # 1. File existence check
    expected_files = [
        "data/manifest.csv",
        "data/clean/clean_metadata.csv",
        "data/dataset_yolo/dataset.yaml",
        "data/dataset_yolo/split_summary.json",
        "data/mitra_ukuran.csv",
        "runs/baseline_lscd_100/weights/best.pt",
        "runs/baseline_lscd_100/eval_summary.json",
        "runs/baseline_lscd_100/size_eval.json",
    ]
    file_status = {f: (root / f).exists() for f in expected_files}

    # 2. Load manifest & clean metadata for session leakage check
    manifest_rows = list(csv.DictReader((root / "data/manifest.csv").open("r", encoding="utf-8")))
    session_map = {Path(r["file"]).name: r.get("session_group", "unknown") for r in manifest_rows}

    ds_root = root / "data/dataset_yolo"
    splits = ["train", "val", "test"]
    split_counts = {}
    split_sessions = defaultdict(set)
    hashes = []  # (split, name, hash)
    issues = []

    model_path = root / "runs/baseline_lscd_100/weights/best.pt"
    model = YOLO(str(model_path)) if model_path.exists() else None

    for sp in splits:
        img_dir = ds_root / "images" / sp
        lbl_dir = ds_root / "labels" / sp
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if img_dir.exists() else []
        n_inst = 0
        for p in imgs:
            split_sessions[sp].add(session_map.get(p.name, p.stem))
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                issues.append({"split": sp, "file": p.name, "type": "corrupt_image", "detail": "cv2 decode failed"})
                continue
            hashes.append((sp, p.name, compute_phash(img_bgr)))
            lbl_path = lbl_dir / (p.stem + ".txt")
            if not lbl_path.exists():
                issues.append({"split": sp, "file": p.name, "type": "missing_label_file", "detail": str(lbl_path)})
                continue
            boxes = load_yolo_boxes(lbl_path)
            if not boxes:
                issues.append({"split": sp, "file": p.name, "type": "empty_label", "detail": "0 bboxes"})
            n_inst += len(boxes)

            valid_boxes = []
            for b in boxes:
                if b["invalid"]:
                    issues.append({"split": sp, "file": p.name, "type": "invalid_label_line", "detail": b["raw"]})
                    continue
                if b["cls"] != 0:
                    issues.append({"split": sp, "file": p.name, "type": "unexpected_class", "detail": f"cls={b['cls']}"})
                if b["area"] < 0.0015:
                    issues.append({"split": sp, "file": p.name, "type": "tiny_box", "detail": f"line={b['line']} area={b['area']:.5f}"})
                if b["area"] > 0.85:
                    issues.append({"split": sp, "file": p.name, "type": "huge_box", "detail": f"line={b['line']} area={b['area']:.3f}"})
                if b["aspect"] > 8.0 or b["aspect"] < 0.125:
                    issues.append({"split": sp, "file": p.name, "type": "extreme_aspect", "detail": f"line={b['line']} aspect={b['aspect']:.2f}"})
                if (
                    b["cx"] - b["bw"] / 2 < -0.01
                    or b["cy"] - b["bh"] / 2 < -0.01
                    or b["cx"] + b["bw"] / 2 > 1.01
                    or b["cy"] + b["bh"] / 2 > 1.01
                ):
                    issues.append({"split": sp, "file": p.name, "type": "out_of_bounds_box", "detail": f"line={b['line']}"})
                valid_boxes.append(b)

            # Check duplicate/overlapping GT boxes (IoU >= 0.85)
            for i in range(len(valid_boxes)):
                for j in range(i + 1, len(valid_boxes)):
                    ov = box_iou(valid_boxes[i], valid_boxes[j])
                    if ov >= 0.85:
                        issues.append(
                            {
                                "split": sp,
                                "file": p.name,
                                "type": "duplicate_gt_box",
                                "detail": f"lines {valid_boxes[i]['line']}&{valid_boxes[j]['line']} IoU={ov:.2f}",
                            }
                        )

            # Check potential unlabeled carton using model conf >= 0.70 with IoU < 0.30 against all GT
            if model is not None:
                res = model.predict(img_bgr, conf=0.70, verbose=False)[0]
                h, w = img_bgr.shape[:2]
                if res.boxes is not None and len(res.boxes) > 0:
                    for xyxy, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        x1, y1, x2, y2 = xyxy
                        pb = {
                            "cx": ((x1 + x2) / 2.0) / w,
                            "cy": ((y1 + y2) / 2.0) / h,
                            "bw": (x2 - x1) / w,
                            "bh": (y2 - y1) / h,
                        }
                        max_ov = max((box_iou(pb, gb) for gb in valid_boxes), default=0.0)
                        if max_ov < 0.25:
                            issues.append(
                                {
                                    "split": sp,
                                    "file": p.name,
                                    "type": "possible_unlabeled_carton",
                                    "detail": f"pred_conf={conf:.2f} max_gt_iou={max_ov:.2f}",
                                }
                            )

        split_counts[sp] = {"images": len(imgs), "instances": n_inst, "sessions": len(split_sessions[sp])}

    # 3. Cross-split near-duplicate pHash check (Hamming <= 6)
    near_dups = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            dist = int(np.count_nonzero(hashes[i][2] != hashes[j][2]))
            if dist <= 6:
                near_dups.append(
                    {
                        "split_a": hashes[i][0],
                        "file_a": hashes[i][1],
                        "split_b": hashes[j][0],
                        "file_b": hashes[j][1],
                        "hamming": dist,
                    }
                )
                issues.append(
                    {
                        "split": f"{hashes[i][0]}<->{hashes[j][0]}",
                        "file": f"{hashes[i][1]} | {hashes[j][1]}",
                        "type": "near_duplicate_phash",
                        "detail": f"hamming={dist}",
                    }
                )

    # 4. Session leakage check
    leak_tv = sorted(split_sessions["train"] & split_sessions["val"])
    leak_tt = sorted(split_sessions["train"] & split_sessions["test"])
    leak_vt = sorted(split_sessions["val"] & split_sessions["test"])

    # 5. Failure analysis on test set using existing per_image_metrics.csv
    fail_csv = root / "runs/baseline_lscd_100/analysis_test_conf050/per_image_metrics.csv"
    test_failures = []
    if fail_csv.exists():
        for r in csv.DictReader(fail_csv.open("r", encoding="utf-8")):
            p = ds_root / "images/test" / r["file"]
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                continue
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            # Exclude letterbox gray padding (value==114)
            non_pad = gray[gray != 114]
            mean_bright = float(np.mean(non_pad)) if non_pad.size else float(np.mean(gray))
            boxes = load_yolo_boxes(ds_root / "labels/test" / (p.stem + ".txt"))
            min_area = min((b["area"] for b in boxes if not b["invalid"]), default=0.0)
            tags = []
            if mean_bright < 85:
                tags.append("gelap")
            if int(r["gt_count"]) >= 12:
                tags.append("padat")
            if min_area < 0.015:
                tags.append("kecil")
            if int(r["FN"]) > 0:
                tags.append("ada_FN")
            if int(r["FP"]) > 0:
                tags.append("ada_FP")
            test_failures.append(
                {
                    "file": r["file"],
                    "gt": int(r["gt_count"]),
                    "pred": int(r["pred_count"]),
                    "TP": int(r["TP"]),
                    "FP": int(r["FP"]),
                    "FN": int(r["FN"]),
                    "F1": float(r["f1"]),
                    "brightness": round(mean_bright, 1),
                    "min_box_area": round(min_area, 4),
                    "tags": tags,
                }
            )

    # Save CSV of issues for human review
    issues_csv = audit_dir / "label_issues.csv"
    with issues_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "file", "type", "detail"])
        w.writeheader()
        w.writerows(issues)

    # Summarize issue counts by type
    issue_counts = defaultdict(int)
    for it in issues:
        issue_counts[it["type"]] += 1

    # Load existing eval_summary.json & size_eval.json if present
    eval_summary = json.loads((root / "runs/baseline_lscd_100/eval_summary.json").read_text(encoding="utf-8")) if (root / "runs/baseline_lscd_100/eval_summary.json").exists() else None
    size_eval = json.loads((root / "runs/baseline_lscd_100/size_eval.json").read_text(encoding="utf-8")) if (root / "runs/baseline_lscd_100/size_eval.json").exists() else None

    report = {
        "file_status": file_status,
        "split_counts": split_counts,
        "session_leakage": {"train_val": leak_tv, "train_test": leak_tt, "val_test": leak_vt},
        "near_duplicate_phash_le_6": len(near_dups),
        "issue_counts": dict(issue_counts),
        "total_issues_flagged": len(issues),
        "existing_eval_summary": eval_summary,
        "existing_size_eval": size_eval,
        "test_failure_analysis_conf050": sorted(test_failures, key=lambda x: x["F1"]),
    }
    (audit_dir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
