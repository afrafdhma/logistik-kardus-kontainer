"""
step2_verify_and_scan.py
1. Memverifikasi 69 gambar `train` yang belum tercatat di `manifest.csv`:
   - Cek kecocokan SHA-256 file raw lokal (`data/raw/lscd/images/<name>`) terhadap
     isi asli arsip resmi LSCD (`coco_style_oneclass.zip` via HTTP Range).
   - Cek tidak ada duplikat / foto mirip (DCT pHash Hamming <= 8) dengan `val` atau `test`.
   - Cek tidak ada kebocoran `session_group` dengan `val` atau `test`.
   - Jika LOLOS semua -> daftarkan ke `data/manifest.csv`.
   - Jika GAGAL -> pindahkan gambar & label ke `quarantine/`.
2. Memindai SELURUH `train`, `val`, dan `test` dengan model baseline
   (`runs/lscd_v2_expanded/weights/best.pt`) TANPA mengubah satu label pun:
   - Ekspor daftar temuan ke `data/audit/step2_label_findings.csv`.
   - Buat overlay untuk SEMUA gambar `val` (15), SEMUA gambar `test` (15),
     dan gambar `train` yang ditandai.
   - Verifikasi ulang SHA-256 `test_set_lock.json`.
"""

import csv
import hashlib
import importlib.util
import json
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

_spec01 = importlib.util.spec_from_file_location("dl01", Path("scripts/01_download_lscd.py"))
dl01 = importlib.util.module_from_spec(_spec01)
_spec01.loader.exec_module(dl01)


def compute_phash(img_bgr: np.ndarray, hs: int = 8) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (hs * 4, hs * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(r)[:hs, :hs]
    m = np.median(d.flatten()[1:])
    return (d > m).flatten()


def load_yolo_xyxy(lbl_path: Path, w: int, h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for i, ln in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
        parts = ln.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        boxes.append(
            {
                "line": i,
                "cls": cls_id,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "area_rel": bw * bh,
                "aspect": bw / bh if bh > 0 else 999.0,
            }
        )
    return boxes


def iou_xyxy(a, b):
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (
        max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
        + max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
        - inter
    )
    return inter / ua if ua > 0 else 0.0


def draw_overlay(img_bgr: np.ndarray, gt_boxes, pred_boxes, title: str):
    canvas = img_bgr.copy()
    for b in gt_boxes:
        cv2.rectangle(canvas, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), (40, 220, 40), 2)
    for p in pred_boxes:
        cv2.rectangle(canvas, (int(p["x1"]), int(p["y1"])), (int(p["x2"]), int(p["y2"])), (0, 140, 255), 2)
        cv2.putText(
            canvas,
            f"{p['conf']:.2f}",
            (int(p["x1"]) + 2, max(15, int(p["y1"]) + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"{title} | GT(hijau)={len(gt_boxes)} Pred(oranye)={len(pred_boxes)}",
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main():
    ds = Path("data/dataset_yolo")
    raw_dir = Path("data/raw/lscd/images")
    ann_dir = Path("data/raw/lscd/annotations")
    manifest_path = Path("data/manifest.csv")
    quarantine_img = Path("quarantine/images")
    quarantine_lbl = Path("quarantine/labels")
    audit_dir = Path("data/audit")
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Load manifest & find unregistered images in train
    manifest_rows = list(csv.DictReader(manifest_path.open("r", encoding="utf-8")))
    known_names = {Path(r["file"]).name for r in manifest_rows}
    train_imgs = sorted(p for p in (ds / "images/train").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    unknown_imgs = [p for p in train_imgs if p.name not in known_names]

    print(f"=== BAGIAN 1: VERIFIKASI {len(unknown_imgs)} GAMBAR BELUM TERCATAT ===")
    # Check timestamps to confirm they were NOT used in baseline training (lscd_v2_expanded)
    baseline_done_path = Path("runs/lscd_v2_expanded/before_after_comparison.json")
    baseline_mtime = baseline_done_path.stat().st_mtime
    newer_than_baseline = sum(1 for p in unknown_imgs if p.stat().st_mtime > baseline_mtime)
    print(f"Timestamp: {newer_than_baseline}/{len(unknown_imgs)} file lebih baru dari selesainya training baseline ({datetime.fromtimestamp(baseline_mtime).strftime('%Y-%m-%d %H:%M:%S')})")

    # Build val/test pHash & session sets
    vt_hashes = []
    vt_sessions = set()
    split_summary = json.loads((ds / "split_summary.json").read_text(encoding="utf-8"))
    vt_sessions |= set(split_summary["val"]["sessions"]) | set(split_summary["test"]["sessions"])
    for sp in ("val", "test"):
        for p in sorted((ds / "images" / sp).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                im = cv2.imread(str(p))
                if im is not None:
                    vt_hashes.append((f"{sp}/{p.name}", compute_phash(im)))

    # Map safe_name -> (split_name, orig_name, zip_member) from COCO JSONs
    import re
    safe_to_meta = {}
    for split_name, json_name in [("train2017", "instances_train2017.json"), ("val2017", "instances_val2017.json")]:
        coco = json.loads((ann_dir / json_name).read_text(encoding="utf-8"))
        for img in coco.get("images", []):
            orig_name = img["file_name"]
            safe_name = f"lscd_{split_name}_{img['id']}_{re.sub(r'[^A-Za-z0-9._-]+', '_', orig_name)}"
            safe_to_meta[safe_name] = (split_name, orig_name, f"images/{split_name}/{orig_name}")

    # Open remote LSCD zip to verify exact SHA-256 of each raw image
    rz = dl01.RemoteZipFile(dl01.GDRIVE_DOWNLOAD_URL)
    registered_rows = []
    quarantined = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    with zipfile.ZipFile(rz) as zf:
        znames = set(zf.namelist())
        for i, p in enumerate(unknown_imgs, 1):
            reason = None
            meta = safe_to_meta.get(p.name)
            raw_path = raw_dir / p.name
            if meta is None:
                reason = "tidak_ditemukan_di_coco_lscd"
            elif not raw_path.exists():
                reason = "file_raw_lokal_tidak_ada"
            elif meta[2] not in znames:
                reason = "tidak_ada_di_arsip_zip_lscd"
            else:
                split_name, orig_name, zmember = meta
                sess = dl01.infer_session_group(orig_name)
                if sess in vt_sessions:
                    reason = f"kebocoran_sesi_dengan_val_atau_test:{sess}"
                else:
                    im = cv2.imread(str(p))
                    if im is None:
                        reason = "gambar_rusak"
                    else:
                        ph = compute_phash(im)
                        dup_hit = next((nm for nm, hh in vt_hashes if int(np.count_nonzero(ph != hh)) <= 8), None)
                        if dup_hit is not None:
                            reason = f"mirip_dengan_{dup_hit}"
                        else:
                            # Exact SHA-256 verification against official LSCD zip entry
                            local_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
                            archive_sha = hashlib.sha256(zf.read(zmember)).hexdigest()
                            if local_sha != archive_sha:
                                reason = f"sha256_tidak_cocok({local_sha[:8]}!={archive_sha[:8]})"

            if reason is not None:
                quarantine_img.mkdir(parents=True, exist_ok=True)
                quarantine_lbl.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(quarantine_img / p.name))
                lp = ds / "labels/train" / (p.stem + ".txt")
                if lp.exists():
                    shutil.move(str(lp), str(quarantine_lbl / lp.name))
                quarantined.append({"file": p.name, "reason": reason})
            else:
                split_name, orig_name, _ = meta
                sess = dl01.infer_session_group(orig_name)
                lp = ds / "labels/train" / (p.stem + ".txt")
                n_inst = len([ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]) if lp.exists() else 0
                registered_rows.append(
                    {
                        "file": str(raw_path.as_posix()),
                        "source_url": dl01.GDRIVE_VIEW_URL,
                        "source_repo": dl01.SOURCE_REPO_URL,
                        "lisensi": dl01.LICENSE_NAME,
                        "tanggal_ambil": now_iso,
                        "sumber": "LSCD_VERIFIED_RECOVERED",
                        "session_group": sess,
                        "original_filename": orig_name,
                        "jumlah_instance": n_inst,
                    }
                )
            if i % 20 == 0 or i == len(unknown_imgs):
                print(f"  Verifikasi SHA256: {i}/{len(unknown_imgs)} (terdaftar={len(registered_rows)}, karantina={len(quarantined)})")

    # Save updated manifest.csv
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
        w.writerows(manifest_rows + registered_rows)

    (audit_dir / "quarantine_log.json").write_text(json.dumps(quarantined, indent=2, ensure_ascii=False), encoding="utf-8")

    # === BAGIAN 2: PINDAI SEMUA SPLIT TANPA MENGUBAH LABEL ===
    print("\n=== BAGIAN 2: PINDAI LABEL train/val/test (TANPA UBAH LABEL) ===")
    model = YOLO("runs/lscd_v2_expanded/weights/best.pt")
    findings = []
    ov_val = audit_dir / "overlays/val"
    ov_test = audit_dir / "overlays/test"
    ov_train = audit_dir / "overlays/train_flagged"
    for d in (ov_val, ov_test, ov_train):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()

    split_stats = {}
    for sp in ("train", "val", "test"):
        idir = ds / "images" / sp
        ldir = ds / "labels" / sp
        imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        total_inst = 0
        flagged_in_split = 0

        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            gt = load_yolo_xyxy(ldir / (p.stem + ".txt"), w, h)
            total_inst += len(gt)

            res = model.predict(im, conf=0.35, iou=0.6, verbose=False)[0]
            preds = []
            if res.boxes is not None and len(res.boxes) > 0:
                for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                    preds.append(
                        {
                            "x1": float(xyxy[0]),
                            "y1": float(xyxy[1]),
                            "x2": float(xyxy[2]),
                            "y2": float(xyxy[3]),
                            "conf": float(cf),
                        }
                    )

            img_flags = []
            # Check GT anomalies
            for b in gt:
                if b["area_rel"] < 0.0015:
                    img_flags.append(("tiny_gt_box", f"line={b['line']} area={b['area_rel']:.5f}"))
                if b["aspect"] > 8.0 or b["aspect"] < 0.125:
                    img_flags.append(("extreme_aspect_gt", f"line={b['line']} aspect={b['aspect']:.2f}"))
            for i in range(len(gt)):
                for j in range(i + 1, len(gt)):
                    ov = iou_xyxy(gt[i], gt[j])
                    if ov >= 0.85:
                        img_flags.append(("duplicate_gt_box", f"lines {gt[i]['line']}&{gt[j]['line']} IoU={ov:.2f}"))

            # Check model predictions against GT
            for pr in preds:
                max_ov = max((iou_xyxy(pr, gb) for gb in gt), default=0.0)
                if pr["conf"] >= 0.45 and max_ov < 0.30:
                    img_flags.append(("possible_missing_label", f"pred_conf={pr['conf']:.2f} max_gt_iou={max_ov:.2f}"))
                elif pr["conf"] >= 0.50 and 0.30 <= max_ov < 0.70:
                    img_flags.append(("possible_shifted_box", f"pred_conf={pr['conf']:.2f} max_gt_iou={max_ov:.2f}"))

            if img_flags:
                flagged_in_split += 1
                for ftype, detail in img_flags:
                    findings.append({"split": sp, "file": p.name, "type": ftype, "detail": detail})

            # Save overlays: ALL images for val & test; flagged images for train
            if sp == "val":
                cv2.imwrite(str(ov_val / f"ov_{p.name}"), draw_overlay(im, gt, preds, f"VAL {p.name}"))
            elif sp == "test":
                cv2.imwrite(str(ov_test / f"ov_{p.name}"), draw_overlay(im, gt, preds, f"TEST {p.name}"))
            elif img_flags:
                cv2.imwrite(str(ov_train / f"ov_{p.name}"), draw_overlay(im, gt, preds, f"TRAIN {p.name}"))

        split_stats[sp] = {"images": len(imgs), "instances": total_inst, "flagged_images": flagged_in_split}

    findings_csv = audit_dir / "step2_label_findings.csv"
    with findings_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "file", "type", "detail"])
        w.writeheader()
        w.writerows(findings)

    # Verify test_set_lock.json SHA-256 unchanged!
    lock = json.loads((audit_dir / "test_set_lock.json").read_text(encoding="utf-8"))
    lock_ok = True
    for rel, expected_sha in lock["sha256"].items():
        actual_sha = hashlib.sha256((ds / rel).read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            lock_ok = False
            print(f"  [LOCK BROKEN] {rel}")

    by_type = defaultdict(int)
    for it in findings:
        by_type[it["type"]] += 1

    summary = {
        "recovered_registered_to_manifest": len(registered_rows),
        "recovered_quarantined": len(quarantined),
        "newer_than_baseline_count": newer_than_baseline,
        "quarantine_details": quarantined,
        "split_counts_after_verification": split_stats,
        "findings_by_type": dict(by_type),
        "total_findings": len(findings),
        "test_set_lock_intact": lock_ok,
        "overlays": {
            "val_all": len(list(ov_val.glob("*.jpg"))) + len(list(ov_val.glob("*.png"))),
            "test_all": len(list(ov_test.glob("*.jpg"))) + len(list(ov_test.glob("*.png"))),
            "train_flagged": len(list(ov_train.glob("*.jpg"))) + len(list(ov_train.glob("*.png"))),
        },
    }
    (audit_dir / "step2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
