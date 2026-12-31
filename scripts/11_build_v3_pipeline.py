"""
11_build_v3_pipeline.py
Pipeline peningkatan menyeluruh (v3) menggunakan data gudang NYATA LSCD (CC BY-NC-SA 4.0):
1. Mengunduh gambar gudang nyata tambahan dari arsip resmi LSCD menggunakan
   parallel HTTP Range requests (tanpa mengunduh seluruh 15.62 GB).
   - Menjaga split `val` (15 gbr) dan `test` (15 gbr) 100% TERKUNCI (0 kebocoran sesi).
   - Memprioritaskan gambar sulit: padat (>=10 kardus), kardus kecil, dan sudut beragam.
2. Cleaning ketat pada data `train` baru & lama (BUKAN pada `test` yang terkunci):
   - Verifikasi integritas gambar (PIL verify + cv2 decode).
   - Deduplikasi DCT perceptual hash (Hamming <= 4).
   - Filter bbox invalid/rusak/ekstrem (area < 0.0008, aspect > 9.0 atau < 0.11,
     serta duplikat GT IoU >= 0.85).
   - Semua data yang dibuang dicatat transparan di `data/audit/v3_cleaning_log.json`.
3. Melatih model yang jauh lebih kuat: `yolov8s.pt` (11.2M params vs 3.0M pada v8n)
   dengan `cos_lr=True`, `epochs=60`, `patience=15`, `close_mosaic=10`,
   dan augmentasi HANYA pada `train`.
4. Melakukan tuning threshold `conf` HANYA pada split `val`, lalu mengevaluasi
   SATU KALI pada `test` set terkunci dan menyimpan perbandingan v1 vs v2 vs v3.
"""

import argparse
import csv
import importlib.util
import json
import random
import re
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image
from ultralytics import YOLO

_spec01 = importlib.util.spec_from_file_location("dl01", Path("scripts/01_download_lscd.py"))
dl01 = importlib.util.module_from_spec(_spec01)
_spec01.loader.exec_module(dl01)

_spec02 = importlib.util.spec_from_file_location("cl02", Path("scripts/02_clean_and_convert.py"))
cl02 = importlib.util.module_from_spec(_spec02)
_spec02.loader.exec_module(cl02)

_spec03 = importlib.util.spec_from_file_location("sp03", Path("scripts/03_split_and_scale.py"))
sp03 = importlib.util.module_from_spec(_spec03)
_spec03.loader.exec_module(sp03)


def fetch_zip_member(url: str, zinfo: zipfile.ZipInfo) -> bytes:
    """Mengambil 1 entry ZIP langsung via HTTP Range menggunakan header_offset."""
    # Local file header is 30 bytes + filename + extra (extra len may differ from central dir)
    start = zinfo.header_offset
    end = start + 30 + len(zinfo.filename.encode("utf-8")) + 128 + zinfo.compress_size
    r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
    r.raise_for_status()
    buf = r.content
    sig, _, _, flag, method, _, _, _, _, fname_len, extra_len = struct.unpack_from("<4sHHHHHIIIHH", buf, 0)
    if sig != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header signature for {zinfo.filename}")
    data_start = 30 + fname_len + extra_len
    comp_data = buf[data_start : data_start + zinfo.compress_size]
    if method == zipfile.ZIP_STORED:
        return comp_data
    elif method == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp_data, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported zip compression method {method} for {zinfo.filename}")


def box_iou_xywh(a, b):
    ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2
    ax2, ay2 = a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2
    bx2, by2 = b[1] + b[3] / 2, b[2] + b[4] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def clean_yolo_boxes(raw_labels):
    """Memfilter bbox invalid, ekstrem, dan duplikat GT IoU >= 0.85."""
    kept = []
    dropped = {"tiny": 0, "extreme_aspect": 0, "dup_gt": 0}
    for cls_id, cx, cy, bw, bh in raw_labels:
        area = bw * bh
        aspect = bw / bh if bh > 0 else 999.0
        if area < 0.0008:
            dropped["tiny"] += 1
            continue
        if aspect > 9.0 or aspect < 0.11:
            dropped["extreme_aspect"] += 1
            continue
        cand = (cls_id, cx, cy, bw, bh)
        if any(box_iou_xywh(cand, prev) >= 0.85 for prev in kept):
            dropped["dup_gt"] += 1
            continue
        kept.append(cand)
    return kept, dropped


def tune_conf_on_val(model: YOLO, val_img_dir: Path, val_lbl_dir: Path):
    """Mencari threshold conf terbaik (maks F1) HANYA pada split val."""
    imgs = sorted(p for p in val_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    preds_cache = []
    for p in imgs:
        img_bgr = cv2.imread(str(p))
        h, w = img_bgr.shape[:2]
        gt = []
        lp = val_lbl_dir / (p.stem + ".txt")
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    gt.append([0, cx, cy, bw, bh])
        res = model.predict(img_bgr, conf=0.15, iou=0.6, verbose=False)[0]
        pr = []
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = xyxy
                pr.append(([0, ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h, (x2 - x1) / w, (y2 - y1) / h], float(cf)))
        preds_cache.append((gt, pr))

    best = {"conf": 0.25, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    grid = []
    for conf_thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        tp = fp = fn = 0
        for gt, pr in preds_cache:
            active = sorted([x for x in pr if x[1] >= conf_thr], key=lambda t: -t[1])
            matched = set()
            for pbox, _ in active:
                best_i = -1
                best_iou = 0.50
                for i, gbox in enumerate(gt):
                    if i in matched:
                        continue
                    ov = box_iou_xywh(pbox, gbox)
                    if ov >= best_iou:
                        best_iou = ov
                        best_i = i
                if best_i >= 0:
                    matched.add(best_i)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt) - len(matched)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        row = {"conf": conf_thr, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "TP": tp, "FP": fp, "FN": fn}
        grid.append(row)
        if f1 > best["f1"]:
            best = row
    return best, grid


def main():
    parser = argparse.ArgumentParser(description="Build & train YOLOv8s v3 on cleaned real LSCD.")
    parser.add_argument("--target-train", type=int, default=450, help="Target total gambar train")
    parser.add_argument("--workers", type=int, default=6, help="Thread paralel HTTP Range download")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--model", type=str, default="yolov8s.pt")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest_path = Path("data/manifest.csv")
    existing_manifest = list(csv.DictReader(manifest_path.open("r", encoding="utf-8")))
    existing_orig_names = {r["original_filename"] for r in existing_manifest}

    split_summary = json.loads(Path("data/dataset_yolo/split_summary.json").read_text(encoding="utf-8"))
    locked_test_sessions = set(split_summary["test"]["sessions"])
    locked_val_sessions = set(split_summary["val"]["sessions"])

    ds_train_img = Path("data/dataset_yolo/images/train")
    ds_train_lbl = Path("data/dataset_yolo/labels/train")
    raw_dir = Path("data/raw/lscd/images")
    cur_train_imgs = sorted(p for p in ds_train_img.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n_need = max(0, args.target_train - len(cur_train_imgs))
    print(f"Train saat ini: {len(cur_train_imgs)} | Target: {args.target_train} | Tambahan baru: {n_need}")

    # Build pHash index from all existing images (train + val + test) to block ANY duplicate
    seen_hashes = []
    for sp in ("train", "val", "test"):
        sp_dir = Path("data/dataset_yolo/images") / sp
        for p in sorted(sp_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                im = cv2.imread(str(p))
                if im is not None:
                    seen_hashes.append((f"{sp}/{p.name}", cl02.compute_phash(im)))

    cleaning_log = {
        "existing_train_boxes_dropped": {"tiny": 0, "extreme_aspect": 0, "dup_gt": 0},
        "new_images_attempted": 0,
        "new_images_kept": 0,
        "new_images_dropped_corrupt": 0,
        "new_images_dropped_phash_dup": 0,
        "new_images_dropped_empty_after_clean": 0,
        "new_boxes_dropped": {"tiny": 0, "extreme_aspect": 0, "dup_gt": 0},
    }

    # Step 1: Strictly clean existing TRAIN labels (leave val & test UNTOUCHED)
    for p in cur_train_imgs:
        lp = ds_train_lbl / (p.stem + ".txt")
        if not lp.exists():
            continue
        raw_lbls = []
        for ln in lp.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) == 5:
                raw_lbls.append((int(parts[0]), *map(float, parts[1:])))
        cleaned, dropped = clean_yolo_boxes(raw_lbls)
        for k, v in dropped.items():
            cleaning_log["existing_train_boxes_dropped"][k] += v
        if len(cleaned) != len(raw_lbls):
            sp03.write_yolo_labels(lp, cleaned)
    print(f"Cleaning label train lama selesai: {cleaning_log['existing_train_boxes_dropped']}")

    # Step 2: Download & clean new real LSCD warehouse images (strictly excluding locked val/test sessions)
    added_rows = []
    if n_need > 0:
        ann_dir = Path("data/raw/lscd/annotations")
        ann_by_key = {}
        candidates = []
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
                if sess in locked_test_sessions or sess in locked_val_sessions:
                    continue
                anns = ann_by_key.get(f"{split_name}__{img['id']}", [])
                if not anns:
                    continue
                w, h = img.get("width", 1), img.get("height", 1)
                img_area = max(1, w * h)
                min_rel = min((a["bbox"][2] * a["bbox"][3]) / img_area for a in anns if len(a.get("bbox", [])) == 4)
                is_hard = (len(anns) >= 8) or (min_rel < 0.025)
                candidates.append(
                    {
                        "id": img["id"],
                        "file_name": fname,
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

        # Oversample slightly (+10%) to hit target even after strict dedup/cleaning drops
        n_pick = int(n_need * 1.08)
        n_hard = int(n_pick * 0.65)
        picked = []
        used_sessions = set()
        for pool, limit in [(hard_cands, n_hard), (other_cands, n_pick)]:
            for c in pool:
                if len(picked) >= limit:
                    break
                if c["session_group"] in used_sessions:
                    continue
                picked.append(c)
                used_sessions.add(c["session_group"])

        print(f"Membuka central directory arsip LSCD untuk {len(picked)} gambar ({args.workers} thread ZIP64-safe)...")
        import threading
        tls = threading.local()

        def get_thread_zf():
            if not hasattr(tls, "zf"):
                rz_local = dl01.RemoteZipFile(dl01.GDRIVE_DOWNLOAD_URL)
                tls.zf = zipfile.ZipFile(rz_local)
            return tls.zf

        tasks = picked
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        def worker(c):
            safe_name = f"lscd_{c['split_name']}_{c['id']}_{re.sub(r'[^A-Za-z0-9._-]+', '_', c['file_name'])}"
            dst_raw = raw_dir / safe_name
            if not dst_raw.exists():
                zf_local = get_thread_zf()
                dst_raw.write_bytes(zf_local.read(c["zip_member"]))
            return c, safe_name, dst_raw

        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(worker, t) for t in tasks]
            for fut in as_completed(futures):
                completed += 1
                cleaning_log["new_images_attempted"] += 1
                try:
                    c, safe_name, dst_raw = fut.result()
                except Exception as exc:
                    cleaning_log["new_images_dropped_corrupt"] += 1
                    print(f"  [GAGAL] {exc}")
                    continue

                if len(added_rows) >= n_need:
                    continue

                # PIL verify + OpenCV decode
                try:
                    with Image.open(dst_raw) as pim:
                        pim.verify()
                except Exception:
                    cleaning_log["new_images_dropped_corrupt"] += 1
                    continue

                img_bgr = cv2.imread(str(dst_raw))
                if img_bgr is None or img_bgr.size == 0:
                    cleaning_log["new_images_dropped_corrupt"] += 1
                    continue

                # pHash dedup across ALL existing train/val/test
                ph = cl02.compute_phash(img_bgr)
                if any(cl02.hamming_distance(ph, prev_h) <= 4 for _, prev_h in seen_hashes):
                    cleaning_log["new_images_dropped_phash_dup"] += 1
                    continue

                h, w = img_bgr.shape[:2]
                raw_lbls = []
                for a in c["anns"]:
                    bx, by, bw, bh = a["bbox"]
                    if bw <= 1 or bh <= 1:
                        continue
                    x1, y1 = max(0.0, float(bx)), max(0.0, float(by))
                    x2, y2 = min(float(w), float(bx + bw)), min(float(h), float(by + bh))
                    nw, nh = (x2 - x1) / w, (y2 - y1) / h
                    if nw <= 0 or nh <= 0:
                        continue
                    raw_lbls.append((0, (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, nw, nh))

                cleaned, dropped = clean_yolo_boxes(raw_lbls)
                for k, v in dropped.items():
                    cleaning_log["new_boxes_dropped"][k] += v
                if not cleaned:
                    cleaning_log["new_images_dropped_empty_after_clean"] += 1
                    continue

                boxed, adj_labels = sp03.letterbox_with_labels(img_bgr, cleaned, target=640)
                if not adj_labels:
                    cleaning_log["new_images_dropped_empty_after_clean"] += 1
                    continue

                seen_hashes.append((f"train/{safe_name}", ph))
                cv2.imwrite(str(ds_train_img / safe_name), boxed)
                sp03.write_yolo_labels(ds_train_lbl / (Path(safe_name).stem + ".txt"), adj_labels)
                cleaning_log["new_images_kept"] += 1
                added_rows.append(
                    {
                        "file": str(dst_raw.as_posix()),
                        "source_url": dl01.GDRIVE_VIEW_URL,
                        "source_repo": dl01.SOURCE_REPO_URL,
                        "lisensi": dl01.LICENSE_NAME,
                        "tanggal_ambil": now_iso,
                        "sumber": "LSCD_V3_CLEAN",
                        "session_group": c["session_group"],
                        "original_filename": c["file_name"],
                        "jumlah_instance": len(adj_labels),
                    }
                )
                if len(added_rows) % 40 == 0 or len(added_rows) == n_need:
                    print(f"  Progres unduh & clean: {len(added_rows)}/{n_need} lolos (checked={completed}/{len(tasks)})")

        # Update manifest.csv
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
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_manifest + added_rows)

    audit_log_path = Path("data/audit/v3_cleaning_log.json")
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    audit_log_path.write_text(json.dumps(cleaning_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Cleaning log:", json.dumps(cleaning_log, indent=2, ensure_ascii=False))

    # Step 3: Train upgraded YOLOv8s v3 (cos_lr, patience, train-only aug)
    data_yaml = str(Path("data/dataset_yolo/dataset.yaml").resolve())
    final_train_count = len([p for p in ds_train_img.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    print(f"\nMemulai training {args.model} v3 pada {final_train_count} gambar train ({args.epochs} epoch, cos_lr=True)...")
    model = YOLO(args.model)
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        patience=15,
        imgsz=640,
        batch=args.batch,
        cos_lr=True,
        close_mosaic=10,
        project=str(Path("runs").resolve()),
        name="lscd_v3_yolov8s",
        exist_ok=True,
        fliplr=0.5,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=7.0,
        scale=0.5,
        mosaic=0.9,
        perspective=0.0,
        flipud=0.0,
        workers=2,
        seed=42,
    )

    best_v3 = Path("runs/lscd_v3_yolov8s/weights/best.pt")
    ev = YOLO(str(best_v3))
    val_m = ev.val(data=data_yaml, split="val", imgsz=640, plots=True)
    test_m = ev.val(data=data_yaml, split="test", imgsz=640, plots=True)

    # Step 4: Tune conf threshold on VAL ONLY
    best_conf, conf_grid = tune_conf_on_val(
        ev,
        Path("data/dataset_yolo/images/val"),
        Path("data/dataset_yolo/labels/val"),
    )

    v1 = json.loads(Path("runs/baseline_lscd_100/eval_summary.json").read_text(encoding="utf-8"))
    v2 = json.loads(Path("runs/lscd_v2_expanded/before_after_comparison.json").read_text(encoding="utf-8"))["after_expanded"]

    report = {
        "final_train_images": final_train_count,
        "cleaning_log": cleaning_log,
        "test_set_locked": True,
        "val_tuned_conf": best_conf,
        "val_conf_grid": conf_grid,
        "comparison_locked_test": {
            "v1_yolov8n_70tr_20ep": v1["test"],
            "v2_yolov8n_130tr_30ep": v2["test"],
            "v3_yolov8s_clean": {
                "mAP50": round(float(test_m.box.map50), 4),
                "mAP50_95": round(float(test_m.box.map), 4),
                "precision": round(float(test_m.box.mp), 4),
                "recall": round(float(test_m.box.mr), 4),
            },
        },
        "comparison_val": {
            "v1_yolov8n_70tr_20ep": v1["val"],
            "v2_yolov8n_130tr_30ep": v2["val"],
            "v3_yolov8s_clean": {
                "mAP50": round(float(val_m.box.map50), 4),
                "mAP50_95": round(float(val_m.box.map), 4),
                "precision": round(float(val_m.box.mp), 4),
                "recall": round(float(val_m.box.mr), 4),
            },
        },
        "best_weights": str(best_v3),
    }
    out_json = Path("runs/lscd_v3_yolov8s/v3_comparison.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PERBANDINGAN v1 vs v2 vs v3 ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
