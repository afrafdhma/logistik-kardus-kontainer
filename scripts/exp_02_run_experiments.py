"""
exp_02_run_experiments.py
Suite eksperimen sistematis (satu perubahan per eksperimen):
1. Baseline: yolov8n, imgsz=640, epochs=30
2. Ukuran s: yolov8s, imgsz=640, epochs=200, patience=40, cos_lr=True
3. Ukuran m: yolov8m, imgsz=640, epochs=200, patience=40, cos_lr=True (fallback batch jika OOM)
4. Ukuran l: yolov8l, imgsz=640, epochs=200, patience=40, cos_lr=True (fallback batch jika OOM)
5. Resolusi 960: ukuran terbaik (dari val) pada imgsz=960, epochs=200, patience=40, cos_lr=True
6. 3 seed untuk konfigurasi terbaik (seed=42 sudah ada, tambah seed=123 & seed=2026)
7. Tuning confidence threshold HANYA pada `val`
8. Evaluasi `test` (50 gambar terkunci) SEKALI di akhir + simpan contoh FP/FN!
"""

import csv
import gc
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def verify_lock():
    ds = Path("data/dataset_yolo")
    lock = json.loads(Path("data/audit/val_test_lock_50.json").read_text(encoding="utf-8"))
    for rel, sha in lock["sha256"].items():
        actual = hashlib.sha256((ds / rel).read_bytes()).hexdigest()
        if actual != sha:
            raise RuntimeError(f"VAL/TEST LOCK BROKEN: {rel}")
    return True


def train_with_oom_fallback(name, model_name, data_yaml, imgsz, epochs, patience, cos_lr, batch_candidates, seed, project_dir):
    for bs in batch_candidates:
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"\n>>> [{name}] model={model_name} imgsz={imgsz} epochs={epochs} batch={bs} seed={seed}")
            model = YOLO(model_name)
            model.train(
                data=data_yaml,
                epochs=epochs,
                patience=patience,
                imgsz=imgsz,
                batch=bs,
                cos_lr=cos_lr,
                close_mosaic=10,
                pretrained=True,
                project=str(project_dir.resolve()),
                name=name,
                exist_ok=True,
                # Augmentasi HANYA pada train
                fliplr=0.5,
                hsv_s=0.5,
                hsv_v=0.4,
                degrees=7.0,
                scale=0.5,
                mosaic=0.9,
                perspective=0.0,
                flipud=0.0,
                workers=2,
                seed=seed,
            )
            best_pt = project_dir / name / "weights" / "best.pt"
            ev = YOLO(str(best_pt))
            vm = ev.val(data=data_yaml, split="val", imgsz=imgsz, plots=False)
            return {
                "name": name,
                "model": model_name,
                "imgsz": imgsz,
                "epochs_requested": epochs,
                "batch_used": bs,
                "seed": seed,
                "status": "ok",
                "best_weights": str(best_pt),
                "val": {
                    "precision": round(float(vm.box.mp), 4),
                    "recall": round(float(vm.box.mr), 4),
                    "mAP50": round(float(vm.box.map50), 4),
                    "mAP50_95": round(float(vm.box.map), 4),
                },
            }
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [OOM] batch={bs} gagal karena VRAM penuh, mencoba batch lebih kecil...")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            return {
                "name": name,
                "model": model_name,
                "imgsz": imgsz,
                "batch_used": bs,
                "seed": seed,
                "status": f"error: {e}",
                "val": None,
            }
    return {
        "name": name,
        "model": model_name,
        "imgsz": imgsz,
        "batch_used": None,
        "seed": seed,
        "status": "oom_all_batches",
        "val": None,
    }


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt_xyxy(lbl_path: Path, w: int, h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) == 5:
            _, cx, cy, bw, bh = map(float, parts)
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def eval_conf_grid(model: YOLO, img_dir: Path, lbl_dir: Path, imgsz: int):
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    cache = []
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt = load_gt_xyxy(lbl_dir / (p.stem + ".txt"), w, h)
        res = model.predict(im, imgsz=imgsz, conf=0.15, iou=0.6, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                preds.append((list(map(float, xyxy)), float(cf)))
        cache.append((p.name, im, gt, preds))

    grid = []
    best = {"conf": 0.25, "f1": -1.0}
    for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        tp = fp = fn = 0
        for _, _, gt, preds in cache:
            active = sorted([x for x in preds if x[1] >= thr], key=lambda t: -t[1])
            matched = set()
            for pbox, _ in active:
                bi, biou = -1, 0.50
                for i, gbox in enumerate(gt):
                    if i in matched:
                        continue
                    ov = iou_xyxy(pbox, gbox)
                    if ov >= biou:
                        bi, biou = i, ov
                if bi >= 0:
                    matched.add(bi)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt) - len(matched)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        row = {"conf": thr, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "TP": tp, "FP": fp, "FN": fn}
        grid.append(row)
        if f1 > best["f1"]:
            best = row
    return best, grid, cache


def save_fp_fn_examples(cache, conf_thr: float, out_dir: Path, max_n: int = 8):
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = []
    for fname, im, gt, preds in cache:
        active = sorted([x for x in preds if x[1] >= conf_thr], key=lambda t: -t[1])
        matched = set()
        fp = 0
        for pbox, _ in active:
            bi, biou = -1, 0.50
            for i, gbox in enumerate(gt):
                if i in matched:
                    continue
                ov = iou_xyxy(pbox, gbox)
                if ov >= biou:
                    bi, biou = i, ov
            if bi >= 0:
                matched.add(bi)
            else:
                fp += 1
        fn = len(gt) - len(matched)
        scored.append((fp + fn, fp, fn, fname, im, gt, active))
    scored.sort(key=lambda x: -x[0])
    saved = []
    for errs, fp, fn, fname, im, gt, active in scored[:max_n]:
        canvas = im.copy()
        for x1, y1, x2, y2 in gt:
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (40, 220, 40), 2)
        for (x1, y1, x2, y2), cf in active:
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 140, 255), 2)
            cv2.putText(canvas, f"{cf:.2f}", (int(x1) + 2, max(14, int(y1) + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(canvas, f"{fname} | FP={fp} FN={fn} (GT=hijau Pred=oranye)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
        cv2.imwrite(str(out_dir / f"err_{fname}"), canvas)
        saved.append({"file": fname, "FP": fp, "FN": fn, "total_err": errs})
    return saved


def main():
    verify_lock()
    print("SHA-256 val (50) & test (50) LOCK terverifikasi utuh!")

    data_yaml = str(Path("data/dataset_yolo/dataset.yaml").resolve())
    proj = Path("runs/exp_suite")
    proj.mkdir(parents=True, exist_ok=True)
    log_path = proj / "experiments_log.json"
    results = []

    def save_log():
        log_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Baseline: yolov8n, 30 epochs on new expanded clean data
    results.append(
        train_with_oom_fallback("exp1_baseline_n_640_30ep", "yolov8n.pt", data_yaml, 640, 30, 30, False, [8, 4], 42, proj)
    )
    save_log()

    # 2-4. Compare s, m, l @ imgsz=640, epochs=200, patience=40, cos_lr=True
    for name, mfile, batches in [
        ("exp2_s_640_200ep_s42", "yolov8s.pt", [8, 4, 2]),
        ("exp3_m_640_200ep_s42", "yolov8m.pt", [4, 2]),
        ("exp4_l_640_200ep_s42", "yolov8l.pt", [2, 1]),
    ]:
        results.append(train_with_oom_fallback(name, mfile, data_yaml, 640, 200, 40, True, batches, 42, proj))
        save_log()

    # Pick best size among {s, m, l} strictly from VAL mAP50-95
    sml_ok = [r for r in results[1:4] if r["status"] == "ok"]
    best_sml = max(sml_ok, key=lambda r: r["val"]["mAP50_95"])
    print(f"\n=== Model terbaik {best_sml['model']} (val mAP50-95={best_sml['val']['mAP50_95']}) ===")

    # 5. Test imgsz=960 on best model size
    b960 = [4, 2, 1] if best_sml["model"] == "yolov8s.pt" else [2, 1]
    res_960 = train_with_oom_fallback(
        f"exp5_{best_sml['model'].replace('.pt','')}_960_200ep_s42",
        best_sml["model"],
        data_yaml,
        960,
        200,
        40,
        True,
        b960,
        42,
        proj,
    )
    results.append(res_960)
    save_log()

    # Select winning (model, imgsz) strictly from VAL mAP50-95
    cands = sml_ok + ([res_960] if res_960["status"] == "ok" else [])
    winner = max(cands, key=lambda r: r["val"]["mAP50_95"])
    print(f"\n=== KONFIGURASI TERBAIK (dari VAL): {winner['model']} @ imgsz={winner['imgsz']} (mAP50-95={winner['val']['mAP50_95']}) ===")

    # 6. Run 2 additional seeds (total 3 seeds: 42, 123, 2026)
    seed_runs = [winner]
    for sd in (123, 2026):
        sr = train_with_oom_fallback(
            f"exp6_best_{winner['model'].replace('.pt','')}_{winner['imgsz']}_s{sd}",
            winner["model"],
            data_yaml,
            winner["imgsz"],
            200,
            40,
            True,
            [winner["batch_used"], max(1, winner["batch_used"] // 2)],
            sd,
            proj,
        )
        results.append(sr)
        if sr["status"] == "ok":
            seed_runs.append(sr)
        save_log()

    # Pick single best checkpoint among 3 seeds strictly from VAL mAP50-95
    best_final = max(seed_runs, key=lambda r: r["val"]["mAP50_95"])
    final_model = YOLO(best_final["best_weights"])

    # 7. Tune confidence threshold STRICTLY on VAL
    best_val_conf, val_conf_grid, _ = eval_conf_grid(
        final_model,
        Path("data/dataset_yolo/images/val"),
        Path("data/dataset_yolo/labels/val"),
        best_final["imgsz"],
    )

    # 8. Verify lock again & evaluate locked TEST (50 images) ONCE!
    verify_lock()
    test_metrics = final_model.val(data=data_yaml, split="test", imgsz=best_final["imgsz"], plots=True)
    _, _, test_cache = eval_conf_grid(
        final_model,
        Path("data/dataset_yolo/images/test"),
        Path("data/dataset_yolo/labels/test"),
        best_final["imgsz"],
    )
    fp_fn_saved = save_fp_fn_examples(test_cache, best_val_conf["conf"], proj / "test_fp_fn_examples", max_n=8)

    final_report = {
        "val_test_lock_intact": True,
        "label_note": "Label asli LSCD (v1_original), TIDAK diverifikasi manual dan TIDAK diubah oleh prediksi model.",
        "all_experiments_val": results,
        "best_config_selected_from_val": {
            "name": best_final["name"],
            "model": best_final["model"],
            "imgsz": best_final["imgsz"],
            "seed": best_final["seed"],
            "best_weights": best_final["best_weights"],
            "val_metrics": best_final["val"],
        },
        "val_tuned_conf": best_val_conf,
        "val_conf_grid": val_conf_grid,
        "locked_test_single_final_eval": {
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
        },
        "test_fp_fn_examples": fp_fn_saved,
    }
    (proj / "final_report.json").write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== LAPORAN AKHIR EKSPERIMEN ===")
    print(json.dumps(final_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
