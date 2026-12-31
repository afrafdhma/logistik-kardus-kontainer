"""
exp_03_fast_maximal.py
Suite eksperimen cepat & maksimal (~45-65 menit total di GTX 1650 Ti, 4 GB VRAM):
- Menggunakan hasil `exp1_baseline_n_640_30ep` yang sudah selesai sebagai baseline.
- `fast1_n_640_60ep_s42` : yolov8n, imgsz=640, epochs=60, patience=20, cos_lr=True (~16 mnt)
- `fast2_s_640_50ep_s42` : yolov8s, imgsz=640, epochs=50, patience=20, cos_lr=True (~27 mnt)
- `fast3_best_s123`      : seed kedua untuk konfigurasi terbaik dari val (~16-27 mnt)
- Tuning confidence threshold HANYA pada `val` (maks F1)
- Verifikasi kunci SHA-256 `val` (50) & `test` (50)
- Evaluasi `test` (50 gambar terkunci) SEKALI di akhir + contoh FP/FN!
"""

import importlib.util
import json
from pathlib import Path

from ultralytics import YOLO

_spec = importlib.util.spec_from_file_location("exp02", Path("scripts/exp_02_run_experiments.py"))
exp02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp02)


def main():
    exp02.verify_lock()
    print("SHA-256 val (50) & test (50) LOCK terverifikasi utuh!")

    data_yaml = str(Path("data/dataset_yolo/dataset.yaml").resolve())
    proj = Path("runs/exp_suite")
    proj.mkdir(parents=True, exist_ok=True)

    # Reuse completed exp1 baseline
    results = []
    log_prev = proj / "experiments_log.json"
    if log_prev.exists():
        for r in json.loads(log_prev.read_text(encoding="utf-8")):
            if r.get("name") == "exp1_baseline_n_640_30ep" and r.get("status") == "ok":
                results.append(r)

    def save_log():
        (proj / "fast_experiments_log.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 1. Fast yolov8n 60 epochs with cos_lr (~16 min)
    r_n60 = exp02.train_with_oom_fallback(
        "fast1_n_640_60ep_s42", "yolov8n.pt", data_yaml, 640, 60, 20, True, [8, 4], 42, proj
    )
    results.append(r_n60)
    save_log()

    # 2. Fast yolov8s 50 epochs with cos_lr (~27 min)
    r_s50 = exp02.train_with_oom_fallback(
        "fast2_s_640_50ep_s42", "yolov8s.pt", data_yaml, 640, 50, 20, True, [8, 4], 42, proj
    )
    results.append(r_s50)
    save_log()

    # Pick winner strictly from VAL mAP50-95
    ok_runs = [r for r in results if r.get("status") == "ok"]
    winner = max(ok_runs, key=lambda r: r["val"]["mAP50_95"])
    print(f"\n=== PEMENANG DARI VAL: {winner['name']} ({winner['model']}, mAP50-95={winner['val']['mAP50_95']}) ===")

    # 3. Second seed confirmation for winning config
    ep_confirm = winner.get("epochs_requested", 50)
    r_s123 = exp02.train_with_oom_fallback(
        f"fast3_{winner['model'].replace('.pt','')}_{ep_confirm}ep_s123",
        winner["model"],
        data_yaml,
        640,
        ep_confirm,
        20,
        True,
        [winner["batch_used"] or 8, 4],
        123,
        proj,
    )
    results.append(r_s123)
    save_log()

    final_candidates = [r for r in results if r.get("status") == "ok"]
    best_final = max(final_candidates, key=lambda r: r["val"]["mAP50_95"])
    final_model = YOLO(best_final["best_weights"])

    # 4. Tune confidence threshold STRICTLY on VAL
    best_val_conf, val_conf_grid, _ = exp02.eval_conf_grid(
        final_model,
        Path("data/dataset_yolo/images/val"),
        Path("data/dataset_yolo/labels/val"),
        640,
    )

    # 5. Verify lock & evaluate locked TEST (50 images) ONCE!
    exp02.verify_lock()
    test_metrics = final_model.val(data=data_yaml, split="test", imgsz=640, plots=True)
    _, _, test_cache = exp02.eval_conf_grid(
        final_model,
        Path("data/dataset_yolo/images/test"),
        Path("data/dataset_yolo/labels/test"),
        640,
    )
    fp_fn_saved = exp02.save_fp_fn_examples(test_cache, best_val_conf["conf"], proj / "test_fp_fn_examples", max_n=8)

    final_report = {
        "val_test_lock_intact": True,
        "label_note": "Label asli LSCD (v1_original), TIDAK diverifikasi manual dan TIDAK diubah berdasarkan prediksi model.",
        "dataset_counts": {
            "train": {"images": 526, "instances": 5642},
            "val": {"images": 50, "instances": 543},
            "test": {"images": 50, "instances": 571},
        },
        "all_experiments_val": results,
        "best_config_selected_from_val": {
            "name": best_final["name"],
            "model": best_final["model"],
            "imgsz": 640,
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
        "targets_met_on_test": {
            "recall_ge_0_93": float(test_metrics.box.mr) >= 0.93,
            "mAP50_ge_0_95": float(test_metrics.box.map50) >= 0.95,
            "mAP50_95_ge_0_78": float(test_metrics.box.map) >= 0.78,
        },
        "test_fp_fn_examples": fp_fn_saved,
    }
    out = proj / "fast_final_report.json"
    out.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== LAPORAN AKHIR (FAST MAXIMAL) ===")
    print(json.dumps(final_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
