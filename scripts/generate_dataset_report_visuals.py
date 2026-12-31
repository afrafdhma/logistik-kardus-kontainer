"""
generate_dataset_report_visuals.py
Membuat paket visualisasi lengkap dataset & hasil evaluasi model akhir di `runs/final_visuals/`:
1. `01_dataset_overview.png` — Jumlah gambar/instance per split, komposisi sumber,
   serta distribusi jumlah kardus per gambar (train vs val vs test).
2. `02_bbox_and_brightness_stats.png` — Sebaran ukuran bbox (w vs h), rasio aspek (w/h),
   serta distribusi kecerahan gambar (tanpa padding letterbox 114).
3. `03_model_comparison.png` — Grafik perbandingan seluruh eksperimen (`v1` -> `v2` ->
   `exp1` -> `fast1` -> `fast2` -> `fast3`) & hasil akhir pada `test` terkunci.
4. `04_val_conf_curve.png` — Kurva Precision, Recall, dan F1 terhadap confidence threshold
   pada `val` (menandai `conf=0.65` terpilih).
"""

import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ds = Path("data/dataset_yolo")
    out_dir = Path("runs/final_visuals")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather dataset stats from train/val/test
    split_imgs = {}
    split_inst = {}
    inst_per_img = {}
    all_w, all_h, all_ar = [], [], []
    bright_by_split = {}

    for sp in ("train", "val", "test"):
        idir = ds / "images" / sp
        ldir = ds / "labels" / sp
        imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        split_imgs[sp] = len(imgs)
        counts = []
        brights = []
        total_b = 0
        for p in imgs:
            lp = ldir / (p.stem + ".txt")
            n = 0
            if lp.exists():
                for ln in lp.read_text(encoding="utf-8").splitlines():
                    parts = ln.split()
                    if len(parts) == 5:
                        _, cx, cy, bw, bh = map(float, parts)
                        n += 1
                        if sp == "train":
                            all_w.append(bw)
                            all_h.append(bh)
                            if bh > 0:
                                all_ar.append(bw / bh)
            counts.append(n)
            total_b += n
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                non_pad = im[im != 114]
                brights.append(float(np.mean(non_pad)) if non_pad.size else float(np.mean(im)))
        split_inst[sp] = total_b
        inst_per_img[sp] = counts
        bright_by_split[sp] = brights

    # Source breakdown from manifest.csv (only images actually in train/val/test)
    active_names = {
        p.name
        for sp in ("train", "val", "test")
        for p in (ds / "images" / sp).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    manifest_rows = list(csv.DictReader(Path("data/manifest.csv").open("r", encoding="utf-8")))
    src_counts = Counter()
    for r in manifest_rows:
        fn = Path(r["file"]).name
        if fn in active_names:
            src_counts[r.get("sumber", "UNKNOWN")] += 1

    # --- Chart 1: Dataset Overview ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    splits = ["train", "val", "test"]
    colors_sp = ["#2563eb", "#16a34a", "#d97706"]

    # Panel A: images & instances
    ax = axes[0]
    x = np.arange(len(splits))
    vals_img = [split_imgs[s] for s in splits]
    vals_ins = [split_inst[s] for s in splits]
    bars = ax.bar(x, vals_img, color=colors_sp, width=0.55)
    for b, vi, vn in zip(bars, vals_img, vals_ins):
        ax.text(b.get_x() + b.get_width() / 2, vi + 12, f"{vi} gbr\n({vn:,} dus)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylim(0, max(vals_img) * 1.25)
    ax.set_ylabel("Jumlah Gambar")
    ax.set_title("Jumlah Gambar & Instance per Split\n(Total: 626 gbr | 6,756 instance)")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: source breakdown
    ax = axes[1]
    labels_src = [k.replace("LSCD_", "") for k in src_counts.keys()]
    vals_src = list(src_counts.values())
    y = np.arange(len(labels_src))
    bars2 = ax.barh(y, vals_src, color="#0ea5e9")
    for b, v in zip(bars2, vals_src):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_src, fontsize=8.5)
    ax.set_xlim(0, max(vals_src) * 1.2)
    ax.set_xlabel("Jumlah Gambar")
    ax.set_title("Komposisi Batch Unduhan LSCD\n(Lisensi: CC BY-NC-SA 4.0)")
    ax.grid(axis="x", alpha=0.3)

    # Panel C: instances per image histogram
    ax = axes[2]
    bins = np.arange(0, max(max(inst_per_img[s]) for s in splits) + 3, 2)
    for s, c in zip(splits, colors_sp):
        ax.hist(inst_per_img[s], bins=bins, density=True, histtype="step", linewidth=2, color=c, label=f"{s} (mean={np.mean(inst_per_img[s]):.1f})")
    ax.set_xlabel("Jumlah Kardus per Gambar")
    ax.set_ylabel("Kepadatan (Density)")
    ax.set_title("Distribusi Kardus per Gambar\n(Keseimbangan train / val / test)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "01_dataset_overview.png", dpi=150)
    plt.close(fig)

    # --- Chart 2: Bbox & Brightness Stats ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    hb = ax.hexbin(all_w, all_h, gridsize=28, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="Jumlah Kotak")
    ax.set_xlabel("Lebar Bbox (ternormalisasi)")
    ax.set_ylabel("Tinggi Bbox (ternormalisasi)")
    ax.set_title("Sebaran Ukuran Kardus (Train)\n5,642 instance")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ar_clip = np.clip(all_ar, 0, 6)
    ax.hist(ar_clip, bins=30, color="#6366f1", edgecolor="white", alpha=0.85)
    ax.axvline(np.median(all_ar), color="#dc2626", linestyle="--", label=f"Median = {np.median(all_ar):.2f}")
    ax.set_xlabel("Rasio Aspek (lebar / tinggi, clip max 6)")
    ax.set_ylabel("Jumlah Kotak")
    ax.set_title("Distribusi Rasio Aspek Kardus")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    for s, c in zip(splits, colors_sp):
        ax.hist(bright_by_split[s], bins=20, density=True, histtype="step", linewidth=2, color=c, label=f"{s} (mean={np.mean(bright_by_split[s]):.0f})")
    ax.set_xlabel("Kecerahan Rata-Rata (0–255, tanpa padding)")
    ax.set_ylabel("Kepadatan (Density)")
    ax.set_title("Distribusi Kecerahan Foto\n(train / val / test)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "02_bbox_and_brightness_stats.png", dpi=150)
    plt.close(fig)

    # --- Chart 3: Model Comparison ---
    rep = json.loads(Path("runs/exp_suite/fast_final_report.json").read_text(encoding="utf-8"))
    v1 = json.loads(Path("runs/baseline_lscd_100/eval_summary.json").read_text(encoding="utf-8"))
    v2 = json.loads(Path("runs/lscd_v2_expanded/before_after_comparison.json").read_text(encoding="utf-8"))["after_expanded"]

    models = [
        ("v1 (70 tr)\ntest 15", v1["test"]),
        ("v2 (130 tr)\ntest 15", v2["test"]),
        ("exp1 n-30ep\nval 50", rep["all_experiments_val"][0]["val"]),
        ("fast2 s-50ep\nval 50", rep["all_experiments_val"][2]["val"]),
        ("fast3 n-s123\nval 50", rep["all_experiments_val"][3]["val"]),
        ("fast1 n-60ep\nval 50", rep["all_experiments_val"][1]["val"]),
        ("FINAL fast1\ntest 50 ★", rep["locked_test_single_final_eval"]),
    ]

    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    x = np.arange(len(models))
    bw = 0.20
    metrics = [("precision", "Precision", "#0ea5e9"), ("recall", "Recall", "#f59e0b"), ("mAP50", "mAP@50", "#10b981"), ("mAP50_95", "mAP@50-95", "#8b5cf6")]
    for idx, (k, lbl, col) in enumerate(metrics):
        vals = [m[1][k] for m in models]
        bars = ax.bar(x + (idx - 1.5) * bw, vals, width=bw, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.axhline(0.95, color="#10b981", linestyle=":", linewidth=1.1, alpha=0.7, label="Target mAP@50 / P (0.95)")
    ax.axhline(0.93, color="#f59e0b", linestyle=":", linewidth=1.1, alpha=0.7, label="Target Recall (0.93)")
    ax.axhline(0.78, color="#8b5cf6", linestyle=":", linewidth=1.1, alpha=0.7, label="Target mAP@50-95 (0.78)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=9)
    ax.set_ylim(0.65, 1.08)
    ax.set_ylabel("Skor (0–1)")
    ax.set_title("Perbandingan Akurasi Seluruh Model (v1 → v2 → Suite 526 Train → Test 50 Terkunci)")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "03_model_comparison.png", dpi=150)
    plt.close(fig)

    # --- Chart 4: Val confidence threshold curve ---
    grid = rep["val_conf_grid"]
    confs = [g["conf"] for g in grid]
    ps = [g["precision"] for g in grid]
    rs = [g["recall"] for g in grid]
    fs = [g["f1"] for g in grid]
    best_c = rep["val_tuned_conf"]["conf"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(confs, ps, "o-", color="#0ea5e9", linewidth=2, label="Precision")
    ax.plot(confs, rs, "s-", color="#f59e0b", linewidth=2, label="Recall")
    ax.plot(confs, fs, "^-", color="#16a34a", linewidth=2.5, label="F1 Score")
    ax.axvline(best_c, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Terpilih dari val: conf={best_c:.2f} (F1={rep['val_tuned_conf']['f1']:.4f})")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Skor (0–1)")
    ax.set_ylim(0.88, 1.00)
    ax.set_title("Tuning Confidence Threshold pada VAL (50 Gambar, 543 Instance)")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "04_val_conf_curve.png", dpi=150)
    plt.close(fig)

    # Save dataset summary stats JSON
    stats = {
        "split_images": split_imgs,
        "split_instances": split_inst,
        "avg_instances_per_image": {s: round(float(np.mean(inst_per_img[s])), 2) for s in splits},
        "avg_brightness": {s: round(float(np.mean(bright_by_split[s])), 1) for s in splits},
        "median_bbox_aspect_ratio_train": round(float(np.median(all_ar)), 2),
        "sources_active": dict(src_counts),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
