"""
build_test_model_folder.py
Mengumpulkan seluruh hasil pengujian model deteksi & uji kontainer 3D ke dalam
satu folder rapi: `test_model_model/` lengkap dengan halaman portal `index.html`.
"""

import importlib.util
import json
import shutil
from pathlib import Path

_spec_th = importlib.util.spec_from_file_location("th10", Path("scripts/10_solve_thpack1.py"))
th10 = importlib.util.module_from_spec(_spec_th)
_spec_th.loader.exec_module(th10)

_spec_pi = importlib.util.spec_from_file_location("pi", Path("scripts/pack_csv_interactive.py"))
pi = importlib.util.module_from_spec(_spec_pi)
_spec_pi.loader.exec_module(pi)

from container_spec import ContainerSpec
from pack_3d import pack_extreme_point, pack_ffd


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def main():
    out = Path("test_model_model")
    d_test = out / "01_uji_test_terkunci_50"
    d_net = out / "02_uji_foto_internet_17"
    d_box = out / "03_uji_kontainer_3d"
    d_gfx = out / "04_grafik_dan_matrix"
    for d in (d_test, d_net / "overlays", d_box, d_gfx):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy locked test evaluation outputs (val9 + top FP/FN examples)
    for f in Path("runs/exp_suite/test_fp_fn_examples").glob("*"):
        copy_if_exists(f, d_test / f.name)
    for name in ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
        copy_if_exists(Path("runs/detect/val9") / name, d_test / name)

    # 2. Copy 17 licensed internet test overlays + gallery + manifest
    for f in Path("data/internet_test/overlays").glob("*"):
        copy_if_exists(f, d_net / "overlays" / f.name)
    copy_if_exists(Path("data/internet_test/review_gallery.html"), d_net / "review_gallery.html")
    copy_if_exists(Path("data/internet_test/internet_manifest.csv"), d_net / "internet_manifest.csv")

    # 3. Copy 3D container PNGs, JSON, and 8-cube self-test HTML
    copy_if_exists(Path("runs/packing_interactive/self_test_8_cubes.html"), d_box / "self_test_8_cubes.html")
    copy_if_exists(Path("runs/benchmark_thpack1/best_thpack1_C1.png"), d_box / "thpack1_20ft_C1.png")
    copy_if_exists(Path("runs/benchmark_thpack1/ep_40ft_C1.png"), d_box / "thpack1_40ft_C1.png")
    copy_if_exists(Path("runs/benchmark_thpack1/thpack1_report.json"), d_box / "thpack1_report.json")
    copy_if_exists(Path("runs/packing_manual_case/best_20ft_C1.png"), d_box / "manual_case_20ft_C1.png")

    # Also build interactive 3D HTML viewers for real thpack1 Problem #1 (20ft FFD & 40ft EP)
    bench_path = Path("data/benchmarks/thpack1.txt")
    if bench_path.exists():
        prob = th10.parse_thpack_problem(bench_path, problem_idx=1)
        items = th10.expand_items(prob)
        cl, cw, ch = prob["container_cm"]
        spec_20 = ContainerSpec(
            code="20ft_thpack1", teu=1,
            inner_l=cl / 100.0, inner_w=cw / 100.0, inner_h=ch / 100.0,
            door_w=cw / 100.0, door_h=ch / 100.0,
            max_payload_kg=999999.0, cog_x_min_pct=0.0, cog_x_max_pct=100.0,
            cog_y_min_pct=0.0, cog_y_max_pct=100.0,
            csc_verified=False, tarif=None, sumber_spec="OR-Library thpack1 (mode geometri)",
        )
        spec_40 = ContainerSpec(
            code="40ft_geom", teu=2,
            inner_l=12.03, inner_w=2.35, inner_h=2.39,
            door_w=2.34, door_h=2.28,
            max_payload_kg=999999.0, cog_x_min_pct=0.0, cog_x_max_pct=100.0,
            cog_y_min_pct=0.0, cog_y_max_pct=100.0,
            csc_verified=False, tarif=None, sumber_spec="SIMULASI_DEFAULT_BUKAN_PELAT_CSC",
        )
        res_20 = pack_ffd(items, spec_20, min_support_ratio=0.80)
        res_40 = pack_extreme_point(items, spec_40, min_support_ratio=0.80)
        pi.build_interactive_3d_html(res_20, d_box / "thpack1_20ft_interaktif.html", "thpack1 #1 — 20 ft (FFD, 2 Kontainer)")
        pi.build_interactive_3d_html(res_40, d_box / "thpack1_40ft_interaktif.html", "thpack1 #1 — 40 ft (EP, 1 Kontainer)")

    # 4. Copy summary charts & training curves
    for f in Path("runs/final_visuals").glob("*.png"):
        copy_if_exists(f, d_gfx / f.name)
    copy_if_exists(Path("runs/exp_suite/fast1_n_640_60ep_s42/results.png"), d_gfx / "training_results.png")

    # 5. Build clean portal index.html
    net_imgs = sorted(p.name for p in (d_net / "overlays").glob("*.jpg"))
    err_imgs = sorted(p.name for p in d_test.glob("err_*.jpg"))
    net_thumbs = "\n".join(
        f'<a class="thumb" href="02_uji_foto_internet_17/overlays/{n}" target="_blank"><img src="02_uji_foto_internet_17/overlays/{n}" alt="{n}"><span>{n}</span></a>'
        for n in net_imgs
    )
    err_thumbs = "\n".join(
        f'<a class="thumb" href="01_uji_test_terkunci_50/{n}" target="_blank"><img src="01_uji_test_terkunci_50/{n}" alt="{n}"><span>{n}</span></a>'
        for n in err_imgs
    )

    index_html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Test Model & Uji Kontainer 3D</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; padding: 24px 32px; }}
  h1 {{ font-size: 24px; margin: 0 0 6px; }}
  .sub {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  section {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
  h2 {{ font-size: 17px; margin: 0 0 12px; color: #f8fafc; }}
  .links {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
  a.btn {{ background: #2563eb; color: #fff; text-decoration: none; padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; }}
  a.btn.alt {{ background: #334155; }}
  .kpi {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }}
  .kpi div {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }}
  .kpi b {{ display: block; font-size: 20px; color: #4ade80; }}
  .kpi span {{ font-size: 12px; color: #94a3b8; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; }}
  .thumb {{ background: #020617; border: 1px solid #334155; border-radius: 8px; overflow: hidden; text-decoration: none; color: #cbd5e1; font-size: 11px; display: flex; flex-direction: column; }}
  .thumb img {{ width: 100%; height: 150px; object-fit: cover; }}
  .thumb span {{ padding: 6px 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .wide {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }}
  .wide img {{ width: 100%; border-radius: 8px; border: 1px solid #334155; background: #fff; }}
</style>
</head>
<body>
  <h1>Folder Test Model &amp; Isi Kontainer 3D</h1>
  <div class="sub">Model akhir: <code>fast1_n_640_60ep_s42</code> (LSCD 526 train / 50 val / 50 test terkunci SHA-256)</div>

  <section>
    <h2>1. Uji Test Terkunci (50 Gambar, 571 Kardus — Evaluasi 1×)</h2>
    <div class="kpi">
      <div><b>96.06%</b><span>Precision (target ≥ 95%)</span></div>
      <div><b>94.00%</b><span>Recall (target ≥ 93%)</span></div>
      <div><b>98.13%</b><span>mAP@50 (target ≥ 95%)</span></div>
      <div><b>88.53%</b><span>mAP@50-95 (target ≥ 78%)</span></div>
    </div>
    <div class="wide" style="margin-bottom:14px;">
      <a href="01_uji_test_terkunci_50/confusion_matrix.png" target="_blank"><img src="01_uji_test_terkunci_50/confusion_matrix.png" alt="Confusion Matrix"></a>
      <a href="01_uji_test_terkunci_50/confusion_matrix_normalized.png" target="_blank"><img src="01_uji_test_terkunci_50/confusion_matrix_normalized.png" alt="Confusion Matrix Normalized"></a>
    </div>
    <div class="sub" style="margin-bottom:8px;">8 Contoh FP/FN Teratas (Hijau = GT asli, Oranye = Prediksi model conf ≥ 0.65):</div>
    <div class="grid">{err_thumbs}</div>
  </section>

  <section>
    <h2>2. Uji 17 Foto Internet Berlisensi CC (conf = 0.45 — Belum Dinilai Manusia)</h2>
    <div class="links">
      <a class="btn" href="02_uji_foto_internet_17/review_gallery.html" target="_blank">Buka Galeri Review Interaktif</a>
      <a class="btn alt" href="02_uji_foto_internet_17/internet_manifest.csv" target="_blank">Buka Manifest URL &amp; Lisensi</a>
    </div>
    <div class="grid">{net_thumbs}</div>
  </section>

  <section>
    <h2>3. Uji Penyusunan Kontainer 3D (20 ft &amp; 40 ft)</h2>
    <div class="links">
      <a class="btn" href="03_uji_kontainer_3d/thpack1_20ft_interaktif.html" target="_blank">3D Interaktif: thpack1 20 ft (88.61% vol)</a>
      <a class="btn" href="03_uji_kontainer_3d/thpack1_40ft_interaktif.html" target="_blank">3D Interaktif: thpack1 40 ft (112/112 dus)</a>
      <a class="btn alt" href="03_uji_kontainer_3d/self_test_8_cubes.html" target="_blank">Self-Test: 8 Kubus 1m → 2×2×2m (100%)</a>
      <a class="btn alt" href="03_uji_kontainer_3d/thpack1_report.json" target="_blank">JSON Urutan Muat</a>
    </div>
    <div class="wide">
      <a href="03_uji_kontainer_3d/thpack1_20ft_C1.png" target="_blank"><img src="03_uji_kontainer_3d/thpack1_20ft_C1.png" alt="thpack1 20ft"></a>
      <a href="03_uji_kontainer_3d/thpack1_40ft_C1.png" target="_blank"><img src="03_uji_kontainer_3d/thpack1_40ft_C1.png" alt="thpack1 40ft"></a>
      <a href="03_uji_kontainer_3d/manual_case_20ft_C1.png" target="_blank"><img src="03_uji_kontainer_3d/manual_case_20ft_C1.png" alt="manual case"></a>
    </div>
  </section>

  <section>
    <h2>4. Grafik Dataset, Training &amp; Perbandingan Model</h2>
    <div class="wide">
      <a href="04_grafik_dan_matrix/01_dataset_overview.png" target="_blank"><img src="04_grafik_dan_matrix/01_dataset_overview.png" alt="dataset overview"></a>
      <a href="04_grafik_dan_matrix/02_bbox_and_brightness_stats.png" target="_blank"><img src="04_grafik_dan_matrix/02_bbox_and_brightness_stats.png" alt="bbox stats"></a>
      <a href="04_grafik_dan_matrix/03_model_comparison.png" target="_blank"><img src="04_grafik_dan_matrix/03_model_comparison.png" alt="model comparison"></a>
      <a href="04_grafik_dan_matrix/04_val_conf_curve.png" target="_blank"><img src="04_grafik_dan_matrix/04_val_conf_curve.png" alt="conf curve"></a>
    </div>
  </section>
</body>
</html>
"""
    (out / "index.html").write_text(index_html, encoding="utf-8")
    total_files = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"Folder `test_model_model/` siap dengan {total_files} berkas!")


if __name__ == "__main__":
    main()
