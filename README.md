# Deteksi Kardus (YOLO) & Penyusunan Muatan Kontainer 3D (20 ft / 40 ft)

Repositori publik berisi dataset nyata **LSCD** yang sudah melalui QC & bebas kebocoran antar split, bobot model **YOLOv8n** terbaik, skrip pipeline lengkap, hasil evaluasi & uji foto internet berlisensi Creative Commons, serta hasil penyusunan kontainer 3D (PNG HD A4 landscape + koordinat CSV).

> **Lisensi Data & Catatan Kejujuran:** Gambar gudang berasal dari **LSCD (Stacked Carton Dataset)** ([yancie-yjr/scd.github.io](https://github.com/yancie-yjr/scd.github.io)) berlisensi **`CC BY-NC-SA 4.0`** (penggunaan **akademik / non-komersial**). Detail URL sumber, lisensi, dan tanggal pengambilan tercatat di `dataset/manifest.csv`. Label menggunakan anotasi asli LSCD (`v1_original`), **tidak diverifikasi manual** dan tidak diubah berdasarkan prediksi model.

---

## 1. Ringkasan Hasil Model Akhir (`best.pt` — `yolov8n`, 60 epoch, `imgsz=640`)
Threshold dipilih **hanya dari `val`** (`conf = 0.65`, `F1 = 0.9694`), lalu dievaluasi **1×** pada `test` set terkunci SHA-256 (`50` gambar, `571` instance):

| Metrik | `val` (50 gbr, 543 inst) | `test` Terkunci (50 gbr, 571 inst) | Target | Status |
| --- | ---: | ---: | :---: | :---: |
| **Precision** | `0.9701` | **`0.9606`** | `≥ 0.95` | Tercapai |
| **Recall** | `0.9566` | **`0.9400`** | `≥ 0.93` | Tercapai |
| **mAP@50** | `0.9803` | **`0.9813`** | `≥ 0.95` | Tercapai |
| **mAP@50-95** | `0.8712` | **`0.8853`** | `≥ 0.78` | Tercapai |

### Perbandingan Seluruh Eksperimen & Statistik Dataset
![Perbandingan Model](hasil_evaluasi/03_model_comparison.png)

| Statistik Dataset | `train` | `val` (dikunci) | `test` (dikunci) |
| --- | ---: | ---: | ---: |
| **Jumlah Gambar** | `526` | `50` | `50` |
| **Jumlah Instance (`carton`)** | `5.642` | `543` | `571` |
| **Rata-rata Kardus/Foto** | `10.73` | `10.86` | `11.42` |

![Ringkasan Dataset](hasil_evaluasi/01_dataset_overview.png)
![Statistik Bbox & Kecerahan](hasil_evaluasi/02_bbox_and_brightness_stats.png)

---

## 2. Confusion Matrix, Kurva PR/F1 & Kurva Training (`test` Terkunci)
Pada default Ultralytics (`conf = 0.25`): **553 True Positive (97%)**, **18 False Negative (3%)**, **50 False Positive**.

| Confusion Matrix (Jumlah) | Confusion Matrix (Normalisasi) |
| :---: | :---: |
| ![Confusion Matrix](hasil_evaluasi/confusion_matrix.png) | ![Confusion Matrix Normalized](hasil_evaluasi/confusion_matrix_normalized.png) |

| Kurva PR (`test`) | Kurva F1 (`test`) |
| :---: | :---: |
| ![PR Curve](hasil_evaluasi/BoxPR_curve.png) | ![F1 Curve](hasil_evaluasi/BoxF1_curve.png) |

![Training Results](hasil_evaluasi/training_results.png)
![Tuning Confidence Threshold pada val](hasil_evaluasi/04_val_conf_curve.png)

---

## 3. Contoh Hasil Deteksi pada `test` Terkunci (FP/FN Teratas, `conf = 0.65`)
*(Hijau = Label GT asli LSCD, Oranye = Prediksi model)*

| `lscd_train2017_5255_857.jpg` (FP=0, FN=8) | `lscd_train2017_1458_297.jpg` (FP=4, FN=0) |
| :---: | :---: |
| ![Test Example 1](hasil_evaluasi/contoh_fp_fn_test/err_lscd_train2017_5255_857.jpg) | ![Test Example 2](hasil_evaluasi/contoh_fp_fn_test/err_lscd_train2017_1458_297.jpg) |

| `lscd_val2017_995_3162.jpg` (FP=1, FN=4) | `lscd_train2017_3320_3446.jpg` (FP=2, FN=2) |
| :---: | :---: |
| ![Test Example 3](hasil_evaluasi/contoh_fp_fn_test/err_lscd_val2017_995_3162.jpg) | ![Test Example 4](hasil_evaluasi/contoh_fp_fn_test/err_lscd_train2017_3320_3446.jpg) |

---

## 4. Uji Foto Internet Berlisensi Creative Commons (`conf = 0.45`)
17 foto berlisensi CC (`CC0` / `PDM` / `CC BY` / `CC BY-SA`) dari Openverse API, **tidak dipakai training** (URL & lisensi di `hasil_uji_internet/internet_manifest.csv`, belum dinilai manusia).

| Tumpukan Gudang | Truk / Kontainer | Tanpa Kardus (Negative Test) |
| :---: | :---: | :---: |
| ![Net 01](hasil_uji_internet/overlays/ov_net_01_tumpukan_gudang.jpg) | ![Net 08](hasil_uji_internet/overlays/ov_net_08_kontainer_truk.jpg) | ![Net 14](hasil_uji_internet/overlays/ov_net_14_tanpa_kardus.jpg) |
| ![Net 03](hasil_uji_internet/overlays/ov_net_03_tumpukan_gudang.jpg) | ![Net 11](hasil_uji_internet/overlays/ov_net_11_kontainer_truk.jpg) | ![Net 16](hasil_uji_internet/overlays/ov_net_16_tanpa_kardus.jpg) |

---

## 5. Hasil Penyusunan Muatan Kontainer 3D (20 ft & 40 ft)
Perbandingan **FFD**, **Extreme-Point Heuristic**, dan **Genetic Algorithm (sadar CoG)** pada data uji simulasi yang sama (10 box, `1.370 kg`). Batas pusat gravitasi (CoG) wajib **`40–60%`** untuk panjang (`X`) dan lebar (`Y`). Koordinat lengkap tersedia di `hasil_kontainer_3d/placements.csv` (tanpa penggeseran manual, tidak mengklaim optimal global).

![Perbandingan Algoritma Kontainer](hasil_kontainer_3d/01_perbandingan_algoritma.png)

| Tampilan 3D (`GA 20 ft` — LOLOS) | Denah per Lapisan (`GA 20 ft` — LOLOS) |
| :---: | :---: |
| ![3D GA 20ft](hasil_kontainer_3d/02_3d_ga_20ft_lolos.png) | ![Denah GA 20ft](hasil_kontainer_3d/03_denah_ga_20ft_lolos.png) |

| Urutan Muat Bertahap (`GA 20 ft`) | Tabel Rincian & Audit Kendala (`GA 20 ft`) |
| :---: | :---: |
| ![Urutan GA 20ft](hasil_kontainer_3d/04_urutan_ga_20ft_lolos.png) | ![Tabel GA 20ft](hasil_kontainer_3d/05_tabel_dan_audit_ga_20ft.png) |

---

## 6. Struktur Folder & Cara Pakai Cepat
```text
├── dataset/            # 626 gambar + label YOLO, dataset.yaml, manifest.csv, template CSV
├── model/              # best.pt, fast_final_report.json, val_test_lock_50.json
├── hasil_evaluasi/     # Confusion matrix, PR/F1, grafik dataset & perbandingan, contoh FP/FN
├── hasil_uji_internet/ # 17 foto CC + manifest + galeri HTML interaktif
├── hasil_kontainer_3d/ # 5 PNG HD A4 (tanpa PDF), placements.csv, hasil_audit.json
└── scripts/            # Seluruh skrip Python pipeline (unduh, QC, train, ukuran, 3D)
```

```bash
# Deteksi kardus dengan model terbaik
yolo detect predict model=model/best.pt source=path/ke/gambar conf=0.65 imgsz=640

# Susun kontainer 3D dari CSV ukuran asli
python scripts/pack_csv_interactive.py --csv dataset/packing_input_boxes_template.csv --container 20ft
```
