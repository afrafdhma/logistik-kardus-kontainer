# Deteksi Kardus (YOLO) & Penyusunan Muatan Kontainer 3D (20 ft / 40 ft)

Repositori rilis bersih berisi dataset nyata LSCD yang sudah melalui QC & bebas kebocoran antar split, bobot model YOLOv8n terbaik, skrip pipeline lengkap, hasil evaluasi, uji foto internet berlisensi Creative Commons, serta hasil penyusunan kontainer 3D (PNG 300 dpi + koordinat CSV).

> **Catatan Lisensi Data:** Subset gambar gudang berasal dari **LSCD (Stacked Carton Dataset)** ([yancie-yjr/scd.github.io](https://github.com/yancie-yjr/scd.github.io)) berlisensi **`CC BY-NC-SA 4.0`** (penggunaan **akademik / non-komersial**). Detail URL & tanggal pengambilan tiap file tercatat di `dataset/manifest.csv`. Label menggunakan anotasi asli LSCD (`v1_original`), **tidak diverifikasi manual** dan tidak diubah berdasarkan prediksi model.

---

## 1. Struktur Folder
```text
├── dataset/
│   ├── images/{train,val,test}/         # 526 train / 50 val / 50 test (letterbox 640 px)
│   ├── labels/{train,val,test}/         # 6.756 instance kelas tunggal: 0 = carton
│   ├── dataset.yaml                     # Konfigurasi YOLO siap pakai (path relatif)
│   ├── manifest.csv                     # Audit sumber URL, lisensi, tanggal, sesi
│   ├── mitra_ukuran_template.csv        # Template input foto lapangan + meteran/timbangan
│   └── packing_input_boxes_template.csv # Template input box (m, kg) untuk susun 3D
├── model/
│   ├── best.pt                          # Bobot terbaik (fast1_n_640_60ep_s42)
│   ├── fast_final_report.json           # Ringkasan semua eksperimen & tuning conf val
│   └── val_test_lock_50.json            # Kunci SHA-256 untuk val (50) & test (50)
├── hasil_evaluasi/                      # Confusion matrix, PR/F1, statistik dataset, 8 contoh FP/FN test
├── hasil_uji_internet/                  # 17 foto CC dari Openverse + manifest + galeri review HTML
├── hasil_kontainer_3d/                  # 5 PNG HD A4 (tanpa PDF) + placements.csv + hasil_audit.json
└── scripts/                             # Seluruh skrip Python pipeline (unduh, QC, train, ukuran, 3D)
```

---

## 2. Dataset Bersih (`626` Gambar | `6.756` Instance)
| Split | Gambar | Instance (`carton`) | Status |
| --- | ---: | ---: | --- |
| **`train`** | **526** | **5.642** | Lolos QC & filter kebocoran adegan (`ResNet18 + ORB + pHash`) |
| **`val`** | **50** | **543** | Terkunci SHA-256 |
| **`test`** | **50** | **571** | Terkunci SHA-256 (dievaluasi 1× di akhir) |

---

## 3. Hasil Model Akhir (`best.pt` — `yolov8n`, 60 epoch, `imgsz=640`, `cos_lr=True`)
Threshold dipilih dari `val` (`conf = 0.65`, `F1 = 0.9694`), lalu dievaluasi **1×** pada `test` terkunci:

| Metrik | `val` (50 gbr, 543 inst) | `test` Terkunci (50 gbr, 571 inst) |
| --- | ---: | ---: |
| **Precision** | `0.9701` | **`0.9606`** |
| **Recall** | `0.9566` | **`0.9400`** |
| **mAP@50** | `0.9803` | **`0.9813`** |
| **mAP@50-95** | `0.8712` | **`0.8853`** |

Confusion matrix `test` (default Ultralytics `conf = 0.25`): **553 TP (97%)**, **18 FN (3%)**, **50 FP**.

---

## 4. Penyusunan Muatan Kontainer 3D (20 ft & 40 ft)
- Perbandingan **FFD**, **Extreme-Point Heuristic**, dan **Genetic Algorithm (sadar CoG)** pada data uji simulasi yang sama (10 box, `1.370 kg`, batas CoG wajib **`40–60%`** untuk X & Y).
- **GA (sadar CoG)**: **LOLOS** di `20ft` (`CoG X=50.0%, Y=50.0%`) dan `40ft` (`CoG X=50.0%, Y=50.0%`). FFD & Extreme-Point ditandai **GAGAL** karena menumpuk di dinding belakang (`CoG X=19.0%` / `9.3%`).
- Tidak mengklaim optimal global; semua koordinat PNG & `placements.csv` berasal murni dari output algoritma.

---

## 5. Cara Pakai Cepat
```bash
# Deteksi pada folder gambar
yolo detect predict model=model/best.pt source=path/ke/gambar conf=0.65 imgsz=640

# Susun kontainer 3D dari CSV ukuran asli
python scripts/pack_csv_interactive.py --csv dataset/packing_input_boxes_template.csv --container 20ft
```
