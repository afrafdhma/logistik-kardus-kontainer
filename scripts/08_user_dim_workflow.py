"""
08_user_dim_workflow.py
Bagian B — Alur review & koreksi ukuran barang sebelum penyusunan 3D:
1. Membaca hasil ukur ArUco/depth (dari size_eval.json) bila tersedia.
2. Menggabungkan dengan data timbangan/dokumen pengguna (data/mitra_ukuran.csv)
   — berat (kg) WAJIB dari input manusia/dokumen, TIDAK PERNAH ditebak dari foto.
3. Mendukung kolom koreksi manual: koreksi_p_cm, koreksi_l_cm, koreksi_t_cm.
4. Menghasilkan daftar barang siap susun (data/barang_siap_susun.json) dan
   menghitung MAE (cm) p, l, t bila ground truth meteran tersedia.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _to_float(val):
    if val is None or str(val).strip() == "":
        return None
    return float(str(val).strip())


def main():
    parser = argparse.ArgumentParser(description="Review & koreksi ukuran barang sebelum packing 3D.")
    parser.add_argument("--csv", type=Path, default=Path("data/mitra_ukuran.csv"))
    parser.add_argument("--size-eval", type=Path, default=Path("runs/baseline_lscd_100/size_eval.json"))
    parser.add_argument("--out-json", type=Path, default=Path("data/barang_siap_susun.json"))
    args = parser.parse_args()

    eval_by_file = {}
    if args.size_eval.exists():
        data = json.loads(args.size_eval.read_text(encoding="utf-8"))
        for d in data.get("detail", []):
            eval_by_file[d.get("file")] = d

    rows = []
    if args.csv.exists():
        with args.csv.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("file") or "").strip()]

    if not rows:
        out = {
            "status": "menunggu_data_mitra",
            "pesan": (
                "data/mitra_ukuran.csv masih kosong. Isi foto lapangan (dengan ArUco/depth), "
                "hasil meteran (p,l,t cm), dan berat timbangan (berat_kg) sebelum menyusun muatan nyata."
            ),
            "mae_cm": {"panjang": None, "lebar": None, "tinggi": None},
            "items": [],
        }
        args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    items = []
    err_p, err_l, err_t = [], [], []
    for r in rows:
        fname = r["file"].strip()
        pred = eval_by_file.get(fname, {})
        # Manual correction takes highest priority before packing
        p_cm = _to_float(r.get("koreksi_p_cm")) or _to_float(r.get("lebar_cm")) or _to_float(pred.get("pred_lebar_cm"))
        l_cm = _to_float(r.get("koreksi_l_cm")) or _to_float(r.get("tebal_cm"))
        t_cm = _to_float(r.get("koreksi_t_cm")) or _to_float(r.get("tinggi_cm")) or _to_float(pred.get("pred_tinggi_cm"))
        berat_kg = _to_float(r.get("berat_kg"))

        if pred.get("pred_lebar_cm") is not None and _to_float(r.get("lebar_cm")) is not None:
            err_p.append(abs(float(pred["pred_lebar_cm"]) - float(r["lebar_cm"])))
        if pred.get("pred_tinggi_cm") is not None and _to_float(r.get("tinggi_cm")) is not None:
            err_t.append(abs(float(pred["pred_tinggi_cm"]) - float(r["tinggi_cm"])))

        items.append(
            {
                "file": fname,
                "lokasi": r.get("lokasi", ""),
                "p_cm": p_cm,
                "l_cm": l_cm,
                "t_cm": t_cm,
                "berat_kg": berat_kg,
                "sumber_berat": "input_timbangan_atau_dokumen" if berat_kg is not None else "belum_diinput",
                "siap_susun": all(v is not None for v in (p_cm, l_cm, t_cm, berat_kg)),
                "catatan": r.get("catatan", ""),
            }
        )

    out = {
        "status": "ok",
        "mae_cm": {
            "panjang": round(float(np.mean(err_p)), 2) if err_p else None,
            "lebar": round(float(np.mean(err_l)), 2) if err_l else None,
            "tinggi": round(float(np.mean(err_t)), 2) if err_t else None,
        },
        "items": items,
    }
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
