"""
generate_packing_hd_a4.py
Menghasilkan laporan & gambar kualitas cetak HD (A4 landscape 3508x2480 px, 300 dpi,
latar putih, PNG + PDF) serta `placements.csv` dari algoritma penyusunan kontainer:
- Membandingkan FFD, Extreme-Point, dan Genetic Algorithm (sadar CoG) pada box &
  kontainer yang SAMA untuk 20 ft dan 40 ft.
- CoG WAJIB 40-60% pada panjang (X) DAN lebar (Y). Jika gagal -> GAGAL.
- Audit penuh: tabrakan, keluar kontainer, box melayang, tumpuan, batas tumpukan, payload, CoG.
- Satu file = satu isi yang jelas: 3D, denah per lapisan, urutan muat bertahap, tabel rincian,
  dan ringkasan perbandingan algoritma.
- Bahasa Indonesia konsisten, font >= 9 pt, legenda di luar gambar, tanpa HTML.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from container_spec import SIMULATION_CONTAINERS
from fixed_packing_suite import (
    TYPE_COLORS,
    _box_faces,
    full_audit,
    make_test_boxes,
    pack_ga_cog_aware,
)
from pack_3d import ContainerLoad, pack_extreme_point, pack_ffd

# Exact A4 landscape at 300 dpi -> 3508 x 2480 px
A4_W_IN = 3508 / 300.0
A4_H_IN = 2480 / 300.0


def save_a4(fig, base_path: Path):
    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base_path.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(base_path.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)


def add_header_banner(fig, title: str, subtitle: str, status: str):
    fig.text(0.5, 0.952, title, ha="center", va="top", fontsize=14.5, fontweight="bold", color="#0f172a")
    fig.text(0.5, 0.905, subtitle, ha="center", va="top", fontsize=9.2, fontweight="normal", color="#334155")


def add_outside_legend(fig, y_pos=0.03):
    handles = [mpatches.Patch(facecolor=col, edgecolor="#0f172a", linewidth=0.6, label=lbl) for lbl, col in TYPE_COLORS.items()]
    handles.append(mpatches.Patch(facecolor="#dcfce7", edgecolor="#16a34a", linestyle="--", linewidth=1.0, label="Zona Aman CoG (40–60%)"))
    handles.append(plt.Line2D([0], [0], marker="o", color="w", label="Pusat Gravitasi (CoG)", markerfacecolor="#111827", markersize=8))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y_pos), ncol=len(handles), frameon=True, fontsize=9.5, edgecolor="#cbd5e1")


def banner_sub(load: ContainerLoad, total_in: int, status: str, cog_ok_txt: str = "X & Y wajib 40–60%"):
    px, py, pz = load.cog_pct
    return (
        f"Box: {len(load.placed)}/{total_in}  |  "
        f"Vol: {load.volume_pct:.2f}%  |  Berat: {load.total_weight_kg:.0f} kg ({load.weight_pct:.2f}%)  |  "
        f"CoG: X={px:.1f}%, Y={py:.1f}%, Z={pz:.1f}% ({cog_ok_txt})  |  Status: {status}"
    )


def render_3d_page(load: ContainerLoad, method: str, status: str, total_in: int, base_path: Path):
    spec = load.spec
    fig = plt.figure(figsize=(A4_W_IN, A4_H_IN), facecolor="white")
    add_header_banner(fig, f"Tampilan 3D Proporsi Asli — {method} ({spec.code})", banner_sub(load, total_in, status), status)

    ax = fig.add_axes([0.11, 0.14, 0.78, 0.70], projection="3d")
    ax.set_facecolor("white")
    for b in load.placed:
        col = TYPE_COLORS.get(b.item.label, "#64748b")
        poly = Poly3DCollection(_box_faces(b.x, b.y, b.z, b.dx, b.dy, b.dz), alpha=0.72, edgecolor="#0f172a", linewidths=0.7)
        poly.set_facecolor(col)
        ax.add_collection3d(poly)
        cx, cy, cz = b.center
        ax.text(cx, cy, cz, str(b.load_seq), fontsize=9.5, fontweight="bold", ha="center", va="center", color="#ffffff")

    cgx, cgy, cgz = load.cog
    ax.scatter([cgx], [cgy], [cgz], color="#111827", edgecolor="#ffffff", s=120, linewidth=1.5, zorder=15)
    ax.set_xlim(0, spec.inner_l)
    ax.set_ylim(0, spec.inner_w)
    ax.set_zlim(0, spec.inner_h)
    ax.set_box_aspect((spec.inner_l, spec.inner_w, spec.inner_h))
    x_ticks = [0, 2, 4, 6, 8, 10, round(spec.inner_l, 2)]
    x_ticks = [t for t in x_ticks if t <= spec.inner_l + 0.01]
    ax.set_xticks(x_ticks)
    ax.set_yticks([0, 1, round(spec.inner_w, 2)])
    ax.set_zticks([0, 1, round(spec.inner_h, 2)])
    ax.set_xlabel("Panjang X (m) — pintu di ujung kanan", labelpad=14, fontsize=10.5)
    ax.set_ylabel("Lebar Y (m)", labelpad=10, fontsize=10.5)
    ax.set_zlabel("Tinggi Z (m)", labelpad=10, fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    ax.view_init(elev=22, azim=-58)

    add_outside_legend(fig, y_pos=0.03)
    save_a4(fig, base_path)


def render_layers_page(load: ContainerLoad, method: str, status: str, total_in: int, base_path: Path):
    spec = load.spec
    layers = defaultdict(list)
    for b in load.placed:
        layers[1 if b.z < 0.05 else 2].append(b)
    lids = sorted(layers.keys())
    fig = plt.figure(figsize=(A4_W_IN, A4_H_IN), facecolor="white")
    add_header_banner(fig, f"Denah per Lapisan — {method} ({spec.code})", banner_sub(load, total_in, status), status)

    cgx, cgy, _ = load.cog
    n = len(lids)
    for i, lid in enumerate(lids):
        if n == 1:
            bottom, h_ax = 0.22, 0.56
        elif n == 2:
            bottom, h_ax = (0.52, 0.27) if i == 0 else (0.14, 0.27)
        else:
            step = 0.68 / n
            bottom, h_ax = 0.80 - (i + 1) * step + 0.05, step - 0.07
        ax = fig.add_axes([0.09, bottom, 0.84, h_ax])
        ax.add_patch(
            mpatches.Rectangle(
                (spec.inner_l * 0.40, spec.inner_w * 0.40),
                spec.inner_l * 0.20, spec.inner_w * 0.20,
                facecolor="#dcfce7", edgecolor="#16a34a", linestyle="--", linewidth=1.2, alpha=0.8,
            )
        )
        for b in layers[lid]:
            col = TYPE_COLORS.get(b.item.label, "#64748b")
            ax.add_patch(mpatches.Rectangle((b.x, b.y), b.dx, b.dy, facecolor=col, edgecolor="#0f172a", linewidth=0.9, alpha=0.82))
            ax.text(b.x + b.dx / 2, b.y + b.dy / 2, str(b.load_seq), ha="center", va="center", fontsize=11, fontweight="bold", color="#ffffff")
        ax.plot(cgx, cgy, marker="o", color="#111827", markeredgecolor="#ffffff", markersize=8)
        ax.axvline(spec.inner_l, color="#dc2626", linestyle="--", linewidth=1.5)
        ax.set_xlim(0, spec.inner_l + 0.20)
        ax.set_ylim(0, spec.inner_w + 0.12)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Panjang X (m) — pintu di garis putus merah", fontsize=10)
        ax.set_ylabel("Lebar Y (m)", fontsize=10)
        ax.tick_params(labelsize=9.5)
        ax.grid(alpha=0.25)
        lbl_t = "Lapisan 1 (Lantai)" if lid == 1 else f"Lapisan {lid} (Atas)"
        ax.set_title(f"{lbl_t} — {len(layers[lid])} box", fontsize=11.5, fontweight="bold", pad=6)

    add_outside_legend(fig, y_pos=0.03)
    save_a4(fig, base_path)


def render_steps_page(load: ContainerLoad, method: str, status: str, total_in: int, base_path: Path):
    spec = load.spec
    total_b = len(load.placed)
    milestones = sorted({max(1, total_b // 4), max(1, total_b // 2), max(1, (3 * total_b) // 4), total_b})
    while len(milestones) < 4:
        milestones.append(total_b)

    fig = plt.figure(figsize=(A4_W_IN, A4_H_IN), facecolor="white")
    add_header_banner(fig, f"Urutan Muat Bertahap — {method} ({spec.code})", banner_sub(load, total_in, status), status)

    positions = [
        [0.06, 0.47, 0.41, 0.34],
        [0.53, 0.47, 0.41, 0.34],
        [0.06, 0.11, 0.41, 0.34],
        [0.53, 0.11, 0.41, 0.34],
    ]
    for k, (ms, pos) in enumerate(zip(milestones, positions)):
        ax = fig.add_axes(pos, projection="3d")
        ax.set_facecolor("white")
        for b in load.placed[:ms]:
            col = TYPE_COLORS.get(b.item.label, "#64748b")
            alpha = 0.85 if b.load_seq == ms else 0.55
            poly = Poly3DCollection(_box_faces(b.x, b.y, b.z, b.dx, b.dy, b.dz), alpha=alpha, edgecolor="#0f172a", linewidths=0.55)
            poly.set_facecolor(col)
            ax.add_collection3d(poly)
            cx, cy, cz = b.center
            ax.text(cx, cy, cz, str(b.load_seq), fontsize=8.5, fontweight="bold", ha="center", va="center", color="#ffffff")
        ax.set_xlim(0, spec.inner_l)
        ax.set_ylim(0, spec.inner_w)
        ax.set_zlim(0, spec.inner_h)
        ax.set_box_aspect((spec.inner_l, spec.inner_w, spec.inner_h))
        ax.set_xticks([0, round(spec.inner_l / 2, 1), round(spec.inner_l, 1)])
        ax.set_yticks([0, round(spec.inner_w, 1)])
        ax.set_zticks([0, round(spec.inner_h, 1)])
        ax.tick_params(labelsize=8.5)
        ax.view_init(elev=22, azim=-58)
        ax.set_title(f"Tahap {k+1}: Langkah 1 s.d. {ms} dari {total_b}", fontsize=10.5, fontweight="bold", pad=2)

    add_outside_legend(fig, y_pos=0.025)
    save_a4(fig, base_path)


def render_table_page(load: ContainerLoad, method: str, status: str, checks: dict, total_in: int, base_path: Path):
    spec = load.spec
    fig = plt.figure(figsize=(A4_W_IN, A4_H_IN), facecolor="white")
    add_header_banner(fig, f"Tabel Rincian Muatan & Audit Kendala — {method} ({spec.code})", banner_sub(load, total_in, status), status)

    # Box detail table
    ax_t = fig.add_axes([0.05, 0.34, 0.90, 0.50])
    ax_t.axis("off")
    cols = ["No", "ID", "Jenis", "Ukuran p×l×t (m)", "Berat (kg)", "Posisi x, y, z (m)", "Tumpuan", "Bongkar ke-"]
    rows = [
        [
            str(b.load_seq),
            b.item.item_id,
            b.item.label,
            f"{b.dx:.2f} × {b.dy:.2f} × {b.dz:.2f}",
            f"{b.item.weight_kg:.0f}",
            f"({b.x:.2f}, {b.y:.2f}, {b.z:.2f})",
            f"{b.support_ratio*100:.0f}%",
            str(b.item.unload_order),
        ]
        for b in load.placed
    ]
    tbl = ax_t.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.65)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f8fafc")

    # Constraint audit table below
    ax_a = fig.add_axes([0.05, 0.06, 0.90, 0.25])
    ax_a.axis("off")
    ax_a.set_title("Audit Otomatis Kendala Fisik & Keseimbangan", fontsize=11.5, fontweight="bold", loc="left", pad=6)
    chk_labels = {
        "tabrakan": "Tabrakan (Overlap)",
        "keluar_kontainer": "Keluar Kontainer",
        "box_melayang": "Box Melayang",
        "tumpuan_cukup": "Tumpuan Dasar (≥ 80%)",
        "batas_tumpukan": "Batas Tumpukan",
        "payload": "Payload Maksimum",
        "pusat_gravitasi": "Pusat Gravitasi (40–60% X & Y)",
    }
    a_rows = [[chk_labels[k], v[0], v[1]] for k, v in checks.items()]
    atbl = ax_a.table(cellText=a_rows, colLabels=["Kendala", "Status", "Keterangan / Alasan"], loc="center", cellLoc="left", colWidths=[0.27, 0.11, 0.62])
    atbl.auto_set_font_size(False)
    atbl.set_fontsize(9.2)
    atbl.scale(1.0, 1.38)
    for (r, c), cell in atbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 1:
            txt = cell.get_text().get_text()
            cell.set_facecolor("#f8fafc" if txt == "LOLOS" else "#e2e8f0")
            cell.set_text_props(color="#0f172a", fontweight="bold")

    save_a4(fig, base_path)


def render_comparison_page(records: list, base_path: Path):
    fig = plt.figure(figsize=(A4_W_IN, A4_H_IN), facecolor="white")
    fig.text(0.5, 0.945, "Perbandingan Algoritma Penyusunan Kontainer (20 ft & 40 ft)", ha="center", va="top", fontsize=16, fontweight="bold", color="#0f172a")
    fig.text(0.5, 0.90, "Data uji sama (10 box simulasi, 1.370 kg) · Batas CoG wajib 40–60% untuk X & Y · Tidak mengklaim optimal global", ha="center", va="top", fontsize=10.5, color="#475569")

    # Table top half
    ax_t = fig.add_axes([0.04, 0.54, 0.92, 0.32])
    ax_t.axis("off")
    cols = ["Kontainer", "Algoritma", "Box Termuat", "#Kontainer", "Vol (%)", "Berat (%)", "CoG X (%)", "CoG Y (%)", "Waktu (s)", "Status"]
    rows = [
        [
            r["kontainer"], r["metode"], r["box_termuat"], str(r["n_kontainer"]),
            f"{r['volume_pct']:.2f}", f"{r['berat_pct']:.2f}",
            f"{r['cog_pct'][0]:.1f}", f"{r['cog_pct'][1]:.1f}",
            f"{r['waktu_s']:.4f}", r["status"],
        ]
        for r in records
    ]
    tbl = ax_t.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", colWidths=[0.08, 0.24, 0.09, 0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.10])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.95)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 9:
            ok = cell.get_text().get_text() == "LOLOS"
            cell.set_facecolor("#f8fafc" if ok else "#e2e8f0")
            cell.set_text_props(color="#0f172a", fontweight="bold")

    # Bottom grouped chart: CoG X & Y distance vs safe zone [40-60%]
    ax_b = fig.add_axes([0.09, 0.11, 0.84, 0.36])
    x = np.arange(len(records))
    cx = [r["cog_pct"][0] for r in records]
    cy = [r["cog_pct"][1] for r in records]
    ax_b.axhspan(40, 60, color="#dcfce7", alpha=0.7, label="Zona Aman CoG (40–60%)")
    ax_b.bar(x - 0.18, cx, width=0.34, color="#2563eb", label="CoG Panjang X (%)")
    ax_b.bar(x + 0.18, cy, width=0.34, color="#f59e0b", label="CoG Lebar Y (%)")
    for i, (vx, vy) in enumerate(zip(cx, cy)):
        ax_b.text(i - 0.18, vx + 1.2, f"{vx:.1f}%", ha="center", va="bottom", fontsize=9)
        ax_b.text(i + 0.18, vy + 1.2, f"{vy:.1f}%", ha="center", va="bottom", fontsize=9)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{r['kontainer']}\n{r['metode'].split('(')[0].strip()}" for r in records], fontsize=9.5)
    ax_b.set_ylim(0, 72)
    ax_b.set_ylabel("Posisi Pusat Gravitasi (%)", fontsize=10.5)
    ax_b.set_title("Evaluasi Keseimbangan Pusat Gravitasi (CoG X dan Y terhadap Zona Aman 40–60%)", fontsize=11.5, fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", fontsize=9.5)
    ax_b.grid(axis="y", alpha=0.3)

    save_a4(fig, base_path)


def main():
    out = Path("runs/packing_hd_a4")
    out.mkdir(parents=True, exist_ok=True)
    items = make_test_boxes()

    records = []
    placement_rows = []

    for c_key in ("20ft", "40ft"):
        spec = SIMULATION_CONTAINERS[c_key]
        runs = [
            (f"ffd_{c_key}", pack_ffd(items, spec, min_support_ratio=0.80)),
            (f"ep_{c_key}", pack_extreme_point(items, spec, min_support_ratio=0.80)),
            (f"ga_{c_key}", pack_ga_cog_aware(items, spec, min_support_ratio=0.80, pop_size=24, generations=35, seed=42)),
        ]
        for slug, res in runs:
            overall, checks = full_audit(res, min_support_ratio=0.80)
            c = res.containers[0]
            render_3d_page(c, res.method, overall, len(items), out / f"3d_{slug}")
            render_layers_page(c, res.method, overall, len(items), out / f"denah_{slug}")
            render_steps_page(c, res.method, overall, len(items), out / f"urutan_{slug}")
            render_table_page(c, res.method, overall, checks, len(items), out / f"tabel_{slug}")

            for c_obj in res.containers:
                for b in c_obj.placed:
                    placement_rows.append({
                        "metode": res.method,
                        "kontainer": c_key,
                        "container_idx": c_obj.container_idx,
                        "id": b.item.item_id,
                        "x": round(b.x, 3),
                        "y": round(b.y, 3),
                        "z": round(b.z, 3),
                        "p": round(b.dx, 3),
                        "l": round(b.dy, 3),
                        "t": round(b.dz, 3),
                        "berat": b.item.weight_kg,
                        "urutan": b.load_seq,
                    })

            records.append({
                "slug": slug,
                "kontainer": c_key,
                "metode": res.method,
                "box_termuat": f"{len(c.placed)}/{len(items)}",
                "n_kontainer": res.n_containers,
                "volume_pct": round(c.volume_pct, 2),
                "berat_kg": round(c.total_weight_kg, 1),
                "berat_pct": round(c.weight_pct, 2),
                "cog_pct": [round(v, 1) for v in c.cog_pct],
                "waktu_s": res.compute_time_s,
                "status": overall,
                "checks": {k: {"status": v[0], "alasan": v[1]} for k, v in checks.items()},
            })
            print(f"[{overall:5s}] {c_key} | {res.method:<32s} | Vol={c.volume_pct:5.2f}% | CoG=({c.cog_pct[0]:4.1f}%, {c.cog_pct[1]:4.1f}%) | t={res.compute_time_s:.4f}s")

    render_comparison_page(records, out / "00_perbandingan_algoritma")

    # Export placements.csv
    pcsv = out / "placements.csv"
    with pcsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metode", "kontainer", "container_idx", "id", "x", "y", "z", "p", "l", "t", "berat", "urutan"])
        w.writeheader()
        w.writerows(placement_rows)

    (out / "hasil_audit.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSelesai! Semua PNG (3508x2480, 300 dpi), PDF, dan placements.csv disimpan di: {out}")


if __name__ == "__main__":
    main()
