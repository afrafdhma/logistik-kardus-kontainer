"""
fixed_packing_suite.py
Perbaikan perhitungan & tampilan penyusunan kontainer 3D (Bahasa Indonesia):
- Batas CoG WAJIB 40-60% pada panjang (X) DAN lebar (Y). Jika gagal -> status GAGAL.
- Membandingkan FFD, Extreme-Point Heuristic, dan Genetic Algorithm (CoG-aware!)
  pada daftar box dan kontainer 20 ft yang SAMA.
- Semua koordinat gambar berasal murni dari output algoritma (tanpa ubah manual).
- Pemeriksaan otomatis penuh: tabrakan, keluar kontainer, box melayang, tumpuan,
  batas tumpukan, payload, dan pusat gravitasi (CoG).
- Output:
  * PNG 300 dpi (constrained_layout, bbox_inches="tight", tanpa label Z dobel,
    nomor urut muat saja, legenda di luar gambar, irisan per lapisan!)
  * HTML 3D interaktif (proporsi asli, drag putar, zoom, tombol Sebelumnya/Berikutnya,
    tabel rincian terpisah: No, ID, Jenis, Ukuran, Berat, Posisi, Tumpuan).
"""

import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from container_spec import ContainerSpec, SIMULATION_CONTAINERS
from pack_3d import (
    EPS,
    CargoItem,
    ContainerLoad,
    PlacedBox,
    PackingResult,
    allowed_orientations,
    boxes_overlap_3d,
    can_place_at,
    fits_through_door,
    item_individually_valid,
    pack_extreme_point,
    pack_ffd,
    rects_overlap_area,
    verify_solution_constraints,
)

# Warna konsisten per jenis box
TYPE_COLORS = {
    "Pallet Berat": "#2563eb",   # Biru
    "Kardus Sedang": "#16a34a",  # Hijau
    "Kardus Ringan": "#d97706",  # Oranye
    "Fragile": "#dc2626",        # Merah
}


def make_test_boxes():
    """
    Daftar box uji yang SAMA untuk FFD, Extreme-Point, dan GA.
    (Data simulasi eksplisit untuk memverifikasi algoritma & semua kendala.)
    """
    return [
        CargoItem("P-01", 1.20, 1.00, 1.00, 220.0, unload_order=2, allow_rotation="upright_only", stackable=True, max_stack_kg=350.0, label="Pallet Berat"),
        CargoItem("P-02", 1.20, 1.00, 1.00, 210.0, unload_order=2, allow_rotation="upright_only", stackable=True, max_stack_kg=350.0, label="Pallet Berat"),
        CargoItem("S-01", 1.00, 0.80, 0.90, 130.0, unload_order=2, allow_rotation="upright_only", stackable=True, max_stack_kg=220.0, label="Kardus Sedang"),
        CargoItem("S-02", 1.00, 0.80, 0.90, 125.0, unload_order=2, allow_rotation="upright_only", stackable=True, max_stack_kg=220.0, label="Kardus Sedang"),
        CargoItem("F-01", 1.20, 1.00, 0.90, 150.0, unload_order=2, allow_rotation="upright_only", stackable=False, max_stack_kg=0.0, label="Fragile"),
        CargoItem("S-03", 1.10, 0.90, 0.85, 145.0, unload_order=1, allow_rotation="upright_only", stackable=True, max_stack_kg=260.0, label="Kardus Sedang"),
        CargoItem("S-04", 1.10, 0.90, 0.85, 140.0, unload_order=1, allow_rotation="upright_only", stackable=True, max_stack_kg=260.0, label="Kardus Sedang"),
        CargoItem("R-01", 0.90, 0.80, 0.70, 95.0, unload_order=1, allow_rotation="upright_only", stackable=True, max_stack_kg=180.0, label="Kardus Ringan"),
        CargoItem("R-02", 0.90, 0.80, 0.70, 90.0, unload_order=1, allow_rotation="upright_only", stackable=True, max_stack_kg=180.0, label="Kardus Ringan"),
        CargoItem("R-03", 0.80, 0.60, 0.60, 65.0, unload_order=1, allow_rotation="upright_only", stackable=True, max_stack_kg=120.0, label="Kardus Ringan"),
    ]


def full_audit(res: PackingResult, min_support_ratio: float = 0.80):
    """Audit detail setiap kendala dengan status LOLOS/GAGAL beserta alasannya."""
    checks = {
        "tabrakan": ("LOLOS", "Tidak ada box yang tumpang tindih."),
        "keluar_kontainer": ("LOLOS", "Seluruh box berada di dalam batas dalam kontainer."),
        "box_melayang": ("LOLOS", "Tidak ada box yang melayang tanpa tumpuan."),
        "tumpuan_cukup": ("LOLOS", f"Seluruh tumpuan dasar >= {int(min_support_ratio*100)}%."),
        "batas_tumpukan": ("LOLOS", "Seluruh beban di atas box masih dalam batas stackable/max_stack_kg."),
        "payload": ("LOLOS", "Berat total <= payload maksimum kontainer."),
        "pusat_gravitasi": ("LOLOS", "CoG panjang (X) dan lebar (Y) keduanya dalam rentang 40%-60%."),
    }
    err_tab, err_out, err_fly, err_sup, err_stk, err_pay, err_cog = [], [], [], [], [], [], []

    for c in res.containers:
        sp = c.spec
        if c.total_weight_kg > sp.max_payload_kg + EPS:
            err_pay.append(f"C{c.container_idx}: {c.total_weight_kg:.1f} > {sp.max_payload_kg:.1f} kg")
        px, py, _ = c.cog_pct
        if not (40.0 <= px <= 60.0 and 40.0 <= py <= 60.0):
            err_cog.append(f"C{c.container_idx}: X={px:.1f}%, Y={py:.1f}% (wajib 40-60%)")
        for i, a in enumerate(c.placed):
            if a.x < -EPS or a.y < -EPS or a.z < -EPS or a.x2 > sp.inner_l + EPS or a.y2 > sp.inner_w + EPS or a.z2 > sp.inner_h + EPS:
                err_out.append(f"C{c.container_idx}/{a.item.item_id}")
            if a.z > EPS and a.support_ratio <= EPS:
                err_fly.append(f"C{c.container_idx}/{a.item.item_id} (z={a.z:.2f}m)")
            if a.support_ratio + EPS < min_support_ratio:
                err_sup.append(f"C{c.container_idx}/{a.item.item_id} ({a.support_ratio*100:.0f}%)")
            for b in c.placed[i + 1 :]:
                if boxes_overlap_3d(a.x, a.y, a.z, a.dx, a.dy, a.dz, b):
                    err_tab.append(f"C{c.container_idx}: {a.item.item_id} & {b.item.item_id}")
            # Check non-stackable / max stack load above box a
            if a.placed if False else True:
                load_above = 0.0
                for other in c.placed:
                    if other is not a and abs(other.z - a.z2) <= 1e-4:
                        ov = rects_overlap_area(a.x, a.y, a.x2, a.y2, other.x, other.y, other.x2, other.y2)
                        if ov > EPS:
                            if not a.item.stackable:
                                err_stk.append(f"C{c.container_idx}/{a.item.item_id} (non-stackable tertindih {other.item.item_id})")
                            load_above += other.item.weight_kg * (ov / (other.dx * other.dy))
                if a.item.stackable and load_above > a.item.max_stack_kg + EPS:
                    err_stk.append(f"C{c.container_idx}/{a.item.item_id} ({load_above:.1f} > {a.item.max_stack_kg:.1f} kg)")

    for key, errs in [
        ("tabrakan", err_tab),
        ("keluar_kontainer", err_out),
        ("box_melayang", err_fly),
        ("tumpuan_cukup", err_sup),
        ("batas_tumpukan", err_stk),
        ("payload", err_pay),
        ("pusat_gravitasi", err_cog),
    ]:
        if errs:
            checks[key] = ("GAGAL", "; ".join(errs[:4]))

    overall = "LOLOS" if all(v[0] == "LOLOS" for v in checks.values()) else "GAGAL"
    return overall, checks


def pack_ga_cog_aware(items, spec: ContainerSpec, min_support_ratio: float = 0.80, pop_size: int = 24, generations: int = 35, seed: int = 42) -> PackingResult:
    """
    Genetic Algorithm sadar-CoG:
    Selain urutan item & orientasi, GA mengoptimalkan `x_offset` (posisi awal sepanjang X)
    dan menempatkan box di titik extreme-point yang meminimalkan deviasi CoG menuju (50%, 50%).
    Semua posisi dihasilkan murni oleh algoritma — tidak ada geser manual setelahnya!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    base = list(items)
    groups = defaultdict(list)
    for i, it in enumerate(base):
        groups[it.unload_order].append(i)
    gkeys = sorted(groups.keys(), reverse=True)

    def decode(chrom):
        perm, orients, x_start = chrom
        containers = []
        unfitted = []
        for pos_i, orig_idx in enumerate(perm):
            it = base[orig_idx]
            ok_ind, reason = item_individually_valid(it, spec)
            if not ok_ind:
                unfitted.append((it, reason))
                continue
            cand_orients = allowed_orientations(it)
            pref = orients[orig_idx] % len(cand_orients)
            o_order = [pref] + [k for k in range(len(cand_orients)) if k != pref]

            placed = False
            for load in containers:
                pts = {(round(x_start, 3), 0.0, 0.0)}
                for b in load.placed:
                    pts.add((round(b.x2, 3), round(b.y, 3), round(b.z, 3)))
                    pts.add((round(b.x, 3), round(b.y2, 3), round(b.z, 3)))
                    pts.add((round(b.x, 3), round(b.y, 3), round(b.z2, 3)))
                # Score feasible positions by minimizing projected CoG distance to (50%, 50%)
                best = None
                for px, py, pz in pts:
                    for oi in o_order:
                        dx, dy, dz = cand_orients[oi]
                        ok, sr = can_place_at(it, px, py, pz, dx, dy, dz, load, min_support_ratio, enforce_lifo=True)
                        if not ok:
                            continue
                        new_wt = load.total_weight_kg + it.weight_kg
                        proj_x = (sum(b.item.weight_kg * b.center[0] for b in load.placed) + it.weight_kg * (px + dx / 2)) / new_wt
                        proj_y = (sum(b.item.weight_kg * b.center[1] for b in load.placed) + it.weight_kg * (py + dy / 2)) / new_wt
                        cog_pen = abs(proj_x / spec.inner_l * 100 - 50.0) + abs(proj_y / spec.inner_w * 100 - 50.0)
                        score = (cog_pen, pz, px, py)
                        if best is None or score < best[0]:
                            best = (score, px, py, pz, dx, dy, dz, sr, oi)
                if best is not None:
                    _, px, py, pz, dx, dy, dz, sr, oi = best
                    load.placed.append(PlacedBox(it, px, py, pz, dx, dy, dz, len(load.placed) + 1, sr, oi))
                    load.total_weight_kg += it.weight_kg
                    load.total_volume_m3 += it.volume_m3
                    placed = True
                    break
            if not placed:
                nl = ContainerLoad(len(containers) + 1, spec)
                for oi in o_order:
                    dx, dy, dz = cand_orients[oi]
                    xs = min(x_start, max(0.0, spec.inner_l - dx))
                    ok, sr = can_place_at(it, xs, 0.0, 0.0, dx, dy, dz, nl, min_support_ratio, enforce_lifo=True)
                    if ok:
                        nl.placed.append(PlacedBox(it, xs, 0.0, 0.0, dx, dy, dz, 1, sr, oi))
                        nl.total_weight_kg += it.weight_kg
                        nl.total_volume_m3 += it.volume_m3
                        containers.append(nl)
                        placed = True
                        break
                if not placed:
                    unfitted.append((it, "tidak ada posisi valid memenuhi seluruh kendala"))

        viols = verify_solution_constraints(containers, min_support_ratio=min_support_ratio)
        return PackingResult(
            method="Genetic Algorithm (sadar CoG)",
            container_type=spec.code,
            containers=containers,
            unfitted=unfitted,
            constraints_ok=(len(viols) == 0),
            constraint_violations=viols,
            compute_time_s=0.0,
            total_cost=None,
            is_optimal_claim=False,
        )

    def fitness(r: PackingResult):
        cog_dev = 0.0
        for c in r.containers:
            px, py, _ = c.cog_pct
            cog_dev += abs(px - 50.0) + abs(py - 50.0)
        return (len(r.constraint_violations), len(r.unfitted), r.n_containers, cog_dev, -r.avg_volume_pct)

    def rand_chrom():
        perm = []
        for k in gkeys:
            g = list(groups[k])
            rng.shuffle(g)
            perm.extend(g)
        orients = [rng.randint(0, 5) for _ in range(len(base))]
        x_start = round(rng.uniform(0.0, spec.inner_l * 0.45), 2)
        return (perm, orients, x_start)

    pop = [rand_chrom() for _ in range(pop_size)]
    # Seed a centered start guess into population
    canon = [i for k in gkeys for i in sorted(groups[k], key=lambda idx: (-base[idx].volume_m3, -base[idx].weight_kg))]
    pop[0] = (canon, [0] * len(base), round(spec.inner_l * 0.25, 2))
    pop[1] = (canon, [0] * len(base), round(spec.inner_l * 0.30, 2))

    best_r, best_f = None, None
    for _ in range(generations):
        scored = []
        for ch in pop:
            r = decode(ch)
            f = fitness(r)
            scored.append((f, ch, r))
            if best_f is None or f < best_f:
                best_f, best_r = f, r
        scored.sort(key=lambda t: t[0])
        elites = [s[1] for s in scored[: max(2, pop_size // 4)]]
        nxt = list(elites)
        while len(nxt) < pop_size:
            p1, p2 = rng.choice(elites), rng.choice(elites)
            perm = list(p1[0])
            orients = [p1[1][i] if rng.random() < 0.5 else p2[1][i] for i in range(len(base))]
            xs = (p1[2] + p2[2]) / 2.0 + rng.uniform(-0.25, 0.25)
            xs = max(0.0, min(spec.inner_l * 0.55, round(xs, 2)))
            if rng.random() < 0.5:
                k = rng.choice(gkeys)
                if len(groups[k]) >= 2:
                    pos = [idx for idx, bidx in enumerate(perm) if base[bidx].unload_order == k]
                    a, b = rng.sample(pos, 2)
                    perm[a], perm[b] = perm[b], perm[a]
            if rng.random() < 0.35:
                orients[rng.randrange(len(base))] = rng.randint(0, 5)
            nxt.append((perm, orients, xs))
        pop = nxt

    best_r.compute_time_s = round(time.perf_counter() - t0, 4)
    return best_r


def _box_faces(x, y, z, dx, dy, dz):
    p = [
        (x, y, z), (x + dx, y, z), (x + dx, y + dy, z), (x, y + dy, z),
        (x, y, z + dz), (x + dx, y, z + dz), (x + dx, y + dy, z + dz), (x, y + dy, z + dz),
    ]
    return [
        [p[0], p[1], p[2], p[3]], [p[4], p[5], p[6], p[7]],
        [p[0], p[1], p[5], p[4]], [p[2], p[3], p[7], p[6]],
        [p[1], p[2], p[6], p[5]], [p[4], p[7], p[3], p[0]],
    ]


def plot_container_clean_300dpi(load: ContainerLoad, method_name: str, overall_status: str, total_input_boxes: int, out_png: Path):
    """
    Gambar PNG 300 dpi bersih sesuai spesifikasi:
    - constrained_layout + bbox_inches='tight' (tidak ada judul/teks terpotong)
    - Tanpa label sumbu Z dobel / angka bertumpuk
    - Hanya nomor urut muat pada box (bukan ID panjang)
    - Irisan per lapisan (Lantai, Lapisan 2, ...) menggantikan tampak samping/atas bertumpuk
    - Legenda warna konsisten per jenis box di LUAR area gambar
    - Ringkasan lengkap di bagian atas
    """
    spec = load.spec
    # Group boxes into horizontal layers by base z rounded to 0.10m
    layers_map = defaultdict(list)
    for b in load.placed:
        lid = 1 if b.z < 0.05 else 2
        layers_map[lid].append(b)
    layer_ids = sorted(layers_map.keys())
    n_slices = max(1, len(layer_ids))

    fig = plt.figure(figsize=(16.5, 5.8), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.35, h_pad=0.2, wspace=0.18)
    gs = fig.add_gridspec(1, 1 + n_slices, width_ratios=[1.55] + [1.0] * n_slices)

    # Panel 1: 3D proportional view
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    for b in load.placed:
        col = TYPE_COLORS.get(b.item.label, "#64748b")
        poly = Poly3DCollection(_box_faces(b.x, b.y, b.z, b.dx, b.dy, b.dz), alpha=0.68, edgecolor="#0f172a", linewidths=0.7)
        poly.set_facecolor(col)
        ax3d.add_collection3d(poly)
        cx, cy, cz = b.center
        ax3d.text(cx, cy, cz, str(b.load_seq), fontsize=8, fontweight="bold", ha="center", va="center", color="#ffffff")

    cgx, cgy, cgz = load.cog
    ax3d.scatter([cgx], [cgy], [cgz], color="#111827", edgecolor="#ffffff", s=85, linewidth=1.2, zorder=10)
    ax3d.set_xlim(0, spec.inner_l)
    ax3d.set_ylim(0, spec.inner_w)
    ax3d.set_zlim(0, spec.inner_h)
    ax3d.set_box_aspect((spec.inner_l, spec.inner_w, spec.inner_h))
    ax3d.set_xticks([0, 2, 4, round(spec.inner_l, 1)])
    ax3d.set_yticks([0, 1, round(spec.inner_w, 1)])
    ax3d.set_zticks([0, 1, 2])
    ax3d.set_xlabel("Panjang X (m)", labelpad=8)
    ax3d.set_ylabel("Lebar Y (m)", labelpad=6)
    ax3d.set_zlabel("Z (m)", labelpad=4)
    ax3d.tick_params(labelsize=8)
    ax3d.view_init(elev=22, azim=-122)
    ax3d.set_title("Tampilan 3D (Proporsi Asli)", fontsize=10.5, pad=6)

    # Layer cross-section slices (Lapisan 1 = Lantai, Lapisan 2 = Atas)
    for idx, lid in enumerate(layer_ids):
        ax = fig.add_subplot(gs[0, 1 + idx])
        # Safe CoG zone (40-60% X & Y)
        ax.add_patch(
            mpatches.Rectangle(
                (spec.inner_l * 0.40, spec.inner_w * 0.40),
                spec.inner_l * 0.20,
                spec.inner_w * 0.20,
                facecolor="#dcfce7",
                edgecolor="#16a34a",
                linestyle="--",
                linewidth=1.0,
                alpha=0.7,
            )
        )
        for b in layers_map[lid]:
            col = TYPE_COLORS.get(b.item.label, "#64748b")
            ax.add_patch(
                mpatches.Rectangle((b.x, b.y), b.dx, b.dy, facecolor=col, edgecolor="#0f172a", linewidth=0.9, alpha=0.78)
            )
            ax.text(
                b.x + b.dx / 2, b.y + b.dy / 2,
                str(b.load_seq),
                ha="center", va="center", fontsize=9, fontweight="bold", color="#ffffff",
            )
        # Draw CoG projection on slice
        ax.plot(cgx, cgy, marker="o", color="#111827", markeredgecolor="#ffffff", markersize=7)
        ax.axvline(spec.inner_l, color="#dc2626", linestyle="--", linewidth=1.2)
        ax.set_xlim(0, spec.inner_l + 0.15)
        ax.set_ylim(0, spec.inner_w + 0.10)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Panjang X (m) — pintu di kanan", fontsize=9)
        ax.set_ylabel("Lebar Y (m)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
        title_lbl = "Irisan Lapisan 1 (Lantai)" if lid == 1 else f"Irisan Lapisan {lid} (Atas)"
        ax.set_title(f"{title_lbl} — {len(layers_map[lid])} box", fontsize=10.5, pad=8)

    # Top summary banner
    px, py, pz = load.cog_pct
    status_color = "#15803d" if overall_status == "LOLOS" else "#b91c1c"
    fig.suptitle(
        f"{method_name} — Kontainer {spec.code}   |   Status: {overall_status}\n"
        f"Box termuat: {len(load.placed)}/{total_input_boxes}   ·   "
        f"Volume: {load.volume_pct:.2f}%   ·   Berat: {load.total_weight_kg:.0f} kg ({load.weight_pct:.2f}%)   ·   "
        f"Pusat Gravitasi: X={px:.1f}%, Y={py:.1f}%, Z={pz:.1f}% (wajib X & Y: 40–60%)",
        fontsize=11.5,
        fontweight="bold",
        color=status_color,
    )

    # Legend OUTSIDE plot area (bottom centered)
    handles = [mpatches.Patch(color=col, label=lbl) for lbl, col in TYPE_COLORS.items()]
    handles.append(mpatches.Patch(facecolor="#dcfce7", edgecolor="#16a34a", linestyle="--", label="Zona Aman CoG (40–60%)"))
    handles.append(plt.Line2D([0], [0], marker="o", color="w", label="Pusat Gravitasi (CoG)", markerfacecolor="#111827", markersize=8))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=True, fontsize=8.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def build_interactive_html_with_table(res: PackingResult, overall_status: str, checks: dict, out_html: Path):
    c = res.containers[0]
    payload = {
        "method": res.method,
        "status": overall_status,
        "checks": checks,
        "code": c.spec.code,
        "L": c.spec.inner_l, "W": c.spec.inner_w, "H": c.spec.inner_h,
        "vol_pct": round(c.volume_pct, 2),
        "wt_kg": round(c.total_weight_kg, 1),
        "wt_pct": round(c.weight_pct, 2),
        "cog": [round(v, 3) for v in c.cog],
        "cog_pct": [round(v, 1) for v in c.cog_pct],
        "boxes": [
            {
                "seq": b.load_seq,
                "id": b.item.item_id,
                "label": b.item.label,
                "color": TYPE_COLORS.get(b.item.label, "#64748b"),
                "x": round(b.x, 3), "y": round(b.y, 3), "z": round(b.z, 3),
                "dx": round(b.dx, 3), "dy": round(b.dy, 3), "dz": round(b.dz, 3),
                "wt": b.item.weight_kg,
                "sup": round(b.support_ratio * 100, 0),
                "uo": b.item.unload_order,
            }
            for b in c.placed
        ],
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Susunan 3D Interaktif — {res.method}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; border-bottom: 1px solid #334155; padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
  header h1 {{ font-size: 16px; margin: 0; margin-right: auto; }}
  .pill {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .ok {{ background: #15803d; }} .bad {{ background: #b91c1c; }}
  .layout {{ display: grid; grid-template-columns: 1fr 390px; gap: 0; min-height: 560px; }}
  #wrap {{ background: #020617; position: relative; min-height: 540px; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  aside {{ background: #1e293b; border-left: 1px solid #334155; padding: 16px; display: flex; flex-direction: column; gap: 12px; font-size: 13px; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }}
  button {{ background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 7px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ background: #475569; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; background: #1e293b; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 7px 10px; text-align: left; }}
  th {{ background: #0f172a; color: #cbd5e1; }}
  .tableWrap {{ padding: 18px 20px; }}
  .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }}
</style>
</head>
<body>
<header>
  <h1>{res.method} — Kontainer {c.spec.code}</h1>
  <span>Box: <b>{len(c.placed)}</b></span>
  <span>Volume: <b>{c.volume_pct:.2f}%</b></span>
  <span>Berat: <b>{c.total_weight_kg:.0f} kg ({c.weight_pct:.2f}%)</b></span>
  <span>CoG: <b>X={c.cog_pct[0]:.1f}%, Y={c.cog_pct[1]:.1f}%</b></span>
  <span class="pill {'ok' if overall_status=='LOLOS' else 'bad'}">{overall_status}</span>
</header>
<div class="layout">
  <div id="wrap"><canvas id="cv"></canvas></div>
  <aside>
    <div class="card">
      <div><b>Urutan muat:</b> <span id="stepTxt"></span></div>
      <input type="range" id="slider" min="0" max="{len(c.placed)}" value="{len(c.placed)}" style="width:100%;margin:8px 0;">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
        <button onclick="setStep(step-1)">← Sebelumnya</button>
        <button onclick="setStep(step+1)">Berikutnya →</button>
        <button id="playBtn" onclick="togglePlay()">Putar</button>
        <button onclick="setStep({len(c.placed)})">Tampilkan Semua</button>
      </div>
    </div>
    <div class="card" id="stepInfo">Drag untuk memutar 3D · Scroll untuk zoom.</div>
    <div class="card" id="checkBox"></div>
    <div class="card">
      <b>Legenda Jenis Box</b><br>
      <div style="margin-top:6px;line-height:1.8;">
        <span class="swatch" style="background:#2563eb;"></span>Pallet Berat<br>
        <span class="swatch" style="background:#16a34a;"></span>Kardus Sedang<br>
        <span class="swatch" style="background:#d97706;"></span>Kardus Ringan<br>
        <span class="swatch" style="background:#dc2626;"></span>Fragile (tidak ditumpuk)
      </div>
    </div>
  </aside>
</div>
<div class="tableWrap">
  <h2 style="font-size:15px;margin:0 0 10px;">Tabel Rincian Urutan Muat (Koordinat Asli Algoritma)</h2>
  <table>
    <thead><tr><th>No</th><th>ID</th><th>Jenis</th><th>Ukuran (p×l×t m)</th><th>Berat (kg)</th><th>Posisi (x, y, z m)</th><th>Tumpuan</th></tr></thead>
    <tbody id="tb"></tbody>
  </table>
</div>
<script>
const D = {data_json};
let step = D.boxes.length, yaw = -0.78, pitch = 0.42, zoom = 1.0, drag = false, lx = 0, ly = 0, timer = null;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');

document.getElementById('checkBox').innerHTML = '<b>Audit Kendala:</b><ul style="margin:6px 0 0 16px;padding:0;font-size:12px;">' +
  Object.entries(D.checks).map(([k,[st,msg]]) => `<li><b style="color:${{st==='LOLOS'?'#4ade80':'#f87171'}}">${{st}}</b> — ${{k}}: ${{msg}}</li>`).join('') + '</ul>';

document.getElementById('tb').innerHTML = D.boxes.map(b =>
  `<tr><td><b>${{b.seq}}</b></td><td>${{b.id}}</td><td><span class="swatch" style="background:${{b.color}};"></span>${{b.label}}</td>` +
  `<td>${{b.dx.toFixed(2)}} × ${{b.dy.toFixed(2)}} × ${{b.dz.toFixed(2)}}</td><td>${{b.wt}}</td>` +
  `<td>(${{b.x.toFixed(2)}}, ${{b.y.toFixed(2)}}, ${{b.z.toFixed(2)}})</td><td>${{b.sup}}%</td></tr>`
).join('');

function setStep(v) {{
  step = Math.max(0, Math.min(D.boxes.length, v));
  document.getElementById('slider').value = step;
  document.getElementById('stepTxt').textContent = `${{step}} / ${{D.boxes.length}}`;
  if (step > 0) {{
    const b = D.boxes[step-1];
    document.getElementById('stepInfo').innerHTML = `<b>No. ${{b.seq}} — ${{b.id}} (${{b.label}})</b><br>Ukuran: ${{b.dx}}×${{b.dy}}×${{b.dz}} m<br>Berat: ${{b.wt}} kg · Posisi: (${{b.x}}, ${{b.y}}, ${{b.z}}) m`;
  }} else {{
    document.getElementById('stepInfo').textContent = 'Kontainer kosong.';
  }}
  draw();
}}
function togglePlay() {{
  if (timer) {{ clearInterval(timer); timer = null; document.getElementById('playBtn').textContent = 'Putar'; return; }}
  if (step >= D.boxes.length) step = 0;
  document.getElementById('playBtn').textContent = 'Jeda';
  timer = setInterval(() => {{ if (step >= D.boxes.length) {{ togglePlay(); return; }} setStep(step+1); }}, 500);
}}
document.getElementById('slider').addEventListener('input', e => setStep(+e.target.value));
cv.addEventListener('mousedown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => drag = false);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.2, Math.min(1.4, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY; draw();
}});
cv.addEventListener('wheel', e => {{ e.preventDefault(); zoom = Math.max(0.5, Math.min(2.8, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); draw(); }}, {{passive:false}});
function resize() {{ cv.width = cv.clientWidth; cv.height = cv.clientHeight; draw(); }}
window.addEventListener('resize', resize);

function proj(x, y, z, scale, cx, cy) {{
  const px = x - D.L/2, py = y - D.W/2, pz = z - D.H/2;
  const rx = px*Math.cos(yaw) - py*Math.sin(yaw);
  const ry = px*Math.sin(yaw) + py*Math.cos(yaw);
  const ty = ry*Math.cos(pitch) - pz*Math.sin(pitch);
  const tz = ry*Math.sin(pitch) + pz*Math.cos(pitch);
  return [cx + rx*scale, cy - tz*scale, ty];
}}
function drawBox(x,y,z,dx,dy,dz,color,alpha,stroke,scale,cx,cy,labelTxt) {{
  const v = [[x,y,z],[x+dx,y,z],[x+dx,y+dy,z],[x,y+dy,z],[x,y,z+dz],[x+dx,y,z+dz],[x+dx,y+dy,z+dz],[x,y+dy,z+dz]].map(p=>proj(p[0],p[1],p[2],scale,cx,cy));
  const faces = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[4,7,3,0]];
  const sorted = faces.map(f=>({{f,d:f.reduce((s,i)=>s+v[i][2],0)/4}})).sort((a,b)=>a.d-b.d);
  ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = stroke; ctx.lineWidth = 1;
  for (const {{f}} of sorted) {{
    ctx.beginPath(); ctx.moveTo(v[f[0]][0],v[f[0]][1]);
    for (let k=1;k<4;k++) ctx.lineTo(v[f[k]][0],v[f[k]][1]);
    ctx.closePath();
    if (color) {{ ctx.fillStyle = color; ctx.fill(); }}
    ctx.stroke();
  }}
  ctx.restore();
  if (labelTxt) {{
    const c = proj(x+dx/2, y+dy/2, z+dz/2, scale, cx, cy);
    ctx.fillStyle = '#fff'; ctx.font = 'bold 12px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(labelTxt, c[0], c[1]);
  }}
}}
function draw() {{
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const scale = Math.min(w, h) * 0.56 / Math.max(D.L, D.W, D.H) * zoom;
  const cx = w/2, cy = h/2;
  drawBox(0,0,0,D.L,D.W,D.H,null,0.9,'#64748b',scale,cx,cy,null);
  const vis = D.boxes.slice(0, step).map(b => ({{b, d: proj(b.x+b.dx/2, b.y+b.dy/2, b.z+b.dz/2, scale, cx, cy)[2]}})).sort((a,b)=>a.d-b.d);
  for (const {{b}} of vis) drawBox(b.x,b.y,b.z,b.dx,b.dy,b.dz,b.color,0.78,'#0f172a',scale,cx,cy,String(b.seq));
  const cp = proj(D.cog[0],D.cog[1],D.cog[2],scale,cx,cy);
  ctx.beginPath(); ctx.arc(cp[0],cp[1],6,0,Math.PI*2); ctx.fillStyle='#ef4444'; ctx.fill(); ctx.strokeStyle='#fff'; ctx.lineWidth=1.5; ctx.stroke();
}}
resize(); setStep(D.boxes.length);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main():
    out_dir = Path("runs/packing_fixed")
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = SIMULATION_CONTAINERS["20ft"]  # 5.90 x 2.35 x 2.39, CoG 40-60% X & Y
    items = make_test_boxes()

    results = [
        ("ffd", pack_ffd(items, spec, min_support_ratio=0.80)),
        ("ep", pack_extreme_point(items, spec, min_support_ratio=0.80)),
        ("ga", pack_ga_cog_aware(items, spec, min_support_ratio=0.80, pop_size=24, generations=35, seed=42)),
    ]

    summary = []
    for slug, r in results:
        overall, checks = full_audit(r, min_support_ratio=0.80)
        png_path = out_dir / f"{slug}_20ft_300dpi.png"
        html_path = out_dir / f"{slug}_20ft_interaktif.html"
        plot_container_clean_300dpi(r.containers[0], r.method, overall, len(items), png_path)
        build_interactive_html_with_table(r, overall, checks, html_path)
        c = r.containers[0]
        rec = {
            "metode": r.method,
            "kontainer": spec.code,
            "status": overall,
            "box_termuat": f"{len(c.placed)}/{len(items)}",
            "volume_pct": round(c.volume_pct, 2),
            "berat_kg": round(c.total_weight_kg, 1),
            "berat_pct": round(c.weight_pct, 2),
            "cog_pct": [round(v, 1) for v in c.cog_pct],
            "waktu_s": r.compute_time_s,
            "checks": {k: {"status": v[0], "alasan": v[1]} for k, v in checks.items()},
            "png_300dpi": str(png_path),
            "html_interaktif": str(html_path),
        }
        summary.append(rec)
        print(f"[{overall:5s}] {r.method:<32s} | Vol={c.volume_pct:.2f}% | CoG=({c.cog_pct[0]:.1f}%, {c.cog_pct[1]:.1f}%) | t={r.compute_time_s:.3f}s")

    (out_dir / "hasil_perbandingan.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
