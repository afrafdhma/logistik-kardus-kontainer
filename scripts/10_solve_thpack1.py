"""
10_solve_thpack1.py
Mengunduh (bila belum ada) dan menyelesaikan Problem #1 dari benchmark publik
OR-Library `thpack1.txt` (Bischoff & Ratcliff, 1995 — Container Loading Problem).

Sumber : https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/thpack1.txt
Catatan: Benchmark thpack1 HANYA memuat dimensi, orientasi, dan jumlah kardus
         (TANPA berat kg dan TANPA tarif). Oleh karena itu:
         - Berat diset 0.0 kg (tidak ditebak!) -> mode geometri murni (CoG berat tidak dihitung).
         - Tarif diset None (biaya tidak dihitung).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from container_spec import ContainerSpec, SIMULATION_CONTAINERS
from pack_3d import (
    CargoItem,
    ContainerLoad,
    PackingResult,
    pack_extreme_point,
    pack_ffd,
    pack_genetic_algorithm,
    pack_with_order,
)

URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/thpack1.txt"


def parse_thpack_problem(path: Path, problem_idx: int = 1):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pos = 1  # skip total count
    while pos < len(lines):
        pid, seed = map(int, lines[pos].split())
        pos += 1
        cl, cw, ch = map(float, lines[pos].split())
        pos += 1
        n_types = int(lines[pos])
        pos += 1
        box_types = []
        for _ in range(n_types):
            vals = list(map(int, lines[pos].split()))
            pos += 1
            btype, bl, fl, bw, fw, bh, fh, qty = vals
            # Map OR-Library orientation flags (axis allowed to be vertical)
            if fl == 1 and fw == 1 and fh == 1:
                allow = "all"
            elif fh == 1 and fl == 0 and fw == 0:
                allow = "upright_only"
            else:
                # For fl/fw flags where 2 axes allowed, keep upright_only/all conservatively
                allow = "all" if (fl + fw + fh) >= 2 else "upright_only"
            box_types.append(
                {
                    "type_id": btype,
                    "length_cm": bl,
                    "width_cm": bw,
                    "height_cm": bh,
                    "flags_lwh": [fl, fw, fh],
                    "allow_rotation": allow,
                    "qty": qty,
                }
            )
        if pid == problem_idx:
            return {
                "problem_id": pid,
                "seed": seed,
                "container_cm": [cl, cw, ch],
                "box_types": box_types,
            }
    raise ValueError(f"Problem {problem_idx} tidak ditemukan di {path}")


def expand_items(problem: dict):
    items = []
    for bt in problem["box_types"]:
        for k in range(1, bt["qty"] + 1):
            items.append(
                CargoItem(
                    item_id=f"T{bt['type_id']}-{k:02d}",
                    length_m=bt["length_cm"] / 100.0,
                    width_m=bt["width_cm"] / 100.0,
                    height_m=bt["height_cm"] / 100.0,
                    weight_kg=0.0,  # TIDAK ADA berat di thpack1 (jangan ditebak!)
                    unload_order=1, # single-stop benchmark
                    allow_rotation=bt["allow_rotation"],
                    stackable=True,
                    max_stack_kg=999999.0,
                    label=f"T{bt['type_id']}",
                )
            )
    return items


def _box_faces(x, y, z, dx, dy, dz):
    p = [
        (x, y, z),
        (x + dx, y, z),
        (x + dx, y + dy, z),
        (x, y + dy, z),
        (x, y, z + dz),
        (x + dx, y, z + dz),
        (x + dx, y + dy, z + dz),
        (x, y + dy, z + dz),
    ]
    return [
        [p[0], p[1], p[2], p[3]],
        [p[4], p[5], p[6], p[7]],
        [p[0], p[1], p[5], p[4]],
        [p[2], p[3], p[7], p[6]],
        [p[1], p[2], p[6], p[5]],
        [p[4], p[7], p[3], p[0]],
    ]


def plot_thpack_layout(load: ContainerLoad, out_path: Path, method_name: str, total_items: int):
    spec = load.spec
    colors = {"T1": "#2563eb", "T2": "#16a34a", "T3": "#d97706"}
    fig = plt.figure(figsize=(16, 5.5))

    # 3D isometric
    ax1 = fig.add_subplot(131, projection="3d")
    for b in load.placed:
        col = colors.get(b.item.label, "#6b7280")
        poly = Poly3DCollection(_box_faces(b.x, b.y, b.z, b.dx, b.dy, b.dz), alpha=0.68, edgecolor="#111827", linewidths=0.45)
        poly.set_facecolor(col)
        ax1.add_collection3d(poly)
    ax1.set_xlim(0, spec.inner_l)
    ax1.set_ylim(0, spec.inner_w)
    ax1.set_zlim(0, spec.inner_h)
    ax1.set_box_aspect((spec.inner_l, spec.inner_w, spec.inner_h))
    ax1.set_xlabel("X Panjang (m)")
    ax1.set_ylabel("Y Lebar (m)")
    ax1.set_zlabel("Z Tinggi (m)")
    ax1.set_title(f"{method_name}\n3D Layout ({len(load.placed)}/{total_items} kardus, {load.volume_pct:.2f}% vol)")

    # Side view X-Z
    ax2 = fig.add_subplot(132)
    for b in load.placed:
        col = colors.get(b.item.label, "#6b7280")
        ax2.add_patch(plt.Rectangle((b.x, b.z), b.dx, b.dz, facecolor=col, edgecolor="#111827", linewidth=0.5, alpha=0.55))
    ax2.axvline(spec.inner_l, color="#dc2626", linestyle="--", linewidth=1.2, label="Pintu")
    ax2.set_xlim(0, spec.inner_l + 0.15)
    ax2.set_ylim(0, spec.inner_h + 0.12)
    ax2.set_xlabel("X Panjang (m)  [0=belakang, kanan=pintu]")
    ax2.set_ylabel("Z Tinggi (m)")
    ax2.set_title("Tampak Samping (X–Z)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # Top view X-Y
    ax3 = fig.add_subplot(133)
    for b in load.placed:
        col = colors.get(b.item.label, "#6b7280")
        ax3.add_patch(plt.Rectangle((b.x, b.y), b.dx, b.dy, facecolor=col, edgecolor="#111827", linewidth=0.5, alpha=0.45))
    # Legend patches
    for lbl, col in colors.items():
        cnt = sum(1 for b in load.placed if b.item.label == lbl)
        ax3.add_patch(plt.Rectangle((-10, -10), 1, 1, facecolor=col, edgecolor="#111827", label=f"{lbl} ({cnt} dus)"))
    ax3.set_xlim(0, spec.inner_l + 0.15)
    ax3.set_ylim(0, spec.inner_w + 0.12)
    ax3.set_xlabel("X Panjang (m)")
    ax3.set_ylabel("Y Lebar (m)")
    ax3.set_title(f"Tampak Atas (X–Y) — Kontainer {spec.code}")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    bench_path = Path("data/benchmarks/thpack1.txt")
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    if not bench_path.exists():
        print(f"Mengunduh benchmark OR-Library: {URL}")
        r = requests.get(URL, timeout=20)
        r.raise_for_status()
        bench_path.write_text(r.text, encoding="utf-8")

    prob = parse_thpack_problem(bench_path, problem_idx=1)
    items = expand_items(prob)
    cl, cw, ch = prob["container_cm"]

    # Geometric-only spec matching exact thpack1 Problem #1 interior
    spec_20ft_bench = ContainerSpec(
        code="20ft_thpack1",
        teu=1,
        inner_l=cl / 100.0,
        inner_w=cw / 100.0,
        inner_h=ch / 100.0,
        door_w=cw / 100.0,
        door_h=ch / 100.0,
        max_payload_kg=999999.0,  # mode geometri murni (berat tidak ada di thpack1)
        cog_x_min_pct=0.0,
        cog_x_max_pct=100.0,
        cog_y_min_pct=0.0,
        cog_y_max_pct=100.0,
        csc_verified=False,
        tarif=None,
        sumber_spec=URL,
    )

    total_cargo_vol = sum(it.volume_m3 for it in items)
    print(f"Problem #1 thpack1: {len(items)} kardus, total volume kardus = {total_cargo_vol:.2f} m³")
    print(f"Volume kontainer 20ft thpack1 ({cl/100:.2f}x{cw/100:.2f}x{ch/100:.2f} m) = {spec_20ft_bench.volume_m3:.2f} m³")
    print(f"Rasio volume teoritis (kardus/kontainer) = {total_cargo_vol / spec_20ft_bench.volume_m3 * 100:.2f}%\n")

    results = [
        pack_ffd(items, spec_20ft_bench, min_support_ratio=0.80),
        pack_extreme_point(items, spec_20ft_bench, min_support_ratio=0.80),
        pack_genetic_algorithm(items, spec_20ft_bench, min_support_ratio=0.80, pop_size=14, generations=18, seed=42),
    ]

    # Pick best by: constraints_ok -> fewest containers -> highest volume in container 1
    ranked = sorted(
        results,
        key=lambda r: (
            not r.constraints_ok,
            len(r.unfitted),
            r.n_containers,
            -r.containers[0].volume_pct if r.containers else 0.0,
        ),
    )

    best = ranked[0]
    out_dir = Path("runs/benchmark_thpack1")
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in best.containers:
        plot_thpack_layout(
            c,
            out_dir / f"best_thpack1_C{c.container_idx}.png",
            best.method,
            len(items),
        )

    # Also test same 112 cartons in a 40ft container with Extreme-Point for comparison
    spec_40ft_geom = ContainerSpec(
        code="40ft_geom",
        teu=2,
        inner_l=12.03,
        inner_w=2.35,
        inner_h=2.39,
        door_w=2.34,
        door_h=2.28,
        max_payload_kg=999999.0,
        cog_x_min_pct=0.0,
        cog_x_max_pct=100.0,
        cog_y_min_pct=0.0,
        cog_y_max_pct=100.0,
        csc_verified=False,
        tarif=None,
        sumber_spec="SIMULASI_DEFAULT_BUKAN_PELAT_CSC",
    )
    res_40ft = pack_extreme_point(items, spec_40ft_geom, min_support_ratio=0.80)
    if res_40ft.containers:
        plot_thpack_layout(res_40ft.containers[0], out_dir / "ep_40ft_C1.png", "Extreme-Point (40ft)", len(items))

    print("=== PERBANDINGAN METODE PADA THPACK1 PROBLEM #1 (20 ft) ===")
    for r in ranked:
        c_vols = [round(c.volume_pct, 2) for c in r.containers]
        c_cnts = [len(c.placed) for c in r.containers]
        print(
            f"  {r.method:<35s} | C={r.n_containers} | OK={str(r.constraints_ok):<5s} | "
            f"Unfit={len(r.unfitted)} | Kardus/C={c_cnts} | Vol%/C={c_vols} | t={r.compute_time_s:.3f}s"
        )
    print(
        f"  {'Extreme-Point (pembanding 40ft)':<35s} | C={res_40ft.n_containers} | OK={str(res_40ft.constraints_ok):<5s} | "
        f"Unfit={len(res_40ft.unfitted)} | Kardus/C={[len(c.placed) for c in res_40ft.containers]} | "
        f"Vol%/C={[round(c.volume_pct, 2) for c in res_40ft.containers]} | t={res_40ft.compute_time_s:.3f}s"
    )

    summary = {
        "source": URL,
        "problem": prob,
        "note": "Mode geometri murni: thpack1 tidak menyediakan berat (kg) atau tarif kontainer.",
        "total_items": len(items),
        "total_cargo_volume_m3": round(total_cargo_vol, 3),
        "container_20ft_volume_m3": round(spec_20ft_bench.volume_m3, 3),
        "best_method": best.method,
        "is_optimal_claim": False,
        "results_20ft": [
            {
                "method": r.method,
                "n_containers": r.n_containers,
                "constraints_ok": r.constraints_ok,
                "unfitted_count": len(r.unfitted),
                "compute_time_s": r.compute_time_s,
                "containers": [
                    {
                        "container_idx": c.container_idx,
                        "n_boxes": len(c.placed),
                        "volume_pct": round(c.volume_pct, 2),
                        "volume_m3": round(c.total_volume_m3, 3),
                    }
                    for c in r.containers
                ],
            }
            for r in ranked
        ],
        "comparison_40ft_ep": {
            "n_containers": res_40ft.n_containers,
            "volume_pct": round(res_40ft.containers[0].volume_pct, 2) if res_40ft.containers else 0.0,
            "n_boxes": len(res_40ft.containers[0].placed) if res_40ft.containers else 0,
            "compute_time_s": res_40ft.compute_time_s,
        },
        "best_loading_sequence_sample": [
            {
                "container": c.container_idx,
                "seq": b.load_seq,
                "item_id": b.item.item_id,
                "pos_xyz_m": [round(b.x, 3), round(b.y, 3), round(b.z, 3)],
                "dim_dxdydz_m": [round(b.dx, 3), round(b.dy, 3), round(b.dz, 3)],
                "support_ratio": round(b.support_ratio, 2),
            }
            for c in best.containers
            for b in c.placed
        ],
    }
    (out_dir / "thpack1_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nVisualisasi 3D & laporan disimpan di: {out_dir}")


if __name__ == "__main__":
    main()
