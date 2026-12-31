"""
07_pack_manual_case.py
Uji awal penyusunan 3D dengan KASUS KECIL yang dapat diverifikasi manual oleh manusia:
- 10 kardus valid (campuran 2 urutan bongkar, 1 non-stackable, berbagai berat & ukuran)
- 1 kardus sengaja melebihi tinggi pintu (2.40 m > door_h 2.28 m) untuk membuktikan
  bahwa barang yang tidak muat selalu ditampilkan dengan alasannya.

Membandingkan FFD, Extreme-Point Heuristic, dan Genetic Algorithm pada 20 ft & 40 ft,
lalu menyimpan visualisasi 3D multi-sudut (isometrik, tampak samping, tampak atas + CoG)
dan laporan JSON lengkap.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from container_spec import SIMULATION_CONTAINERS
from pack_3d import (
    CargoItem,
    ContainerLoad,
    PackingResult,
    pack_extreme_point,
    pack_ffd,
    pack_genetic_algorithm,
)


def make_manual_test_case():
    """Kasus kecil berlabel eksplisit SIMULASI_UJI_MANUAL (bukan data lapangan)."""
    return [
        CargoItem("K-01", 1.20, 1.00, 1.00, 180.0, unload_order=2, stackable=True, max_stack_kg=300.0, label="Bongkar ke-2"),
        CargoItem("K-02", 1.20, 1.00, 1.00, 175.0, unload_order=2, stackable=True, max_stack_kg=300.0, label="Bongkar ke-2"),
        CargoItem("K-03", 1.00, 0.80, 0.90, 120.0, unload_order=2, stackable=True, max_stack_kg=200.0, label="Bongkar ke-2"),
        CargoItem("K-04", 1.00, 0.80, 0.90, 115.0, unload_order=2, stackable=True, max_stack_kg=200.0, label="Bongkar ke-2"),
        CargoItem("K-05", 1.20, 1.00, 0.90, 150.0, unload_order=2, stackable=False, max_stack_kg=0.0, label="Fragile"),
        CargoItem("K-06", 1.10, 0.90, 0.85, 140.0, unload_order=1, stackable=True, max_stack_kg=250.0, label="Bongkar ke-1"),
        CargoItem("K-07", 1.10, 0.90, 0.85, 130.0, unload_order=1, stackable=True, max_stack_kg=250.0, label="Bongkar ke-1"),
        CargoItem("K-08", 0.90, 0.80, 0.70, 90.0, unload_order=1, stackable=True, max_stack_kg=180.0, label="Bongkar ke-1"),
        CargoItem("K-09", 0.90, 0.80, 0.70, 85.0, unload_order=1, stackable=True, max_stack_kg=180.0, label="Bongkar ke-1"),
        CargoItem("K-10", 0.80, 0.60, 0.60, 60.0, unload_order=1, stackable=True, max_stack_kg=120.0, label="Bongkar ke-1"),
        # Sengaja lebih tinggi dari pintu (2.40 m > door_h 2.28 m) untuk uji penolakan
        CargoItem("K-OVER", 2.40, 2.40, 2.40, 250.0, unload_order=1, allow_rotation="fixed", label="Uji terlalu tinggi"),
    ]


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


def plot_container_load(load: ContainerLoad, out_path: Path, title_prefix: str):
    spec = load.spec
    fig = plt.figure(figsize=(15, 5.2))
    palette = {1: "#2563eb", 2: "#d97706"}  # biru = bongkar 1 (dekat pintu), oranye = bongkar 2 (belakang)

    # Panel 1: 3D Isometric
    ax1 = fig.add_subplot(131, projection="3d")
    for b in load.placed:
        col = palette.get(b.item.unload_order, "#059669")
        poly = Poly3DCollection(_box_faces(b.x, b.y, b.z, b.dx, b.dy, b.dz), alpha=0.62, edgecolor="#111827", linewidths=0.7)
        poly.set_facecolor(col)
        ax1.add_collection3d(poly)
        cx, cy, cz = b.center
        ax1.text(cx, cy, cz, b.item.item_id, fontsize=6.5, ha="center", va="center", color="#000000")

    cx, cy, cz = load.cog
    ax1.scatter([cx], [cy], [cz], color="#dc2626", s=65, marker="o", label="CoG")
    ax1.set_xlim(0, spec.inner_l)
    ax1.set_ylim(0, spec.inner_w)
    ax1.set_zlim(0, spec.inner_h)
    ax1.set_box_aspect((spec.inner_l, spec.inner_w, spec.inner_h))
    ax1.set_xlabel("X Panjang (m)")
    ax1.set_ylabel("Y Lebar (m)")
    ax1.set_zlabel("Z Tinggi (m)")
    ax1.set_title(f"{title_prefix} — 3D ({spec.code})")

    # Panel 2: Side view (X-Z)
    ax2 = fig.add_subplot(132)
    for b in load.placed:
        col = palette.get(b.item.unload_order, "#059669")
        rect = plt.Rectangle((b.x, b.z), b.dx, b.dz, facecolor=col, edgecolor="#111827", alpha=0.55)
        ax2.add_patch(rect)
        ax2.text(b.x + b.dx / 2, b.z + b.dz / 2, f"{b.load_seq}:{b.item.item_id}", fontsize=6.5, ha="center", va="center")
    ax2.axvline(spec.inner_l, color="#dc2626", linestyle="--", linewidth=1.2, label="Pintu")
    ax2.plot(cx, cz, "ro", markersize=7, label="CoG")
    ax2.set_xlim(0, spec.inner_l + 0.15)
    ax2.set_ylim(0, spec.inner_h + 0.15)
    ax2.set_xlabel("X Panjang (m)  [0=belakang, kanan=pintu]")
    ax2.set_ylabel("Z Tinggi (m)")
    ax2.set_title("Tampak Samping (Urutan Muat)")
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(alpha=0.3)

    # Panel 3: Top view (X-Y) + CoG safe box
    ax3 = fig.add_subplot(133)
    sx0 = spec.inner_l * spec.cog_x_min_pct / 100.0
    sx1 = spec.inner_l * spec.cog_x_max_pct / 100.0
    sy0 = spec.inner_w * spec.cog_y_min_pct / 100.0
    sy1 = spec.inner_w * spec.cog_y_max_pct / 100.0
    safe_rect = plt.Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, facecolor="#bbf7d0", edgecolor="#16a34a", linestyle="--", alpha=0.4, label="Zona aman CoG")
    ax3.add_patch(safe_rect)
    for b in load.placed:
        col = palette.get(b.item.unload_order, "#059669")
        rect = plt.Rectangle((b.x, b.y), b.dx, b.dy, facecolor=col, edgecolor="#111827", alpha=0.45)
        ax3.add_patch(rect)
        ax3.text(b.x + b.dx / 2, b.y + b.dy / 2, b.item.item_id, fontsize=6.5, ha="center", va="center")
    ax3.plot(cx, cy, "ro", markersize=7, label=f"CoG ({load.cog_pct[0]:.1f}%, {load.cog_pct[1]:.1f}%)")
    ax3.set_xlim(0, spec.inner_l + 0.15)
    ax3.set_ylim(0, spec.inner_w + 0.15)
    ax3.set_xlabel("X Panjang (m)")
    ax3.set_ylabel("Y Lebar (m)")
    ax3.set_title(f"Tampak Atas — Vol {load.volume_pct:.1f}% | Berat {load.weight_pct:.2f}%")
    ax3.legend(fontsize=7, loc="upper right")
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def serialize_result(res: PackingResult) -> dict:
    return {
        "method": res.method,
        "container_type": res.container_type,
        "n_containers": res.n_containers,
        "constraints_ok": res.constraints_ok,
        "constraint_violations": res.constraint_violations,
        "avg_volume_pct": round(res.avg_volume_pct, 2),
        "total_cost": res.total_cost,
        "cost_note": "Tidak dihitung (tarif belum diinput pengguna)" if res.total_cost is None else "Dihitung dari tarif pengguna",
        "compute_time_s": res.compute_time_s,
        "is_optimal_claim": res.is_optimal_claim,
        "unfitted": [{"item_id": it.item_id, "reason": r} for it, r in res.unfitted],
        "containers": [
            {
                "container_idx": c.container_idx,
                "volume_pct": round(c.volume_pct, 2),
                "weight_kg": round(c.total_weight_kg, 2),
                "weight_pct": round(c.weight_pct, 2),
                "cog_m": [round(v, 3) for v in c.cog],
                "cog_pct": [round(v, 1) for v in c.cog_pct],
                "cog_within_bounds": c.cog_within_bounds(),
                "csc_verified": c.spec.csc_verified,
                "loading_sequence": [
                    {
                        "seq": b.load_seq,
                        "item_id": b.item.item_id,
                        "unload_order": b.item.unload_order,
                        "pos_xyz_m": [round(b.x, 3), round(b.y, 3), round(b.z, 3)],
                        "dim_dxdydz_m": [round(b.dx, 3), round(b.dy, 3), round(b.dz, 3)],
                        "weight_kg": b.item.weight_kg,
                        "support_ratio": round(b.support_ratio, 2),
                    }
                    for b in c.placed
                ],
            }
            for c in res.containers
        ],
    }


def main():
    out_dir = Path("runs/packing_manual_case")
    out_dir.mkdir(parents=True, exist_ok=True)
    items = make_manual_test_case()

    all_results = []
    for c_key in ("20ft", "40ft"):
        spec = SIMULATION_CONTAINERS[c_key]
        for fn in (pack_ffd, pack_extreme_point, pack_genetic_algorithm):
            res = fn(items, spec)
            all_results.append(res)

    # Sort by selection rule: constraints_ok DESC, unfitted ASC, n_containers ASC, avg_volume_pct DESC
    ranked = sorted(
        all_results,
        key=lambda r: (
            not r.constraints_ok,
            len(r.unfitted),
            r.n_containers,
            r.total_cost if r.total_cost is not None else 0.0,
            -r.avg_volume_pct,
        ),
    )

    best = ranked[0]
    for c in best.containers:
        plot_container_load(
            c,
            out_dir / f"best_{best.container_type}_C{c.container_idx}.png",
            f"{best.method}",
        )
    # Also save 20ft vs 40ft EP visualizations for quick visual comparison
    for r in all_results:
        if r.method == "Extreme-Point Heuristic" and r.containers:
            plot_container_load(
                r.containers[0],
                out_dir / f"ep_{r.container_type}_C1.png",
                f"EP {r.container_type}",
            )

    summary = {
        "note": "SIMULASI_UJI_MANUAL untuk verifikasi logika & kendala 3D (bukan data/tarif nyata).",
        "jumlah_item_input": len(items),
        "selection_rule": "constraints_ok -> fewest unfitted -> fewest containers -> lowest cost (jika tarif diinput) -> highest volume %",
        "terbaik": {
            "method": best.method,
            "container_type": best.container_type,
            "n_containers": best.n_containers,
            "constraints_ok": best.constraints_ok,
            "avg_volume_pct": round(best.avg_volume_pct, 2),
            "unfitted_count": len(best.unfitted),
        },
        "perbandingan": [serialize_result(r) for r in ranked],
    }
    (out_dir / "packing_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== PERBANDINGAN METODE (KASUS UJI MANUAL) ===")
    for r in ranked:
        print(
            f"  {r.container_type:4s} | {r.method:<35s} | C={r.n_containers} | "
            f"OK={str(r.constraints_ok):<5s} | Unfit={len(r.unfitted)} | "
            f"Vol={r.avg_volume_pct:5.2f}% | t={r.compute_time_s:.4f}s | viol={len(r.constraint_violations)}"
        )
    print("\nBarang tidak muat pada kandidat terbaik:")
    for it, reason in best.unfitted:
        print(f"  - {it.item_id}: {reason}")
    print(f"\nLaporan & visualisasi 3D disimpan di: {out_dir}")


if __name__ == "__main__":
    main()
