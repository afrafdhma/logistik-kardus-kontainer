"""
pack_3d.py
Mesin penyusunan muatan kontainer 3D (20 ft / 40 ft) dengan pemeriksaan kendala lengkap:
1. Tidak tumpang tindih (AABB eksak)
2. Muat lewat bukaan pintu kontainer
3. Orientasi yang diizinkan (upright_only = 2 rotasi vertikal, all = 6 rotasi)
4. Batas tumpukan (stackable & max_stack_kg di atas setiap kardus)
5. Tumpuan stabil (rasio luas dasar tertumpu >= min_support_ratio, default 0.80)
6. Urutan bongkar (LIFO: unload_order lebih besar dimuat DULU di belakang x=0;
   unload_order=1 dimuat TERAKHIR di dekat pintu x=inner_l)
7. Payload maksimum kontainer
8. Pusat gravitasi (CoG) dalam batas aman yang dikonfigurasi

Membandingkan 3 metode:
- First-Fit Decreasing (FFD)
- Extreme-Point Heuristic (EP)
- Genetic Algorithm (GA) — metaheuristik, BUKAN klaim optimal global!

Aturan pemilihan:
Semua kendala terpenuhi -> jumlah kontainer paling sedikit -> biaya terendah
(HANYA bila tarif diinput pengguna) -> utilisasi volume tertinggi.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from container_spec import ContainerSpec

EPS = 1e-6


@dataclass
class CargoItem:
    item_id: str
    length_m: float  # p
    width_m: float   # l
    height_m: float  # t
    weight_kg: float # wajib dari timbangan/dokumen, bukan tebakan foto
    unload_order: int = 1  # 1 = bongkar paling awal (dekat pintu), angka besar = bongkar belakangan (dalam)
    allow_rotation: str = "upright_only"  # "upright_only" | "all" | "fixed"
    stackable: bool = True
    max_stack_kg: float = 500.0  # beban maksimum yang boleh ditumpuk DI ATAS kardus ini
    label: str = ""

    @property
    def volume_m3(self) -> float:
        return self.length_m * self.width_m * self.height_m


@dataclass
class PlacedBox:
    item: CargoItem
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    load_seq: int
    support_ratio: float
    orientation_idx: int

    @property
    def x2(self) -> float:
        return self.x + self.dx

    @property
    def y2(self) -> float:
        return self.y + self.dy

    @property
    def z2(self) -> float:
        return self.z + self.dz

    @property
    def center(self) -> Tuple[float, float, float]:
        return (self.x + self.dx / 2.0, self.y + self.dy / 2.0, self.z + self.dz / 2.0)


@dataclass
class ContainerLoad:
    container_idx: int
    spec: ContainerSpec
    placed: List[PlacedBox] = field(default_factory=list)
    total_weight_kg: float = 0.0
    total_volume_m3: float = 0.0

    @property
    def volume_pct(self) -> float:
        return (self.total_volume_m3 / self.spec.volume_m3) * 100.0 if self.spec.volume_m3 > 0 else 0.0

    @property
    def weight_pct(self) -> float:
        return (self.total_weight_kg / self.spec.max_payload_kg) * 100.0 if self.spec.max_payload_kg > 0 else 0.0

    @property
    def cog(self) -> Tuple[float, float, float]:
        if not self.placed or self.total_weight_kg <= 0:
            return (0.0, 0.0, 0.0)
        wx = sum(b.item.weight_kg * b.center[0] for b in self.placed)
        wy = sum(b.item.weight_kg * b.center[1] for b in self.placed)
        wz = sum(b.item.weight_kg * b.center[2] for b in self.placed)
        return (wx / self.total_weight_kg, wy / self.total_weight_kg, wz / self.total_weight_kg)

    @property
    def cog_pct(self) -> Tuple[float, float, float]:
        cx, cy, cz = self.cog
        return (
            cx / self.spec.inner_l * 100.0,
            cy / self.spec.inner_w * 100.0,
            cz / self.spec.inner_h * 100.0,
        )

    def cog_within_bounds(self) -> bool:
        if not self.placed:
            return True
        px, py, _ = self.cog_pct
        return (
            self.spec.cog_x_min_pct <= px <= self.spec.cog_x_max_pct
            and self.spec.cog_y_min_pct <= py <= self.spec.cog_y_max_pct
        )


@dataclass
class PackingResult:
    method: str
    container_type: str
    containers: List[ContainerLoad]
    unfitted: List[Tuple[CargoItem, str]]
    constraints_ok: bool
    constraint_violations: List[str]
    compute_time_s: float
    total_cost: Optional[float]
    is_optimal_claim: bool = False  # selalu False untuk heuristik/metaheuristik

    @property
    def n_containers(self) -> int:
        return len(self.containers)

    @property
    def avg_volume_pct(self) -> float:
        if not self.containers:
            return 0.0
        return sum(c.volume_pct for c in self.containers) / len(self.containers)


def allowed_orientations(item: CargoItem) -> List[Tuple[float, float, float]]:
    p, l, t = item.length_m, item.width_m, item.height_m
    if item.allow_rotation == "fixed":
        cands = [(p, l, t)]
    elif item.allow_rotation == "upright_only":
        cands = [(p, l, t), (l, p, t)]
    else:  # "all"
        cands = [
            (p, l, t),
            (l, p, t),
            (p, t, l),
            (t, p, l),
            (l, t, p),
            (t, l, p),
        ]
    # Deduplicate while preserving order
    unique = []
    for c in cands:
        if not any(all(abs(c[k] - u[k]) < EPS for k in range(3)) for u in unique):
            unique.append(c)
    return unique


def fits_through_door(dx: float, dy: float, dz: float, spec: ContainerSpec) -> bool:
    """Kotak muat lewat pintu jika salah satu orientasi penampangnya <= (door_w, door_h)."""
    dims = (dx, dy, dz)
    pairs = [
        (dims[1], dims[2]),
        (dims[0], dims[2]),
        (dims[0], dims[1]),
    ]
    for a, b in pairs:
        if (a <= spec.door_w + EPS and b <= spec.door_h + EPS) or (
            b <= spec.door_w + EPS and a <= spec.door_h + EPS
        ):
            return True
    return False


def rects_overlap_area(ax1: float, ay1: float, ax2: float, ay2: float, bx1: float, by1: float, bx2: float, by2: float) -> float:
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 - ix1 <= EPS or iy2 - iy1 <= EPS:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def boxes_overlap_3d(x: float, y: float, z: float, dx: float, dy: float, dz: float, b: PlacedBox) -> bool:
    return (
        x < b.x2 - EPS
        and x + dx > b.x + EPS
        and y < b.y2 - EPS
        and y + dy > b.y + EPS
        and z < b.z2 - EPS
        and z + dz > b.z + EPS
    )


def compute_support_and_stack_ok(
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    weight_kg: float,
    load: ContainerLoad,
    min_support_ratio: float,
) -> Tuple[bool, float, str]:
    """Memeriksa tumpuan dasar >= min_support_ratio & batas stackable/max_stack_kg."""
    if z <= EPS:
        return True, 1.0, ""
    base_area = dx * dy
    supported_area = 0.0
    supporters: List[Tuple[PlacedBox, float]] = []
    for b in load.placed:
        if abs(b.z2 - z) <= 1e-4:
            ov = rects_overlap_area(x, y, x + dx, y + dy, b.x, b.y, b.x2, b.y2)
            if ov > EPS:
                if not b.item.stackable:
                    return False, 0.0, "non_stackable_below"
                supported_area += ov
                supporters.append((b, ov))
    ratio = supported_area / base_area if base_area > 0 else 0.0
    if ratio + EPS < min_support_ratio:
        return False, ratio, f"support_low({ratio:.2f})"

    # Distribute new box weight proportionally to supporting contact areas
    for b, ov in supporters:
        existing_load = 0.0
        for other in load.placed:
            if other.z >= b.z2 - 1e-4:
                ov_o = rects_overlap_area(b.x, b.y, b.x2, b.y2, other.x, other.y, other.x2, other.y2)
                if ov_o > EPS:
                    # approximate share of other's weight resting on b
                    other_base = other.dx * other.dy
                    existing_load += other.item.weight_kg * (ov_o / other_base)
        added_share = weight_kg * (ov / supported_area)
        if existing_load + added_share > b.item.max_stack_kg + EPS:
            return False, ratio, "max_stack_exceeded"

    return True, ratio, ""


def can_place_at(
    item: CargoItem,
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    dz: float,
    load: ContainerLoad,
    min_support_ratio: float,
    enforce_lifo: bool,
) -> Tuple[bool, float]:
    spec = load.spec
    if x < -EPS or y < -EPS or z < -EPS:
        return False, 0.0
    if x + dx > spec.inner_l + EPS or y + dy > spec.inner_w + EPS or z + dz > spec.inner_h + EPS:
        return False, 0.0
    if load.total_weight_kg + item.weight_kg > spec.max_payload_kg + EPS:
        return False, 0.0
    if not fits_through_door(dx, dy, dz, spec):
        return False, 0.0
    for b in load.placed:
        if boxes_overlap_3d(x, y, z, dx, dy, dz, b):
            return False, 0.0
    # LIFO unloading constraint: items with smaller unload_order (unloaded earlier)
    # must NOT sit behind (smaller x2) items with larger unload_order that block them.
    if enforce_lifo:
        for b in load.placed:
            if b.item.unload_order < item.unload_order and b.x < x + dx - EPS:
                # only conflict if they overlap in Y or Z corridor toward door
                if y < b.y2 - EPS and y + dy > b.y + EPS:
                    return False, 0.0
    sup_ok, ratio, _ = compute_support_and_stack_ok(
        x, y, z, dx, dy, item.weight_kg, load, min_support_ratio
    )
    return sup_ok, ratio


def verify_solution_constraints(
    containers: List[ContainerLoad], min_support_ratio: float = 0.80
) -> List[str]:
    violations = []
    for c in containers:
        if c.total_weight_kg > c.spec.max_payload_kg + EPS:
            violations.append(f"C{c.container_idx}: payload {c.total_weight_kg:.1f} > {c.spec.max_payload_kg:.1f} kg")
        if not c.cog_within_bounds():
            px, py, _ = c.cog_pct
            violations.append(
                f"C{c.container_idx}: CoG di luar batas (x={px:.1f}% [{c.spec.cog_x_min_pct}-{c.spec.cog_x_max_pct}%], "
                f"y={py:.1f}% [{c.spec.cog_y_min_pct}-{c.spec.cog_y_max_pct}%])"
            )
        for i, a in enumerate(c.placed):
            if a.x < -EPS or a.y < -EPS or a.z < -EPS or a.x2 > c.spec.inner_l + EPS or a.y2 > c.spec.inner_w + EPS or a.z2 > c.spec.inner_h + EPS:
                violations.append(f"C{c.container_idx}/{a.item.item_id}: keluar batas kontainer")
            if not fits_through_door(a.dx, a.dy, a.dz, c.spec):
                violations.append(f"C{c.container_idx}/{a.item.item_id}: tidak muat lewat pintu")
            if a.support_ratio + EPS < min_support_ratio:
                violations.append(f"C{c.container_idx}/{a.item.item_id}: tumpuan {a.support_ratio:.2f} < {min_support_ratio}")
            for b in c.placed[i + 1 :]:
                if boxes_overlap_3d(a.x, a.y, a.z, a.dx, a.dy, a.dz, b):
                    violations.append(f"C{c.container_idx}: overlap {a.item.item_id} & {b.item.item_id}")
    return violations


def item_individually_valid(item: CargoItem, spec: ContainerSpec) -> Tuple[bool, str]:
    if item.weight_kg > spec.max_payload_kg + EPS:
        return False, f"berat {item.weight_kg} kg > payload kontainer {spec.max_payload_kg} kg"
    orients = allowed_orientations(item)
    for dx, dy, dz in orients:
        if (
            dx <= spec.inner_l + EPS
            and dy <= spec.inner_w + EPS
            and dz <= spec.inner_h + EPS
            and fits_through_door(dx, dy, dz, spec)
        ):
            return True, ""
    return False, f"dimensi ({item.length_m}x{item.width_m}x{item.height_m} m) tidak muat di dalam / pintu {spec.code}"


def _extreme_points(load: ContainerLoad) -> List[Tuple[float, float, float]]:
    pts = {(0.0, 0.0, 0.0)}
    for b in load.placed:
        pts.add((round(b.x2, 4), round(b.y, 4), round(b.z, 4)))
        pts.add((round(b.x, 4), round(b.y2, 4), round(b.z, 4)))
        pts.add((round(b.x, 4), round(b.y, 4), round(b.z2, 4)))
    # Prefer back wall (small x), bottom (small z), left (small y)
    return sorted(pts, key=lambda p: (p[0], p[2], p[1]))


def _ffd_candidate_points(load: ContainerLoad) -> List[Tuple[float, float, float]]:
    # Classic layer-by-layer grid points derived from placed boxes
    xs = sorted({0.0} | {round(b.x2, 4) for b in load.placed})
    ys = sorted({0.0} | {round(b.y2, 4) for b in load.placed})
    zs = sorted({0.0} | {round(b.z2, 4) for b in load.placed})
    return [(x, y, z) for x in xs for z in zs for y in ys]


def pack_with_order(
    items: Sequence[CargoItem],
    spec: ContainerSpec,
    method_name: str,
    use_extreme_points: bool,
    orient_choices: Optional[Sequence[int]] = None,
    min_support_ratio: float = 0.80,
    enforce_lifo: bool = True,
) -> PackingResult:
    t0 = time.perf_counter()
    containers: List[ContainerLoad] = []
    unfitted: List[Tuple[CargoItem, str]] = []

    for idx, item in enumerate(items):
        valid, reason = item_individually_valid(item, spec)
        if not valid:
            unfitted.append((item, reason))
            continue

        orients = allowed_orientations(item)
        if orient_choices is not None:
            preferred = orient_choices[idx] % len(orients)
            orient_order = [preferred] + [k for k in range(len(orients)) if k != preferred]
        else:
            orient_order = list(range(len(orients)))

        placed_flag = False
        # Try existing containers first (First-Fit)
        for load in containers:
            pts = _extreme_points(load) if use_extreme_points else _ffd_candidate_points(load)
            best_pos = None
            for pt in pts:
                px, py, pz = pt
                for oi in orient_order:
                    dx, dy, dz = orients[oi]
                    ok, sup_ratio = can_place_at(
                        item, px, py, pz, dx, dy, dz, load, min_support_ratio, enforce_lifo
                    )
                    if ok:
                        best_pos = (px, py, pz, dx, dy, dz, sup_ratio, oi)
                        break
                if best_pos is not None:
                    break
            if best_pos is not None:
                px, py, pz, dx, dy, dz, sup_ratio, oi = best_pos
                load.placed.append(
                    PlacedBox(item, px, py, pz, dx, dy, dz, len(load.placed) + 1, sup_ratio, oi)
                )
                load.total_weight_kg += item.weight_kg
                load.total_volume_m3 += item.volume_m3
                placed_flag = True
                break

        if not placed_flag:
            new_load = ContainerLoad(container_idx=len(containers) + 1, spec=spec)
            for oi in orient_order:
                dx, dy, dz = orients[oi]
                ok, sup_ratio = can_place_at(
                    item, 0.0, 0.0, 0.0, dx, dy, dz, new_load, min_support_ratio, enforce_lifo
                )
                if ok:
                    new_load.placed.append(
                        PlacedBox(item, 0.0, 0.0, 0.0, dx, dy, dz, 1, sup_ratio, oi)
                    )
                    new_load.total_weight_kg += item.weight_kg
                    new_load.total_volume_m3 += item.volume_m3
                    containers.append(new_load)
                    placed_flag = True
                    break
            if not placed_flag:
                unfitted.append((item, "tidak ada posisi valid memenuhi seluruh kendala"))

    violations = verify_solution_constraints(containers, min_support_ratio=min_support_ratio)
    total_cost = None
    if spec.tarif is not None:
        total_cost = spec.tarif * len(containers)
    dt = time.perf_counter() - t0
    return PackingResult(
        method=method_name,
        container_type=spec.code,
        containers=containers,
        unfitted=unfitted,
        constraints_ok=(len(violations) == 0),
        constraint_violations=violations,
        compute_time_s=round(dt, 4),
        total_cost=total_cost,
        is_optimal_claim=False,
    )


def pack_ffd(items: Sequence[CargoItem], spec: ContainerSpec, min_support_ratio: float = 0.80) -> PackingResult:
    ordered = sorted(items, key=lambda it: (-it.unload_order, -it.volume_m3, -it.weight_kg))
    return pack_with_order(ordered, spec, "FFD (First-Fit Decreasing)", use_extreme_points=False, min_support_ratio=min_support_ratio)


def pack_extreme_point(items: Sequence[CargoItem], spec: ContainerSpec, min_support_ratio: float = 0.80) -> PackingResult:
    ordered = sorted(items, key=lambda it: (-it.unload_order, -it.volume_m3, -it.weight_kg))
    return pack_with_order(ordered, spec, "Extreme-Point Heuristic", use_extreme_points=True, min_support_ratio=min_support_ratio)


def _ga_fitness(res: PackingResult) -> Tuple:
    """
    Urutan prioritas:
    1. Sedikit pelanggaran kendala
    2. Sedikit barang tidak muat
    3. Sedikit jumlah kontainer
    4. Tinggi rata-rata utilisasi volume
    5. CoG mendekati tengah panjang (x=50%) & lebar (y=50%)
    """
    cog_dev = 0.0
    if res.containers:
        cog_dev = sum(
            abs(c.cog_pct[0] - 50.0) + abs(c.cog_pct[1] - 50.0) for c in res.containers
        ) / len(res.containers)
    return (
        len(res.constraint_violations),
        len(res.unfitted),
        res.n_containers,
        -res.avg_volume_pct,
        cog_dev,
    )


def pack_genetic_algorithm(
    items: Sequence[CargoItem],
    spec: ContainerSpec,
    min_support_ratio: float = 0.80,
    pop_size: int = 20,
    generations: int = 25,
    seed: int = 42,
) -> PackingResult:
    """
    Genetic Algorithm (metaheuristik) dengan pengelompokan LIFO tetap terjaga:
    gen = permutasi item di dalam setiap grup unload_order + gen orientasi.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    base_items = list(items)
    # Group indices by unload_order descending so LIFO ordering stays valid
    groups: Dict[int, List[int]] = {}
    for i, it in enumerate(base_items):
        groups.setdefault(it.unload_order, []).append(i)
    group_keys = sorted(groups.keys(), reverse=True)

    def random_chrom():
        perm = []
        for k in group_keys:
            g = list(groups[k])
            rng.shuffle(g)
            perm.extend(g)
        orients = [rng.randint(0, 5) for _ in range(len(base_items))]
        return (perm, orients)

    def decode(chrom):
        perm, orients = chrom
        ordered = [base_items[i] for i in perm]
        chosen_orients = [orients[i] for i in perm]
        return pack_with_order(
            ordered,
            spec,
            "Genetic Algorithm (metaheuristik)",
            use_extreme_points=True,
            orient_choices=chosen_orients,
            min_support_ratio=min_support_ratio,
        )

    # Seed population with canonical FFD ordering + random variations
    canonical_perm = [
        i
        for k in group_keys
        for i in sorted(groups[k], key=lambda idx: (-base_items[idx].volume_m3, -base_items[idx].weight_kg))
    ]
    population = [(canonical_perm, [0] * len(base_items))] + [random_chrom() for _ in range(pop_size - 1)]

    best_res = None
    best_fit = None

    for _ in range(generations):
        scored = []
        for ch in population:
            res = decode(ch)
            fit = _ga_fitness(res)
            scored.append((fit, ch, res))
            if best_fit is None or fit < best_fit:
                best_fit = fit
                best_res = res
        scored.sort(key=lambda x: x[0])
        elites = [s[1] for s in scored[: max(2, pop_size // 4)]]

        next_pop = list(elites)
        while len(next_pop) < pop_size:
            p1 = rng.choice(elites)
            p2 = rng.choice(elites)
            # Crossover orientation genes & group-preserving order swap
            child_orients = [
                p1[1][i] if rng.random() < 0.5 else p2[1][i] for i in range(len(base_items))
            ]
            child_perm = list(p1[0])
            # Mutate by swapping two items inside the same unload_order group
            if rng.random() < 0.5:
                k = rng.choice(group_keys)
                if len(groups[k]) >= 2:
                    g_positions = [pos for pos, idx in enumerate(child_perm) if base_items[idx].unload_order == k]
                    a, b = rng.sample(g_positions, 2)
                    child_perm[a], child_perm[b] = child_perm[b], child_perm[a]
            if rng.random() < 0.3:
                mi = rng.randrange(len(base_items))
                child_orients[mi] = rng.randint(0, 5)
            next_pop.append((child_perm, child_orients))
        population = next_pop

    best_res.compute_time_s = round(time.perf_counter() - t0, 4)
    best_res.is_optimal_claim = False
    return best_res
