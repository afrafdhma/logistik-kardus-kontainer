"""
container_spec.py
Definisi spesifikasi kontainer 20 ft (1 TEU) dan 40 ft (2 TEU).
Nilai default di bawah HANYA untuk simulasi awal — wajib diganti per unit kontainer
dari pelat CSC / spesifikasi pemilik sebelum operasi nyata.
Tarif default = None (biaya HANYA dihitung jika pengguna mengisi tarif).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ContainerSpec:
    code: str
    teu: int
    inner_l: float  # sumbu X (panjang dalam, meter) — pintu di x = inner_l
    inner_w: float  # sumbu Y (lebar dalam, meter)
    inner_h: float  # sumbu Z (tinggi dalam, meter)
    door_w: float   # lebar bukaan pintu (meter)
    door_h: float   # tinggi bukaan pintu (meter)
    max_payload_kg: float
    cog_x_min_pct: float = 40.0  # batas aman CoG longitudinal (% dari panjang)
    cog_x_max_pct: float = 60.0
    cog_y_min_pct: float = 40.0  # batas aman CoG lateral (% dari lebar)
    cog_y_max_pct: float = 60.0
    csc_verified: bool = False
    tarif: Optional[float] = None  # HANYA diisi pengguna; None = tidak dihitung
    sumber_spec: str = "SIMULASI_DEFAULT_BUKAN_PELAT_CSC"

    @property
    def volume_m3(self) -> float:
        return self.inner_l * self.inner_w * self.inner_h


SIMULATION_CONTAINERS = {
    "20ft": ContainerSpec(
        code="20ft",
        teu=1,
        inner_l=5.90,
        inner_w=2.35,
        inner_h=2.39,
        door_w=2.34,
        door_h=2.28,
        max_payload_kg=21700.0,  # nilai simulasi umum; ganti dari pelat CSC
        csc_verified=False,
        tarif=None,
    ),
    "40ft": ContainerSpec(
        code="40ft",
        teu=2,
        inner_l=12.03,
        inner_w=2.35,
        inner_h=2.39,
        door_w=2.34,
        door_h=2.28,
        max_payload_kg=26680.0,  # nilai simulasi umum; ganti dari pelat CSC
        csc_verified=False,
        tarif=None,
    ),
}
