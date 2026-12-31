"""
01_download_lscd.py
Mengunduh sampel NYATA dari LSCD (Live-captured Stacked Carton Dataset, subset gudang)
dari tautan Google Drive resmi repository https://github.com/yancie-yjr/scd.github.io
menggunakan HTTP Range requests sehingga hanya mengunduh N gambar yang dibutuhkan
(bukan seluruh arsip 15.62 GB).

Lisensi sumber : CC BY-NC-SA 4.0 (hanya untuk penggunaan akademik / non-komersial)
URL repo resmi : https://github.com/yancie-yjr/scd.github.io
URL unduhan    : https://drive.google.com/file/d/1JRk_YjPpGcTCB-bvlJ37KsI5Sx1tfbUc/view
"""

import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

SOURCE_REPO_URL = "https://github.com/yancie-yjr/scd.github.io"
GDRIVE_FILE_ID = "1JRk_YjPpGcTCB-bvlJ37KsI5Sx1tfbUc"
GDRIVE_VIEW_URL = f"https://drive.google.com/file/d/{GDRIVE_FILE_ID}/view?usp=sharing"
GDRIVE_DOWNLOAD_URL = (
    f"https://drive.usercontent.google.com/download?id={GDRIVE_FILE_ID}&export=download&confirm=t"
)
LICENSE_NAME = "CC BY-NC-SA 4.0 (non-commercial / academic only)"


class RemoteZipFile(io.RawIOBase):
    """Seekable HTTP-Range reader for remote ZIP archives."""

    def __init__(self, url: str):
        self.url = url
        self.session = requests.Session()
        r = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
        r.raise_for_status()
        if "Content-Range" not in r.headers:
            raise RuntimeError("Server tidak mendukung HTTP Range request.")
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self._buf = b""
        self._buf_start = -1
        self._buf_end = -1

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == -1:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        if self._buf_start <= self.pos and end <= self._buf_end:
            s = self.pos - self._buf_start
            data = self._buf[s : s + (end - self.pos + 1)]
            self.pos += len(data)
            return data

        # Prefetch >= 256 KB to minimize round-trips during central-directory parsing
        if end - self.pos < 262144:
            fetch_end = min(self.size - 1, self.pos + 262144 - 1)
            fetch_start = max(0, self.pos - 65536) if self.pos > self.size - 2097152 else self.pos
        else:
            fetch_start = self.pos
            fetch_end = end

        r = self.session.get(
            self.url,
            headers={"Range": f"bytes={fetch_start}-{fetch_end}"},
            timeout=120,
        )
        r.raise_for_status()
        self._buf = r.content
        self._buf_start = fetch_start
        self._buf_end = fetch_start + len(self._buf) - 1
        s = self.pos - self._buf_start
        data = self._buf[s : s + (end - self.pos + 1)]
        self.pos += len(data)
        return data


def infer_session_group(filename: str) -> str:
    """
    Mengelompokkan nama file LSCD berdasarkan pola prefix sesi foto
    (mis. '1 (12).jpg' -> 'sess_1', '00c12.jpg' -> 'sess_00c', 'IMG_2020...' -> 'sess_IMG_2020').
    """
    stem = Path(filename).stem
    # Pattern: "1 (12)" or "batchA (3)"
    m = re.match(r"^([A-Za-z0-9_-]+)\s*\(\d+\)$", stem)
    if m:
        return f"lscd_{m.group(1).strip()}"
    # Pattern: "20201025_123456" or "IMG_20201025_..."
    m = re.match(r"^([A-Za-z]+_\d{8}|\d{8})", stem)
    if m:
        return f"lscd_{m.group(1)}"
    # Pattern: "00c12" -> "00c"
    m = re.match(r"^([0-9]+[a-zA-Z]+)", stem)
    if m:
        return f"lscd_{m.group(1)}"
    # Fallback: leading letters/digits before trailing digits
    m = re.match(r"^([A-Za-z_-]+)", stem)
    if m and len(m.group(1)) >= 2:
        return f"lscd_{m.group(1)}"
    return f"lscd_{stem[:3]}"


def stratified_sample(images: list, n_target: int, seed: int) -> list:
    """Memilih sampel gambar merata antar sesi foto/prefix."""
    rng = random.Random(seed)
    by_group = defaultdict(list)
    for img in images:
        by_group[infer_session_group(img["file_name"])].append(img)

    groups = sorted(by_group.keys())
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(by_group[g])

    selected = []
    # Round-robin across session groups so we get diverse warehouse scenes
    idx = 0
    while len(selected) < n_target:
        added_this_round = False
        for g in groups:
            if idx < len(by_group[g]):
                selected.append(by_group[g][idx])
                added_this_round = True
                if len(selected) >= n_target:
                    break
        if not added_this_round:
            break
        idx += 1
    return selected


def main():
    parser = argparse.ArgumentParser(description="Unduh sampel NYATA LSCD via HTTP Range ZIP.")
    parser.add_argument("--n-images", type=int, default=100, help="Jumlah gambar target (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Seed acak untuk reproduksibilitas")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"), help="Folder keluaran raw")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"), help="Path manifest.csv")
    args = parser.parse_args()

    out_img_dir = args.out_dir / "lscd" / "images"
    out_ann_dir = args.out_dir / "lscd" / "annotations"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_ann_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Membuka arsip jarak jauh LSCD: {GDRIVE_VIEW_URL}")
    print(f"Lisensi terverifikasi: {LICENSE_NAME}")
    rz = RemoteZipFile(GDRIVE_DOWNLOAD_URL)
    print(f"Ukuran arsip penuh: {rz.size / 1e9:.2f} GB (hanya {args.n_images} gambar yang akan diunduh)")

    with zipfile.ZipFile(rz) as zf:
        available = set(zf.namelist())
        coco_splits = {
            "train2017": "annotations/instances_train2017.json",
            "val2017": "annotations/instances_val2017.json",
        }

        all_images = []
        ann_by_img_id = {}
        categories = None
        for split_name, json_path in coco_splits.items():
            local_json = out_ann_dir / Path(json_path).name
            if not local_json.exists():
                print(f"Mengunduh anotasi {json_path} ...")
                data = zf.read(json_path)
                local_json.write_bytes(data)
            coco = json.loads(local_json.read_text(encoding="utf-8"))
            if categories is None:
                categories = coco.get("categories", [])
            for img in coco.get("images", []):
                zip_member = f"images/{split_name}/{img['file_name']}"
                if zip_member in available:
                    img_copy = dict(img)
                    img_copy["_split"] = split_name
                    img_copy["_zip_member"] = zip_member
                    img_copy["_unique_key"] = f"{split_name}__{img['id']}"
                    all_images.append(img_copy)
            for ann in coco.get("annotations", []):
                key = f"{split_name}__{ann['image_id']}"
                ann_by_img_id.setdefault(key, []).append(ann)

        print(f"Total gambar tersedia di LSCD: {len(all_images)} | Kategori asli: {categories}")
        selected = stratified_sample(all_images, args.n_images, args.seed)
        print(f"Memilih {len(selected)} gambar secara terstratifikasi antar sesi foto...")

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        manifest_rows = []
        subset_coco_images = []
        subset_coco_annotations = []
        downloaded = 0
        failed = 0

        for i, img in enumerate(selected, 1):
            split_name = img["_split"]
            zip_member = img["_zip_member"]
            orig_name = img["file_name"]
            safe_name = f"lscd_{split_name}_{img['id']}_{re.sub(r'[^A-Za-z0-9._-]+', '_', orig_name)}"
            dst_path = out_img_dir / safe_name
            try:
                if not dst_path.exists():
                    blob = zf.read(zip_member)
                    dst_path.write_bytes(blob)
                downloaded += 1
            except Exception as exc:
                failed += 1
                print(f"  [GAGAL] {zip_member}: {exc}")
                continue

            session_grp = infer_session_group(orig_name)
            subset_img = {
                "id": img["id"],
                "file_name": safe_name,
                "original_file_name": orig_name,
                "width": img.get("width"),
                "height": img.get("height"),
                "origin_split": split_name,
                "session_group": session_grp,
            }
            subset_coco_images.append(subset_img)
            anns = ann_by_img_id.get(img["_unique_key"], [])
            subset_coco_annotations.extend(anns)

            manifest_rows.append(
                {
                    "file": str(dst_path.as_posix()),
                    "source_url": GDRIVE_VIEW_URL,
                    "source_repo": SOURCE_REPO_URL,
                    "lisensi": LICENSE_NAME,
                    "tanggal_ambil": now_iso,
                    "sumber": "LSCD",
                    "session_group": session_grp,
                    "original_filename": orig_name,
                    "jumlah_instance": len(anns),
                }
            )
            if i % 20 == 0 or i == len(selected):
                print(f"  Progres: {i}/{len(selected)} (berhasil={downloaded}, gagal={failed})")

    subset_coco_path = out_ann_dir / "lscd_subset_coco.json"
    subset_coco_path.write_text(
        json.dumps(
            {
                "info": {
                    "description": "Subset nyata dari LSCD (Stacked Carton Dataset)",
                    "source_repo": SOURCE_REPO_URL,
                    "source_url": GDRIVE_VIEW_URL,
                    "license": LICENSE_NAME,
                    "downloaded_at": now_iso,
                },
                "categories": categories,
                "images": subset_coco_images,
                "annotations": subset_coco_annotations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write manifest.csv (replace existing LSCD rows while preserving any mitra rows)
    existing_rows = []
    if args.manifest.exists():
        with args.manifest.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("sumber") != "LSCD":
                    existing_rows.append(row)

    fieldnames = [
        "file",
        "source_url",
        "source_repo",
        "lisensi",
        "tanggal_ambil",
        "sumber",
        "session_group",
        "original_filename",
        "jumlah_instance",
    ]
    with args.manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows + manifest_rows)

    print(
        f"\nSelesai. Berhasil unduh: {downloaded}, gagal: {failed}, "
        f"total instance: {len(subset_coco_annotations)}"
    )
    print(f"Manifest disimpan di : {args.manifest}")
    print(f"Anotasi subset COCO  : {subset_coco_path}")


if __name__ == "__main__":
    main()
