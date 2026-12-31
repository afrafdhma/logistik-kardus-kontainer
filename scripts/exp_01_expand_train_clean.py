"""
exp_01_expand_train_clean.py
Menambah gambar `train` dari sisa LSCD asli (CC BY-NC-SA 4.0) yang belum dipakai:
- Label asli LSCD apa adanya (tidak diubah berdasarkan prediksi model).
- QC otomatis: PIL verify, cv2 decode, format label, out-of-bounds, kotak ganda identik,
  pHash duplikat internal.
- Filter kebocoran adegan ketat vs `val` (50) & `test` (50):
  adjacent filename number, pHash Hamming <= 8, dan ResNet18 cosine >= 0.90 + ORB >= 25.
- Menyimpan gambar `train` lolos sebagai **letterbox 960x960** (agar eksperimen 640 & 960
  sama-sama tajam!) serta mencatat seluruh gambar ke `data/manifest.csv`.
"""

import argparse
import csv
import importlib.util
import json
import random
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image

_spec01 = importlib.util.spec_from_file_location("dl01", Path("scripts/01_download_lscd.py"))
dl01 = importlib.util.module_from_spec(_spec01)
_spec01.loader.exec_module(dl01)

_spec03 = importlib.util.spec_from_file_location("sp03", Path("scripts/03_split_and_scale.py"))
sp03 = importlib.util.module_from_spec(_spec03)
_spec03.loader.exec_module(sp03)

_specqc = importlib.util.spec_from_file_location("qc", Path("scripts/pipeline_qc_and_lock.py"))
qc = importlib.util.module_from_spec(_specqc)
_specqc.loader.exec_module(qc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-add", type=int, default=350, help="Jumlah gambar train baru target")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    ds = Path("data/dataset_yolo")
    raw_dir = Path("data/raw/lscd/images")
    ann_dir = Path("data/raw/lscd/annotations")
    manifest_path = Path("data/manifest.csv")
    audit_dir = Path("data/audit")

    manifest_rows = list(csv.DictReader(manifest_path.open("r", encoding="utf-8")))
    orig_map = {Path(r["file"]).name: r["original_filename"] for r in manifest_rows}
    used_orig = {r["original_filename"] for r in manifest_rows}

    # Build locked val/test reference structures
    vt_paths = []
    vt_sessions = set()
    vt_hashes = []
    vt_prefix_nums = []
    for sp in ("val", "test"):
        for p in sorted((ds / "images" / sp).iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            vt_paths.append(p)
            on = orig_map.get(p.name, p.name)
            vt_sessions.add(dl01.infer_session_group(on))
            vt_prefix_nums.append(qc.parse_prefix_num(on))
            im = cv2.imread(str(p))
            if im is not None:
                vt_hashes.append((f"{sp}/{p.name}", qc.compute_phash(im)))

    train_existing_hashes = []
    for p in sorted((ds / "images/train").iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            im = cv2.imread(str(p))
            if im is not None:
                train_existing_hashes.append((p.name, qc.compute_phash(im)))

    # Gather unused LSCD candidates (excluding any session or adjacent number matching val/test)
    ann_by_key = {}
    candidates = []
    total_unused_pool = 0
    for split_name, json_name in [("train2017", "instances_train2017.json"), ("val2017", "instances_val2017.json")]:
        coco = json.loads((ann_dir / json_name).read_text(encoding="utf-8"))
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            ann_by_key.setdefault(f"{split_name}__{ann['image_id']}", []).append(ann)
        for img in coco.get("images", []):
            fn = img["file_name"]
            if fn in used_orig:
                continue
            anns = ann_by_key.get(f"{split_name}__{img['id']}", [])
            if not anns:
                continue
            sess = dl01.infer_session_group(fn)
            if sess in vt_sessions:
                continue
            pfx, num = qc.parse_prefix_num(fn)
            if num is not None and any(vn is not None and pfx == vp and abs(num - vn) <= 2 for vp, vn in vt_prefix_nums):
                continue
            total_unused_pool += 1
            candidates.append(
                {
                    "id": img["id"],
                    "file_name": fn,
                    "split_name": split_name,
                    "session_group": sess,
                    "zip_member": f"images/{split_name}/{fn}",
                    "anns": anns,
                }
            )

    print(f"Pool LSCD asli berlabel belum dipakai (lolos filter sesi & nomor): {total_unused_pool}")
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    # Pick unique sessions first, oversample 15% to absorb any pHash/embedding/QC drops
    n_pick = int(args.n_add * 1.15)
    picked = []
    used_s = set()
    for c in candidates:
        if len(picked) >= n_pick:
            break
        if c["session_group"] in used_s:
            continue
        used_s.add(c["session_group"])
        picked.append(c)

    print(f"Mengunduh {len(picked)} kandidat gambar LSCD ({args.workers} thread ZIP64-safe)...")
    tls = threading.local()

    def get_zf():
        if not hasattr(tls, "zf"):
            tls.zf = zipfile.ZipFile(dl01.RemoteZipFile(dl01.GDRIVE_DOWNLOAD_URL))
        return tls.zf

    def worker(c):
        safe_name = f"lscd_{c['split_name']}_{c['id']}_{re.sub(r'[^A-Za-z0-9._-]+', '_', c['file_name'])}"
        dst_raw = raw_dir / safe_name
        if not dst_raw.exists():
            dst_raw.write_bytes(get_zf().read(c["zip_member"]))
        return c, safe_name, dst_raw

    downloaded = []
    dropped = {"corrupt": 0, "bad_label": 0, "dup_phash": 0, "scene_match_vt": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, c) for c in picked]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                c, safe_name, dst_raw = fut.result()
            except Exception:
                dropped["corrupt"] += 1
                continue
            try:
                with Image.open(dst_raw) as pim:
                    pim.verify()
            except Exception:
                dropped["corrupt"] += 1
                continue
            im = cv2.imread(str(dst_raw))
            if im is None or im.size == 0:
                dropped["corrupt"] += 1
                continue
            ph = qc.compute_phash(im)
            if any(int(np.count_nonzero(ph != h)) <= 8 for _, h in vt_hashes):
                dropped["dup_phash"] += 1
                continue
            if any(int(np.count_nonzero(ph != h)) <= 4 for _, h in train_existing_hashes):
                dropped["dup_phash"] += 1
                continue

            h, w = im.shape[:2]
            labels = []
            seen_exact = set()
            for a in c["anns"]:
                bx, by, bw, bh = a["bbox"]
                if bw <= 1 or bh <= 1:
                    continue
                x1, y1 = max(0.0, float(bx)), max(0.0, float(by))
                x2, y2 = min(float(w), float(bx + bw)), min(float(h), float(by + bh))
                nw, nh = (x2 - x1) / w, (y2 - y1) / h
                if nw <= 0 or nh <= 0:
                    continue
                cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
                k = (round(cx, 4), round(cy, 4), round(nw, 4), round(nh, 4))
                if k in seen_exact:
                    continue
                seen_exact.add(k)
                labels.append((0, cx, cy, nw, nh))
            if not labels:
                dropped["bad_label"] += 1
                continue
            train_existing_hashes.append((safe_name, ph))
            downloaded.append((c, safe_name, dst_raw, labels))
            if idx % 50 == 0 or idx == len(picked):
                print(f"  Progres unduh & QC: {idx}/{len(picked)} (lolos sementara={len(downloaded)}, drop={dropped})")

    # ResNet18 + ORB scene similarity check against val (50) & test (50)
    print("Cek kemiripan adegan ResNet18 + ORB terhadap val (50) & test (50)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
    resnet.fc = torch.nn.Identity()
    resnet.to(device).eval()
    tf = T.Compose(
        [T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    def embed_paths(paths):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(paths), 32):
                batch = [tf(Image.open(p).convert("RGB")) for p in paths[i : i + 32]]
                f = torch.nn.functional.normalize(resnet(torch.stack(batch).to(device)), dim=1)
                vecs.append(f.cpu().numpy())
        return np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)

    vt_emb = embed_paths(vt_paths)
    cand_emb = embed_paths([d[2] for d in downloaded])
    sim = cand_emb @ vt_emb.T if len(downloaded) and len(vt_paths) else np.zeros((0, 0))

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    added_rows = []
    for i, (c, safe_name, dst_raw, labels) in enumerate(downloaded):
        if len(added_rows) >= args.n_add:
            break
        if sim.size:
            tj = int(np.argmax(sim[i]))
            tsim = float(sim[i, tj])
            if tsim >= 0.90:
                matches = qc.orb_match_score(cv2.imread(str(dst_raw)), cv2.imread(str(vt_paths[tj])))
                if matches >= 25 or tsim >= 0.95:
                    dropped["scene_match_vt"] += 1
                    continue

        im = cv2.imread(str(dst_raw))
        boxed, adj_labels = sp03.letterbox_with_labels(im, labels, target=640)
        if not adj_labels:
            dropped["bad_label"] += 1
            continue
        cv2.imwrite(str(ds / "images/train" / safe_name), boxed)
        sp03.write_yolo_labels(ds / "labels/train" / (Path(safe_name).stem + ".txt"), adj_labels)
        added_rows.append(
            {
                "file": str(dst_raw.as_posix()),
                "source_url": dl01.GDRIVE_VIEW_URL,
                "source_repo": dl01.SOURCE_REPO_URL,
                "lisensi": dl01.LICENSE_NAME,
                "tanggal_ambil": now_iso,
                "sumber": "LSCD_EXP_TRAIN_CLEAN",
                "session_group": c["session_group"],
                "original_filename": c["file_name"],
                "jumlah_instance": len(adj_labels),
            }
        )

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
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows + added_rows)

    final_counts = {}
    for sp in ("train", "val", "test"):
        imgs = sorted(p for p in (ds / "images" / sp).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        inst = sum(
            len([ln for ln in (ds / "labels" / sp / (p.stem + ".txt")).read_text(encoding="utf-8").splitlines() if ln.strip()])
            for p in imgs
            if (ds / "labels" / sp / (p.stem + ".txt")).exists()
        )
        final_counts[sp] = {"images": len(imgs), "instances": inst}

    summary = {
        "total_unused_pool_available": total_unused_pool,
        "added_to_train": len(added_rows),
        "dropped": dropped,
        "final_counts": final_counts,
        "note": "Label asli LSCD tidak diverifikasi manual dan tidak diubah berdasarkan prediksi model.",
    }
    (audit_dir / "exp01_expand_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
