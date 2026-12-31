"""
pipeline_qc_and_lock.py
1. Memastikan label asli LSCD (`v1_original`) dipakai untuk semua file asal (tidak ada
   label yang diubah berdasarkan prediksi model).
2. Pemeriksaan otomatis penuh pada train/val/test:
   - File gambar rusak (PIL verify + cv2 decode)
   - Format label salah (bukan 5 kolom, NaN/Inf, kelas != 0)
   - Koordinat di luar gambar (toleransi 1e-3)
   - Kotak ganda identik (diff < 1e-4)
   - Duplikat gambar (DCT pHash Hamming <= 4)
3. Cek kemiripan adegan antar split (train vs val/test):
   - ResNet18 embedding cosine similarity (>= 0.90) + ORB feature matching
   - DCT pHash (Hamming <= 8)
   - Nomor file berdekatan dalam prefix yang sama (|num_a - num_b| <= 2)
   -> Gambar `train` yang bermasalah atau satu adegan dengan `val`/`test`
      dipindahkan ke `quarantine/` dan dicatat.
   -> `val` (50) dan `test` (50) TIDAK diubah; dikunci SHA-256.
4. Melaporkan jumlah sisa gambar LSCD asli berlabel yang tersedia.
"""

import csv
import hashlib
import importlib.util
import json
import math
import re
import shutil
from collections import defaultdict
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


def compute_phash(img_bgr: np.ndarray, hs: int = 8) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (hs * 4, hs * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(r)[:hs, :hs]
    m = np.median(d.flatten()[1:])
    return (d > m).flatten()


def parse_prefix_num(orig_name: str):
    stem = Path(orig_name).stem
    m = re.match(r"^([A-Za-z0-9_-]+)\s*\((\d+)\)$", stem)
    if m:
        return m.group(1).strip().lower(), int(m.group(2))
    m = re.match(r"^([0-9]+[a-zA-Z]+)(\d+)$", stem)
    if m:
        return m.group(1).lower(), int(m.group(2))
    m = re.match(r"^([A-Za-z_-]*)(\d+)$", stem)
    if m:
        return m.group(1).lower() or "num", int(m.group(2))
    return stem.lower(), None


def check_label_file(lbl_path: Path):
    issues = []
    if not lbl_path.exists():
        return ["missing_label_file"], 0
    lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return ["empty_label_file"], 0
    seen_exact = set()
    for i, ln in enumerate(lines, 1):
        parts = ln.split()
        if len(parts) != 5:
            issues.append(f"bad_format_line_{i}")
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
        except ValueError:
            issues.append(f"non_numeric_line_{i}")
            continue
        if any(math.isnan(v) or math.isinf(v) for v in (cx, cy, bw, bh)):
            issues.append(f"nan_inf_line_{i}")
            continue
        if cls_id != 0:
            issues.append(f"bad_class_{cls_id}_line_{i}")
        if bw <= 0 or bh <= 0:
            issues.append(f"non_positive_size_line_{i}")
        if cx - bw / 2 < -1e-3 or cy - bh / 2 < -1e-3 or cx + bw / 2 > 1.001 or cy + bh / 2 > 1.001:
            issues.append(f"out_of_bounds_line_{i}")
        key = (round(cx, 4), round(cy, 4), round(bw, 4), round(bh, 4))
        if key in seen_exact:
            issues.append(f"identical_dup_box_line_{i}")
        seen_exact.add(key)
    return issues, len(lines)


def orb_match_score(img_a_bgr: np.ndarray, img_b_bgr: np.ndarray) -> int:
    orb = cv2.ORB_create(nfeatures=500)
    ga = cv2.cvtColor(img_a_bgr, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b_bgr, cv2.COLOR_BGR2GRAY)
    _, da = orb.detectAndCompute(ga, None)
    _, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(da) < 5 or len(db) < 5:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(da, db)
    good = [m for m in matches if m.distance < 45]
    return len(good)


def main():
    ds = Path("data/dataset_yolo")
    v1_lbl_root = Path("data/versions/v1_original/labels")
    audit_dir = Path("data/audit")
    q_img = Path("quarantine/images")
    q_lbl = Path("quarantine/labels")
    q_img.mkdir(parents=True, exist_ok=True)
    q_lbl.mkdir(parents=True, exist_ok=True)

    # 1. Restore any existing file's label strictly from v1_original (no AI edits!)
    restored = 0
    if v1_lbl_root.exists():
        for sp in ("train", "val", "test"):
            src_dir = v1_lbl_root / sp
            if not src_dir.exists():
                continue
            for p in src_dir.glob("*.txt"):
                dst = ds / "labels" / sp / p.name
                if dst.exists() and dst.read_bytes() != p.read_bytes():
                    shutil.copy2(p, dst)
                    restored += 1
    print(f"Label dipulihkan persis ke v1_original: {restored} file berubah")

    manifest_rows = list(csv.DictReader(Path("data/manifest.csv").open("r", encoding="utf-8")))
    orig_map = {Path(r["file"]).name: r["original_filename"] for r in manifest_rows}
    sess_map = {Path(r["file"]).name: r["session_group"] for r in manifest_rows}

    # 2. Automatic QC on val/test/train
    qc_issues_vt = []
    quarantined = []
    imgs_by_sp = {}
    hashes_by_sp = {}
    for sp in ("val", "test", "train"):
        imgs_by_sp[sp] = sorted(p for p in (ds / "images" / sp).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        hashes_by_sp[sp] = {}

    for sp in ("val", "test"):
        for p in imgs_by_sp[sp]:
            try:
                with Image.open(p) as pim:
                    pim.verify()
            except Exception as e:
                qc_issues_vt.append({"split": sp, "file": p.name, "issue": f"corrupt:{e}"})
                continue
            im = cv2.imread(str(p))
            if im is None:
                qc_issues_vt.append({"split": sp, "file": p.name, "issue": "cv2_none"})
                continue
            hashes_by_sp[sp][p.name] = compute_phash(im)
            li, _ = check_label_file(ds / "labels" / sp / (p.stem + ".txt"))
            if li:
                qc_issues_vt.append({"split": sp, "file": p.name, "issue": ";".join(li)})

    # Check train QC + internal duplicates
    seen_train_hash = []
    clean_train_imgs = []
    for p in imgs_by_sp["train"]:
        reasons = []
        try:
            with Image.open(p) as pim:
                pim.verify()
        except Exception as e:
            reasons.append(f"corrupt:{e}")
        im = cv2.imread(str(p)) if not reasons else None
        if not reasons and im is None:
            reasons.append("cv2_none")
        if not reasons:
            li, _ = check_label_file(ds / "labels" / "train" / (p.stem + ".txt"))
            if li:
                reasons.extend(li)
        if not reasons:
            ph = compute_phash(im)
            dup = next((nm for nm, hh in seen_train_hash if int(np.count_nonzero(ph != hh)) <= 4), None)
            if dup is not None:
                reasons.append(f"train_dup_phash:{dup}")
            else:
                seen_train_hash.append((p.name, ph))
                hashes_by_sp["train"][p.name] = ph
        if reasons:
            shutil.move(str(p), str(q_img / p.name))
            lp = ds / "labels/train" / (p.stem + ".txt")
            if lp.exists():
                shutil.move(str(lp), str(q_lbl / lp.name))
            quarantined.append({"file": p.name, "reason": ";".join(reasons)})
        else:
            clean_train_imgs.append(p)

    # 3. Cross-split scene similarity: ResNet18 embeddings + ORB + pHash + adjacent filename numbers
    print("Menghitung ResNet18 embedding untuk cek kemiripan adegan train vs val/test...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
    resnet.fc = torch.nn.Identity()
    resnet.to(device).eval()
    tf = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    def embed_paths(paths):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(paths), 32):
                batch = [tf(Image.open(p).convert("RGB")) for p in paths[i : i + 32]]
                x = torch.stack(batch).to(device)
                f = resnet(x)
                f = torch.nn.functional.normalize(f, dim=1)
                vecs.append(f.cpu().numpy())
        return np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)

    vt_paths = imgs_by_sp["val"] + imgs_by_sp["test"]
    vt_emb = embed_paths(vt_paths)
    tr_emb = embed_paths(clean_train_imgs)

    sim_matrix = tr_emb @ vt_emb.T if len(clean_train_imgs) and len(vt_paths) else np.zeros((0, 0))
    vt_prefix_nums = [parse_prefix_num(orig_map.get(p.name, p.name)) for p in vt_paths]

    leaked_examples = []
    kept_train_after_leak = []
    for i, tp in enumerate(clean_train_imgs):
        leak_reason = None
        # (a) Adjacent filename number in same prefix
        tpfx, tnum = parse_prefix_num(orig_map.get(tp.name, tp.name))
        if tnum is not None:
            for j, (vpfx, vnum) in enumerate(vt_prefix_nums):
                if vnum is not None and tpfx == vpfx and abs(tnum - vnum) <= 2:
                    leak_reason = f"adjacent_number({orig_map.get(tp.name,'')}~{orig_map.get(vt_paths[j].name,'')})"
                    break
        # (b) pHash similarity <= 8
        if leak_reason is None:
            tph = hashes_by_sp["train"][tp.name]
            for sp in ("val", "test"):
                for vname, vph in hashes_by_sp[sp].items():
                    dist = int(np.count_nonzero(tph != vph))
                    if dist <= 8:
                        leak_reason = f"phash_similar({sp}/{vname}, hamming={dist})"
                        break
                if leak_reason:
                    break
        # (c) ResNet18 cosine >= 0.90 confirmed by ORB feature matches >= 25
        if leak_reason is None and sim_matrix.size:
            top_j = int(np.argmax(sim_matrix[i]))
            top_sim = float(sim_matrix[i, top_j])
            if top_sim >= 0.90:
                vp = vt_paths[top_j]
                im_a = cv2.imread(str(tp))
                im_b = cv2.imread(str(vp))
                matches = orb_match_score(im_a, im_b)
                if matches >= 25 or top_sim >= 0.95:
                    leak_reason = f"scene_match({vp.parent.name}/{vp.name}, cos={top_sim:.3f}, orb={matches})"

        if leak_reason is not None:
            shutil.move(str(tp), str(q_img / tp.name))
            lp = ds / "labels/train" / (tp.stem + ".txt")
            if lp.exists():
                shutil.move(str(lp), str(q_lbl / lp.name))
            rec = {"file": tp.name, "reason": leak_reason}
            quarantined.append(rec)
            leaked_examples.append(rec)
        else:
            kept_train_after_leak.append(tp)

    # 4. Lock val (50) and test (50) with SHA-256
    lock = {}
    for sp in ("val", "test"):
        for kind in ("images", "labels"):
            for p in sorted((ds / kind / sp).iterdir()):
                lock[f"{kind}/{sp}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (audit_dir / "val_test_lock_50.json").write_text(
        json.dumps({"locked_files": len(lock), "sha256": lock}, indent=2), encoding="utf-8"
    )

    # 5. Count remaining unused LSCD images
    used_orig = {orig_map.get(p.name) for p in kept_train_after_leak + vt_paths if orig_map.get(p.name)}
    vt_sessions = {sess_map.get(p.name, p.stem) for p in vt_paths}
    total_lscd = 0
    avail_unused = 0
    ann_dir = Path("data/raw/lscd/annotations")
    for split_name, json_name in [("train2017", "instances_train2017.json"), ("val2017", "instances_val2017.json")]:
        coco = json.loads((ann_dir / json_name).read_text(encoding="utf-8"))
        ann_ids = {a["image_id"] for a in coco.get("annotations", []) if a.get("iscrowd", 0) != 1}
        for img in coco.get("images", []):
            total_lscd += 1
            if img["id"] not in ann_ids:
                continue
            fn = img["file_name"]
            if fn in used_orig:
                continue
            if dl01.infer_session_group(fn) in vt_sessions:
                continue
            avail_unused += 1

    # Save val/test counts + report
    final_counts = {}
    for sp in ("train", "val", "test"):
        imgs = sorted(p for p in (ds / "images" / sp).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        inst = sum(
            len([ln for ln in (ds / "labels" / sp / (p.stem + ".txt")).read_text(encoding="utf-8").splitlines() if ln.strip()])
            for p in imgs
            if (ds / "labels" / sp / (p.stem + ".txt")).exists()
        )
        final_counts[sp] = {"images": len(imgs), "instances": inst}

    report = {
        "labels_restored_to_v1": restored,
        "qc_issues_val_test": qc_issues_vt,
        "quarantined_from_train_total": len(quarantined),
        "leaked_scene_examples": leaked_examples[:20],
        "quarantine_all": quarantined,
        "final_counts": final_counts,
        "lscd_total_images": total_lscd,
        "lscd_available_unused_labeled": avail_unused,
        "val_test_lock_file": "data/audit/val_test_lock_50.json",
    }
    (audit_dir / "qc_lock_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
