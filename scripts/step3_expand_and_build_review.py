"""
step3_expand_and_build_review.py
1. Memperbesar `val` -> 50 gambar (+35), `test` -> 50 gambar (+35), dan menambah `train` (+50)
   dari LSCD asli (CC BY-NC-SA 4.0) yang BELUM pernah dipakai:
   - Dipisah ketat berdasarkan `session_group` (0 kebocoran antar split).
   - Cek DCT pHash (Hamming <= 8) agar tidak ada duplikat/mirip lintas split.
   - Mencatat seluruh gambar baru ke `data/manifest.csv`.
   - TIDAK mengubah label lama sedikit pun!
2. Memindai seluruh `val` (50), `test` (50), dan `train` (baru+lama) dengan model baseline
   (`runs/lscd_v2_expanded/weights/best.pt`) untuk memasukkan temuan ke antrean review.
3. Membuat overlay:
   - SEMUA 50 gambar `val` -> `data/audit/overlays_v2/val/`
   - SEMUA 50 gambar `test` -> `data/audit/overlays_v2/test/`
   - Semua gambar `train` yang tertandai -> `data/audit/overlays_v2/train_flagged/`
4. Membuat `data/audit/review_queue.csv` (urut `val` -> `test` -> `train`) dan
   antarmuka HTML interaktif `data/audit/review_ui.html` (Setuju / Tolak / Lewati + ekspor CSV).
"""

import csv
import importlib.util
import json
import random
import re
import threading
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

_spec01 = importlib.util.spec_from_file_location("dl01", Path("scripts/01_download_lscd.py"))
dl01 = importlib.util.module_from_spec(_spec01)
_spec01.loader.exec_module(dl01)

_spec03 = importlib.util.spec_from_file_location("sp03", Path("scripts/03_split_and_scale.py"))
sp03 = importlib.util.module_from_spec(_spec03)
_spec03.loader.exec_module(sp03)

_spec2 = importlib.util.spec_from_file_location("st2", Path("scripts/step2_verify_and_scan.py"))
st2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(st2)


def build_html_reviewer(queue_rows: list, out_html: Path):
    """Membuat reviewer HTML mandiri tanpa server (cukup buka di browser)."""
    data_json = json.dumps(queue_rows, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Antrean Review Label (val -> test -> train)</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ padding: 14px 20px; background: #1e293b; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; border-bottom: 1px solid #334155; }}
  header h1 {{ font-size: 16px; margin: 0; margin-right: auto; }}
  button, select {{ background: #334155; color: #f8fafc; border: 1px solid #475569; padding: 7px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #475569; }}
  button.approve {{ background: #15803d; border-color: #16a34a; }}
  button.reject {{ background: #b91c1c; border-color: #dc2626; }}
  button.skip {{ background: #92400e; border-color: #d97706; }}
  button.export {{ background: #2563eb; border-color: #3b82f6; }}
  main {{ display: grid; grid-template-columns: 1fr 340px; gap: 16px; padding: 16px 20px; height: calc(100vh - 64px); box-sizing: border-box; }}
  .imgbox {{ background: #020617; border: 1px solid #334155; border-radius: 8px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .imgbox img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .panel {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .val {{ background: #1d4ed8; }} .test {{ background: #7e22ce; }} .train {{ background: #334155; }}
  textarea {{ width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 8px; min-height: 70px; }}
  .actions {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }}
  .nav {{ display: flex; gap: 8px; }}
  .stat {{ font-size: 12px; color: #94a3b8; }}
  .meta {{ font-size: 13px; line-height: 1.5; }}
</style>
</head>
<body>
<header>
  <h1>Review Label Kardus (Hijau=GT Asli, Oranye=Prediksi Model)</h1>
  <select id="splitFilter">
    <option value="all">Semua Split (val → test → train)</option>
    <option value="val">VAL saja</option>
    <option value="test">TEST saja</option>
    <option value="train">TRAIN saja</option>
  </select>
  <span class="stat" id="progressText"></span>
  <button class="export" onclick="exportCSV()">Ekspor review_decisions.csv</button>
</header>
<main>
  <div class="imgbox"><img id="preview" alt="overlay"></div>
  <div class="panel">
    <div class="meta">
      <span class="badge" id="splitBadge"></span>
      <span class="stat" id="idxText"></span>
      <div style="margin-top:8px;"><b>File:</b> <span id="fileName"></span></div>
      <div><b>Tipe Temuan:</b> <span id="findingType"></span></div>
      <div><b>Detail:</b> <span id="findingDetail"></span></div>
      <div><b>Status saat ini:</b> <span id="curDecision">belum_direview</span></div>
    </div>
    <div>
      <label style="font-size:12px;color:#94a3b8;">Catatan (opsional):</label>
      <textarea id="noteInput" placeholder="mis. hapus kotak ganda / tambah kardus kanan bawah / pertahankan GT"></textarea>
    </div>
    <div class="actions">
      <button class="approve" onclick="decide('SETUJU')">Setuju</button>
      <button class="reject" onclick="decide('TOLAK')">Tolak</button>
      <button class="skip" onclick="decide('LEWATI')">Lewati</button>
    </div>
    <div class="nav">
      <button style="flex:1" onclick="move(-1)">← Sebelumnya</button>
      <button style="flex:1" onclick="move(1)">Berikutnya →</button>
    </div>
    <div class="stat">
      Pintasan keyboard: <b>1</b> Setuju · <b>2</b> Tolak · <b>3</b> Lewati · <b>←/→</b> Pindah.<br>
      File keputusan disimpan otomatis di browser (localStorage) sampai Anda klik <b>Ekspor</b>.
    </div>
  </div>
</main>
<script>
const ROWS = {data_json};
const STORE_KEY = 'lscd_review_decisions_v1';
let saved = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}');
let filtered = ROWS.slice();
let idx = 0;

function applyFilter() {{
  const sp = document.getElementById('splitFilter').value;
  filtered = sp === 'all' ? ROWS.slice() : ROWS.filter(r => r.split === sp);
  idx = 0;
  render();
}}
document.getElementById('splitFilter').addEventListener('change', applyFilter);

function render() {{
  const doneCount = ROWS.filter(r => saved[r.id]?.keputusan).length;
  document.getElementById('progressText').textContent = `Selesai: ${{doneCount}} / ${{ROWS.length}}`;
  if (!filtered.length) {{
    document.getElementById('fileName').textContent = '-';
    document.getElementById('preview').src = '';
    return;
  }}
  const r = filtered[idx];
  const st = saved[r.id] || {{}};
  const badge = document.getElementById('splitBadge');
  badge.textContent = r.split.toUpperCase();
  badge.className = 'badge ' + r.split;
  document.getElementById('idxText').textContent = `  #${{idx + 1}} / ${{filtered.length}}`;
  document.getElementById('fileName').textContent = r.file;
  document.getElementById('findingType').textContent = r.type;
  document.getElementById('findingDetail').textContent = r.detail;
  document.getElementById('curDecision').textContent = st.keputusan || 'belum_direview';
  document.getElementById('noteInput').value = st.catatan || '';
  document.getElementById('preview').src = r.overlay_rel;
}}

function decide(choice) {{
  if (!filtered.length) return;
  const r = filtered[idx];
  saved[r.id] = {{
    keputusan: choice,
    catatan: document.getElementById('noteInput').value.trim()
  }};
  localStorage.setItem(STORE_KEY, JSON.stringify(saved));
  if (idx < filtered.length - 1) idx++;
  render();
}}

function move(delta) {{
  if (!filtered.length) return;
  idx = Math.max(0, Math.min(filtered.length - 1, idx + delta));
  render();
}}

function exportCSV() {{
  const cols = ['id', 'split', 'file', 'type', 'detail', 'keputusan', 'catatan'];
  const esc = v => '"' + String(v ?? '').replaceAll('"', '""') + '"';
  const lines = [cols.join(',')];
  for (const r of ROWS) {{
    const st = saved[r.id] || {{}};
    lines.push([r.id, r.split, r.file, r.type, r.detail, st.keputusan || '', st.catatan || ''].map(esc).join(','));
  }}
  const blob = new Blob([lines.join('\\n')], {{type: 'text/csv;charset=utf-8;'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'review_decisions.csv';
  a.click();
}}

window.addEventListener('keydown', e => {{
  if (document.activeElement.tagName === 'TEXTAREA') return;
  if (e.key === '1') decide('SETUJU');
  if (e.key === '2') decide('TOLAK');
  if (e.key === '3') decide('LEWATI');
  if (e.key === 'ArrowRight') move(1);
  if (e.key === 'ArrowLeft') move(-1);
}});

render();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def main():
    ds = Path("data/dataset_yolo")
    raw_dir = Path("data/raw/lscd/images")
    ann_dir = Path("data/raw/lscd/annotations")
    manifest_path = Path("data/manifest.csv")
    audit_dir = Path("data/audit")
    audit_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = list(csv.DictReader(manifest_path.open("r", encoding="utf-8")))
    used_orig_names = {r["original_filename"] for r in manifest_rows}
    used_sessions = {r["session_group"] for r in manifest_rows}

    # Current counts & target counts
    targets = {"val": 50, "test": 50, "train": None}
    cur_counts = {}
    all_hashes = []
    for sp in ("train", "val", "test"):
        imgs = sorted(p for p in (ds / "images" / sp).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        cur_counts[sp] = len(imgs)
        for p in imgs:
            im = cv2.imread(str(p))
            if im is not None:
                all_hashes.append((sp, p.name, st2.compute_phash(im)))

    need = {
        "val": max(0, targets["val"] - cur_counts["val"]),
        "test": max(0, targets["test"] - cur_counts["test"]),
        "train": 50,  # +50 real LSCD images from other sessions
    }
    print(f"Saat ini: {cur_counts} | Tambahan baru dibutuhkan: {need}")

    # Gather unused LSCD candidates from unique sessions not yet used anywhere
    ann_by_key = {}
    candidates = []
    for split_name, json_name in [("train2017", "instances_train2017.json"), ("val2017", "instances_val2017.json")]:
        coco = json.loads((ann_dir / json_name).read_text(encoding="utf-8"))
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            ann_by_key.setdefault(f"{split_name}__{ann['image_id']}", []).append(ann)
        for img in coco.get("images", []):
            fname = img["file_name"]
            if fname in used_orig_names:
                continue
            sess = dl01.infer_session_group(fname)
            if sess in used_sessions:
                continue
            anns = ann_by_key.get(f"{split_name}__{img['id']}", [])
            if not anns:
                continue
            candidates.append(
                {
                    "id": img["id"],
                    "file_name": fname,
                    "split_name": split_name,
                    "session_group": sess,
                    "zip_member": f"images/{split_name}/{fname}",
                    "anns": anns,
                }
            )

    rng = random.Random(2027)
    rng.shuffle(candidates)
    # Assign strictly unique session_group per split
    picked_by_split = {"val": [], "test": [], "train": []}
    reserved_sessions = set(used_sessions)
    order_quota = [("val", need["val"]), ("test", need["test"]), ("train", need["train"])]
    cand_idx = 0
    for sp, q in order_quota:
        while len(picked_by_split[sp]) < q and cand_idx < len(candidates):
            c = candidates[cand_idx]
            cand_idx += 1
            if c["session_group"] in reserved_sessions:
                continue
            reserved_sessions.add(c["session_group"])
            picked_by_split[sp].append(c)

    all_picked = [(sp, c) for sp in ("val", "test", "train") for c in picked_by_split[sp]]
    print(f"Mengunduh {len(all_picked)} gambar nyata LSCD (4 thread ZIP64-safe)...")

    tls = threading.local()

    def get_zf():
        if not hasattr(tls, "zf"):
            tls.zf = zipfile.ZipFile(dl01.RemoteZipFile(dl01.GDRIVE_DOWNLOAD_URL))
        return tls.zf

    def worker(item):
        sp, c = item
        safe_name = f"lscd_{c['split_name']}_{c['id']}_{re.sub(r'[^A-Za-z0-9._-]+', '_', c['file_name'])}"
        dst_raw = raw_dir / safe_name
        if not dst_raw.exists():
            dst_raw.write_bytes(get_zf().read(c["zip_member"]))
        return sp, c, safe_name, dst_raw

    new_manifest_rows = []
    new_files_by_split = defaultdict(list)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    skipped_dup = 0
    skipped_err = 0

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(worker, it) for it in all_picked]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                sp, c, safe_name, dst_raw = fut.result()
            except Exception as exc:
                skipped_err += 1
                print(f"  [GAGAL] {exc}")
                continue
            try:
                with Image.open(dst_raw) as pim:
                    pim.verify()
            except Exception:
                skipped_err += 1
                continue
            im = cv2.imread(str(dst_raw))
            if im is None:
                skipped_err += 1
                continue
            ph = st2.compute_phash(im)
            if any(int(np.count_nonzero(ph != prev_h)) <= 8 for _, _, prev_h in all_hashes):
                skipped_dup += 1
                continue
            h, w = im.shape[:2]
            raw_lbls = []
            for a in c["anns"]:
                bx, by, bw, bh = a["bbox"]
                if bw <= 1 or bh <= 1:
                    continue
                x1, y1 = max(0.0, float(bx)), max(0.0, float(by))
                x2, y2 = min(float(w), float(bx + bw)), min(float(h), float(by + bh))
                nw, nh = (x2 - x1) / w, (y2 - y1) / h
                if nw <= 0 or nh <= 0:
                    continue
                raw_lbls.append((0, (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, nw, nh))
            if not raw_lbls:
                continue
            boxed, adj_labels = sp03.letterbox_with_labels(im, raw_lbls, target=640)
            cv2.imwrite(str(ds / "images" / sp / safe_name), boxed)
            sp03.write_yolo_labels(ds / "labels" / sp / (Path(safe_name).stem + ".txt"), adj_labels)
            all_hashes.append((sp, safe_name, ph))
            new_files_by_split[sp].append(safe_name)
            new_manifest_rows.append(
                {
                    "file": str(dst_raw.as_posix()),
                    "source_url": dl01.GDRIVE_VIEW_URL,
                    "source_repo": dl01.SOURCE_REPO_URL,
                    "lisensi": dl01.LICENSE_NAME,
                    "tanggal_ambil": now_iso,
                    "sumber": f"LSCD_STEP3_{sp.upper()}",
                    "session_group": c["session_group"],
                    "original_filename": c["file_name"],
                    "jumlah_instance": len(adj_labels),
                }
            )
            if done % 25 == 0 or done == len(all_picked):
                print(f"  Progres unduh: {done}/{len(all_picked)} (berhasil={len(new_manifest_rows)}, dup={skipped_dup}, err={skipped_err})")

    # Save updated manifest.csv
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
        w.writerows(manifest_rows + new_manifest_rows)

    # Scan ALL val, test, train and build overlays + review queue (val -> test -> train)
    print("\nMemindai seluruh dataset & membuat antrean review (val -> test -> train)...")
    model = YOLO("runs/lscd_v2_expanded/weights/best.pt")
    ov_root = audit_dir / "overlays_v2"
    for sub in ("val", "test", "train_flagged"):
        d = ov_root / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()

    queue_rows = []
    final_counts = {}
    rid = 0
    for sp in ("val", "test", "train"):
        idir = ds / "images" / sp
        ldir = ds / "labels" / sp
        imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        total_inst = 0
        flagged_imgs = 0
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            gt = st2.load_yolo_xyxy(ldir / (p.stem + ".txt"), w, h)
            total_inst += len(gt)
            res = model.predict(im, conf=0.35, iou=0.6, verbose=False)[0]
            preds = []
            if res.boxes is not None and len(res.boxes) > 0:
                for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                    preds.append(
                        {"x1": float(xyxy[0]), "y1": float(xyxy[1]), "x2": float(xyxy[2]), "y2": float(xyxy[3]), "conf": float(cf)}
                    )

            img_flags = []
            for b in gt:
                if b["area_rel"] < 0.0015:
                    img_flags.append(("tiny_gt_box", f"line={b['line']} area={b['area_rel']:.5f}"))
                if b["aspect"] > 8.0 or b["aspect"] < 0.125:
                    img_flags.append(("extreme_aspect_gt", f"line={b['line']} aspect={b['aspect']:.2f}"))
            for i in range(len(gt)):
                for j in range(i + 1, len(gt)):
                    ov = st2.iou_xyxy(gt[i], gt[j])
                    if ov >= 0.85:
                        img_flags.append(("duplicate_gt_box", f"lines {gt[i]['line']}&{gt[j]['line']} IoU={ov:.2f}"))
            for pr in preds:
                max_ov = max((st2.iou_xyxy(pr, gb) for gb in gt), default=0.0)
                if pr["conf"] >= 0.45 and max_ov < 0.30:
                    img_flags.append(("possible_missing_label", f"pred_conf={pr['conf']:.2f} max_gt_iou={max_ov:.2f}"))
                elif pr["conf"] >= 0.50 and 0.30 <= max_ov < 0.70:
                    img_flags.append(("possible_shifted_box", f"pred_conf={pr['conf']:.2f} max_gt_iou={max_ov:.2f}"))

            is_new = p.name in set(new_files_by_split[sp])
            if img_flags:
                flagged_imgs += 1

            sub_dir = sp if sp in ("val", "test") else "train_flagged"
            ov_rel = f"overlays_v2/{sub_dir}/ov_{p.name}"
            if sp in ("val", "test"):
                cv2.imwrite(str(ov_root / sub_dir / f"ov_{p.name}"), st2.draw_overlay(im, gt, preds, f"{sp.upper()} {p.name}"))
                if img_flags:
                    for ftype, detail in img_flags:
                        rid += 1
                        queue_rows.append({"id": rid, "split": sp, "file": p.name, "type": ftype, "detail": detail, "overlay_rel": ov_rel, "keputusan": "", "catatan": ""})
                elif is_new:
                    rid += 1
                    queue_rows.append({"id": rid, "split": sp, "file": p.name, "type": "new_image_review", "detail": f"GT={len(gt)} Pred={len(preds)}", "overlay_rel": ov_rel, "keputusan": "", "catatan": ""})
            else:
                if img_flags:
                    cv2.imwrite(str(ov_root / sub_dir / f"ov_{p.name}"), st2.draw_overlay(im, gt, preds, f"TRAIN {p.name}"))
                    for ftype, detail in img_flags:
                        rid += 1
                        queue_rows.append({"id": rid, "split": sp, "file": p.name, "type": ftype, "detail": detail, "overlay_rel": ov_rel, "keputusan": "", "catatan": ""})
                elif is_new:
                    cv2.imwrite(str(ov_root / sub_dir / f"ov_{p.name}"), st2.draw_overlay(im, gt, preds, f"TRAIN_NEW {p.name}"))
                    rid += 1
                    queue_rows.append({"id": rid, "split": sp, "file": p.name, "type": "new_image_review", "detail": f"GT={len(gt)} Pred={len(preds)}", "overlay_rel": ov_rel, "keputusan": "", "catatan": ""})

        final_counts[sp] = {"images": len(imgs), "instances": total_inst, "added_now": len(new_files_by_split[sp]), "flagged_images": flagged_imgs}

    qcsv = audit_dir / "review_queue.csv"
    with qcsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "split", "file", "type", "detail", "overlay_rel", "keputusan", "catatan"])
        w.writeheader()
        w.writerows(queue_rows)

    qhtml = audit_dir / "review_ui.html"
    build_html_reviewer(queue_rows, qhtml)

    # Verify zero session overlap across all manifest entries in train/val/test
    by_sp_sess = defaultdict(set)
    for r in manifest_rows + new_manifest_rows:
        fn = Path(r["file"]).name
        for sp in ("train", "val", "test"):
            if (ds / "images" / sp / fn).exists():
                by_sp_sess[sp].add(r["session_group"])

    summary = {
        "final_counts": final_counts,
        "skipped_dup_phash": skipped_dup,
        "skipped_error": skipped_err,
        "session_overlap": {
            "train_val": len(by_sp_sess["train"] & by_sp_sess["val"]),
            "train_test": len(by_sp_sess["train"] & by_sp_sess["test"]),
            "val_test": len(by_sp_sess["val"] & by_sp_sess["test"]),
        },
        "review_queue_total": len(queue_rows),
        "review_queue_by_split": {
            sp: sum(1 for r in queue_rows if r["split"] == sp) for sp in ("val", "test", "train")
        },
        "review_csv": str(qcsv),
        "review_html": str(qhtml),
    }
    (audit_dir / "step3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
