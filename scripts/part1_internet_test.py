"""
part1_internet_test.py
BAGIAN 1:
1. Mencari 30 foto NYATA berlisensi jelas dari Wikimedia Commons API
   (CC0, Public Domain, CC BY, CC BY-SA) — mencakup:
   - kardus menumpuk / gudang / tertutup / miring / jauh
   - kardus di dalam truk / kontainer
   - foto TANPA kardus (hard negative: kontainer kosong, gudang kosong, palet kosong)
2. Mencatat URL halaman, URL file, dan lisensi di `data/internet_test/internet_manifest.csv`.
3. TIDAK dipakai training. Menjalankan `runs/exp_suite/fast1_n_640_60ep_s42/weights/best.pt`
   dengan `conf = 0.45`.
4. Membuat galeri HTML interaktif `data/internet_test/review_gallery.html` agar pengguna
   bisa menandai: Benar / Terlewat / Salah Deteksi.
   (Tidak menghitung atau menyebut akurasi sebelum ada penandaan pengguna!)
"""

import csv
import json
import re
import time
from pathlib import Path

import cv2
import requests
from ultralytics import YOLO

API_URL = "https://api.openverse.org/v1/images/"
HEADERS = {"User-Agent": "LogistikBoxDetectorEval/1.0 (academic project)"}
ALLOWED_LICENSE_KEYWORDS = ("cc0", "pdm", "by", "by-sa")

SEARCH_PLAN = [
    ("tumpukan_gudang", "cardboard boxes warehouse stacked", 8),
    ("tertutup_miring_jauh", "cardboard boxes pallet shipping", 8),
    ("kontainer_truk", "loading boxes truck cargo", 6),
    ("tanpa_kardus", "empty shipping container interior", 4),
    ("tanpa_kardus", "empty warehouse interior floor", 4),
]


def is_allowed_license(lic_short: str) -> bool:
    s = (lic_short or "").lower()
    if "nc" in s or "nd" in s:
        return False
    return s in ALLOWED_LICENSE_KEYWORDS


def search_commons(query: str, limit: int = 20):
    params = {
        "q": query,
        "license": "cc0,pdm,by,by-sa",
        "page_size": limit,
    }
    r = requests.get(API_URL, params=params, headers=HEADERS, timeout=25)
    r.raise_for_status()
    results = r.json().get("results", [])
    out = []
    for it in results:
        img_url = it.get("url", "")
        if not img_url or "upload.wikimedia.org" in img_url:
            continue
        lic = it.get("license", "")
        if not is_allowed_license(lic):
            continue
        lic_ver = it.get("license_version", "")
        lic_label = f"CC {lic.upper()} {lic_ver}".strip() if lic not in ("cc0", "pdm") else lic.upper()
        out.append(
            {
                "title": it.get("title", ""),
                "page_url": it.get("foreign_landing_url", img_url),
                "img_url": img_url,
                "license": lic_label,
                "license_url": it.get("license_url", ""),
                "width": it.get("width"),
                "height": it.get("height"),
            }
        )
    return out


def build_gallery_html(rows: list, out_html: Path):
    data_json = json.dumps(rows, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Galeri Uji Foto Internet (30 Foto — conf=0.45)</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ position: sticky; top: 0; z-index: 10; background: #1e293b; border-bottom: 1px solid #334155; padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }}
  header h1 {{ font-size: 16px; margin: 0; margin-right: auto; }}
  .stat {{ font-size: 13px; color: #94a3b8; }}
  button {{ background: #334155; color: #f8fafc; border: 1px solid #475569; padding: 6px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; }}
  button.export {{ background: #2563eb; border-color: #3b82f6; padding: 8px 14px; font-weight: 600; }}
  button.active-ok {{ background: #15803d; border-color: #22c55e; }}
  button.active-fn {{ background: #b45309; border-color: #f59e0b; }}
  button.active-fp {{ background: #b91c1c; border-color: #ef4444; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; padding: 20px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card img {{ width: 100%; height: 260px; object-fit: contain; background: #020617; }}
  .body {{ padding: 12px; display: flex; flex-direction: column; gap: 8px; font-size: 12px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #334155; color: #cbd5e1; font-size: 11px; }}
  .neg {{ background: #4c1d95; color: #ede9fe; }}
  .btns {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }}
  input[type=text] {{ width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 6px 8px; font-size: 12px; }}
  a {{ color: #60a5fa; text-decoration: none; }}
</style>
</head>
<body>
<header>
  <h1>Galeri Uji Foto Internet — Model best.pt (conf = 0.45)</h1>
  <span class="stat" id="summaryStat">Belum ada penandaan (0 / {len(rows)})</span>
  <button class="export" onclick="exportCSV()">Ekspor internet_review.csv</button>
</header>
<div class="grid" id="grid"></div>
<script>
const ROWS = {data_json};
const KEY = 'internet_test_review_v1';
let marks = JSON.parse(localStorage.getItem(KEY) || '{{}}');

function render() {{
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  let done = 0, cOk = 0, cFn = 0, cFp = 0;
  for (const r of ROWS) {{
    const st = marks[r.id] || {{}};
    if (st.status) done++;
    if (st.status === 'benar') cOk++;
    if (st.status === 'terlewat') cFn++;
    if (st.status === 'salah_deteksi') cFp++;
    const isNeg = r.kategori === 'tanpa_kardus';
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <a href="${{r.overlay_rel}}" target="_blank"><img src="${{r.overlay_rel}}" alt="${{r.file}}"></a>
      <div class="body">
        <div>
          <span class="badge ${{isNeg ? 'neg' : ''}}">${{r.kategori}}</span>
          <span class="badge">${{r.lisensi}}</span>
          <span class="badge">Pred: ${{r.jumlah_deteksi}} kotak</span>
        </div>
        <div><b>#${{r.id}}</b> ${{r.file}} — <a href="${{r.page_url}}" target="_blank">sumber</a></div>
        <div class="btns">
          <button class="${{st.status==='benar' ? 'active-ok' : ''}}" onclick="mark(${{r.id}}, 'benar')">Benar</button>
          <button class="${{st.status==='terlewat' ? 'active-fn' : ''}}" onclick="mark(${{r.id}}, 'terlewat')">Terlewat</button>
          <button class="${{st.status==='salah_deteksi' ? 'active-fp' : ''}}" onclick="mark(${{r.id}}, 'salah_deteksi')">Salah Deteksi</button>
        </div>
        <input type="text" placeholder="Catatan opsional..." value="${{(st.catatan||'').replaceAll('"','&quot;')}}" onchange="setNote(${{r.id}}, this.value)">
      </div>`;
    grid.appendChild(card);
  }}
  document.getElementById('summaryStat').textContent = `Ditandai: ${{done}}/${{ROWS.length}} (Benar: ${{cOk}} | Terlewat: ${{cFn}} | Salah: ${{cFp}})`;
}}

function mark(id, status) {{
  marks[id] = marks[id] || {{}};
  marks[id].status = status;
  localStorage.setItem(KEY, JSON.stringify(marks));
  render();
}}

function setNote(id, txt) {{
  marks[id] = marks[id] || {{}};
  marks[id].catatan = txt;
  localStorage.setItem(KEY, JSON.stringify(marks));
}}

function exportCSV() {{
  const cols = ['id','file','kategori','lisensi','page_url','jumlah_deteksi','status_review','catatan'];
  const esc = v => '"' + String(v ?? '').replaceAll('"','""') + '"';
  const lines = [cols.join(',')];
  for (const r of ROWS) {{
    const st = marks[r.id] || {{}};
    lines.push([r.id, r.file, r.kategori, r.lisensi, r.page_url, r.jumlah_deteksi, st.status||'', st.catatan||''].map(esc).join(','));
  }}
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], {{type:'text/csv;charset=utf-8;'}}));
  a.download = 'internet_review.csv';
  a.click();
}}

render();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def main():
    out_root = Path("data/internet_test")
    img_dir = out_root / "images"
    ov_dir = out_root / "overlays"
    img_dir.mkdir(parents=True, exist_ok=True)
    ov_dir.mkdir(parents=True, exist_ok=True)

    seen_urls = set()
    selected = []
    for kategori, query, quota in SEARCH_PLAN:
        print(f"Mencari Wikimedia Commons [{kategori}]: '{query}' (target {quota})...")
        try:
            items = search_commons(query, limit=15)
        except Exception as exc:
            print(f"  [ERR] {exc}")
            continue
        got = 0
        for it in items:
            if got >= quota:
                break
            if it["page_url"] in seen_urls:
                continue
            seen_urls.add(it["page_url"])
            fname = f"net_{len(selected)+1:02d}_{kategori}.jpg"
            dst = img_dir / fname
            try:
                r = requests.get(it["img_url"], headers=HEADERS, timeout=25)
                r.raise_for_status()
                dst.write_bytes(r.content)
                im = cv2.imread(str(dst))
                if im is None or im.size == 0:
                    dst.unlink(missing_ok=True)
                    continue
                selected.append(
                    {
                        "id": len(selected) + 1,
                        "file": fname,
                        "kategori": kategori,
                        "lisensi": it["license"],
                        "page_url": it["page_url"],
                        "img_url": it["img_url"],
                        "title": it["title"],
                    }
                )
                got += 1
                time.sleep(0.6)
            except Exception as exc:
                print(f"    skip {it['title'][:40]}: {exc}")
                dst.unlink(missing_ok=True)
                continue
        print(f"  Dapat {got}/{quota} gambar")

    print(f"\nTotal foto internet terkumpul: {len(selected)}. Menjalankan best.pt (conf=0.45)...")
    model = YOLO("runs/exp_suite/fast1_n_640_60ep_s42/weights/best.pt")
    rows = []
    for item in selected:
        src = img_dir / item["file"]
        im = cv2.imread(str(src))
        res = model.predict(im, imgsz=640, conf=0.45, iou=0.6, verbose=False)[0]
        canvas = im.copy()
        n_det = 0
        if res.boxes is not None and len(res.boxes) > 0:
            n_det = len(res.boxes)
            for xyxy, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255), 3)
                cv2.putText(canvas, f"carton {cf:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2, cv2.LINE_AA)
        ov_name = f"ov_{item['file']}"
        cv2.imwrite(str(ov_dir / ov_name), canvas)
        row = dict(item)
        row["jumlah_deteksi"] = n_det
        row["overlay_rel"] = f"overlays/{ov_name}"
        rows.append(row)

    manifest_csv = out_root / "internet_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "file", "kategori", "lisensi", "page_url", "img_url", "title", "jumlah_deteksi"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ["id", "file", "kategori", "lisensi", "page_url", "img_url", "title", "jumlah_deteksi"]})

    gallery_html = out_root / "review_gallery.html"
    build_gallery_html(rows, gallery_html)
    print(f"Selesai! Manifest: {manifest_csv} | Galeri HTML: {gallery_html}")
    print("Catatan: Tidak ada angka akurasi yang dihitung sebelum penandaan pengguna selesai.")


if __name__ == "__main__":
    main()
