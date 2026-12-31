"""
pack_csv_interactive.py
BAGIAN 2:
Mesin penyusunan kontainer 20/40 ft (atau ukuran kustom) dari CSV input pengguna.
- Algoritma: Extreme-Point Heuristic, urut volume/berat terbesar.
- Cek otomatis: tidak tumpang tindih, tidak keluar kontainer, muat lewat pintu,
  tumpuan cukup (>= 0.80), batas tumpukan (stackable & max_stack_kg), payload,
  dan pusat gravitasi (CoG).
- Menghasilkan visualisasi **3D interaktif HTML mandiri** (drag untuk putar, zoom,
  slider urutan muat langkah demi langkah, tombol Play/Pause, % ruang/berat, dan
  daftar box tidak muat).
- Menyertakan mode uji jawaban diketahui (`--self-test`): 8 kubus 1x1x1 m dalam
  ruang 2x2x2 m HARUS muat semua (8/8, 100.00% volume, 0 pelanggaran).
"""

import argparse
import csv
import json
from pathlib import Path

from container_spec import ContainerSpec, SIMULATION_CONTAINERS
from pack_3d import CargoItem, pack_extreme_point


def load_boxes_from_csv(csv_path: Path):
    items = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not (r.get("id") or "").strip():
                continue
            qty = max(1, int(r.get("jumlah") or 1))
            rot_raw = (r.get("boleh_diputar") or "upright_only").strip().lower()
            if rot_raw in ("ya", "true", "1", "all"):
                allow = "all"
            elif rot_raw in ("tidak", "false", "0", "fixed"):
                allow = "fixed"
            else:
                allow = "upright_only"
            stackable = (r.get("stackable") or "true").strip().lower() not in ("tidak", "false", "0")
            for k in range(1, qty + 1):
                bid = f"{r['id'].strip()}-{k:02d}" if qty > 1 else r["id"].strip()
                items.append(
                    CargoItem(
                        item_id=bid,
                        length_m=float(r["panjang_m"]),
                        width_m=float(r["lebar_m"]),
                        height_m=float(r["tinggi_m"]),
                        weight_kg=float(r["berat_kg"]),
                        unload_order=int(r.get("unload_order") or 1),
                        allow_rotation=allow,
                        stackable=stackable,
                        max_stack_kg=float(r.get("max_stack_kg") or 500.0),
                        label=(r.get("label") or r["id"]).strip(),
                    )
                )
    return items


def build_interactive_3d_html(result, out_html: Path, title: str):
    """Membuat visualisasi 3D HTML5 Canvas mandiri (offline, tanpa CDN)."""
    payload = {
        "title": title,
        "method": result.method,
        "constraints_ok": result.constraints_ok,
        "violations": result.constraint_violations,
        "unfitted": [{"id": it.item_id, "reason": r} for it, r in result.unfitted],
        "containers": [
            {
                "idx": c.container_idx,
                "code": c.spec.code,
                "L": c.spec.inner_l,
                "W": c.spec.inner_w,
                "H": c.spec.inner_h,
                "vol_pct": round(c.volume_pct, 2),
                "wt_kg": round(c.total_weight_kg, 2),
                "wt_pct": round(c.weight_pct, 2),
                "cog": [round(v, 3) for v in c.cog],
                "cog_pct": [round(v, 1) for v in c.cog_pct],
                "boxes": [
                    {
                        "seq": b.load_seq,
                        "id": b.item.item_id,
                        "label": b.item.label or b.item.item_id,
                        "x": b.x, "y": b.y, "z": b.z,
                        "dx": b.dx, "dy": b.dy, "dz": b.dz,
                        "wt": b.item.weight_kg,
                        "sup": round(b.support_ratio, 2),
                        "uo": b.item.unload_order,
                    }
                    for b in c.placed
                ],
            }
            for c in result.containers
        ],
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; display: grid; grid-template-columns: 1fr 340px; height: 100vh; }}
  #canvasWrap {{ position: relative; background: #020617; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  aside {{ background: #1e293b; border-left: 1px solid #334155; padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; font-size: 13px; }}
  h2 {{ font-size: 15px; margin: 0; }}
  .box {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }}
  .ok {{ color: #4ade80; font-weight: 700; }}
  .bad {{ color: #f87171; font-weight: 700; }}
  button, select {{ background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 6px 10px; cursor: pointer; }}
  input[type=range] {{ width: 100%; }}
  ul {{ margin: 4px 0 0 18px; padding: 0; font-size: 12px; }}
</style>
</head>
<body>
<div id="canvasWrap"><canvas id="c"></canvas></div>
<aside>
  <h2>{title}</h2>
  <div class="box" id="stats"></div>
  <div class="box">
    <label>Kontainer:</label>
    <select id="cSel"></select>
    <div style="margin-top:10px;">
      <label>Urutan muat: <b id="stepLbl">0</b></label>
      <input type="range" id="stepSlider" min="0" max="0" value="0">
      <div style="display:flex;gap:8px;margin-top:6px;">
        <button id="playBtn" onclick="togglePlay()">Play</button>
        <button onclick="setStep(0)">Reset</button>
        <button onclick="showAll()">Semua</button>
      </div>
    </div>
  </div>
  <div class="box" id="stepDetail">Drag untuk memutar 3D · Scroll untuk zoom.</div>
  <div class="box" id="unfitBox"></div>
</aside>
<script>
const DATA = {data_json};
const COLORS = ['#2563eb','#16a34a','#d97706','#dc2626','#7c3aed','#0891b2','#db2777','#65a30d'];
let cIdx = 0, step = 0, yaw = -0.7, pitch = 0.45, zoom = 1.0, dragging = false, lx = 0, ly = 0, timer = null;
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');

const cSel = document.getElementById('cSel');
DATA.containers.forEach((c, i) => {{
  const o = document.createElement('option');
  o.value = i; o.textContent = `Kontainer #${{c.idx}} (${{c.code}} — ${{c.boxes.length}} box)`;
  cSel.appendChild(o);
}});
cSel.addEventListener('change', () => {{ cIdx = +cSel.value; showAll(); }});

function setStep(v) {{
  const c = DATA.containers[cIdx];
  step = Math.max(0, Math.min(c.boxes.length, v));
  document.getElementById('stepSlider').value = step;
  document.getElementById('stepLbl').textContent = `${{step}} / ${{c.boxes.length}}`;
  if (step > 0) {{
    const b = c.boxes[step - 1];
    document.getElementById('stepDetail').innerHTML =
      `<b>Langkah #${{b.seq}}: ${{b.id}}</b><br>Posisi (x,y,z): (${{b.x.toFixed(2)}}, ${{b.y.toFixed(2)}}, ${{b.z.toFixed(2)}}) m<br>` +
      `Ukuran: ${{b.dx.toFixed(2)}}×${{b.dy.toFixed(2)}}×${{b.dz.toFixed(2)}} m · Berat: ${{b.wt}} kg · Tumpuan: ${{(b.sup*100).toFixed(0)}}%`;
  }} else {{
    document.getElementById('stepDetail').textContent = 'Kontainer kosong. Geser slider atau klik Play.';
  }}
  draw();
}}
function showAll() {{
  const c = DATA.containers[cIdx];
  document.getElementById('stepSlider').max = c.boxes.length;
  setStep(c.boxes.length);
}}
function togglePlay() {{
  if (timer) {{ clearInterval(timer); timer = null; document.getElementById('playBtn').textContent = 'Play'; return; }}
  if (step >= DATA.containers[cIdx].boxes.length) step = 0;
  document.getElementById('playBtn').textContent = 'Pause';
  timer = setInterval(() => {{
    if (step >= DATA.containers[cIdx].boxes.length) {{ togglePlay(); return; }}
    setStep(step + 1);
  }}, 450);
}}
document.getElementById('stepSlider').addEventListener('input', e => setStep(+e.target.value));

canvas.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.2, Math.min(1.4, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
}});
canvas.addEventListener('wheel', e => {{ e.preventDefault(); zoom = Math.max(0.4, Math.min(3.0, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); draw(); }}, {{passive:false}});

function resize() {{ canvas.width = canvas.clientWidth; canvas.height = canvas.clientHeight; draw(); }}
window.addEventListener('resize', resize);

function project(x, y, z, c, scale, cx, cy) {{
  const px = x - c.L / 2, py = y - c.W / 2, pz = z - c.H / 2;
  const rx = px * Math.cos(yaw) - py * Math.sin(yaw);
  const ry = px * Math.sin(yaw) + py * Math.cos(yaw);
  const rz = pz;
  const ty = ry * Math.cos(pitch) - rz * Math.sin(pitch);
  const tz = ry * Math.sin(pitch) + rz * Math.cos(pitch);
  return [cx + rx * scale, cy - tz * scale, ty];
}}

function drawCube(x, y, z, dx, dy, dz, color, alpha, c, scale, cx, cy, stroke='#0f172a') {{
  const v = [
    [x,y,z],[x+dx,y,z],[x+dx,y+dy,z],[x,y+dy,z],
    [x,y,z+dz],[x+dx,y,z+dz],[x+dx,y+dy,z+dz],[x,y+dy,z+dz]
  ].map(p => project(p[0],p[1],p[2],c,scale,cx,cy));
  const faces = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[4,7,3,0]];
  const sorted = faces.map(f => ({{ f, depth: f.reduce((s,i)=>s+v[i][2],0)/4 }})).sort((a,b)=>a.depth-b.depth);
  ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = stroke; ctx.lineWidth = 1;
  for (const {{f}} of sorted) {{
    ctx.beginPath(); ctx.moveTo(v[f[0]][0], v[f[0]][1]);
    for (let k=1;k<4;k++) ctx.lineTo(v[f[k]][0], v[f[k]][1]);
    ctx.closePath();
    if (color) {{ ctx.fillStyle = color; ctx.fill(); }}
    ctx.stroke();
  }}
  ctx.restore();
  return v.reduce((s,p)=>s+p[2],0)/8;
}}

function draw() {{
  if (!DATA.containers.length) return;
  const c = DATA.containers[cIdx];
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const maxD = Math.max(c.L, c.W, c.H);
  const scale = Math.min(w, h) * 0.52 / maxD * zoom;
  const cx = w / 2, cy = h / 2;

  // Container wireframe
  drawCube(0,0,0,c.L,c.W,c.H,null,0.9,c,scale,cx,cy,'#64748b');

  // Visible boxes sorted back-to-front
  const vis = c.boxes.slice(0, step).map((b, i) => {{
    const p = project(b.x+b.dx/2, b.y+b.dy/2, b.z+b.dz/2, c, scale, cx, cy);
    return {{ b, i, depth: p[2] }};
  }}).sort((a,b)=>a.depth-b.depth);

  for (const {{b, i}} of vis) {{
    const col = COLORS[i % COLORS.length];
    drawCube(b.x, b.y, b.z, b.dx, b.dy, b.dz, col, 0.78, c, scale, cx, cy, '#0f172a');
  }}

  // CoG marker
  const cogP = project(c.cog[0], c.cog[1], c.cog[2], c, scale, cx, cy);
  ctx.beginPath(); ctx.arc(cogP[0], cogP[1], 6, 0, Math.PI*2);
  ctx.fillStyle = '#ef4444'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();

  const statusHtml = DATA.constraints_ok ? '<span class="ok">SEMUA KENDALA OK</span>' : '<span class="bad">ADA PELANGGARAN</span>';
  document.getElementById('stats').innerHTML =
    `<div><b>Metode:</b> ${{DATA.method}}</div>` +
    `<div><b>Ruang terisi:</b> ${{c.vol_pct}}%</div>` +
    `<div><b>Berat terisi:</b> ${{c.wt_kg}} kg (${{c.wt_pct}}%)</div>` +
    `<div><b>Pusat gravitasi:</b> (${{c.cog[0]}}, ${{c.cog[1]}}, ${{c.cog[2]}}) m [${{c.cog_pct[0]}}%, ${{c.cog_pct[1]}}%]</div>` +
    `<div><b>Status:</b> ${{statusHtml}}</div>` +
    (DATA.violations.length ? `<ul>${{DATA.violations.map(v=>`<li class="bad">${{v}}</li>`).join('')}}</ul>` : '');

  document.getElementById('unfitBox').innerHTML =
    `<b>Box tidak muat (${{DATA.unfitted.length}}):</b>` +
    (DATA.unfitted.length ? `<ul>${{DATA.unfitted.map(u=>`<li>${{u.id}}: ${{u.reason}}</li>`).join('')}}</ul>` : ' <i>Tidak ada (semua muat).</i>');
}}

resize();
showAll();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Susun box dari CSV dengan 3D interaktif.")
    parser.add_argument("--self-test", action="store_true", help="Uji 8 kubus 1x1x1 m dalam ruang 2x2x2 m")
    parser.add_argument("--csv", type=Path, default=Path("data/packing_input_boxes.csv"))
    parser.add_argument("--container", type=str, default="20ft", choices=["20ft", "40ft", "custom"])
    parser.add_argument("--inner-l", type=float, default=None)
    parser.add_argument("--inner-w", type=float, default=None)
    parser.add_argument("--inner-h", type=float, default=None)
    parser.add_argument("--payload-kg", type=float, default=None)
    parser.add_argument("--out-html", type=Path, default=Path("runs/packing_interactive/layout_3d.html"))
    args = parser.parse_args()

    if args.self_test:
        spec = ContainerSpec(
            code="uji_2x2x2",
            teu=0,
            inner_l=2.0, inner_w=2.0, inner_h=2.0,
            door_w=2.0, door_h=2.0,
            max_payload_kg=1000.0,
            csc_verified=False,
            tarif=None,
            sumber_spec="SELF_TEST_8_KUBUS_1M",
        )
        items = [
            CargoItem(f"KUBUS-{i}", 1.0, 1.0, 1.0, 100.0, unload_order=1, allow_rotation="fixed", stackable=True, max_stack_kg=500.0, label="Kubus 1m")
            for i in range(1, 9)
        ]
        res = pack_extreme_point(items, spec, min_support_ratio=0.80)
        passed = (
            res.n_containers == 1
            and len(res.containers[0].placed) == 8
            and len(res.unfitted) == 0
            and abs(res.containers[0].volume_pct - 100.0) < 1e-4
            and res.constraints_ok
        )
        out_html = Path("runs/packing_interactive/self_test_8_cubes.html")
        build_interactive_3d_html(res, out_html, "Self-Test: 8 Kubus 1m dalam Ruang 2×2×2 m")
        print(json.dumps({
            "self_test_passed": passed,
            "containers_used": res.n_containers,
            "placed": len(res.containers[0].placed) if res.containers else 0,
            "unfitted": len(res.unfitted),
            "volume_pct": round(res.containers[0].volume_pct, 2) if res.containers else 0.0,
            "weight_kg": res.containers[0].total_weight_kg if res.containers else 0.0,
            "cog_m": [round(v, 3) for v in res.containers[0].cog] if res.containers else [],
            "constraints_ok": res.constraints_ok,
            "violations": res.constraint_violations,
            "html_3d": str(out_html),
        }, indent=2, ensure_ascii=False))
        return

    if args.container == "custom" and all(v is not None for v in (args.inner_l, args.inner_w, args.inner_h, args.payload_kg)):
        spec = ContainerSpec(
            code="custom", teu=0,
            inner_l=args.inner_l, inner_w=args.inner_w, inner_h=args.inner_h,
            door_w=args.inner_w, door_h=args.inner_h,
            max_payload_kg=args.payload_kg,
            csc_verified=False, tarif=None, sumber_spec="INPUT_PENGGUNA",
        )
    else:
        base = SIMULATION_CONTAINERS[args.container if args.container in ("20ft", "40ft") else "20ft"]
        spec = ContainerSpec(
            code=base.code, teu=base.teu,
            inner_l=args.inner_l or base.inner_l,
            inner_w=args.inner_w or base.inner_w,
            inner_h=args.inner_h or base.inner_h,
            door_w=base.door_w, door_h=base.door_h,
            max_payload_kg=args.payload_kg or base.max_payload_kg,
            csc_verified=base.csc_verified, tarif=None, sumber_spec=base.sumber_spec,
        )

    items = load_boxes_from_csv(args.csv)
    if not items:
        print(f"CSV {args.csv} belum berisi data box. Isi ukuran asli (m) & berat (kg) terlebih dahulu.")
        return

    res = pack_extreme_point(items, spec, min_support_ratio=0.80)
    build_interactive_3d_html(res, args.out_html, f"Susunan Kontainer {spec.code} (Extreme-Point)")
    print(f"Selesai! {len(items) - len(res.unfitted)}/{len(items)} box muat dalam {res.n_containers} kontainer. HTML: {args.out_html}")


if __name__ == "__main__":
    main()
