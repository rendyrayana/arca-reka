// Four-view anchor painting (spec Section 5). Paint flat, fully opaque anchor colours on
// orthographic pictures; the backend back-projects them to faces with the evaluation's rules.
const VIEWS = ['front', 'back', 'left', 'right'];

export function setupViews(app) {
  const { S, $ } = app;
  const V = {};                 // view -> {w, h, grey:ImageBitmap, data:ImageData, u32, canvas, ctx}
  let cur = 'front', meta = null, mesh = null;
  const cam = { s: 1, x: 0, y: 0 };    // screen = img * s + (x, y)
  const stage = $('stage'), sctx = stage.getContext('2d');
  const undo = [], redo = [];
  let stroke = null;            // {view, idx:[], old:[], last:[x,y]}
  let touched = null;           // Uint8Array per current view, reused
  const changed = new Set();    // views edited since the last autosave

  // ------------------------------------------------------------ loading
  async function load(meshName) {
    mesh = meshName; meta = await (await fetch('/api/views/' + encodeURIComponent(meshName))).json();
    for (const v of VIEWS) {
      const [w, h] = meta[v].px;
      const canvas = new OffscreenCanvas(w, h), ctx = canvas.getContext('2d', { willReadFrequently: true });
      const data = ctx.createImageData(w, h);
      V[v] = { w, h, grey: null, data, u32: new Uint32Array(data.data.buffer), canvas, ctx, dirty: true };
      createImageBitmap(await (await fetch(`/api/view_image/${encodeURIComponent(meshName)}/${v}`)).blob())
        .then(b => { V[v].grey = b; if (v === cur) draw(); });
    }
    undo.length = 0; redo.length = 0;
    $('draftBtn').hidden = !VIEWS.some(v => meta[v].has_draft);
    select('front', true);
  }

  async function loadImages(urlFor, which) {
    for (const v of which) {
      const r = await fetch(urlFor(v)); if (!r.ok) continue;
      const img = await createImageBitmap(await r.blob());
      const c = new OffscreenCanvas(V[v].w, V[v].h), x = c.getContext('2d');
      x.drawImage(img, 0, 0);
      V[v].data.data.set(x.getImageData(0, 0, V[v].w, V[v].h).data);
      V[v].dirty = true;
    }
    undo.length = 0; redo.length = 0; draw();
  }
  async function loadDrafts() {
    const which = VIEWS.filter(v => meta[v].has_draft);
    await loadImages(v => `/api/view_layer/${encodeURIComponent(mesh)}/${v}`, which);
    which.forEach(v => changed.add(v)); app.layersChanged();
    return which;
  }
  const loadSaved = which => loadImages(v => `/api/session/${encodeURIComponent(mesh)}/layer/${v}?t=${Date.now()}`, which);

  // ------------------------------------------------------------ view / camera
  function select(v, fit) {
    cur = v;
    document.querySelectorAll('#viewTabs button').forEach(b => b.classList.toggle('on', b.dataset.view === v));
    touched = new Uint8Array(V[v].w * V[v].h);
    if (fit) fitView(); else draw();
  }
  function fitView() {
    const r = stage.getBoundingClientRect(), { w, h } = V[cur];
    stage.width = r.width * devicePixelRatio; stage.height = r.height * devicePixelRatio;
    cam.s = Math.min(stage.width / w, stage.height / h) * 0.95;
    cam.x = (stage.width - w * cam.s) / 2; cam.y = (stage.height - h * cam.s) / 2;
    draw();
  }
  function draw() {
    const v = V[cur]; if (!v) return;
    if (v.dirty) { v.ctx.putImageData(v.data, 0, 0); v.dirty = false; }
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    sctx.fillStyle = '#f4f2ee'; sctx.fillRect(0, 0, stage.width, stage.height);
    sctx.setTransform(cam.s, 0, 0, cam.s, cam.x, cam.y);
    sctx.imageSmoothingEnabled = cam.s < 1;
    sctx.fillStyle = '#ffffff'; sctx.fillRect(0, 0, v.w, v.h);
    if (v.grey) sctx.drawImage(v.grey, 0, 0);
    sctx.globalAlpha = +$('layerOpacity').value; sctx.imageSmoothingEnabled = false;
    sctx.drawImage(v.canvas, 0, 0); sctx.globalAlpha = 1;
    sctx.strokeStyle = '#b9b2a6'; sctx.lineWidth = 1 / cam.s; sctx.strokeRect(0, 0, v.w, v.h);
    if (hover && S.mode !== 'orbit') {
      sctx.beginPath(); sctx.arc(hover[0], hover[1], radiusPx(), 0, Math.PI * 2);
      sctx.strokeStyle = S.mode === 'erase' ? '#b00020' : '#1f1d1a'; sctx.lineWidth = 1.5 / cam.s; sctx.stroke();
    }
  }
  new ResizeObserver(() => { if (S.workspace === 'views' && meta) fitView(); }).observe(stage);

  // brush radius: same world radius as the 3D brush, converted to picture pixels
  const radiusPx = () => { const e = meta[cur].extent; return Math.max(1, S.radius / (e[1] - e[0]) * V[cur].w); };
  const toImg = ev => {
    const r = stage.getBoundingClientRect();
    const sx = (ev.clientX - r.left) * devicePixelRatio, sy = (ev.clientY - r.top) * devicePixelRatio;
    return [(sx - cam.x) / cam.s, (sy - cam.y) / cam.s];
  };

  // ------------------------------------------------------------ painting (flat colour, no antialiasing)
  const packRGBA = (hex, a) => {
    const n = parseInt(hex.slice(1), 16);
    return (((a & 255) << 24) | ((n & 255) << 16) | (((n >> 8) & 255) << 8) | ((n >> 16) & 255)) >>> 0;   // little-endian RGBA, unsigned
  };
  function stamp(cx, cy, erase) {
    const v = V[cur], r = radiusPx(), r2 = r * r, u = v.u32;
    const col = S.active >= 0 ? packRGBA(S.anchors[S.active].color, 255) : 0;
    const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(v.w - 1, Math.ceil(cx + r));
    const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(v.h - 1, Math.ceil(cy + r));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const dx = x + 0.5 - cx, dy = y + 0.5 - cy; if (dx * dx + dy * dy > r2) continue;
      const i = y * v.w + x, old = u[i], empty = (old >>> 24) === 0;
      let nv;
      if (erase) { if (empty || (S.protect && S.active >= 0 && old !== col)) continue; nv = 0; }
      else { if (S.active < 0 || old === col || (S.protect && !empty)) continue; nv = col; }
      if (!touched[i]) { touched[i] = 1; stroke.idx.push(i); stroke.old.push(old); }
      u[i] = nv;
    }
    v.dirty = true;
  }
  function strokeTo(p, erase) {
    const [x0, y0] = stroke.last || p, d = Math.hypot(p[0] - x0, p[1] - y0), step = Math.max(1, radiusPx() / 3);
    const n = Math.max(1, Math.ceil(d / step));
    for (let k = 1; k <= n; k++) stamp(x0 + (p[0] - x0) * k / n, y0 + (p[1] - y0) * k / n, erase);
    if (!stroke.last) stamp(p[0], p[1], erase);
    stroke.last = p;
  }
  function endStroke() {
    if (!stroke) return;
    for (const i of stroke.idx) touched[i] = 0;
    if (stroke.idx.length) {
      undo.push({ view: stroke.view, idx: Uint32Array.from(stroke.idx), old: Uint32Array.from(stroke.old) });
      if (undo.length > 100) undo.shift();
      redo.length = 0; changed.add(stroke.view); app.layersChanged();
    }
    stroke = null;
  }
  function applyDiff(from, to) {
    const d = from.pop(); if (!d) return;
    const v = V[d.view], u = v.u32, cur_ = new Uint32Array(d.idx.length);
    d.idx.forEach((i, k) => { cur_[k] = u[i]; u[i] = d.old[k]; });
    to.push({ view: d.view, idx: d.idx, old: cur_ });
    v.dirty = true; changed.add(d.view); if (d.view !== cur) select(d.view); draw(); app.layersChanged();
  }

  // ------------------------------------------------------------ pointer
  let hover = null, pan = null;
  stage.addEventListener('contextmenu', e => e.preventDefault());
  stage.addEventListener('pointerdown', e => {
    stage.setPointerCapture(e.pointerId);
    if (e.button === 0 && S.mode !== 'orbit') {
      stroke = { view: cur, idx: [], old: [], last: null };
      strokeTo(toImg(e), S.mode === 'erase' || e.altKey); draw();
    } else pan = [e.clientX, e.clientY];
  });
  stage.addEventListener('pointermove', e => {
    hover = toImg(e);
    if (stroke) strokeTo(hover, S.mode === 'erase' || e.altKey);
    else if (pan) {
      cam.x += (e.clientX - pan[0]) * devicePixelRatio; cam.y += (e.clientY - pan[1]) * devicePixelRatio; pan = [e.clientX, e.clientY];
    }
    draw();
  });
  stage.addEventListener('pointerup', () => { endStroke(); pan = null; draw(); });
  stage.addEventListener('pointerleave', () => { hover = null; draw(); });
  stage.addEventListener('wheel', e => {
    e.preventDefault();
    const r = stage.getBoundingClientRect();
    const sx = (e.clientX - r.left) * devicePixelRatio, sy = (e.clientY - r.top) * devicePixelRatio;
    const k = Math.exp(-e.deltaY * 0.0015), ns = Math.min(8, Math.max(0.05, cam.s * k));
    cam.x = sx - (sx - cam.x) * ns / cam.s; cam.y = sy - (sy - cam.y) * ns / cam.s; cam.s = ns; draw();
  }, { passive: false });

  // ------------------------------------------------------------ anchor edits mirrored into the layers
  function recolorPixels(oldHex, newHex) {
    const a = packRGBA(oldHex, 255), b = packRGBA(newHex, 255);
    for (const v of VIEWS) { const u = V[v]?.u32; if (!u) continue; let n = 0; for (let i = 0; i < u.length; i++) if (u[i] === a) { u[i] = b; n++; } if (n) { V[v].dirty = true; changed.add(v); } }
    draw();
  }
  // returns a patch so deleting an anchor can be undone
  function erasePixels(hex) {
    const a = packRGBA(hex, 255), patch = [];
    for (const v of VIEWS) {
      const u = V[v]?.u32; if (!u) continue; const idx = [];
      for (let i = 0; i < u.length; i++) if (u[i] === a) { u[i] = 0; idx.push(i); }
      if (idx.length) { patch.push({ view: v, idx: Uint32Array.from(idx), val: a }); V[v].dirty = true; changed.add(v); }
    }
    draw(); return patch;
  }
  function restorePatch(patch) {
    for (const p of patch) { const u = V[p.view].u32; for (const i of p.idx) u[i] = p.val; V[p.view].dirty = true; changed.add(p.view); }
    draw();
  }
  function clearView() {
    const u = V[cur].u32, idx = [], old = [];
    for (let i = 0; i < u.length; i++) if (u[i]) { idx.push(i); old.push(u[i]); u[i] = 0; }
    if (idx.length) { undo.push({ view: cur, idx: Uint32Array.from(idx), old: Uint32Array.from(old) }); redo.length = 0; }
    V[cur].dirty = true; changed.add(cur); draw(); app.layersChanged();
  }

  // ------------------------------------------------------------ project / export
  async function toDataURL(v) {
    if (V[v].dirty) { V[v].ctx.putImageData(V[v].data, 0, 0); V[v].dirty = false; }
    const blob = await V[v].canvas.convertToBlob({ type: 'image/png' });
    return new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(blob); });
  }
  async function project() {
    const layers = {}; for (const v of VIEWS) layers[v] = await toDataURL(v);
    const r = await fetch('/api/backproject', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mesh, colors: S.anchors.map(a => a.color), layers }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    return r.json();
  }
  async function exportPNGs(stem) {
    for (const v of VIEWS) {
      const a = document.createElement('a'); a.href = await toDataURL(v); a.download = `${stem}_${v}_anchors.png`; a.click();
      await new Promise(r => setTimeout(r, 250));
    }
  }
  async function takeChanged() {
    const out = {};
    for (const v of [...changed]) out[v] = V[v].u32.some(x => x !== 0) ? await toDataURL(v) : '';
    changed.clear(); return out;
  }
  const hasPaint = () => VIEWS.some(v => V[v]?.u32.some(x => x !== 0));

  return { load, loadDrafts, loadSaved, takeChanged, restorePatch, current: () => cur, select, fitView, draw, project, exportPNGs, recolorPixels, erasePixels, clearView, hasPaint,
    undo: () => applyDiff(undo, redo), redo: () => applyDiff(redo, undo) };
}
