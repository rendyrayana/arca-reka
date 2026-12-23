import * as THREE from 'three';
import { computeBoundsTree, disposeBoundsTree, acceleratedRaycast } from './vendor/three-mesh-bvh.module.js';
// fast ray picking: a bounding-volume tree instead of testing every triangle
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { setupViews } from './views.js';
import { LineSegments2 } from './vendor/lines/LineSegments2.js';
import { LineSegmentsGeometry } from './vendor/lines/LineSegmentsGeometry.js';
import { LineMaterial } from './vendor/lines/LineMaterial.js';

// ---------------------------------------------------------------- state
// S.anchorOf (per face) is the source of truth; anchor face lists are derived from it.
const S = {
  mesh: null, V: null, F: null, nF: 0,
  anchors: [],          // {name, color, hidden, core_rings, count}
  pins: [],             // part names: {name, face}; labels only, never protected from cuts
  tags: true,           // show names on the model
  anchorOf: null,       // Int32Array per face, -1 none
  active: -1,           // anchor being painted
  hover: -1,            // anchor highlighted from the list
  labels: null, lastResult: null, stale: false,
  step: 'mark', view: 'anchors', outlines: true, method: 'mesh',
  mode: 'orbit',        // 'orbit' | 'paint' | 'erase'
  radius: 0.02,         // brush radius, world units (set relative to model size on load)
  protect: true,        // painting does not overwrite other anchors
  paintSeconds: 0, timerOn: false, lastTick: 0,
  undo: [], redo: [],
  workspace: '3d', viewsLoaded: false, savedLayers: [], unseen: null,
  explode: 0,
  print: null, showSolid: false,   // printable kit from the server, and whether the parts pane shows it
};
const BASE = new THREE.Color('#d8d3ca');
const PART = ['#8fb3d9','#e3a77a','#9fcf9a','#d79bb6','#c9c27a','#a6a0d6','#7fc4bf','#e0c39d',
  '#b5b5b5','#d98c8c','#93b98a','#c4a3c9','#8ec1e0','#e6d27f','#a8907a','#7f9fb8','#cfa0a0','#9bc7a8',
  '#b9a4d8','#d6b48c'];
const ANCHOR_COLORS = ['#FF0000','#00C000','#0000FF','#FFFF00','#FF00FF','#00FFFF','#FF8000','#8000FF',
  '#008080','#804000','#FF0080','#80FF00','#0080FF','#800000','#008000','#000080','#808000','#800080'];
const partColor = k => new THREE.Color(PART[k % PART.length]).multiplyScalar(k >= PART.length ? 0.8 : 1);
const $ = id => document.getElementById(id);
const esc = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const enc = encodeURIComponent;

// ---------------------------------------------------------------- toasts
function toast(msg, { action, kind, ms = 3500 } = {}) {
  const el = document.createElement('div');
  el.className = 'toast' + (kind ? ' ' + kind : '');
  el.innerHTML = `<span>${esc(msg)}</span>`;
  if (action) {
    const b = document.createElement('button'); b.textContent = action.label;
    b.onclick = () => { action.fn(); el.remove(); }; el.appendChild(b); ms = Math.max(ms, 6000);
  }
  $('toasts').appendChild(el);
  while ($('toasts').children.length > 3) $('toasts').firstChild.remove();
  setTimeout(() => el.remove(), ms);
}
const status = msg => toast(msg, { ms: 2500 });
function busy(text) { $('busyText').textContent = text; $('busy').hidden = !text; }

// ---------------------------------------------------------------- three setup
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#f3f1ed');
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8070, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(1, 2, 3); camera.add(key); scene.add(camera);
const cursor = new THREE.Mesh(new THREE.RingGeometry(0.92, 1, 48),
  new THREE.MeshBasicMaterial({ color: 0x1d1b18, depthTest: false, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
cursor.renderOrder = 10; cursor.visible = false; scene.add(cursor);

let nameCache = null, tagCache = null, anchorTags = null, nameFace = -1, tagUsed = 0;
const tagEls = [], _v = new THREE.Vector3();
let meshObj = null, partsObj = null, printObj = null, linesA = null, linesB = null, colA = null, colB = null, dirty = false;
const lineMat = new LineMaterial({ vertexColors: true, linewidth: 1.5, worldUnits: false });
function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view); resize();
renderer.setAnimationLoop(() => {
  if (dirty) { dirty = false; recolor(); }
  tickTimer();
  controls.update(); renderFrame();
});
// one or two viewports (side by side shares the camera, so both halves rotate together)
function renderFrame(w = view.clientWidth, h = view.clientHeight) {
  if (!meshObj) { renderer.render(scene, camera); return; }
  tagUsed = 0;
  const has = S.labels || (S.print && printObj);       // a kit cut from anchors needs no segmentation
  const split = S.view === 'split' && has;
  const panes = split ? [[0, w / 2, false], [w / 2, w / 2, true]] : [[0, w, !!(S.view === 'parts' && has)]];
  renderer.setScissorTest(split);
  for (const [x, pw, parts] of panes) {
    const solid = parts && S.showSolid && printObj;
    meshObj.visible = !parts; if (partsObj) partsObj.visible = parts && !solid;
    if (printObj) printObj.visible = !!solid;
    if (linesA) linesA.visible = !parts;
    if (linesB) linesB.visible = parts && !solid;
    // narrow panes zoom out so the model keeps fitting across the width
    camera.aspect = pw / h; camera.zoom = Math.min(1, (pw / h) / 0.9) / (parts ? 1 + 0.9 * S.explode : 1); camera.updateProjectionMatrix();
    lineMat.resolution.set(pw * renderer.getPixelRatio(), h * renderer.getPixelRatio());
    renderer.setViewport(x, 0, pw, h); renderer.setScissor(x, 0, pw, h);
    renderer.render(scene, camera);
    if (w === view.clientWidth) placeTags(x, pw, h, parts, solid);
  }
  renderer.setScissorTest(false);
  if (w === view.clientWidth) flushTags();
}

// ---------------------------------------------------------------- mesh + session loading
async function loadMesh(name) {
  busy('Loading ' + name + '…');
  const buf = await (await fetch('/api/mesh/' + enc(name))).arrayBuffer();
  const [nV, nF] = new Uint32Array(buf, 0, 2);
  S.V = new Float32Array(buf, 8, nV * 3);
  S.F = new Uint32Array(buf, 8 + nV * 12, nF * 3);
  S.nF = nF; S.mesh = name; S.labels = null; S.lastResult = null; S.stale = false;
  clearPrint();
  S.explode = 0; $('explodeIn').value = 0; $('explodeVal').textContent = '0%';
  buildGeometry();
  buildAdjacency();
  $('meshInfo').textContent = `${nF.toLocaleString()} faces`;
  const d = await (await fetch('/api/session/' + enc(name))).json();
  if (d.exists) {
    setAnchors(d); S.savedLayers = d.layers || [];
    if (d.K) $('kIn').value = d.K;
    status('Restored your last session');
  } else {
    setAnchors(await (await fetch('/api/anchors/' + enc(name))).json()); S.savedLayers = [];
  }
  S.viewsLoaded = false;
  renderResult(); updateKHint(); updateSteps();
  busy('');
  if (S.workspace === 'views') await enterViews();
}

function buildGeometry() {
  const { V, F, nF } = S;
  const pos = new Float32Array(nF * 9), cen = new Float32Array(nF * 3);
  for (let f = 0; f < nF; f++) for (let k = 0; k < 3; k++) {
    const v = F[3 * f + k];
    for (let d = 0; d < 3; d++) { pos[9 * f + 3 * k + d] = V[3 * v + d]; cen[3 * f + d] += V[3 * v + d] / 3; }
  }
  S.cen = cen;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  colA = new THREE.BufferAttribute(new Float32Array(nF * 9), 3);
  colB = new THREE.BufferAttribute(new Float32Array(nF * 9), 3);
  g.setAttribute('color', colA);
  g.computeVertexNormals();
  g.computeBoundingBox(); g.computeBoundingSphere();
  // parts mesh: own positions (moved apart in the exploded view), own colours, shared normals
  const gB = new THREE.BufferGeometry();
  gB.setAttribute('position', new THREE.BufferAttribute(pos.slice(), 3));
  gB.setAttribute('normal', g.attributes.normal);
  gB.setAttribute('color', colB);
  gB.computeBoundingSphere();
  S.pos0 = pos;
  for (const o of [meshObj, partsObj]) if (o) { scene.remove(o); o.geometry.dispose(); }
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.85, metalness: 0, flatShading: true,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  // parts are open shells: show their inside too, so separated pieces read as solid
  const matB = mat.clone(); matB.side = THREE.DoubleSide;
  g.computeBoundsTree({ indirect: true });   // indirect keeps face order, so faceIndex stays valid
  meshObj = new THREE.Mesh(g, mat); partsObj = new THREE.Mesh(gB, matB); partsObj.visible = false;
  scene.add(meshObj, partsObj);
  const bb = g.boundingBox;
  S.center = bb.getCenter(new THREE.Vector3()); S.diag = bb.getSize(new THREE.Vector3()).length();
  setRadius(+$('radIn').value);
  camera.near = S.diag / 100; camera.far = S.diag * 20;
  presetCamera('front');
}

// edge pairs (outlines) + face neighbour lists (brush flood fill)
function buildAdjacency() {
  const { F, nF } = S, map = new Map(), pairs = [];
  for (let f = 0; f < nF; f++) for (let k = 0; k < 3; k++) {
    let a = F[3 * f + k], b = F[3 * f + (k + 1) % 3]; if (a > b) [a, b] = [b, a];
    const key = a * 4294967296 + b, o = map.get(key);
    if (o === undefined) map.set(key, f); else pairs.push(o, f, a, b);
  }
  S.edgePairs = Int32Array.from(pairs);   // (f1, f2, v1, v2)*
  const deg = new Int32Array(nF + 1);
  for (let e = 0; e < pairs.length; e += 4) { deg[pairs[e] + 1]++; deg[pairs[e + 1] + 1]++; }
  for (let f = 0; f < nF; f++) deg[f + 1] += deg[f];
  const nb = new Int32Array(deg[nF]), fill = deg.slice(0, nF);
  for (let e = 0; e < pairs.length; e += 4) { nb[fill[pairs[e]]++] = pairs[e + 1]; nb[fill[pairs[e + 1]]++] = pairs[e]; }
  S.nbPtr = deg; S.nb = nb;
}

// ---------------------------------------------------------------- autosave
let saveTimer = 0, saving = false, savePending = false;
function setSaveState(t, cls = '') { const el = $('saveState'); el.textContent = t; el.className = 'save ' + cls; }
function scheduleSave(delay = 1200) {
  clearTimeout(saveTimer); setSaveState('Unsaved changes', 'saving');
  saveTimer = setTimeout(saveNow, delay);
}
async function saveNow() {
  if (!S.mesh) return;
  if (saving) { savePending = true; return; }
  saving = true; setSaveState('Saving…', 'saving');
  try {
    const body = { ...anchorsJson(), K: +$('kIn').value, saved_at: new Date().toISOString() };
    let r = await fetch('/api/session/' + enc(S.mesh), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(r.statusText);
    if (S.viewsLoaded) {
      const layers = await views.takeChanged();
      for (const [v, data] of Object.entries(layers)) {
        r = await fetch(`/api/session/${enc(S.mesh)}/layer/${v}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ data }) });
        if (!r.ok) throw new Error(r.statusText);
      }
    }
    setSaveState('Saved');
  } catch (e) { setSaveState('Not saved: retrying', 'error'); setTimeout(() => scheduleSave(0), 5000); }
  finally { saving = false; if (savePending) { savePending = false; saveNow(); } }
}
// on close: flush the latest anchors + timer in one beacon (layers are saved as they change)
window.addEventListener('pagehide', () => {
  if (!S.mesh) return;
  const body = JSON.stringify({ ...anchorsJson(), K: +$('kIn').value, saved_at: new Date().toISOString() });
  navigator.sendBeacon('/api/session/' + enc(S.mesh), new Blob([body], { type: 'application/json' }));
});

// ---------------------------------------------------------------- anchors
function setAnchors(d) {
  S.anchors = (d.anchors || []).map(a => ({ name: a.name, color: a.color, hidden: !!a.hidden, core_rings: a.core_rings ?? null }));
  S.pins = (d.names || []).filter(p => p && p.name && p.face >= 0 && p.face < S.nF).map(p => ({ name: String(p.name), face: p.face | 0 }));
  renderNameList();
  S.anchorOf = new Int32Array(S.nF).fill(-1);
  (d.anchors || []).forEach((a, i) => { for (const f of a.faces) if (f >= 0 && f < S.nF) S.anchorOf[f] = i; });
  S.method = d.method || 'mesh'; S.paintSeconds = d.paint_seconds || 0; S.unseen = d.unseen_faces || null;
  S.active = S.anchors.length ? Math.min(d.active ?? 0, S.anchors.length - 1) : -1;
  S.undo = []; S.redo = [];
  countFaces(); renderAnchorList(); recolor(); renderTimer();
}
function countFaces() {
  const n = new Array(S.anchors.length).fill(0);
  for (let f = 0; f < S.nF; f++) if (S.anchorOf[f] >= 0) n[S.anchorOf[f]]++;
  S.anchors.forEach((a, i) => a.count = n[i]);
}
function facesOf(i) {
  const out = [];
  for (let f = 0; f < S.nF; f++) if (S.anchorOf[f] === i) out.push(f);
  return out;
}
function anchorsChanged() { markStale(); countFaces(); renderAnchorList(); recolor(); updateSteps(); scheduleSave(); }

function addAnchor() {
  if (S.step !== 'mark') setStep('mark');
  const used = new Set(S.anchors.map(a => a.color.toUpperCase()));
  const color = ANCHOR_COLORS.find(c => !used.has(c)) || '#' + Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, '0');
  S.anchors.push({ name: `Anchor ${S.anchors.length + 1}`, color, hidden: false, core_rings: null, count: 0 });
  S.active = S.anchors.length - 1;
  if (S.mode === 'orbit') setMode('paint');
  renderAnchorList(); scheduleSave();
  const inp = $('anchorList').querySelectorAll('.nm')[S.active];
  if (inp) { inp.readOnly = false; requestAnimationFrame(() => { inp.focus(); inp.select(); }); }
}
function deleteAnchor(i) {
  const name = S.anchors[i].name;
  pushUndo();
  const patch = S.viewsLoaded ? views.erasePixels(S.anchors[i].color) : [];
  for (let f = 0; f < S.nF; f++) { const a = S.anchorOf[f]; if (a === i) S.anchorOf[f] = -1; else if (a > i) S.anchorOf[f] = a - 1; }
  S.anchors.splice(i, 1);
  S.active = Math.min(S.active, S.anchors.length - 1);
  anchorsChanged();
  toast(`Deleted “${name}”`, { action: { label: 'Undo', fn: () => { restore(S.undo, S.redo); if (patch.length) views.restorePatch(patch); } } });
}

function renderAnchorList() {
  const ul = $('anchorList'); ul.innerHTML = '';
  if (S.hover >= 0) { S.hover = -1; dirty = true; }   // the hovered row is gone
  S.anchors.forEach((a, i) => {
    const li = document.createElement('li');
    li.className = (a.hidden ? 'hidden ' : '') + (i === S.active ? 'active' : '');
    li.innerHTML = `<input type="color" class="sw" value="${a.color.toLowerCase()}" title="Change colour">
      <input class="nm" value="${esc(a.name)}" title="Double-click to rename" readonly>
      <span class="fc">${(a.count || 0).toLocaleString()}</span>
      <span class="acts">
        <button class="mini foc" title="Show on model"><svg><use href="#i-target"/></svg></button>
        <button class="mini eye" title="${a.hidden ? 'Show' : 'Hide'}"><svg><use href="#i-${a.hidden ? 'eye-off' : 'eye'}"/></svg></button>
        <button class="mini del" title="Delete"><svg><use href="#i-trash"/></svg></button>
      </span>`;
    const nm = li.querySelector('.nm');
    li.onclick = e => { if (!e.target.closest('button') && e.target.type !== 'color') { S.active = i; markActive(); } };
    li.onmouseenter = () => { S.hover = i; dirty = true; };
    li.onmouseleave = () => { S.hover = -1; dirty = true; };
    nm.ondblclick = () => { nm.readOnly = false; nm.select(); };
    nm.onblur = () => { nm.readOnly = true; };
    nm.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter' || e.key === 'Escape') nm.blur(); };
    nm.onchange = () => { a.name = nm.value.trim() || a.name; nm.value = a.name; updateBrushBar(); scheduleSave(); };
    li.querySelector('.sw').oninput = e => { const old = a.color; a.color = e.target.value.toUpperCase(); if (S.viewsLoaded) views.recolorPixels(old, a.color); dirty = true; updateBrushBar(); scheduleSave(); };
    li.querySelector('.foc').onclick = () => focusAnchor(i);
    li.querySelector('.eye').onclick = () => { a.hidden = !a.hidden; renderAnchorList(); recolor(); scheduleSave(); };
    li.querySelector('.del').onclick = () => deleteAnchor(i);
    ul.appendChild(li);
  });
  if (!S.anchors.length) ul.innerHTML = '<li class="empty" style="cursor:default">No anchors yet. Add one to start painting.</li>';
  $('emptyCard').hidden = !!S.anchors.length || S.step !== 'mark' || S.workspace !== '3d';
  updateBrushBar();
}
function markActive() {
  [...$('anchorList').children].forEach((li, j) => li.classList.toggle('active', j === S.active));
  updateBrushBar(); scheduleSave(3000);
}
function updateBrushBar() {
  const show = S.step === 'mark' && (S.mode === 'paint' || S.mode === 'erase' || S.mode === 'rect');
  $('brushBar').hidden = !show;
  const a = S.anchors[S.active];
  $('brushSwatch').style.background = S.mode === 'erase' ? 'transparent' : (a ? a.color : 'transparent');
  $('brushName').textContent = S.mode === 'erase'
    ? (S.protect && a ? `Erasing ${a.name}` : 'Erasing')
    : (a ? a.name : 'Add an anchor first');
}

// focus the camera on one anchor (centroid, seen from its average outward direction)
function focusAnchor(i) {
  const fs = facesOf(i); if (!fs.length) return status('This anchor has no faces yet');
  const c = new THREE.Vector3(), n = new THREE.Vector3(), C = S.cen, P = S.pos0;
  const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), fn = new THREE.Vector3();
  for (const f of fs) {
    c.x += C[3 * f]; c.y += C[3 * f + 1]; c.z += C[3 * f + 2];
    e1.set(P[9 * f + 3] - P[9 * f], P[9 * f + 4] - P[9 * f + 1], P[9 * f + 5] - P[9 * f + 2]);
    e2.set(P[9 * f + 6] - P[9 * f], P[9 * f + 7] - P[9 * f + 1], P[9 * f + 8] - P[9 * f + 2]);
    n.add(fn.crossVectors(e1, e2));
  }
  c.divideScalar(fs.length);
  if (n.lengthSq() < 1e-12) n.copy(camera.position).sub(controls.target);
  n.normalize();
  controls.target.copy(c); camera.position.copy(c).addScaledVector(n, S.diag * 0.75); controls.update();
  S.hover = i; dirty = true; setTimeout(() => { if (S.hover === i) { S.hover = -1; dirty = true; } }, 1200);
}

// ---------------------------------------------------------------- painting
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
ray.firstHitOnly = true;
function pick(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  return ray.intersectObject(meshObj, false)[0];
}
// faces within radius of the hit point, connected to the hit face (no bleed through thin parts)
function brushFaces(hit) {
  const p = hit.point, r2 = S.radius * S.radius, C = S.cen, out = [], seen = new Uint8Array(S.nF);
  const stack = [hit.faceIndex]; seen[hit.faceIndex] = 1;
  while (stack.length) {
    const f = stack.pop(); out.push(f);
    for (let k = S.nbPtr[f]; k < S.nbPtr[f + 1]; k++) {
      const g = S.nb[k]; if (seen[g]) continue; seen[g] = 1;
      const dx = C[3 * g] - p.x, dy = C[3 * g + 1] - p.y, dz = C[3 * g + 2] - p.z;
      if (dx * dx + dy * dy + dz * dz <= r2) stack.push(g);
    }
  }
  return out;
}
function applyBrush(hit, erase) {
  const fs = brushFaces(hit), changed = [];
  for (const f of fs) {
    const cur = S.anchorOf[f];
    if (erase) {
      if (cur >= 0 && (!S.protect || cur === S.active || S.active < 0)) { S.anchorOf[f] = -1; changed.push(f); }
    } else if (S.active >= 0 && cur !== S.active && (!S.protect || cur < 0)) { S.anchorOf[f] = S.active; changed.push(f); }
  }
  if (changed.length) { paintColors(changed); S.strokeChanged = true; }
}
// during a stroke: recolour only the faces that changed (outlines and counts update when the stroke ends)
function paintColors(fs) {
  const col = colA.array, cache = new Map();
  for (const f of fs) {
    const a = S.anchorOf[f]; let c = BASE;
    if (a >= 0 && !S.anchors[a].hidden) {
      c = cache.get(a);
      if (!c) { c = new THREE.Color(S.anchors[a].color).lerp(BASE, 0.15); cache.set(a, c); }
    }
    for (let k = 9 * f; k < 9 * f + 9; k += 3) { col[k] = c.r; col[k + 1] = c.g; col[k + 2] = c.b; }
  }
  colA.needsUpdate = true;
}
function placeCursor(hit) {
  if (!hit) { cursor.visible = false; return; }
  cursor.visible = true; cursor.position.copy(hit.point);
  const n = hit.face.normal.clone().transformDirection(meshObj.matrixWorld);
  cursor.lookAt(hit.point.clone().add(n)); cursor.scale.setScalar(S.radius);
  cursor.material.color.set(S.mode === 'erase' ? 0xb00020 : 0x1d1b18);
}
let painting = false;
const el = renderer.domElement;
// rectangle tool: paint every face you can see inside a screen rectangle (alt = erase)
let rect = null; const rectDiv = document.createElement('div');
rectDiv.style.cssText = 'position:fixed;border:1.5px dashed #1d1b18;background:rgba(29,27,24,.08);pointer-events:none;display:none;z-index:50';
document.body.appendChild(rectDiv);
function drawRect(ev) {
  const x0 = Math.min(rect.x, ev.clientX), y0 = Math.min(rect.y, ev.clientY);
  Object.assign(rectDiv.style, { left: x0 + 'px', top: y0 + 'px', width: Math.abs(ev.clientX - rect.x) + 'px', height: Math.abs(ev.clientY - rect.y) + 'px', display: 'block' });
}
function rectFaces(x0, y0, x1, y1) {
  const r = renderer.domElement.getBoundingClientRect(), C = S.cen, M = meshObj.matrixWorld, v = new THREE.Vector3(), out = [];
  const nx0 = ((x0 - r.left) / r.width) * 2 - 1, nx1 = ((x1 - r.left) / r.width) * 2 - 1;
  const ny0 = -((y1 - r.top) / r.height) * 2 + 1, ny1 = -((y0 - r.top) / r.height) * 2 + 1;
  const eps = S.diag * 2e-3;
  for (let f = 0; f < S.nF; f++) {
    v.set(C[3 * f], C[3 * f + 1], C[3 * f + 2]).applyMatrix4(M);
    const w = v.clone().project(camera);
    if (w.x < nx0 || w.x > nx1 || w.y < ny0 || w.y > ny1 || w.z > 1) continue;
    ndc.set(w.x, w.y); ray.setFromCamera(ndc, camera);
    const h = ray.intersectObject(meshObj, false)[0];
    if (h && (h.faceIndex === f || h.point.distanceTo(v) < eps)) out.push(f);   // visible, not hidden behind
  }
  return out;
}
el.addEventListener('pointerdown', ev => {
  if (S.mode === 'rect' && ev.button === 0) {
    if (S.active < 0 && !ev.altKey) return toast('Add an anchor first', { action: { label: '+ New anchor', fn: addAnchor } });
    rect = { x: ev.clientX, y: ev.clientY, erase: ev.altKey }; el.setPointerCapture(ev.pointerId); drawRect(ev); return;
  }
  if (S.mode === 'orbit' || ev.button !== 0) return;
  if (S.mode === 'name') { const hit = pick(ev); if (hit) openNameBox(ev, hit.faceIndex); return; }
  if (S.mode === 'paint' && S.active < 0) return toast('Add an anchor first', { action: { label: '+ New anchor', fn: addAnchor } });
  const hit = pick(ev); if (!hit) return;
  painting = true; S.strokeChanged = false; pushUndo(); el.setPointerCapture(ev.pointerId);
  applyBrush(hit, S.mode === 'erase' || ev.altKey);
});
el.addEventListener('pointermove', ev => {
  if (S.mode === 'rect') { if (rect) drawRect(ev); return; }
  if (S.mode === 'orbit' || S.mode === 'name') return;
  const hit = pick(ev); placeCursor(hit);
  if (painting && hit) applyBrush(hit, S.mode === 'erase' || ev.altKey);
});
el.addEventListener('pointerup', ev => {
  if (rect) {
    const r0 = rect; rect = null; rectDiv.style.display = 'none';
    const x0 = Math.min(r0.x, ev.clientX), x1 = Math.max(r0.x, ev.clientX), y0 = Math.min(r0.y, ev.clientY), y1 = Math.max(r0.y, ev.clientY);
    if (x1 - x0 < 3 || y1 - y0 < 3) return;
    pushUndo(); const changed = [];
    for (const f of rectFaces(x0, y0, x1, y1)) {
      const cur = S.anchorOf[f];
      if (r0.erase) { if (cur >= 0 && (!S.protect || cur === S.active || S.active < 0)) { S.anchorOf[f] = -1; changed.push(f); } }
      else if (cur !== S.active && (!S.protect || cur < 0)) { S.anchorOf[f] = S.active; changed.push(f); }
    }
    if (changed.length) { S.redo = []; S.method = 'mesh'; anchorsChanged(); } else S.undo.pop();
    return;
  }
  if (!painting) return; painting = false;
  if (S.strokeChanged) { S.redo = []; S.method = 'mesh'; anchorsChanged(); }
  else S.undo.pop();
});
el.addEventListener('pointerleave', () => { cursor.visible = false; });

function setMode(m) {
  if (m !== 'orbit' && S.step !== 'mark') setStep('mark');
  S.mode = m;
  document.querySelectorAll('#tools [data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === m));
  // paint/erase: left = brush, right = rotate, middle = pan, wheel = zoom
  controls.mouseButtons = m === 'orbit'
    ? { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
    : { LEFT: null, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };
  cursor.visible = false;
  el.style.cursor = m === 'orbit' ? 'grab' : 'crosshair'; rect = null; rectDiv.style.display = 'none';
  if (m !== 'orbit' && S.view !== 'anchors') setView('anchors');
  if (S.workspace === 'views') views.draw();
  if (S.timerOn && m === 'orbit' && S.mesh) scheduleSave();   // keep the painting time
  S.timerOn = m !== 'orbit'; S.lastTick = performance.now();
  renderTimer(); updateBrushBar();
}
function setRadius(pct) { S.radius = (pct / 100) * (S.diag || 1); $('radVal').textContent = pct.toFixed(1) + '%'; }

// ---------------------------------------------------------------- undo
function pushUndo() { S.undo.push({ a: S.anchorOf.slice(), n: S.anchors.map(a => ({ ...a })) }); if (S.undo.length > 50) S.undo.shift(); }
function restore(from, to) {
  const st = from.pop(); if (!st) return false;
  to.push({ a: S.anchorOf.slice(), n: S.anchors.map(a => ({ ...a })) });
  S.anchorOf = st.a; S.anchors = st.n; S.active = Math.min(Math.max(S.active, 0), S.anchors.length - 1);
  anchorsChanged(); return true;
}
function undo() { S.workspace === 'views' ? views.undo() : restore(S.undo, S.redo); }
function redo() { S.workspace === 'views' ? views.redo() : restore(S.redo, S.undo); }

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' && !e.target.readOnly && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (e.target.tagName === 'SELECT') return;
  const mod = e.metaKey || e.ctrlKey;
  if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if (mod) return;
  if (e.key === '?') toggleHelp();
  else if (e.key === 'Escape' && !$('helpModal').hidden) toggleHelp(false);
  else if (e.key === 'b') setMode('paint');
  else if (e.key === 'e') setMode('erase');
  else if (e.key === 'r') setMode('rect');
  else if (e.key === 'n') setMode('name');
  else if (e.key === 'v' || e.key === 'Escape') setMode('orbit');
  else if (e.key === '1') setStep('mark');
  else if (e.key === '2') setStep('segment');
  else if (e.key === '3') setStep('fill');
  else if (e.key === '4') setStep('joints');
  else if (e.key === '5') setStep('export');
  else if (e.key === '[' || e.key === ']') {
    const r = $('radIn'); r.value = Math.max(+r.min, Math.min(+r.max, +r.value + (e.key === ']' ? 0.5 : -0.5))); setRadius(+r.value);
    if (S.workspace === 'views') views.draw();
  }
});
function toggleHelp(show = $('helpModal').hidden) { $('helpModal').hidden = !show; }

// ---------------------------------------------------------------- timer (paint mode active and tab visible)
let lastTimerSave = 0;
function tickTimer() {
  const now = performance.now();
  if (S.timerOn && !document.hidden) {
    S.paintSeconds += (now - S.lastTick) / 1000;
    if (Math.floor(S.paintSeconds) !== S.shownSec) renderTimer();
    if (now - lastTimerSave > 30000) { lastTimerSave = now; scheduleSave(0); }
  }
  S.lastTick = now;
}
function renderTimer() {
  const s = Math.floor(S.paintSeconds); S.shownSec = s;
  $('timer').textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  $('timerChip').classList.toggle('running', S.timerOn);
}

// ---------------------------------------------------------------- colouring
// Two colour sets: A = anchors, B = parts. Two outline sets to match. The render loop picks
// one (single view) or both (side by side, scissored viewports sharing one camera).
function fillColors(attr, parts) {
  const col = attr.array, c = new THREE.Color(), h = S.hover;
  const ac = S.anchors.map((a, i) => new THREE.Color(a.color).lerp(BASE, h >= 0 && i !== h ? 0.75 : 0.15));
  const base = h >= 0 && !parts ? BASE.clone().lerp(new THREE.Color('#ffffff'), 0.3) : BASE;
  for (let f = 0; f < S.nF; f++) {
    const a = S.anchorOf[f];
    if (parts) c.copy(partColor(S.labels[f]));
    else if (a >= 0 && !S.anchors[a].hidden) c.copy(ac[a]);
    else c.copy(base);
    for (let k = 0; k < 9; k += 3) { col[9 * f + k] = c.r; col[9 * f + k + 1] = c.g; col[9 * f + k + 2] = c.b; }
  }
  attr.needsUpdate = true;
}
// exploded view: each part moves away from the model centre along (part centroid - centre)
function partOffsets(L = S.labels) {
  if (!L || !S.explode) return null;
  const K = Math.max(...L) + 1, sum = new Float64Array(K * 3), n = new Float64Array(K), C = S.cen;
  let mx = 0, my = 0, mz = 0;
  for (let f = 0; f < S.nF; f++) {
    const l = L[f]; if (l < 0) continue; n[l]++;
    sum[3 * l] += C[3 * f]; sum[3 * l + 1] += C[3 * f + 1]; sum[3 * l + 2] += C[3 * f + 2];
    mx += C[3 * f]; my += C[3 * f + 1]; mz += C[3 * f + 2];
  }
  mx /= S.nF; my /= S.nF; mz /= S.nF;
  const off = new Float32Array(K * 3);
  for (let l = 0; l < K; l++) if (n[l]) {
    off[3 * l] = (sum[3 * l] / n[l] - mx) * S.explode;
    off[3 * l + 1] = (sum[3 * l + 1] / n[l] - my) * S.explode;
    off[3 * l + 2] = (sum[3 * l + 2] / n[l] - mz) * S.explode;
  }
  return off;
}
function applyExplode() {
  if (!partsObj) { explodePrint(); return; }
  const off = partOffsets(), p = partsObj.geometry.attributes.position.array, p0 = S.pos0;
  if (!off) p.set(p0);
  else for (let f = 0; f < S.nF; f++) {
    const l = S.labels[f], ox = off[3 * l], oy = off[3 * l + 1], oz = off[3 * l + 2];
    for (let k = 9 * f; k < 9 * f + 9; k += 3) { p[k] = p0[k] + ox; p[k + 1] = p0[k + 1] + oy; p[k + 2] = p0[k + 2] + oz; }
  }
  partsObj.geometry.attributes.position.needsUpdate = true;
  partsObj.geometry.computeBoundingSphere();
  explodePrint();
  buildOutlines();
}

function recolor() {
  if (!meshObj) return;
  fillColors(colA, false);
  if (S.labels) fillColors(colB, true);
  buildOutlines(); renderLegend(); renderPaneLabels();
}

function makeLines(pos, cols) {
  const g = new LineSegmentsGeometry();
  g.setPositions(new Float32Array(pos)); g.setColors(new Float32Array(cols));
  const l = new LineSegments2(g, lineMat); l.renderOrder = 2; return l;
}
function buildOutlines() {
  for (const l of [linesA, linesB]) if (l) { scene.remove(l); l.geometry.dispose(); }
  linesA = linesB = null;
  if (lineMat.linewidth <= 0) return;
  const P = S.edgePairs, V = S.V, c = new THREE.Color();
  const vis = i => i >= 0 && !S.anchors[i].hidden;
  const A = { pos: [], col: [] }, B = { pos: [], col: [] };
  const off = partOffsets();
  const push = (o, e, f) => {
    const l = off && f !== undefined ? 3 * S.labels[f] : -1;
    const ox = l >= 0 ? off[l] : 0, oy = l >= 0 ? off[l + 1] : 0, oz = l >= 0 ? off[l + 2] : 0;
    for (const v of [P[e + 2], P[e + 3]]) { o.pos.push(V[3 * v] + ox, V[3 * v + 1] + oy, V[3 * v + 2] + oz); o.col.push(c.r, c.g, c.b); }
  };
  // parts pane: when exploded, a cut edge belongs to both pieces, so draw it on each
  const pushB = (e, fa, fb) => { push(B, e, fa); if (off && S.labels[fa] !== S.labels[fb]) push(B, e, fb); };
  for (let e = 0; e < P.length; e += 4) {
    const fa = P[e], fb = P[e + 1], aa = S.anchorOf[fa], ab = S.anchorOf[fb];
    const anchorEdge = S.outlines && aa !== ab && (vis(aa) || vis(ab));
    if (anchorEdge) { c.set(S.anchors[vis(aa) ? aa : ab].color).multiplyScalar(0.45); push(A, e); }
    if (S.labels) {
      if (anchorEdge) { c.set(S.anchors[vis(aa) ? aa : ab].color).multiplyScalar(0.8); pushB(e, fa, fb); }
      else if (S.labels[fa] !== S.labels[fb]) { c.set('#2a2724'); pushB(e, fa, fb); }
    }
  }
  if (A.pos.length) { linesA = makeLines(A.pos, A.col); scene.add(linesA); }
  if (B.pos.length) { linesB = makeLines(B.pos, B.col); scene.add(linesB); }
}

function partsShown() { return S.labels && (S.view === 'parts' || S.view === 'split'); }
function renderLegend() {
  const el = $('legend');
  if (!partsShown() || S.workspace !== '3d') { el.innerHTML = ''; return; }
  const K = Math.max(...S.labels) + 1;
  el.innerHTML = `<b>Parts</b>` + Array.from({ length: K }, (_, k) =>
    `<span><i style="background:#${partColor(k).getHexString()}"></i>${esc(partName(k, false))}</span>`).join('');
}
function paneTitles() {
  const nA = S.anchors.filter(a => !a.hidden).length, K = S.labels ? Math.max(...S.labels) + 1 : 0;
  return { a: `Anchors (${nA})`, b: `Parts (K = ${K})` };
}
function renderPaneLabels() {
  const t = paneTitles(), split = S.view === 'split' && (S.labels || S.print), show = S.step !== 'mark' || S.labels;
  const solid = S.showSolid && S.print && S.view !== 'anchors';
  const tb = solid ? `Solid parts (${S.kit ? S.kit.parts.length : S.print.parts.length})` : t.b;
  $('paneA').textContent = S.view === 'parts' && (S.labels || solid) ? tb : t.a;
  $('paneA').hidden = S.step === 'mark';
  $('paneB').textContent = tb; $('paneB').hidden = !split || !show;
}

// ---------------------------------------------------------------- steps
function setStep(st) {
  S.step = st;
  document.querySelectorAll('#steps [data-step]').forEach(b => b.classList.toggle('on', b.dataset.step === st));
  document.querySelectorAll('#panel .step').forEach(d => d.hidden = d.dataset.step !== st);
  renderKit(); renderViewBar();
  $('tools').hidden = st !== 'mark';
  if (st !== 'mark') {
    if (S.mode !== 'orbit') setMode('orbit');
    if (S.workspace !== '3d') setWorkspace('3d');
    if (S.labels && S.view === 'anchors') setView('split');
  } else if (S.view !== 'anchors') setView('anchors');
  renderAnchorList(); renderPaneLabels(); updateBrushBar(); renderLegend();
}
function updateSteps() {
  const b = q => document.querySelector(`#steps [data-step="${q}"]`);
  b('mark').classList.toggle('done', S.anchors.some(a => a.count > 0));
  b('segment').classList.toggle('done', !!S.labels && !S.stale);
  b('fill').classList.toggle('done', !!S.print);
  b('joints').classList.toggle('done', !!S.kit && S.kit !== S.print);
  renderViewBar();
}
document.querySelectorAll('#steps [data-step]').forEach(b => b.onclick = () => setStep(b.dataset.step));
document.querySelectorAll('[data-goto]').forEach(b => b.onclick = () => setStep(b.dataset.goto));

// ---------------------------------------------------------------- segment
function markStale() {
  if (S.labels && !S.stale) { S.stale = true; renderResult(); }
}
function updateKHint() {
  const k = +$('kIn').value, h = $('kHint');
  h.textContent = k >= 11 && k <= 14 ? 'Recommended: 11–14' : 'Outside the recommended 11–14';
  h.classList.toggle('off', !(k >= 11 && k <= 14));
}
async function segment() {
  const K = +$('kIn').value;
  const baseline = $('baseChk').checked;
  if (!baseline && !S.anchors.some(a => a.count)) toast('No anchors painted: this is a plain segmentation');
  const btn = $('segBtn'); btn.disabled = true; busy(`Segmenting into ${K} parts…`);
  try {
    const r = await fetch('/api/segment', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mesh: S.mesh, K, baseline, anchors: S.anchors.map((a, i) => ({ name: a.name, color: a.color,
        faces: facesOf(i), core_rings: a.core_rings })) }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    S.lastResult = d; S.labels = Int32Array.from(d.labels); S.stale = false;
    clearPrint();
    applyExplode();
    setView(S.view === 'anchors' ? 'split' : S.view);
    renderResult(); renderMetrics(d); updateSteps(); scheduleSave();
    status(`Segmented in ${d.metrics.seconds.toFixed(1)} s`);
  } catch (e) { toast('Segmentation failed: ' + e.message, { kind: 'error' }); }
  finally { btn.disabled = false; busy(''); }
}

// plain-language summary; the paper's numbers stay under "Evaluation details"
function renderResult() {
  const el = $('result');
  if (!S.lastResult) { el.innerHTML = ''; $('metrics').innerHTML = '<p class="muted">Segment to see the numbers.</p>'; return; }
  const d = S.lastResult, m = d.metrics, K = d.K;
  const stale = S.stale ? `<div class="stale"><svg class="ic"><use href="#i-warn"/></svg>Anchors changed since this result. Segment again to update.</div>` : '';
  const stats = `<div class="stats">
      <div><b>${K}</b><span>parts</span></div>
      <div><b>${m.trim6 ? m.trim6.cut_pct.toFixed(1) + '%' : '–'}</b><span>anchor area cut</span></div>
      <div><b>${m.smallest_part_pct.toFixed(1)}%</b><span>smallest part</span></div></div>`;
  if (!m.trim6) { el.innerHTML = stale + stats; return; }
  const t = m.trim6, whole = t.scored - t.split;
  const ok = t.split === 0;
  const head = `<div class="headline ${ok ? 'ok' : 'warn'}"><svg><use href="#i-${ok ? 'check' : 'warn'}"/></svg>
    <div><b>${whole} of ${t.scored} anchors kept whole</b>
    <span>${d.algorithm.includes('baseline') ? 'Baseline (anchors ignored). ' : ''}Measured on each anchor's core, ignoring a thin edge band.</span></div></div>`;
  const rows = S.anchors.map((a, i) => {
    const v = t.per_anchor[a.name];
    const tag = v === undefined ? '<span class="tag na">too small to score</span>'
      : v > 5 ? `<span class="tag warn">cut ${v.toFixed(1)}%</span>` : '<span class="tag ok">whole</span>';
    return { i, v: v ?? -1, html: `<li data-i="${i}" title="Show on model"><span class="dot" style="background:${a.color}"></span><span>${esc(a.name)}</span>${tag}</li>` };
  }).sort((x, y) => y.v - x.v);
  el.innerHTML = stale + head + stats + `<h3 style="margin-top:14px">Anchors</h3><ul class="alist">${rows.map(r => r.html).join('')}</ul>`;
  el.querySelectorAll('.alist li').forEach(li => {
    li.onclick = () => { if (S.view !== 'anchors') setView('anchors'); focusAnchor(+li.dataset.i); };
    li.onmouseenter = () => { S.hover = +li.dataset.i; dirty = true; };
    li.onmouseleave = () => { S.hover = -1; dirty = true; };
  });
}
function renderMetrics(d) {
  const m = d.metrics, el = $('metrics');
  if (!m.trim0) { el.innerHTML = `<p class="muted">Smallest part ${m.smallest_part_pct.toFixed(2)}% of area.</p>`; return; }
  const row = t => `<tr><td>trim ${t}</td><td>${m['trim' + t].cut_pct.toFixed(2)}%</td><td>${m['trim' + t].split} / ${m['trim' + t].scored}</td></tr>`;
  el.innerHTML = `<table><tr><th>R1</th><th>anchor area cut</th><th>anchors split</th></tr>${row(0)}${row(3)}${row(6)}</table>
    <p class="muted">Smallest part ${m.smallest_part_pct.toFixed(2)}% of area · ${m.seconds.toFixed(2)} s.
    Trim = face rings removed from each anchor's edge before scoring. Split = more than 5% of the anchor off its main part.</p>`;
}

// ---------------------------------------------------------------- export / import
function download(name, text, type = 'application/json') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const stem = () => S.mesh.replace(/\.obj$/i, '').replace(/\s+/g, '_');
function anchorsJson() {
  return { mesh: S.mesh, n_faces: S.nF, method: S.method, paint_seconds: Math.round(S.paintSeconds), active: S.active,
    anchors: S.anchors.map((a, i) => ({ id: i, name: a.name, color: a.color, faces: facesOf(i),
      ...(a.core_rings ? { core_rings: a.core_rings } : {}), ...(a.hidden ? { hidden: true } : {}) })),
    names: S.pins.map(p => ({ name: p.name, face: p.face })),
    ...(S.unseen ? { unseen_faces: S.unseen } : {}) };
}
function exportPly() {
  const col = (partsShown() ? colB : colA).array, nV = S.V.length / 3;
  const out = [`ply\nformat ascii 1.0\nelement vertex ${nV}\nproperty float x\nproperty float y\nproperty float z\n` +
    `element face ${S.nF}\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`];
  for (let v = 0; v < nV; v++) out.push(`${S.V[3 * v]} ${S.V[3 * v + 1]} ${S.V[3 * v + 2]}\n`);
  for (let f = 0; f < S.nF; f++) {
    const r = Math.round(col[9 * f] * 255), g = Math.round(col[9 * f + 1] * 255), b = Math.round(col[9 * f + 2] * 255);
    out.push(`3 ${S.F[3 * f]} ${S.F[3 * f + 1]} ${S.F[3 * f + 2]} ${r} ${g} ${b}\n`);
  }
  download(`${stem()}_${partsShown() ? 'parts' : 'anchors'}.ply`, out.join(''), 'application/octet-stream');
}

// ---------------------------------------------------------------- ui wiring
function setView(v) {
  S.view = v;
  document.querySelectorAll('#viewSeg button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  recolor(); renderPaneLabels();
}
document.querySelectorAll('#viewSeg button').forEach(b => b.onclick = () => {
  if (b.dataset.v !== 'anchors' && !S.labels && !S.print) return toast('Segment first to see the parts', { action: { label: 'Go to Segment', fn: () => setStep('segment') } });
  setView(b.dataset.v);
});
document.querySelectorAll('#tools [data-m]').forEach(b => b.onclick = () => setMode(b.dataset.m));
$('undoBtn').onclick = undo; $('redoBtn').onclick = redo;
$('outlineChk').onchange = e => { S.outlines = e.target.checked; buildOutlines(); };
$('protectChk').onchange = e => { S.protect = e.target.checked; updateBrushBar(); };
$('radIn').oninput = e => { setRadius(+e.target.value); if (S.workspace === 'views') views.draw(); };
$('addAnchor').onclick = addAnchor; $('emptyAdd').onclick = addAnchor;
$('clearAll').onclick = () => {
  if (!S.anchors.length) return;
  pushUndo(); S.anchors = []; S.anchorOf.fill(-1); S.active = -1; anchorsChanged();
  toast('Removed all anchors', { action: { label: 'Undo', fn: () => restore(S.undo, S.redo) } });
};
$('fillBtn').onclick = async () => {
  if (!S.anchors.length) return toast('Paint at least one anchor first');
  $('fillBtn').disabled = true;
  try {
    const r = await fetch('/api/anchors/clean', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mesh: S.mesh, anchor: Array.from(S.anchorOf) }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    pushUndo(); S.anchorOf = Int32Array.from(d.anchor); anchorsChanged();
    toast(`Whole model covered: ${d.faces_filled.toLocaleString()} faces filled, ${d.specks_cleared.toLocaleString()} speck faces cleared`,
      { action: { label: 'Undo', fn: () => restore(S.undo, S.redo) }, ms: 6000 });
  } catch (e) { toast('Could not clean anchors: ' + e.message, { kind: 'error' }); }
  finally { $('fillBtn').disabled = false; }
};
$('timerReset').onclick = () => {
  const old = S.paintSeconds; S.paintSeconds = 0; renderTimer(); scheduleSave();
  toast('Painting timer reset', { action: { label: 'Undo', fn: () => { S.paintSeconds = old; renderTimer(); scheduleSave(); } } });
};
// two-click confirm for the one action that replaces work (the old session is kept as a backup)
$('startOver').onclick = async e => {
  const b = e.currentTarget;
  if (!b.classList.contains('confirm')) {
    b.classList.add('confirm'); b.textContent = 'Click again to start over';
    setTimeout(() => { b.classList.remove('confirm'); b.textContent = 'Start over…'; }, 4000); return;
  }
  b.classList.remove('confirm'); b.textContent = 'Start over…';
  clearTimeout(saveTimer);
  await fetch('/api/session/' + enc(S.mesh), { method: 'DELETE' });
  await loadMesh(S.mesh); setSaveState('Saved');
  toast('Started over. Your previous session was kept as a backup in out/sessions.');
};
$('segBtn').onclick = segment;
$('kIn').oninput = () => { updateKHint(); scheduleSave(); };
$('kDec').onclick = () => { $('kIn').value = Math.max(2, +$('kIn').value - 1); updateKHint(); scheduleSave(); };
$('kInc').onclick = () => { $('kIn').value = Math.min(40, +$('kIn').value + 1); updateKHint(); scheduleSave(); };
$('meshSel').onchange = async e => { await saveNow(); loadMesh(e.target.value); };
$('expAnch').onclick = () => download(`${stem()}_anchors.json`, JSON.stringify((({ active, ...r }) => r)(anchorsJson())));
$('expLab').onclick = () => S.lastResult
  ? download(`${stem()}_labels.json`, JSON.stringify((({ metrics, ...r }) => r)(S.lastResult)))
  : toast('Segment first', { action: { label: 'Go to Segment', fn: () => setStep('segment') } });
$('expPly').onclick = exportPly;
$('impBtn').onclick = () => $('impFile').click();
$('impFile').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const d = JSON.parse(await f.text());
    if (d.n_faces && d.n_faces !== S.nF) throw new Error(`file has ${d.n_faces} faces, this scan has ${S.nF}`);
    pushUndo(); const und = S.undo.pop();
    setAnchors(d); S.undo.push(und); S.labels = null; S.lastResult = null; renderResult(); setView('anchors'); updateSteps(); scheduleSave();
    toast(`Imported ${S.anchors.length} anchors`, { action: { label: 'Undo', fn: () => restore(S.undo, S.redo) } });
  } catch (err) { toast('Import failed: ' + err.message, { kind: 'error' }); }
  e.target.value = '';
};
$('helpBtn').onclick = () => toggleHelp(true);
$('helpClose').onclick = () => toggleHelp(false);
$('helpModal').onclick = e => { if (e.target.id === 'helpModal') toggleHelp(false); };

// ---------------------------------------------------------------- four-view workspace
const views = setupViews({ S, $, status, layersChanged: () => { S.layersDirty = true; scheduleSave(); } });
async function enterViews() {
  if (!S.viewsLoaded) {
    busy('Preparing the four views…');
    await views.load(S.mesh); S.viewsLoaded = true;
    if (S.savedLayers.length) await views.loadSaved(S.savedLayers);
    busy('');
  }
  views.fitView();
}
async function setWorkspace(w) {
  S.workspace = w;
  document.querySelectorAll('#wsSeg button').forEach(b => b.classList.toggle('on', b.dataset.w === w));
  $('views2d').hidden = w !== 'views';
  view.classList.toggle('views', w === 'views');
  $('camBar').hidden = w === 'views';
  if (w === 'views') await enterViews();
  renderAnchorList(); renderLegend();
}
document.querySelectorAll('#wsSeg button').forEach(b => b.onclick = () => setWorkspace(b.dataset.w));
document.querySelectorAll('#viewTabs button').forEach(b => b.onclick = () => views.select(b.dataset.view, true));
$('layerOpacity').oninput = () => views.draw();
$('draftBtn').onclick = async () => { const w = await views.loadDrafts(); status('Loaded draft layers: ' + w.join(', ')); };
$('clearView').onclick = () => { views.clearView(); toast(`Cleared the ${views.current()} view`, { action: { label: 'Undo', fn: () => views.undo() } }); };
$('savePngs').onclick = async () => {
  if (!S.viewsLoaded) await enterViews().then(() => setWorkspace('3d'));
  if (!views.hasPaint()) return toast('No four-view paint to export');
  views.exportPNGs(stem());
};
$('projBtn').onclick = async () => {
  if (!S.anchors.length) return toast('Add anchors first');
  const btn = $('projBtn'); btn.disabled = true; busy('Applying the four views to the 3D model…');
  try {
    const d = await views.project();
    pushUndo();
    S.anchorOf = Int32Array.from(d.anchor, x => (x < 0 ? -1 : x));
    S.unseen = d.anchor.reduce((u, x, f) => (x === -2 && u.push(f), u), []);
    S.method = 'views';
    anchorsChanged();
    await setWorkspace('3d'); setView('anchors');
    toast(`Applied. The four views see ${d.coverage_faces_pct.toFixed(1)}% of the surface; ${S.unseen.length.toLocaleString()} hidden faces stay unmarked.`,
      { action: { label: 'Undo', fn: () => restore(S.undo, S.redo) }, ms: 8000 });
  } catch (e) { toast('Could not apply: ' + e.message, { kind: 'error' }); }
  finally { btn.disabled = false; busy(''); }
};

// ---------------------------------------------------------------- 3D print kit
// The server closes each part into a solid (interior split by nearest surface), adds pegs and
// sockets, and keeps the kit for download. The parts pane can show those solids instead of shells.
function clearPrint() {
  S.print = null; S.kit = null; S.showSolid = false;
  if (printObj) { scene.remove(printObj); printObj.geometry.dispose(); printObj = null; }
  renderPrint(); renderKit();
}
async function makePrint() {
  let painted = 0; for (const x of S.anchorOf) if (x >= 0) painted++;
  const covered = painted > 0.9 * S.nF;                 // anchors cover the model: flat cuts use them as parts
  const cm = $('smoothIn').value;
  const byAnchors = cm === 'anchors' || ((cm === 'flat' || (cm === 'planes' && !S.labels)) && covered);
  if (!S.labels && !byAnchors) return toast('Segment first', { action: { label: 'Go to Segment', fn: () => setStep('segment') } });
  if (S.stale) toast('Anchors changed since the last segmentation: the kit uses the last result');
  const body = { mesh: S.mesh, labels: byAnchors ? Array.from(S.anchorOf, x => Math.max(x, 0)) : Array.from(S.labels), height_mm: +$('printH').value,
    joints: false, clearance_mm: +$('clearIn').value, mode: ['flat', 'anchors', 'planes'].includes(cm) ? cm : 'smooth', labels_are_anchors: byAnchors, smooth_mm: isNaN(+$('smoothIn').value) ? 3 : +$('smoothIn').value,
    flat_tol: +$('flatTol').value, anchor: Array.from(S.anchorOf) };
  $('printBtn').disabled = true; busy('Filling solid parts… (about 10 s)');
  try {
    const r = await fetch('/api/print', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    clearPrint();
    S.printByAnchors = byAnchors;
    S.print = await r.json(); S.kit = S.print;
    await loadPrintPreview(S.print.token);
    S.showSolid = true; if (S.view === 'anchors') setView('parts');
    renderPrint(); renderKit(); updateSteps();
    status(`Built ${S.print.parts.length} solid parts in ${S.print.seconds} s`);
  } catch (e) { toast('Could not build the print kit: ' + e.message, { kind: 'error' }); }
  finally { $('printBtn').disabled = false; busy(''); }
}
async function loadPrintPreview(token) {
  if (printObj) { scene.remove(printObj); printObj.geometry.dispose(); printObj = null; }
  const buf = await (await fetch(`/api/print/${token}/preview`)).arrayBuffer();
  const [nV, nF] = new Uint32Array(buf, 0, 2);
  const V = new Float32Array(buf, 8, nV * 3), F = new Uint32Array(buf, 8 + nV * 12, nF * 3);
  const P = new Uint8Array(buf, 8 + nV * 12 + nF * 12, nF);
  // parts share no vertices, so a part id per vertex is enough for colour and explode
  const part = new Uint8Array(nV), col = new Float32Array(nV * 3);
  for (let f = 0; f < nF; f++) for (let k = 0; k < 3; k++) part[F[3 * f + k]] = P[f];
  for (let v = 0; v < nV; v++) { const c = partColor(part[v]); col[3 * v] = c.r; col[3 * v + 1] = c.g; col[3 * v + 2] = c.b; }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(V.slice(), 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setIndex(new THREE.BufferAttribute(F.slice(), 1));
  g.computeVertexNormals();
  printObj = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, metalness: 0, flatShading: true }));
  printObj.visible = S.showSolid; printObj.userData = { V0: V.slice(), part };
  scene.add(printObj); explodePrint();
}
function explodePrint() {
  if (!printObj) return;
  const { V0, part } = printObj.userData, p = printObj.geometry.attributes.position.array;
  const off = partOffsets(S.printByAnchors ? S.anchorOf : S.labels);   // a kit cut from anchors explodes by anchor
  if (!off) p.set(V0);
  else for (let v = 0; v < part.length; v++) {
    const l = 3 * part[v]; p[3 * v] = V0[3 * v] + off[l]; p[3 * v + 1] = V0[3 * v + 1] + off[l + 1]; p[3 * v + 2] = V0[3 * v + 2] + off[l + 2];
  }
  printObj.geometry.attributes.position.needsUpdate = true; printObj.geometry.computeBoundingSphere();
}
function renderPrint() {
  renderViewBar(); renderPaneLabels();
  const el = $('printResult');
  if (!S.print) { el.innerHTML = ''; return; }
  const R = S.print, ok = R.joints.filter(j => j.ok), skipped = R.joints.filter(j => !j.ok && j.pair);
  const open = R.parts.filter(p => !p.watertight).length, multi = R.parts.filter(p => p.pieces > 1);
  const vol = R.parts.reduce((t, p) => t + p.volume_cm3, 0);
  el.innerHTML = `
    <div class="headline ${open ? 'warn' : 'ok'}"><svg><use href="#i-${open ? 'warn' : 'check'}"/></svg>
      <div><b>${R.parts.length} solid parts</b>
      <span>${open ? `${open} part(s) not fully closed: check them in your slicer.` : 'Every part is closed and ready for a slicer.'}
      ${multi.length ? ` Part ${multi.map(p => p.part).join(', ')} prints in ${multi.map(p => p.pieces).join('/')} pieces.` : ''}
      ${R.flat_joints != null ? ` ${R.flat_joints} of ${R.flat_joints + R.curved_joints} joints flat; the rest follow the anchor border.` : ''}</span></div></div>
    <div class="stats">
      <div><b>${R.height_mm}</b><span>mm tall</span></div>
      <div><b>${Math.round(vol)}</b><span>cm³ material</span></div>
      <div><b>${R.parts.filter(p => p.pieces === 1).length}/${R.parts.length}</b><span>parts in one piece</span></div></div>
`;
}
$('printBtn').onclick = makePrint;

// view bar in the editor: what to show (steps 2-5)
function renderViewBar() {
  const vb = $('viewBar'); if (!vb) return;
  vb.hidden = S.step === 'mark' || !(S.labels || S.print);
  $('solidSeg').hidden = !S.print;
  document.querySelectorAll('#solidSeg button').forEach(b => b.classList.toggle('on', (b.dataset.s === '1') === !!S.showSolid));
}
document.querySelectorAll('#solidSeg button').forEach(b => b.onclick = () => {
  S.showSolid = b.dataset.s === '1'; if (S.showSolid && S.view === 'anchors') setView('parts');
  renderViewBar(); renderPaneLabels(); dirty = true;
});

// ---------------------------------------------------------------- joints and kit export
async function makePegs() {
  if (!S.print) return toast('Fill the solid parts first', { action: { label: 'Go to Fill', fn: () => setStep('fill') } });
  $('pegBtn').disabled = true; busy('Adding pegs and sockets…');
  try {
    const r = await fetch(`/api/print/${S.print.token}/pegs`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clearance_mm: +$('clearIn').value, count: $('pegCount').value, size: $('pegSize').value, shape: $('pegShape').value }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    S.kit = await r.json();
    await loadPrintPreview(S.kit.token);
    S.showSolid = true; if (S.view === 'anchors') setView('parts');
    const ok = S.kit.joints.filter(j => j.ok).length;
    status(`Added ${ok} pegs in ${S.kit.seconds} s`);
  } catch (e) { toast('Could not add pegs: ' + e.message, { kind: 'error' }); }
  finally { $('pegBtn').disabled = false; busy(''); renderKit(); updateSteps(); renderPaneLabels(); }
}
async function noPegs() {
  if (!S.print) return toast('Fill the solid parts first', { action: { label: 'Go to Fill', fn: () => setStep('fill') } });
  if (S.kit !== S.print) { S.kit = S.print; await loadPrintPreview(S.kit.token); }
  renderKit(); updateSteps(); toast('No joints: the parts are glued together');
}
// part names for the downloaded files: {"1": "Face", ...}; parts without a name keep their number
function kitNames() {
  const out = {}; if (!S.kit) return '';
  for (const p of S.kit.parts) { const n = namesFor(true).get(p.part - 1); if (n) out[p.part] = partName(p.part - 1, true); }
  return encodeURIComponent(JSON.stringify(out));
}
function renderKit() {
  const jr = $('jointResult'), dl = $('kitDl');
  if (!jr) return;
  const K = S.kit;
  if (!S.print) { jr.innerHTML = '<p class="muted">Fill the solid parts first.</p>'; dl.innerHTML = '<p class="muted">Fill the solid parts first.</p>'; return; }
  const ok = K.joints.filter(j => j.ok), skipped = K.joints.filter(j => !j.ok && j.pair);
  jr.innerHTML = K === S.print ? '<p class="muted">No joints yet: the parts will be glued.</p>' : `
    <div class="headline ok"><svg><use href="#i-check"/></svg><div><b>${ok.length} pegs</b>
      <span>${new Set(ok.map(j => j.pair.join('-'))).size} of ${new Set(K.joints.map(j => j.pair.join('-'))).size} touching pairs joined; fit ${$('clearIn').selectedOptions[0].text.toLowerCase()}.</span></div></div>
    <details class="more" open><summary>Pegs</summary><ul class="jl">
      ${ok.map(j => `<li><span>${esc(partName(j.peg_on - 1, true))} → ${esc(partName(j.socket_in - 1, true))}</span><span class="muted">${j.shape && j.shape !== 'round' ? j.shape + ' ' : ''}⌀${j.diameter_mm} × ${j.depth_mm} mm</span></li>`).join('')}
      ${skipped.map(j => `<li><span>${esc(partName(j.pair[0] - 1, true))} / ${esc(partName(j.pair[1] - 1, true))}</span><span class="muted">${esc(j.why)}</span></li>`).join('')}
    </ul></details>`;
  dl.innerHTML = `<p class="hint" style="margin-top:0">${K.parts.length} solid parts, ${K.height_mm} mm tall, ${K === S.print ? 'no joints (glue)' : ok.length + ' pegs'}.</p>
    <div class="dl">
      <a class="btn" href="/api/print/${K.token}/kit.zip?names=${kitNames()}" download><svg class="ic"><use href="#i-download"/></svg>STL (.zip)</a>
      <a class="btn" href="/api/print/${K.token}/kit.3mf?names=${kitNames()}" download><svg class="ic"><use href="#i-download"/></svg>3MF</a>
    </div>`;
}
$('pegBtn').onclick = makePegs;
$('pegOff').onclick = noPegs;

// ---------------------------------------------------------------- camera presets & figure tools
function presetCamera(dir) {
  const d = { front: [0, 0.05, 1], back: [0, 0.05, -1], left: [-1, 0.05, 0], right: [1, 0.05, 0], three: [0.55, 0.25, 0.8] }[dir];
  const v = new THREE.Vector3(...d).normalize().multiplyScalar(S.diag * 1.55);
  controls.target.copy(S.center); camera.position.copy(S.center).add(v); camera.up.set(0, 1, 0);
  camera.updateProjectionMatrix(); controls.update();
}
document.querySelectorAll('#camBar button').forEach(b => b.onclick = () => presetCamera(b.dataset.cam));
let explodeRaf = 0;
$('explodeIn').oninput = e => {
  S.explode = +e.target.value; $('explodeVal').textContent = Math.round(S.explode * 100) + '%';
  if (!S.labels && !printObj) return;
  if (S.view === 'anchors') setView('parts');
  cancelAnimationFrame(explodeRaf); explodeRaf = requestAnimationFrame(applyExplode);
};
$('lineW').oninput = e => {
  const w = +e.target.value, had = lineMat.linewidth > 0;
  lineMat.linewidth = w; $('lineWVal').textContent = w ? w.toFixed(1) + ' px' : 'off';
  if (had !== (w > 0)) buildOutlines();
};
$('uiScale').onchange = e => document.documentElement.style.setProperty('--ui', e.target.value);
$('figChk').onchange = e => document.body.classList.toggle('figure', e.target.checked);

// high-resolution PNG of the 3D view, with pane titles and the part legend drawn in
async function savePng(scale = 3) {
  const w = view.clientWidth, h = view.clientHeight, pr = renderer.getPixelRatio(), lw = lineMat.linewidth;
  renderer.setPixelRatio(scale); renderer.setSize(w, h, false); lineMat.linewidth = lw * scale / pr;
  renderFrame(w, h);
  const img = renderer.domElement, W = img.width, H = img.height;
  const out = document.createElement('canvas'); out.width = W; out.height = H;
  const x = out.getContext('2d'); x.drawImage(img, 0, 0);
  renderer.setPixelRatio(pr); renderer.setSize(w, h, false); lineMat.linewidth = lw;
  const fs = Math.round(H * 0.032), t = paneTitles(), split = S.view === 'split' && S.labels;
  x.font = `600 ${fs}px -apple-system, Helvetica, Arial, sans-serif`; x.fillStyle = '#1d1b18'; x.textBaseline = 'top';
  const titles = split ? [[t.a, 0], [t.b, W / 2]] : [[partsShown() ? t.b : t.a, 0]];
  for (const [s_, x0] of titles) x.fillText(s_, x0 + fs, fs);
  if (split) { x.strokeStyle = '#d6d0c5'; x.lineWidth = Math.max(1, scale); x.beginPath(); x.moveTo(W / 2, fs); x.lineTo(W / 2, H - fs); x.stroke(); }
  if (partsShown()) {
    const K = Math.max(...S.labels) + 1, sw = Math.round(fs * 0.8), cols = Math.ceil(K / 2), cw = fs * 2.6;
    const lx = W - cols * cw - fs, ly = H - 2 * (fs * 1.3) - fs;
    x.font = `${Math.round(fs * 0.8)}px -apple-system, Helvetica, Arial, sans-serif`;
    for (let k = 0; k < K; k++) {
      const cx = lx + (k % cols) * cw, cy = ly + Math.floor(k / cols) * fs * 1.3;
      x.fillStyle = '#' + partColor(k).getHexString(); x.fillRect(cx, cy, sw, sw);
      x.fillStyle = '#1d1b18'; x.fillText(String(k + 1), cx + sw + fs * 0.3, cy);
    }
  }
  const a = document.createElement('a'); a.href = out.toDataURL('image/png');
  a.download = `${stem()}_${S.view}_${W}x${H}.png`; a.click();
  status(`Saved ${W}×${H} image`);
}
$('savePng').onclick = () => savePng(+$('pngScale').value);

// ---------------------------------------------------------------- part names
// A name is a pin on one face. After Segment, the part holding the pin takes its name; after Fill,
// the solid part nearest the pin does. Parts without a pin fall back to the anchor they hold.
function renderNameList() {
  const ul = $('nameList'); if (!ul) return;
  ul.innerHTML = S.pins.length ? '' : '<li class="empty">No names yet.</li>';
  S.pins.forEach((p, i) => {
    const li = document.createElement('li');
    li.innerHTML = `<svg class="ic"><use href="#i-tag"/></svg><span>${esc(p.name)}</span>
      <button class="mini del" title="Remove"><svg><use href="#i-trash"/></svg></button>`;
    li.querySelector('.del').onclick = e => { e.stopPropagation(); S.pins.splice(i, 1); namesChanged(); };
    li.querySelector('span').ondblclick = () => { const n = prompt('Rename', p.name); if (n && n.trim()) { p.name = n.trim(); namesChanged(); } };
    li.onclick = () => focusFace(p.face);
    ul.appendChild(li);
  });
}
function namesChanged() { nameCache = null; renderNameList(); renderLegend(); renderKit(); scheduleSave(); }
function focusFace(f) {
  const C = S.cen, p = new THREE.Vector3(C[3 * f], C[3 * f + 1], C[3 * f + 2]);
  const d = camera.position.clone().sub(controls.target);
  controls.target.copy(p); camera.position.copy(p).add(d); controls.update();
}
function openNameBox(ev, face) {
  nameFace = face;
  const r = view.getBoundingClientRect(), box = $('nameBox');
  box.hidden = false;
  box.style.left = Math.min(ev.clientX - r.left + 10, r.width - 260) + 'px';
  box.style.top = Math.min(ev.clientY - r.top + 10, r.height - 60) + 'px';
  $('nameIn').value = ''; $('nameIn').focus();
}
$('nameBox').onsubmit = e => {
  e.preventDefault();
  const n = $('nameIn').value.trim();
  if (n && nameFace >= 0) { S.pins.push({ name: n, face: nameFace }); namesChanged(); }
  $('nameBox').hidden = true; nameFace = -1;
};
$('nameIn').onkeydown = e => { if (e.key === 'Escape') { e.stopPropagation(); $('nameBox').hidden = true; } };
$('addName').onclick = () => { setMode('name'); toast('Click on the model where the part is'); };
$('tagChk').onchange = e => { S.tags = e.target.checked; };

// names per part id, cached until labels, kit or pins change
function partIds(solid) {
  return solid ? S.kit : S.labels;
}
function computeNames(solid) {
  const names = new Map(), add = (k, n) => { if (k < 0) return; if (!names.has(k)) names.set(k, []); if (!names.get(k).includes(n)) names.get(k).push(n); };
  if (solid && printObj) {
    const { V0, part } = printObj.userData, C = S.cen;
    for (const p of S.pins) {
      const x = C[3 * p.face], y = C[3 * p.face + 1], z = C[3 * p.face + 2];
      let best = Infinity, bk = -1;
      for (let v = 0; v < part.length; v += 3) {
        const dx = V0[3 * v] - x, dy = V0[3 * v + 1] - y, dz = V0[3 * v + 2] - z, d = dx * dx + dy * dy + dz * dz;
        if (d < best) { best = d; bk = part[v]; }
      }
      add(bk, p.name);
    }
  } else if (S.labels) for (const p of S.pins) add(S.labels[p.face], p.name);
  // fallback: an anchor with most of its faces in one part names it
  const L = solid ? (S.printByAnchors ? S.anchorOf : S.labels) : S.labels;
  if (L) {
    const K = Math.max(...L) + 1, nA = S.anchors.length, cnt = new Int32Array(Math.max(1, K * nA));
    for (let f = 0; f < S.nF; f++) { const a = S.anchorOf[f], l = L[f]; if (a >= 0 && l >= 0) cnt[l * nA + a]++; }
    // every anchor names the part holding most of it, biggest anchor first
    const order = [...S.anchors.keys()].sort((x, y) => (S.anchors[y].count || 0) - (S.anchors[x].count || 0));
    for (const a of order) {
      let bk = -1, bn = 0;
      for (let k = 0; k < K; k++) if (cnt[k * nA + a] > bn) { bn = cnt[k * nA + a]; bk = k; }
      if (bk >= 0 && bn > 0.5 * (S.anchors[a].count || 1)) add(bk, S.anchors[a].name);
    }
  }
  return names;
}
function namesFor(solid) {
  const key = (solid ? 'k' + (S.kit && S.kit.token) : 'l') + ':' + S.pins.length;
  if (!nameCache || nameCache.key !== key || nameCache.labels !== S.labels) nameCache = { key, labels: S.labels, names: computeNames(solid), anchors: {} };
  return nameCache.names;
}
function partName(k, solid = !!(S.showSolid && S.print)) {
  const n = namesFor(solid).get(k);
  if (!n) return `Part ${k + 1}`;
  return n.length > 2 ? `${n[0]} + ${n.length - 1} more` : n.join(' + ');
}

// tag anchors: pins sit on their face; part labels on the surface point nearest the part centre
function partTagPoints(solid) {
  const key = (solid ? 'k' + (S.kit && S.kit.token) + ':' + (printObj ? printObj.geometry.attributes.position.version : 0) : 'l') + ':' + S.explode;
  if (tagCache && tagCache.key === key && tagCache.labels === S.labels) return tagCache.pts;
  // per part: points spread over its surface, the one nearest its centre first
  let P, ids, n;
  if (solid && printObj) { P = printObj.geometry.attributes.position.array; ids = printObj.userData.part; n = ids.length; }
  else if (S.labels) {
    const off = partOffsets(S.labels), C = S.cen; ids = S.labels; n = S.nF; P = new Float32Array(n * 3);
    for (let f = 0; f < n; f++) { const k = ids[f]; P[3 * f] = C[3 * f] + (off ? off[3 * k] : 0); P[3 * f + 1] = C[3 * f + 1] + (off ? off[3 * k + 1] : 0); P[3 * f + 2] = C[3 * f + 2] + (off ? off[3 * k + 2] : 0); }
  } else return new Map();
  const lists = new Map();
  for (let i = 0; i < n; i++) { let L = lists.get(ids[i]); if (!L) lists.set(ids[i], L = []); L.push(i); }
  const pts = new Map();
  for (const [k, L] of lists) {
    let cx = 0, cy = 0, cz = 0; for (const i of L) { cx += P[3 * i]; cy += P[3 * i + 1]; cz += P[3 * i + 2]; }
    cx /= L.length; cy /= L.length; cz /= L.length;
    const d = i => (P[3 * i] - cx) ** 2 + (P[3 * i + 1] - cy) ** 2 + (P[3 * i + 2] - cz) ** 2;
    const step = Math.max(1, Math.floor(L.length / 40)), cand = [];
    for (let i = 0; i < L.length; i += step) cand.push(L[i]);
    cand.sort((a, b) => d(a) - d(b));
    pts.set(k, cand.slice(0, 24).map(i => new THREE.Vector3(P[3 * i], P[3 * i + 1], P[3 * i + 2])));
  }
  tagCache = { key, labels: S.labels, pts };
  return pts;
}
function tagEl() {
  let t = tagEls[tagUsed];
  if (!t) { t = document.createElement('div'); $('tags').appendChild(t); tagEls.push(t); }
  tagUsed++; return t;
}
function faceNormal(f, out = [0, 0, 0]) {
  const V = S.V, F = S.F, a = 3 * F[3 * f], b = 3 * F[3 * f + 1], c = 3 * F[3 * f + 2];
  const ux = V[b] - V[a], uy = V[b + 1] - V[a + 1], uz = V[b + 2] - V[a + 2], wx = V[c] - V[a], wy = V[c + 1] - V[a + 1], wz = V[c + 2] - V[a + 2];
  out[0] += uy * wz - uz * wy; out[1] += uz * wx - ux * wz; out[2] += ux * wy - uy * wx; return out;
}
// a label hides when its surface (a mark's mean normal, or a pin's neighbourhood) faces away
// hidden when the scan is in the way: one ray per label, redone only after the camera settles
const seeRay = new THREE.Raycaster(), seen = new Map();
seeRay.firstHitOnly = true;
let seenAt = 0, seenCam = '', lastCam = '';
function facingAway(world, n, obj = meshObj) {
  if (!n || !obj || !obj.visible) return false;
  const cam = camera.position.toArray().map(x => x.toFixed(4)).join(',');
  const key = obj.id + ':' + world.x.toFixed(5) + ',' + world.y.toFixed(5) + ',' + world.z.toFixed(5);
  const now = performance.now();
  if (cam !== lastCam) { lastCam = cam; seenAt = now; }                 // camera moved this frame
  if (now - seenAt < 150) return seen.has(key) ? seen.get(key) : false;  // still moving: keep last answer
  if (cam !== seenCam) { seenCam = cam; seen.clear(); }                 // settled at a new view: recheck once
  if (seen.has(key)) return seen.get(key);
  const dir = world.clone().sub(camera.position), d = dir.length();
  seeRay.set(camera.position, dir.normalize()); seeRay.far = d + 1;
  const hit = seeRay.intersectObject(obj, false)[0];
  const hidden = !!hit && hit.distance < d - 0.01 * S.diag;
  seen.set(key, hidden); return hidden;
}
function pinNormal(f) {
  const n = faceNormal(f);
  for (let k = S.nbPtr[f]; k < S.nbPtr[f + 1]; k++) { const g = S.nb[k]; faceNormal(g, n); for (let j = S.nbPtr[g]; j < S.nbPtr[g + 1]; j++) faceNormal(S.nb[j], n); }
  return n;
}
function putTag(world, x0, pw, h, text, color, cls, n = null) {
  if (facingAway(world, n)) return;
  _v.copy(world).project(camera);
  if (_v.z > 1 || Math.abs(_v.x) > 1.05 || Math.abs(_v.y) > 1.05) return;
  const t = tagEl();
  const html = `<i style="background:${color}"></i>${esc(text)}`;
  if (t._h !== html) { t.innerHTML = html; t._h = html; }
  t.className = 'tag ' + cls; t.hidden = false;
  t.style.left = (x0 + (_v.x + 1) / 2 * pw).toFixed(1) + 'px';
  t.style.top = ((1 - _v.y) / 2 * h).toFixed(1) + 'px';
}
function placeTags(x0, pw, h, parts, solid) {
  if (!S.tags || S.workspace !== '3d') return;
  if (!parts) {
    const C = S.cen;
    for (const [i, cand] of anchorTagPoints()) {
      const an = S.anchors[i]; if (!an || an.hidden) continue;
      const v = cand.find(p => !facingAway(p, true)); if (v) putTag(v, x0, pw, h, an.name, an.color, 'part');
    }
    for (const p of S.pins) putTag(new THREE.Vector3(C[3 * p.face], C[3 * p.face + 1], C[3 * p.face + 2]), x0, pw, h, p.name, '#1d1b18', 'pin', true);
    return;
  }
  const isSolid = !!solid;
  if (!isSolid && !S.labels) return;
  const names = namesFor(isSolid);
  const obj = isSolid ? printObj : partsObj;
  for (const [k, cand] of partTagPoints(isSolid)) {
    const n = names.get(k), v = cand.find(p => !facingAway(p, true, obj)); if (!v) continue;
    putTag(v, x0, pw, h, n ? partName(k, isSolid) : `Part ${k + 1}`, '#' + partColor(k).getHexString(), 'part' + (n ? '' : ' faint'));
  }
}
// one label per anchor, on its face nearest the anchor's centre (recomputed when anchors change)

function anchorTagPoints() {
  if (!S.anchorOf || !S.cen || !S.V || S.anchorOf.length !== S.nF) return new Map();
  const key = S.anchors.map(a => a.count).join(',') + '|' + S.anchors.length;
  if (anchorTags && anchorTags.key === key && anchorTags.of === S.anchorOf) return anchorTags.pts;
  const n = S.anchors.length, C = S.cen, sum = new Float64Array(n * 4), best = new Float64Array(n).fill(Infinity), bf = new Int32Array(n).fill(-1);
  const nrm = Array.from({ length: n }, () => [0, 0, 0]);
  for (let f = 0; f < S.nF; f++) { const a = S.anchorOf[f]; if (a < 0) continue; faceNormal(f, nrm[a]); sum[4 * a] += C[3 * f]; sum[4 * a + 1] += C[3 * f + 1]; sum[4 * a + 2] += C[3 * f + 2]; sum[4 * a + 3]++; }
  for (let f = 0; f < S.nF; f++) {
    const a = S.anchorOf[f]; if (a < 0) continue; const m = sum[4 * a + 3];
    const d = (C[3 * f] - sum[4 * a] / m) ** 2 + (C[3 * f + 1] - sum[4 * a + 1] / m) ** 2 + (C[3 * f + 2] - sum[4 * a + 2] / m) ** 2;
    if (d < best[a]) { best[a] = d; bf[a] = f; }
  }
  // candidates: the face nearest the centre, then faces spread over the mark, nearest first
  const lists = Array.from({ length: n }, () => []);
  for (let f = 0; f < S.nF; f++) { const a = S.anchorOf[f]; if (a >= 0) lists[a].push(f); }
  const pts = new Map();
  for (let a = 0; a < n; a++) if (bf[a] >= 0) {
    const L = lists[a], m = sum[4 * a + 3], cx = sum[4 * a] / m, cy = sum[4 * a + 1] / m, cz = sum[4 * a + 2] / m;
    const step = Math.max(1, Math.floor(L.length / 24)), cand = [bf[a]];
    for (let i = 0; i < L.length; i += step) cand.push(L[i]);
    const d = f => (C[3 * f] - cx) ** 2 + (C[3 * f + 1] - cy) ** 2 + (C[3 * f + 2] - cz) ** 2;
    cand.sort((x, y) => d(x) - d(y));
    pts.set(a, cand.slice(0, 8).map(f => new THREE.Vector3(C[3 * f], C[3 * f + 1], C[3 * f + 2])));
  }
  anchorTags = { key, of: S.anchorOf, pts };
  return pts;
}
function flushTags() { for (let i = tagUsed; i < tagEls.length; i++) tagEls[i].hidden = true; }


// ---------------------------------------------------------------- start
setMode('orbit');
setStep('mark');
const list = await (await fetch('/api/meshes')).json();
const sel = $('meshSel');
sel.innerHTML = list.map(n => `<option>${esc(n)}</option>`).join('');
if (list.length) await loadMesh(list[0]);
window.ARCA = S;   // debugging
window.ARCA_VIEW = { camera, controls, scene, get mesh() { return meshObj; }, redraw() { dirty = true; } };   // used by the demo recorder

// Flatness only matters for anchor-safe flat cuts
function syncFlatRow() { $('flatRow').hidden = $('smoothIn').value !== 'flat'; }
$('smoothIn').addEventListener('change', syncFlatRow); syncFlatRow();

