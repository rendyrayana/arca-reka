import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { setupViews } from './views.js';
import { LineSegments2 } from './vendor/lines/LineSegments2.js';
import { LineSegmentsGeometry } from './vendor/lines/LineSegmentsGeometry.js';
import { LineMaterial } from './vendor/lines/LineMaterial.js';

// ---------------------------------------------------------------- state
// S.anchorOf (per face) is the source of truth; anchor face lists are derived from it.
const S = {
  mesh: null, V: null, F: null, nF: 0,
  anchors: [],          // {name, color, hidden, core_rings}
  anchorOf: null,       // Int32Array per face, -1 none
  active: -1,           // anchor being painted
  labels: null, lastResult: null, stale: false,
  view: 'anchors', outlines: true, method: 'mesh',
  mode: 'orbit',        // 'orbit' | 'paint' | 'erase'
  radius: 0.02,         // brush radius, world units (set relative to model size on load)
  protect: true,        // painting does not overwrite other anchors
  paintSeconds: 0, timerOn: false, lastTick: 0,
  undo: [], redo: [],
  workspace: '3d', viewsLoaded: false, unseen: null,
  explode: 0,           // exploded-view factor for the parts mesh
};
const BASE = new THREE.Color('#d8d3ca');
const PART = ['#8fb3d9','#e3a77a','#9fcf9a','#d79bb6','#c9c27a','#a6a0d6','#7fc4bf','#e0c39d',
  '#b5b5b5','#d98c8c','#93b98a','#c4a3c9','#8ec1e0','#e6d27f','#a8907a','#7f9fb8','#cfa0a0','#9bc7a8',
  '#b9a4d8','#d6b48c'];
// default colours for new anchors (Barong key first, then extras)
const ANCHOR_COLORS = ['#FF0000','#00C000','#0000FF','#FFFF00','#FF00FF','#00FFFF','#FF8000','#8000FF',
  '#008080','#804000','#FF0080','#80FF00','#0080FF','#800000','#008000','#000080','#808000','#800080'];
const partColor = k => new THREE.Color(PART[k % PART.length]).multiplyScalar(k >= PART.length ? 0.8 : 1);
const $ = id => document.getElementById(id);

// ---------------------------------------------------------------- three setup
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#f4f2ee');
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8070, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(1, 2, 3); camera.add(key); scene.add(camera);
const cursor = new THREE.Mesh(new THREE.RingGeometry(0.92, 1, 48),
  new THREE.MeshBasicMaterial({ color: 0x1f1d1a, depthTest: false, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
cursor.renderOrder = 10; cursor.visible = false; scene.add(cursor);

let meshObj = null, partsObj = null, linesA = null, linesB = null, colA = null, colB = null, dirty = false;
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
  const split = S.view === 'split' && S.labels;
  const panes = split ? [[0, w / 2, false], [w / 2, w / 2, true]] : [[0, w, !!(S.view === 'parts' && S.labels)]];
  renderer.setScissorTest(split);
  for (const [x, pw, parts] of panes) {
    meshObj.visible = !parts; partsObj.visible = parts;
    if (linesA) linesA.visible = !parts;
    if (linesB) linesB.visible = parts;
    // narrow panes zoom out so the model keeps fitting across the width
    camera.aspect = pw / h; camera.zoom = Math.min(1, (pw / h) / 0.9) / (parts ? 1 + 0.9 * S.explode : 1); camera.updateProjectionMatrix();
    lineMat.resolution.set(pw * renderer.getPixelRatio(), h * renderer.getPixelRatio());
    renderer.setViewport(x, 0, pw, h); renderer.setScissor(x, 0, pw, h);
    renderer.render(scene, camera);
  }
  renderer.setScissorTest(false);
}

// ---------------------------------------------------------------- mesh
async function loadMesh(name) {
  status('Loading ' + name + '…');
  const buf = await (await fetch('/api/mesh/' + encodeURIComponent(name))).arrayBuffer();
  const [nV, nF] = new Uint32Array(buf, 0, 2);
  S.V = new Float32Array(buf, 8, nV * 3);
  S.F = new Uint32Array(buf, 8 + nV * 12, nF * 3);
  S.nF = nF; S.mesh = name; S.labels = null; S.explode = 0; $('explodeIn').value = 0; $('explodeVal').textContent = '0%'; S.lastResult = null; S.undo = []; S.redo = [];
  buildGeometry();
  buildAdjacency();
  $('meshInfo').textContent = `${nV.toLocaleString()} vertices · ${nF.toLocaleString()} faces`;
  const d = await (await fetch('/api/anchors/' + encodeURIComponent(name))).json();
  setAnchors(d);
  S.viewsLoaded = false; if (S.workspace === 'views') await enterViews();
  $('metrics').innerHTML = '';
  status(S.anchors.length ? 'Loaded saved anchors' : 'No anchors yet: add one and paint');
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
  meshObj = new THREE.Mesh(g, mat); partsObj = new THREE.Mesh(gB, matB); partsObj.visible = false;
  scene.add(meshObj, partsObj);
  const bb = g.boundingBox, c = bb.getCenter(new THREE.Vector3()), r = bb.getSize(new THREE.Vector3()).length();
  S.diag = r;
  setRadius(+$('radIn').value);
  controls.target.copy(c);
  camera.position.set(c.x, c.y + r * 0.08, c.z + r * 1.55);
  camera.near = r / 100; camera.far = r * 20; camera.updateProjectionMatrix();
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

// ---------------------------------------------------------------- anchors
function setAnchors(d) {
  S.anchors = (d.anchors || []).map(a => ({ name: a.name, color: a.color, hidden: false, core_rings: a.core_rings ?? null }));
  S.anchorOf = new Int32Array(S.nF).fill(-1);
  (d.anchors || []).forEach((a, i) => { for (const f of a.faces) if (f >= 0 && f < S.nF) S.anchorOf[f] = i; });
  S.method = d.method || 'mesh'; S.paintSeconds = d.paint_seconds || 0;
  S.active = S.anchors.length ? 0 : -1;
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
function addAnchor() {
  const used = new Set(S.anchors.map(a => a.color.toUpperCase()));
  const color = ANCHOR_COLORS.find(c => !used.has(c)) || '#' + Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, '0');
  S.anchors.push({ name: `anchor ${S.anchors.length + 1}`, color, hidden: false, core_rings: null, count: 0 });
  S.active = S.anchors.length - 1;
  if (S.mode === 'orbit') setMode('paint');
  renderAnchorList();
  const inp = $('anchorList').querySelectorAll('.nm')[S.active]; inp?.focus(); inp?.select();
}
function deleteAnchor(i) {
  if (S.anchors[i].count && !confirm(`Delete "${S.anchors[i].name}" (${S.anchors[i].count} faces)?`)) return;
  pushUndo();
  if (S.viewsLoaded) views.erasePixels(S.anchors[i].color);
  for (let f = 0; f < S.nF; f++) { const a = S.anchorOf[f]; if (a === i) S.anchorOf[f] = -1; else if (a > i) S.anchorOf[f] = a - 1; }
  S.anchors.splice(i, 1);
  S.active = Math.min(S.active, S.anchors.length - 1);
  markStale(); countFaces(); renderAnchorList(); recolor();
}

function renderAnchorList() {
  const ul = $('anchorList'); ul.innerHTML = '';
  const per = (!S.stale && S.lastResult?.metrics?.per_anchor_cut_pct) || {};
  S.anchors.forEach((a, i) => {
    const li = document.createElement('li');
    li.className = (a.hidden ? 'hidden ' : '') + (i === S.active ? 'active' : '');
    const cut = per[a.name];
    li.innerHTML = `<input type="color" class="sw" value="${a.color.toLowerCase()}" title="Colour">
      <input class="nm" value="${a.name.replace(/"/g, '&quot;')}" title="Click to select, edit to rename">
      <span class="fc">${(a.count || 0).toLocaleString()}${cut !== undefined ? ` · <span class="cut ${cut > 5 ? 'bad' : ''}">${cut.toFixed(1)}%</span>` : ''}</span>
      <span class="acts"><button class="eye" title="Hide/show">${a.hidden ? '○' : '●'}</button><button class="del" title="Delete">×</button></span>`;
    li.onclick = e => { if (e.target.tagName !== 'BUTTON' && e.target.type !== 'color') { S.active = i; markActive(); } };
    li.querySelector('.nm').onchange = e => { a.name = e.target.value.trim() || a.name; };
    li.querySelector('.sw').oninput = e => { const old = a.color; a.color = e.target.value.toUpperCase(); if (S.viewsLoaded) views.recolorPixels(old, a.color); dirty = true; };
    li.querySelector('.eye').onclick = () => { a.hidden = !a.hidden; renderAnchorList(); recolor(); };
    li.querySelector('.del').onclick = () => deleteAnchor(i);
    ul.appendChild(li);
  });
  $('anchorCount').textContent = S.anchors.length ? `(${S.anchors.length})` : '';
  $('paintHint').textContent = S.active >= 0 ? `Painting: ${S.anchors[S.active].name}` : 'Add an anchor to paint';
}
function markActive() {
  [...$('anchorList').children].forEach((li, j) => li.classList.toggle('active', j === S.active));
  $('paintHint').textContent = S.active >= 0 ? `Painting: ${S.anchors[S.active].name}` : 'Add an anchor to paint';
}

// ---------------------------------------------------------------- painting
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pick(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  return ray.intersectObject(meshObj, false)[0];
}
// faces within radius of the hit point, connected to the hit face (geodesic-ish: no bleed through thin parts)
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
  const fs = brushFaces(hit); let changed = 0;
  for (const f of fs) {
    const cur = S.anchorOf[f];
    if (erase) {
      if (cur >= 0 && (!S.protect || cur === S.active || S.active < 0)) { S.anchorOf[f] = -1; changed++; }
    } else if (S.active >= 0 && cur !== S.active && (!S.protect || cur < 0)) { S.anchorOf[f] = S.active; changed++; }
  }
  if (changed) { dirty = true; S.strokeChanged = true; }
}
function placeCursor(hit) {
  if (!hit) { cursor.visible = false; return; }
  cursor.visible = true; cursor.position.copy(hit.point);
  const n = hit.face.normal.clone().transformDirection(meshObj.matrixWorld);
  cursor.lookAt(hit.point.clone().add(n)); cursor.scale.setScalar(S.radius);
  cursor.material.color.set(S.mode === 'erase' ? 0xb00020 : 0x1f1d1a);
}
let painting = false;
const el = renderer.domElement;
el.addEventListener('pointerdown', ev => {
  if (S.mode === 'orbit' || ev.button !== 0) return;
  const hit = pick(ev); if (!hit) return;
  painting = true; S.strokeChanged = false; pushUndo(); el.setPointerCapture(ev.pointerId);
  applyBrush(hit, S.mode === 'erase' || ev.altKey);
});
el.addEventListener('pointermove', ev => {
  if (S.mode === 'orbit') return;
  const hit = pick(ev); placeCursor(hit);
  if (painting && hit) applyBrush(hit, S.mode === 'erase' || ev.altKey);
});
el.addEventListener('pointerup', () => {
  if (!painting) return; painting = false;
  if (S.strokeChanged) { S.redo = []; markStale(); countFaces(); renderAnchorList(); S.method = 'mesh'; }
  else S.undo.pop();
});
el.addEventListener('pointerleave', () => { cursor.visible = false; });

function setMode(m) {
  S.mode = m;
  document.querySelectorAll('#modeSeg button').forEach(b => b.classList.toggle('on', b.dataset.m === m));
  // paint/erase: left = brush, right = rotate, middle = pan, wheel = zoom
  controls.mouseButtons = m === 'orbit'
    ? { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
    : { LEFT: null, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };
  cursor.visible = false;
  el.style.cursor = m === 'orbit' ? 'grab' : 'crosshair';
  if (m !== 'orbit' && S.view !== 'anchors' && S.workspace === '3d') setView('anchors');   // painting needs the single anchor view
  if (S.workspace === 'views') views.draw();
  S.timerOn = m !== 'orbit'; S.lastTick = performance.now();
  renderTimer();
}
function setRadius(pct) { S.radius = (pct / 100) * (S.diag || 1); $('radVal').textContent = pct.toFixed(1) + '%'; }

// ---------------------------------------------------------------- undo
function pushUndo() { S.undo.push({ a: S.anchorOf.slice(), n: S.anchors.map(a => ({ ...a })) }); if (S.undo.length > 50) S.undo.shift(); }
function restore(from, to) {
  const st = from.pop(); if (!st) return;
  to.push({ a: S.anchorOf.slice(), n: S.anchors.map(a => ({ ...a })) });
  S.anchorOf = st.a; S.anchors = st.n; S.active = Math.min(S.active, S.anchors.length - 1);
  markStale(); countFaces(); renderAnchorList(); recolor();
}
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  const mod = e.metaKey || e.ctrlKey;
  if (mod && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    if (S.workspace === 'views') e.shiftKey ? views.redo() : views.undo();
    else e.shiftKey ? restore(S.redo, S.undo) : restore(S.undo, S.redo);
  }
  else if (e.key === 'b') setMode('paint');
  else if (e.key === 'e') setMode('erase');
  else if (e.key === 'v' || e.key === 'Escape') setMode('orbit');
  else if (e.key === '[' || e.key === ']') {
    const r = $('radIn'); r.value = Math.max(+r.min, Math.min(+r.max, +r.value + (e.key === ']' ? 0.5 : -0.5))); setRadius(+r.value);
  }
});

// ---------------------------------------------------------------- timer (paint mode active and tab visible)
function tickTimer() {
  const now = performance.now();
  if (S.timerOn && !document.hidden) {
    S.paintSeconds += (now - S.lastTick) / 1000;
    if (Math.floor(S.paintSeconds) !== S.shownSec) renderTimer();
  }
  S.lastTick = now;
}
function renderTimer() {
  const s = Math.floor(S.paintSeconds); S.shownSec = s;
  $('timer').textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  $('timer').classList.toggle('running', S.timerOn);
}

// ---------------------------------------------------------------- colouring
// Two colour sets: A = anchors, B = parts. Two outline sets to match. The render loop picks
// one (single view) or both (side by side, scissored viewports sharing one camera).
function fillColors(attr, parts) {
  const col = attr.array, c = new THREE.Color();
  const ac = S.anchors.map(a => new THREE.Color(a.color).lerp(BASE, 0.15));
  for (let f = 0; f < S.nF; f++) {
    const a = S.anchorOf[f];
    if (parts) c.copy(partColor(S.labels[f]));
    else if (a >= 0 && !S.anchors[a].hidden) c.copy(ac[a]);
    else c.copy(BASE);
    for (let k = 0; k < 9; k += 3) { col[9 * f + k] = c.r; col[9 * f + k + 1] = c.g; col[9 * f + k + 2] = c.b; }
  }
  attr.needsUpdate = true;
}
// exploded view: each part moves away from the model centre along (part centroid - centre)
function partOffsets() {
  if (!S.labels || !S.explode) return null;
  const K = Math.max(...S.labels) + 1, sum = new Float64Array(K * 3), n = new Float64Array(K), C = S.cen;
  let mx = 0, my = 0, mz = 0;
  for (let f = 0; f < S.nF; f++) {
    const l = S.labels[f]; n[l]++;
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
  if (!partsObj) return;
  const off = partOffsets(), p = partsObj.geometry.attributes.position.array, p0 = S.pos0;
  if (!off) p.set(p0);
  else for (let f = 0; f < S.nF; f++) {
    const l = S.labels[f], ox = off[3 * l], oy = off[3 * l + 1], oz = off[3 * l + 2];
    for (let k = 9 * f; k < 9 * f + 9; k += 3) { p[k] = p0[k] + ox; p[k + 1] = p0[k + 1] + oy; p[k + 2] = p0[k + 2] + oz; }
  }
  partsObj.geometry.attributes.position.needsUpdate = true;
  partsObj.geometry.computeBoundingSphere();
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
    `<span><i class="sw" style="background:#${partColor(k).getHexString()}"></i>${k + 1}</span>`).join('');
}
function paneTitles() {
  const nA = S.anchors.filter(a => !a.hidden).length, K = S.labels ? Math.max(...S.labels) + 1 : 0;
  return { a: `Anchors (${nA})`, b: `Parts (K = ${K})` };
}
function renderPaneLabels() {
  const t = paneTitles(), split = S.view === 'split' && S.labels;
  $('paneA').textContent = S.view === 'parts' && S.labels ? t.b : t.a;
  $('paneB').textContent = t.b; $('paneB').hidden = !split;
  $('paneA').classList.toggle('half', !!split);
}

// ---------------------------------------------------------------- segment
function markStale() {
  if (S.labels && !S.stale) { S.stale = true; status('Anchors changed: press Segment to update the parts'); }
}
async function segment() {
  const K = +$('kIn').value;
  const baseline = $('baseChk').checked;
  const btn = $('segBtn'); btn.disabled = true; $('busy').hidden = false;
  const t0 = performance.now();
  try {
    const r = await fetch('/api/segment', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mesh: S.mesh, K, baseline, anchors: S.anchors.map((a, i) => ({ name: a.name, color: a.color,
        faces: facesOf(i), core_rings: a.core_rings })) }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    S.lastResult = d; S.labels = Int32Array.from(d.labels); S.stale = false;
    applyExplode();
    if (S.mode !== 'orbit') setMode('orbit');
    setView(S.view === 'anchors' ? 'split' : S.view); renderMetrics(d); renderAnchorList();
    status(`Segmented into ${K} parts · ${d.metrics.seconds.toFixed(2)} s compute, ${((performance.now() - t0) / 1000).toFixed(1)} s total`);
  } catch (e) { status('Error: ' + e.message); }
  finally { btn.disabled = false; $('busy').hidden = true; }
}

function renderMetrics(d) {
  const m = d.metrics, el = $('metrics');
  if (!m.trim0) { el.innerHTML = `<div class="muted">Smallest part ${m.smallest_part_pct.toFixed(2)}% of area</div>`; return; }
  const row = t => `<tr><td>trim ${t}</td><td>${m['trim' + t].cut_pct.toFixed(2)}%</td><td>${m['trim' + t].split} / ${m['trim' + t].scored}</td></tr>`;
  el.innerHTML = `<table><tr><th>R1</th><th>anchor area cut</th><th>anchors split</th></tr>${row(0)}${row(3)}${row(6)}</table>
    <div class="muted">Smallest part ${m.smallest_part_pct.toFixed(2)}% of area${d.algorithm.includes('baseline') ? ' · baseline' : ''}</div>`;
}

// ---------------------------------------------------------------- export / import
function download(name, text, type = 'application/json') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const stem = () => S.mesh.replace(/\.obj$/i, '').replace(/\s+/g, '_');
function anchorsJson() {
  return { mesh: S.mesh, n_faces: S.nF, method: S.method, paint_seconds: Math.round(S.paintSeconds),
    anchors: S.anchors.map((a, i) => ({ id: i, name: a.name, color: a.color, faces: facesOf(i),
      ...(a.core_rings ? { core_rings: a.core_rings } : {}) })),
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
function status(t) { $('status').textContent = t; }
function setView(v) {
  S.view = v;
  document.querySelectorAll('#viewSeg button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  recolor();
}
document.querySelectorAll('#viewSeg button').forEach(b => b.onclick = () => setView(b.dataset.v));
document.querySelectorAll('#modeSeg button').forEach(b => b.onclick = () => setMode(b.dataset.m));
$('outlineChk').onchange = e => { S.outlines = e.target.checked; buildOutlines(); };
$('protectChk').onchange = e => { S.protect = e.target.checked; };
$('radIn').oninput = e => setRadius(+e.target.value);
$('addAnchor').onclick = addAnchor;
$('clearAll').onclick = () => {
  if (!S.anchors.length || !confirm('Remove all anchors? (Undo with Ctrl/Cmd+Z)')) return;
  pushUndo(); S.anchors = []; S.anchorOf.fill(-1); S.active = -1; markStale(); countFaces(); renderAnchorList(); recolor();
};
$('timerReset').onclick = () => { if (confirm('Reset painting time to 0?')) { S.paintSeconds = 0; renderTimer(); } };
$('segBtn').onclick = segment;
$('meshSel').onchange = e => loadMesh(e.target.value);
$('expAnch').onclick = () => download(`${stem()}_anchors.json`, JSON.stringify(anchorsJson()));
$('expLab').onclick = () => S.lastResult
  ? download(`${stem()}_labels.json`, JSON.stringify((({ metrics, ...r }) => r)(S.lastResult)))
  : status('Segment first');
$('expPly').onclick = exportPly;
$('impBtn').onclick = () => $('impFile').click();
$('impFile').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const d = JSON.parse(await f.text());
  if (d.n_faces && d.n_faces !== S.nF) return status(`Face count mismatch: file ${d.n_faces}, mesh ${S.nF}`);
  setAnchors(d); S.labels = null; setView('anchors'); status(`Imported ${S.anchors.length} anchors`);
  e.target.value = '';
};

// ---------------------------------------------------------------- four-view workspace
const views = setupViews({ S, $, status, layersChanged: () => status('Views edited: press "Project to mesh" to update the anchors') });
async function enterViews() {
  if (!S.viewsLoaded) { status('Rendering the four views…'); await views.load(S.mesh); S.viewsLoaded = true; status('Four views ready'); }
  views.fitView();
}
async function setWorkspace(w) {
  S.workspace = w;
  document.querySelectorAll('#wsSeg button').forEach(b => b.classList.toggle('on', b.dataset.w === w));
  $('views2d').hidden = w !== 'views';
  $('viewSeg').style.display = w === 'views' ? 'none' : '';
  if (w === 'views') await enterViews();
}
document.querySelectorAll('#wsSeg button').forEach(b => b.onclick = () => setWorkspace(b.dataset.w));
document.querySelectorAll('#viewTabs button').forEach(b => b.onclick = () => views.select(b.dataset.view, true));
$('layerOpacity').oninput = () => views.draw();
$('draftBtn').onclick = () => views.loadDrafts();
$('clearView').onclick = () => { if (confirm('Clear all paint in this view?')) views.clearView(); };
$('savePngs').onclick = () => views.exportPNGs(stem());
$('projBtn').onclick = async () => {
  if (!S.anchors.length) return status('Add anchors first');
  const btn = $('projBtn'); btn.disabled = true; $('busy').textContent = 'Projecting…'; $('busy').hidden = false;
  try {
    const d = await views.project();
    pushUndo();
    S.anchorOf = Int32Array.from(d.anchor, x => (x < 0 ? -1 : x));
    S.unseen = d.anchor.reduce((u, x, f) => (x === -2 && u.push(f), u), []);
    S.method = 'views';
    markStale(); countFaces(); renderAnchorList(); recolor();
    $('viewsInfo').textContent = `Projected: ${d.coverage_faces_pct.toFixed(1)}% of faces / ${d.coverage_area_pct.toFixed(1)}% of area seen in at least one view; ` +
      `${S.unseen.length.toLocaleString()} faces never seen (left unanchored).`;
    status(`Anchors projected from four views (${d.seconds.toFixed(1)} s). Coverage ${d.coverage_faces_pct.toFixed(1)}% of faces`);
    await setWorkspace('3d'); setView('anchors');
  } catch (e) { status('Error: ' + e.message); }
  finally { btn.disabled = false; $('busy').hidden = true; $('busy').textContent = 'Segmenting…'; }
};

// ---------------------------------------------------------------- camera presets & figure tools
function presetCamera(dir) {
  const bb = meshObj.geometry.boundingBox, c = bb.getCenter(new THREE.Vector3()), r = S.diag;
  const d = { front: [0, 0, 1], back: [0, 0, -1], left: [-1, 0, 0], right: [1, 0, 0], three: [0.55, 0.25, 0.8] }[dir];
  const v = new THREE.Vector3(...d).normalize().multiplyScalar(r * 1.55);
  controls.target.copy(c); camera.position.copy(c).add(v); camera.up.set(0, 1, 0); controls.update();
}
document.querySelectorAll('#camBar button').forEach(b => b.onclick = () => presetCamera(b.dataset.cam));
let explodeRaf = 0;
$('explodeIn').oninput = e => {
  S.explode = +e.target.value; $('explodeVal').textContent = Math.round(S.explode * 100) + '%';
  if (S.labels && S.view === 'anchors') setView('parts');
  cancelAnimationFrame(explodeRaf); explodeRaf = requestAnimationFrame(applyExplode);
};
$('lineW').oninput = e => { lineMat.linewidth = +e.target.value; $('lineWVal').textContent = (+e.target.value).toFixed(1) + ' px'; };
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
  x.font = `600 ${fs}px -apple-system, Helvetica, Arial, sans-serif`; x.fillStyle = '#1f1d1a'; x.textBaseline = 'top';
  const titles = split ? [[t.a, 0], [t.b, W / 2]] : [[partsShown() ? t.b : t.a, 0]];
  for (const [s_, x0] of titles) x.fillText(s_, x0 + fs, fs);
  if (split) { x.strokeStyle = '#d6d0c6'; x.lineWidth = Math.max(1, scale); x.beginPath(); x.moveTo(W / 2, fs); x.lineTo(W / 2, H - fs); x.stroke(); }
  if (partsShown()) {
    const K = Math.max(...S.labels) + 1, sw = Math.round(fs * 0.8), cols = Math.ceil(K / 2), cw = fs * 2.6;
    const lx = W - cols * cw - fs, ly = H - 2 * (fs * 1.3) - fs;
    x.font = `${Math.round(fs * 0.8)}px -apple-system, Helvetica, Arial, sans-serif`;
    for (let k = 0; k < K; k++) {
      const cx = lx + (k % cols) * cw, cy = ly + Math.floor(k / cols) * fs * 1.3;
      x.fillStyle = '#' + partColor(k).getHexString(); x.fillRect(cx, cy, sw, sw);
      x.fillStyle = '#1f1d1a'; x.fillText(String(k + 1), cx + sw + fs * 0.3, cy);
    }
  }
  const a = document.createElement('a'); a.href = out.toDataURL('image/png');
  a.download = `${stem()}_${S.view}_${W}x${H}.png`; a.click();
  status(`Saved ${W}×${H} PNG`);
}
$('savePng').onclick = () => savePng(+$('pngScale').value);

setMode('orbit');
const list = await (await fetch('/api/meshes')).json();
const sel = $('meshSel');
sel.innerHTML = list.map(n => `<option>${n}</option>`).join('');
if (list.length) loadMesh(list[0]);
window.ARCA = S;   // debugging
