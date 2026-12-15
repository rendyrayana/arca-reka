import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

// ---------------------------------------------------------------- state
const S = {
  mesh: null, V: null, F: null, nF: 0,
  anchors: [],          // {name, color, faces:Int32Array, hidden, core_rings}
  anchorOf: null,       // Int32Array per face, -1 none
  labels: null, lastResult: null,
  view: 'anchors', outlines: true, method: 'mesh', paintSeconds: null,
};
const BASE = new THREE.Color('#d8d3ca');
// muted part palette (kept distinct from the saturated anchor key)
const PART = ['#8fb3d9','#e3a77a','#9fcf9a','#d79bb6','#c9c27a','#a6a0d6','#7fc4bf','#e0c39d',
  '#b5b5b5','#d98c8c','#93b98a','#c4a3c9','#8ec1e0','#e6d27f','#a8907a','#7f9fb8','#cfa0a0','#9bc7a8',
  '#b9a4d8','#d6b48c'];
const partColor = k => new THREE.Color(PART[k % PART.length]).multiplyScalar(k >= PART.length ? 0.8 : 1);

// ---------------------------------------------------------------- three setup
const view = document.getElementById('view');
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

let meshObj = null, lineObj = null;
function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize); resize();
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

// ---------------------------------------------------------------- mesh
async function loadMesh(name) {
  status('Loading ' + name + '…');
  const buf = await (await fetch('/api/mesh/' + encodeURIComponent(name))).arrayBuffer();
  const [nV, nF] = new Uint32Array(buf, 0, 2);
  S.V = new Float32Array(buf, 8, nV * 3);
  S.F = new Uint32Array(buf, 8 + nV * 12, nF * 3);
  S.nF = nF; S.mesh = name; S.labels = null; S.lastResult = null;
  buildGeometry();
  buildAdjacency();
  document.getElementById('meshInfo').textContent = `${nV.toLocaleString()} vertices · ${nF.toLocaleString()} faces`;
  const d = await (await fetch('/api/anchors/' + encodeURIComponent(name))).json();
  setAnchors(d);
  document.getElementById('metrics').innerHTML = '';
  status(S.anchors.length ? 'Loaded saved anchors' : 'No anchors yet');
}

function buildGeometry() {
  const { V, F, nF } = S;
  const pos = new Float32Array(nF * 9);
  for (let f = 0; f < nF; f++) for (let k = 0; k < 3; k++) {
    const v = F[3 * f + k]; pos.set([V[3 * v], V[3 * v + 1], V[3 * v + 2]], 9 * f + 3 * k);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(nF * 9), 3));
  g.computeVertexNormals();
  g.computeBoundingBox();
  if (meshObj) { scene.remove(meshObj); meshObj.geometry.dispose(); }
  meshObj = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.85, metalness: 0, flatShading: true,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
  scene.add(meshObj);
  const bb = g.boundingBox, c = bb.getCenter(new THREE.Vector3()), r = bb.getSize(new THREE.Vector3()).length();
  controls.target.copy(c);
  camera.position.set(c.x, c.y + r * 0.1, c.z + r * 2.1);
  camera.near = r / 100; camera.far = r * 20; camera.updateProjectionMatrix();
}

// edge -> faces, for outlines
function buildAdjacency() {
  const { F, nF } = S, map = new Map(), pairs = [];
  for (let f = 0; f < nF; f++) for (let k = 0; k < 3; k++) {
    let a = F[3 * f + k], b = F[3 * f + (k + 1) % 3]; if (a > b) [a, b] = [b, a];
    const key = a * 4294967296 + b, o = map.get(key);
    if (o === undefined) map.set(key, f); else pairs.push(o, f, a, b);
  }
  S.edgePairs = Int32Array.from(pairs);   // (f1, f2, v1, v2)*
}

// ---------------------------------------------------------------- anchors
function setAnchors(d) {
  S.anchors = (d.anchors || []).map(a => ({ name: a.name, color: a.color, faces: Int32Array.from(a.faces),
    hidden: false, core_rings: a.core_rings ?? null }));
  S.method = d.method || 'mesh'; S.paintSeconds = d.paint_seconds ?? null;
  rebuildAnchorOf(); renderAnchorList(); recolor();
}
function rebuildAnchorOf() {
  S.anchorOf = new Int32Array(S.nF).fill(-1);
  S.anchors.forEach((a, i) => { for (const f of a.faces) if (f >= 0 && f < S.nF) S.anchorOf[f] = i; });
}

function renderAnchorList() {
  const ul = document.getElementById('anchorList'); ul.innerHTML = '';
  const per = S.lastResult?.metrics?.per_anchor_cut_pct || {};
  S.anchors.forEach((a, i) => {
    const li = document.createElement('li'); if (a.hidden) li.className = 'hidden';
    const cut = per[a.name];
    li.innerHTML = `<span class="sw" style="background:${a.color}"></span>
      <span title="${a.core_rings ? 'core rings: ' + a.core_rings : ''}">${a.name}</span>
      <span class="fc">${a.faces.length.toLocaleString()}${cut !== undefined ? ` · <span class="cut ${cut > 5 ? 'bad' : ''}">${cut.toFixed(1)}%</span>` : ''}</span>
      <button class="eye" title="Hide/show">${a.hidden ? '○' : '●'}</button>`;
    li.querySelector('.eye').onclick = () => { a.hidden = !a.hidden; renderAnchorList(); recolor(); };
    ul.appendChild(li);
  });
  document.getElementById('anchorCount').textContent = S.anchors.length ? `(${S.anchors.length})` : '';
}

// ---------------------------------------------------------------- colouring
function recolor() {
  if (!meshObj) return;
  const col = meshObj.geometry.attributes.color.array, c = new THREE.Color();
  for (let f = 0; f < S.nF; f++) {
    const a = S.anchorOf[f];
    if (S.view === 'parts' && S.labels) c.copy(partColor(S.labels[f]));
    else if (a >= 0 && !S.anchors[a].hidden) c.set(S.anchors[a].color).lerp(BASE, 0.15);
    else c.copy(BASE);
    for (let k = 0; k < 3; k++) col.set([c.r, c.g, c.b], 9 * f + 3 * k);
  }
  meshObj.geometry.attributes.color.needsUpdate = true;
  buildOutlines(); renderLegend();
}

function buildOutlines() {
  if (lineObj) { scene.remove(lineObj); lineObj.geometry.dispose(); lineObj = null; }
  const showAnchorEdges = S.outlines && (S.view === 'parts' || true);
  const P = S.edgePairs, V = S.V, pos = [], cols = [], c = new THREE.Color();
  const vis = i => i >= 0 && !S.anchors[i].hidden;
  for (let e = 0; e < P.length; e += 4) {
    const fa = P[e], fb = P[e + 1], aa = S.anchorOf[fa], ab = S.anchorOf[fb];
    let draw = false;
    if (showAnchorEdges && aa !== ab && (vis(aa) || vis(ab))) {   // anchor boundary
      c.set(S.anchors[vis(aa) ? aa : ab].color).multiplyScalar(S.view === 'parts' ? 0.75 : 0.45); draw = true;
    } else if (S.view === 'parts' && S.labels && S.labels[fa] !== S.labels[fb]) {   // part boundary
      c.set('#2a2724'); draw = true;
    }
    if (!draw) continue;
    for (const v of [P[e + 2], P[e + 3]]) { pos.push(V[3 * v], V[3 * v + 1], V[3 * v + 2]); cols.push(c.r, c.g, c.b); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
  lineObj = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true }));
  scene.add(lineObj);
}

function renderLegend() {
  const el = document.getElementById('legend');
  if (S.view !== 'parts' || !S.labels) { el.innerHTML = ''; return; }
  const K = Math.max(...S.labels) + 1;
  el.innerHTML = Array.from({ length: K }, (_, k) =>
    `<span><i class="sw" style="background:#${partColor(k).getHexString()}"></i>Part ${k + 1}</span>`).join('');
}

// ---------------------------------------------------------------- segment
async function segment() {
  const K = +document.getElementById('kIn').value;
  const baseline = document.getElementById('baseChk').checked;
  const btn = document.getElementById('segBtn'); btn.disabled = true;
  document.getElementById('busy').hidden = false;
  const t0 = performance.now();
  try {
    const r = await fetch('/api/segment', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mesh: S.mesh, K, baseline, anchors: S.anchors.map(a => ({ name: a.name, color: a.color,
        faces: Array.from(a.faces), core_rings: a.core_rings })) }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    S.lastResult = d; S.labels = Int32Array.from(d.labels);
    setView('parts'); renderMetrics(d); renderAnchorList();
    status(`Segmented into ${K} parts · ${d.metrics.seconds.toFixed(2)} s compute, ${((performance.now() - t0) / 1000).toFixed(1)} s total`);
  } catch (e) { status('Error: ' + e.message); }
  finally { btn.disabled = false; document.getElementById('busy').hidden = true; }
}

function renderMetrics(d) {
  const m = d.metrics, el = document.getElementById('metrics');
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
  return { mesh: S.mesh, n_faces: S.nF, method: S.method, paint_seconds: S.paintSeconds,
    anchors: S.anchors.map((a, i) => ({ id: i, name: a.name, color: a.color, faces: Array.from(a.faces),
      ...(a.core_rings ? { core_rings: a.core_rings } : {}) })) };
}
function exportPly() {
  if (!S.labels && S.view === 'parts') return status('Segment first');
  const col = meshObj.geometry.attributes.color.array, nV = S.V.length / 3;
  let s = `ply\nformat ascii 1.0\nelement vertex ${nV}\nproperty float x\nproperty float y\nproperty float z\n` +
    `element face ${S.nF}\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`;
  const out = [s];
  for (let v = 0; v < nV; v++) out.push(`${S.V[3 * v]} ${S.V[3 * v + 1]} ${S.V[3 * v + 2]}\n`);
  for (let f = 0; f < S.nF; f++) {
    const r = Math.round(col[9 * f] * 255), g = Math.round(col[9 * f + 1] * 255), b = Math.round(col[9 * f + 2] * 255);
    out.push(`3 ${S.F[3 * f]} ${S.F[3 * f + 1]} ${S.F[3 * f + 2]} ${r} ${g} ${b}\n`);
  }
  download(`${stem()}_${S.view}.ply`, out.join(''), 'application/octet-stream');
}

// ---------------------------------------------------------------- ui wiring
function status(t) { document.getElementById('status').textContent = t; }
function setView(v) {
  S.view = v;
  document.querySelectorAll('#viewSeg button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  recolor();
}
document.querySelectorAll('#viewSeg button').forEach(b => b.onclick = () => setView(b.dataset.v));
document.getElementById('outlineChk').onchange = e => { S.outlines = e.target.checked; buildOutlines(); };
document.getElementById('segBtn').onclick = segment;
document.getElementById('meshSel').onchange = e => loadMesh(e.target.value);
document.getElementById('expAnch').onclick = () => download(`${stem()}_anchors.json`, JSON.stringify(anchorsJson()));
document.getElementById('expLab').onclick = () => S.lastResult
  ? download(`${stem()}_labels.json`, JSON.stringify((({ metrics, ...r }) => r)(S.lastResult)))
  : status('Segment first');
document.getElementById('expPly').onclick = exportPly;
document.getElementById('impBtn').onclick = () => document.getElementById('impFile').click();
document.getElementById('impFile').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const d = JSON.parse(await f.text());
  if (d.n_faces && d.n_faces !== S.nF) return status(`Face count mismatch: file ${d.n_faces}, mesh ${S.nF}`);
  setAnchors(d); S.labels = null; setView('anchors'); status(`Imported ${S.anchors.length} anchors`);
  e.target.value = '';
};

const list = await (await fetch('/api/meshes')).json();
const sel = document.getElementById('meshSel');
sel.innerHTML = list.map(n => `<option>${n}</option>`).join('');
if (list.length) loadMesh(list[0]);
window.ARCA = S;   // debugging
