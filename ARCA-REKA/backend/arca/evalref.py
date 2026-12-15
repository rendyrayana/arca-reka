"""ARCA-REKA evaluation code, consolidated from the notebook cells that produced the
Barong pilot numbers (manuscript Table 4). Functions are unchanged in logic; only
reorganised into one module.

Usage:
    python arcareka_eval.py --mesh "Barong Clean.obj" --anchors-dir Anchors/ \
        --manual barong_manual_labels.npy [--anchors-npy barong_anchors_2d_v1.npy]
"""
import argparse, json, time
import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score

# ---------------------------------------------------------------- anchors
ANCHOR_KEY = [  # order = anchor index used in the evaluation
    ('left wing', '#FF0000'), ('right wing', '#00C000'), ('head (face/mask)', '#0000FF'),
    ('hair / mane', '#FFFF00'), ('necklace', '#FF00FF'), ('left hand', '#00FFFF'),
    ('right hand', '#FF8000'), ('left leg', '#8000FF'), ('right leg', '#008080'),
    ('tail', '#804000'), ('genital', '#FF0080'), ('upper base', '#80FF00'), ('lower base', '#0080FF')]
SMALL_ANCHORS = ('genital', 'necklace', 'right hand')  # 1 trim ring in the core; others 3

# view = (horizontal axis, horizontal sign, depth axis, depth sign); vertical = +Y.
VIEWS = {'front': (0, 1, 2, 1), 'back': (0, -1, 2, -1), 'left': (2, -1, 0, -1), 'right': (2, 1, 0, 1)}
PAD, WIDTH_PX = 0.03, 2000


def view_meta(V):
    lo, hi = V.min(0), V.max(0); meta = {}
    for name, (h, hs, d, ds) in VIEWS.items():
        hmin, hmax = (lo[h] * hs, hi[h] * hs) if hs > 0 else (hi[h] * hs, lo[h] * hs)
        ext = [hmin - PAD, hmax + PAD, lo[1] - PAD, hi[1] + PAD]
        hpx = int(WIDTH_PX * (ext[3] - ext[2]) / (ext[1] - ext[0]))
        meta[name] = dict(h_axis=h, h_sign=hs, depth_axis=d, depth_sign=ds, extent=ext, px=[WIDTH_PX, hpx])
    return meta


def face_index_buffer(T, m):
    """Face id (1-based, 0 = background) visible at each pixel. Painter's algorithm in
    matplotlib Agg: faces drawn back-to-front by mean vertex depth along the view axis,
    antialiased=False; figure = px/200 in at 200 dpi, axes fill the figure, limits = extent.
    Row 0 of the returned array is the TOP of the image (= max Y)."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    h, hs, dax, ds = m['h_axis'], m['h_sign'], m['depth_axis'], m['depth_sign']
    w, hp = m['px']; ext = m['extent']; Fn = len(T)
    P = np.stack([T[:, :, h] * hs, T[:, :, 1]], -1)
    o = np.argsort(T[:, :, dax].mean(1) * ds)            # stable? np default quicksort (not stable)
    ids = np.arange(1, Fn + 1)
    rgb = np.stack([(ids >> 16) & 255, (ids >> 8) & 255, ids & 255], 1) / 255
    fig = plt.figure(figsize=(w / 200, hp / 200), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.add_collection(PolyCollection(P[o], facecolors=rgb[o], edgecolors='none', antialiased=False))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(np.int64); plt.close(fig)
    fid = (buf[:, :, 0] << 16) | (buf[:, :, 1] << 8) | buf[:, :, 2]
    fid[fid > Fn] = 0
    return fid


def backproject(mesh, layer_paths):
    """layer_paths: {'front': path, ...} to flat-colour RGBA anchor layers of the view size.
    Returns per-face anchor index (-1 = seen, not an anchor; -2 = never seen) and stats."""
    from PIL import Image
    T = mesh.vertices[mesh.faces]; Fn = len(T); meta = view_meta(mesh.vertices)
    hexs = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in ANCHOR_KEY])
    votes = np.zeros((Fn, len(ANCHOR_KEY) + 1))      # last column = visible, unpainted
    for v, path in layer_paths.items():
        fid = face_index_buffer(T, meta[v])
        lay = np.asarray(Image.open(path).convert('RGBA')).astype(int)
        assert lay.shape[:2] == fid.shape, (v, lay.shape, fid.shape)
        lab_px = np.full(fid.shape, len(ANCHOR_KEY))
        for i, c in enumerate(hexs):   # colour match: alpha > 128 and L1 (sum |dR|+|dG|+|dB|) < 30
            lab_px[(lay[:, :, 3] > 128) & (np.abs(lay[:, :, :3] - c).sum(2) < 30)] = i
        vis = fid > 0
        np.add.at(votes, (fid[vis] - 1, lab_px[vis]), 1)   # one vote per pixel
    seen = votes.sum(1) > 0
    lab = np.where(seen, votes.argmax(1), -2)               # ties -> lowest index (np.argmax)
    lab[lab == len(ANCHOR_KEY)] = -1
    stats = dict(faces_seen_pct=100 * seen.mean(), area_seen_pct=100 * mesh.area_faces[seen].sum() / mesh.area)
    return lab, stats                                       # no cleanup after voting


# ---------------------------------------------------------------- graph + segmentation
def adjacency(mesh):
    adj = mesh.face_adjacency; F = len(mesh.faces)
    return sp.coo_matrix((np.ones(2 * len(adj)), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                         shape=(F, F)).tocsr()


def erode(A, m, k):
    for _ in range(k):
        m = m & ~(A @ (~m).astype(float) > 0)
    return m


def anchor_cores(mesh, anchor, A=None):
    A = adjacency(mesh) if A is None else A
    core = np.full(len(mesh.faces), -1)
    for i, (name, _) in enumerate(ANCHOR_KEY):
        m = erode(A, anchor == i, 1 if name in SMALL_ANCHORS else 3)
        core[m] = i
    return core


def edge_weights(mesh):
    C = mesh.triangles_center; adj = mesh.face_adjacency
    ang = mesh.face_adjacency_angles; conv = mesh.face_adjacency_convex
    dang = np.where(conv, 0.2, 1.0) * (1 - np.cos(ang))
    dgeo = np.linalg.norm(C[adj[:, 0]] - C[adj[:, 1]], axis=1)
    d = 0.5 * dgeo / dgeo.mean() + 0.5 * dang / (dang.mean() + 1e-12)
    return np.exp(-d / d.mean())


def build_graph(mesh, core=None, mustlink=50.0):
    C = mesh.triangles_center; adj = mesh.face_adjacency; F = len(C)
    w = edge_weights(mesh)
    if core is not None:
        same = (core[adj[:, 0]] == core[adj[:, 1]]) & (core[adj[:, 0]] >= 0)
        w = w.copy(); w[same] *= mustlink
    A = sp.coo_matrix((np.r_[w, w], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(F, F)).tocsr()
    cc = connected_components(A)[1]
    _, nn = cKDTree(C).query(C, k=4)
    br = np.array([(i, j) for i in range(F) for j in nn[i, 1:] if cc[i] != cc[j]])
    if len(br):
        A = A + sp.coo_matrix((np.full(len(br), w.mean()), (br[:, 0], br[:, 1])), shape=(F, F)).tocsr()
        A = A.maximum(A.T)
    return A


def spectral(A, K):
    return SpectralClustering(K, affinity='precomputed', assign_labels='cluster_qr', random_state=0).fit_predict(A)


# ---------------------------------------------------------------- metrics
def r1(mesh, anchor, L, trim, A=None):
    A = adjacency(mesh) if A is None else A; area = mesh.area_faces; v = []
    for i in range(len(ANCHOR_KEY)):
        m = erode(A, anchor == i, trim)
        if area[m].sum() == 0 or m.sum() < 20:
            continue                                   # anchor skipped (too small after trimming)
        a = np.bincount(L[m], weights=area[m]); v.append(1 - a.max() / a.sum())
    v = np.array(v)
    return 100 * v.mean(), int((v > 0.05).sum()), len(v)


def boundary_points(mesh, L):
    adj = mesh.face_adjacency
    m = L[adj[:, 0]] != L[adj[:, 1]]
    return mesh.vertices[mesh.face_adjacency_edges[m]].mean(1)


def boundary_f1(mesh, L, ref, tol_frac=0.02):
    tol = tol_frac * np.linalg.norm(mesh.extents)
    b, r = boundary_points(mesh, L), boundary_points(mesh, ref)
    pr = np.mean(cKDTree(r).query(b)[0] < tol); rc = np.mean(cKDTree(b).query(r)[0] < tol)
    return 2 * pr * rc / (pr + rc)


def smallest_part_pct(mesh, L):
    pa = np.bincount(L, weights=mesh.area_faces); pa = pa[pa > 0]
    return 100 * pa.min() / pa.sum()


def evaluate(mesh, anchor, L, ref=None):
    A = adjacency(mesh); row = {}
    for t in (0, 3, 6):
        row[f'anchor_area_cut_pct_trim{t}'], row[f'anchors_split_trim{t}'], row[f'anchors_scored_trim{t}'] = r1(mesh, anchor, L, t, A)
    row['smallest_part_pct'] = smallest_part_pct(mesh, L)
    if ref is not None and not np.array_equal(L, ref):
        row['ARI'] = adjusted_rand_score(ref, L); row['boundary_F1'] = boundary_f1(mesh, L, ref)
    return row


# ---------------------------------------------------------------- main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--anchors-dir', help='folder with Barong_{front,back,left,right}_anchors.png')
    ap.add_argument('--anchors-npy', help='saved per-face anchor labels (skips back-projection)')
    ap.add_argument('--manual', help='per-face manual labels .npy')
    ap.add_argument('--K', type=int, default=13)
    a = ap.parse_args()
    mesh = trimesh.load(a.mesh, force='mesh', process=False)
    if a.anchors_dir:
        t = time.time()
        anchor, st = backproject(mesh, {v: f'{a.anchors_dir}/Barong_{v}_anchors.png' for v in VIEWS})
        print('back-projection %.1fs' % (time.time() - t), st)
        if a.anchors_npy:
            print('identical to saved anchors:', np.array_equal(anchor, np.load(a.anchors_npy)))
    else:
        anchor = np.load(a.anchors_npy)
    ref = np.load(a.manual) if a.manual else None
    out = {}
    t = time.time(); plain = spectral(build_graph(mesh), a.K); out['spectral_plain'] = time.time() - t
    t = time.time(); guided = spectral(build_graph(mesh, anchor_cores(mesh, anchor)), a.K); out['anchor_guided'] = time.time() - t
    res = {'manual': evaluate(mesh, anchor, ref) if ref is not None else None,
           'spectral_plain': evaluate(mesh, anchor, plain, ref),
           'anchor_guided': evaluate(mesh, anchor, guided, ref), 'seconds': out}
    print(json.dumps(res, indent=1, default=float))
