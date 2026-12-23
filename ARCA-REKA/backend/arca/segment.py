"""Anchor-guided spectral segmentation.

All maths comes from `evalref.py`, a byte-identical copy of the paper's
evaluation code (Data/Eval/arcareka_eval.py). This module only generalises
the anchor list (any names/colours) and the core-ring choice:

    rings[a] given  -> use it (Barong: 1 for genital, necklace, right hand)
    else            -> 1 if the anchor has < 500 faces, else 3
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import lobpcg
from scipy.spatial import cKDTree
from . import evalref as ev

ALGORITHM = "anchor-guided spectral v2 (1% minimum part)"
PARAMS = {"eta_convex": 0.2, "eta_concave": 1.0, "mustlink": 50,
          "core_rings": "per-anchor; default 3 (1 if <500 faces)",
          "random_state": 0, "assign_labels": "cluster_qr",
          "min_part_pct": 1.0}
MIN_PART_PCT = 1.0
SMALL_FACES = 500


def ring_count(n_faces, override=None):
    if override is not None:
        return int(override)
    return 1 if n_faces < SMALL_FACES else 3


def anchor_cores(mesh, anchor, rings=None, A=None):
    rings = rings or {}
    A = ev.adjacency(mesh) if A is None else A
    core = np.full(len(mesh.faces), -1)
    used = {}
    for a in np.unique(anchor[anchor >= 0]):
        a = int(a)
        m = anchor == a
        r = ring_count(int(m.sum()), rings.get(a))
        used[a] = r
        core[ev.erode(A, m, r)] = a
    return core, used


def _split_in_two(G, idx):
    """Divide one part along its weakest connection (Fiedler vector of the part's graph)."""
    H = G[idx][:, idx]
    n, c = connected_components(H)
    if n > 1:                                   # already in pieces: largest piece vs the rest
        return (c != np.bincount(c).argmax()).astype(int)
    X = np.random.default_rng(0).standard_normal((len(idx), 3))
    w, V = lobpcg(laplacian(H, normed=True), X, largest=False, tol=1e-5, maxiter=500)
    f = V[:, np.argsort(w)[1]]
    return (f > np.median(f)).astype(int)


def enforce_min_part(mesh, G, labels, K, min_pct=MIN_PART_PCT, max_steps=20000):
    """Part-size rule (paper Section 6.3): every part is one connected piece of at least
    min_pct % of the surface; slivers join the neighbour with the longest shared border
    (or the nearest part, for loose pieces); then the largest part is split in two
    until there are K parts."""
    adj = mesh.face_adjacency; area = mesh.area_faces; C = mesh.triangles_center; n = len(labels)
    tot = area.sum()

    Gc = G.tocoo(); gr, gc = Gc.row, Gc.col   # graph edges incl. bridges to loose scan pieces

    def pieces(L):
        same = L[gr] == L[gc]
        g = sp.coo_matrix((np.ones(same.sum()), (gr[same], gc[same])), shape=(n, n))
        return np.unique(connected_components(g, directed=False)[1], return_inverse=True)[1]

    def absorb(L, s):
        e = (L[gr] == s) ^ (L[gc] == s)
        if e.any():
            nb = np.where(L[gr[e]] == s, L[gc[e]], L[gr[e]])
            L[L == s] = np.bincount(nb).argmax()
        else:
            idx = np.where(L != s)[0]
            _, j = cKDTree(C[idx]).query(C[L == s])
            L[L == s] = np.bincount(L[idx[j]]).argmax()
        return np.unique(L, return_inverse=True)[1]

    L = pieces(np.asarray(labels))
    for _ in range(max_steps):
        pa = np.bincount(L, weights=area); k = len(pa)
        if pa.min() < min_pct / 100 * tot or k > K:
            L = absorb(L, int(pa.argmin())); continue
        if k < K:
            p = int(pa.argmax()); idx = np.where(L == p)[0]
            s = _split_in_two(G, idx); L = L.copy(); L[idx[s == 1]] = k
            L = pieces(L); continue
        break
    return L


def _main_body(mesh, min_pct=MIN_PART_PCT):
    """Faces of the scan without loose pieces smaller than min_pct % of the surface
    (scan noise); those pieces join their nearest part after segmentation."""
    A = ev.adjacency(mesh)
    _, cc = connected_components(A)
    area = np.bincount(cc, weights=mesh.area_faces)
    keep = np.where(area[cc] >= min_pct / 100 * mesh.area_faces.sum())[0]
    if len(keep) == len(mesh.faces):
        return mesh, keep
    return mesh.submesh([keep], append=True, repair=False), keep


def _lift(mesh, keep, sub_labels):
    F = len(mesh.faces)
    if len(keep) == F:
        return sub_labels
    L = np.full(F, -1); L[keep] = sub_labels
    out = np.setdiff1d(np.arange(F), keep)
    _, j = cKDTree(mesh.triangles_center[keep]).query(mesh.triangles_center[out])
    L[out] = sub_labels[j]
    return L


def anchor_guided_segment(mesh, anchor, K, rings=None, min_pct=MIN_PART_PCT):
    sub, keep = _main_body(mesh, min_pct)
    core, used = anchor_cores(sub, np.asarray(anchor)[keep], rings)
    G = ev.build_graph(sub, core)
    labels = enforce_min_part(sub, G, ev.spectral(G, K), K, min_pct)
    full_core = np.full(len(mesh.faces), -1); full_core[keep] = core
    return _lift(mesh, keep, labels), full_core, used


def plain_spectral(mesh, K, min_pct=MIN_PART_PCT):
    sub, keep = _main_body(mesh, min_pct)
    G = ev.build_graph(sub)
    return _lift(mesh, keep, enforce_min_part(sub, G, ev.spectral(G, K), K, min_pct))
