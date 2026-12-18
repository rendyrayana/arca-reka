"""Clean painted anchors and grow them so every face belongs to an anchor.

1. Specks: small islands of an anchor (paint slips) are cleared.
2. Fill: unpainted faces join the nearest anchor, measured along the surface; crossing a concave crease
   costs extra, so fronts meet in the creases, where a cut is natural.
3. Smooth: a few majority passes tidy the new borders (painted faces never change).
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

CREASE = 6.0       # a fully concave edge costs this many times its length


def _face_graph(mesh: trimesh.Trimesh):
    fa = mesh.face_adjacency
    C = mesh.triangles_center
    d = np.linalg.norm(C[fa[:, 0]] - C[fa[:, 1]], axis=1)
    ang = mesh.face_adjacency_angles
    concave = ~mesh.face_adjacency_convex
    w = d * (1 + CREASE * concave * (ang / np.pi))
    return fa, w


def clean_anchors(mesh: trimesh.Trimesh, anchor: np.ndarray, fill: bool = True,
                  speck_share: float = 0.05, smooth_passes: int = 2):
    a = np.asarray(anchor).copy()
    a[a < 0] = -1
    n = len(a)
    fa, w = _face_graph(mesh)
    A = mesh.area_faces
    removed = 0
    # 1. specks: keep the islands of each anchor that hold at least speck_share of its area
    for g in np.unique(a[a >= 0]):
        idx = np.flatnonzero(a == g)
        pos = np.full(n, -1); pos[idx] = np.arange(len(idx))
        m = (a[fa[:, 0]] == g) & (a[fa[:, 1]] == g)
        e = fa[m]
        G = coo_matrix((np.ones(len(e)), (pos[e[:, 0]], pos[e[:, 1]])), shape=(len(idx), len(idx)))
        k, comp = connected_components(G, directed=False)
        if k > 1:
            area = np.bincount(comp, weights=A[idx])
            drop = area < speck_share * area.max()
            gone = idx[drop[comp]]
            a[gone] = -1
            removed += len(gone)
    painted = a >= 0
    filled = 0
    if fill and painted.any() and (~painted).any():
        G = coo_matrix((np.r_[w, w], (np.r_[fa[:, 0], fa[:, 1]], np.r_[fa[:, 1], fa[:, 0]])), shape=(n, n)).tocsr()
        src = np.flatnonzero(painted)
        dist, _, sources = dijkstra(G, directed=False, indices=src, min_only=True, return_predecessors=True)
        ok = (sources >= 0) & ~painted
        a[ok] = a[sources[ok]]
        # pieces of the scan no anchor can reach along the surface: nearest anchor in space
        rest = np.flatnonzero(a < 0)
        if len(rest):
            C = mesh.triangles_center
            lab = np.flatnonzero(a >= 0)
            _, j = cKDTree(C[lab]).query(C[rest])
            a[rest] = a[lab[j]]
        filled = int((~painted).sum())
        # 3. majority smoothing on grown faces only
        for _ in range(smooth_passes):
            K = int(a.max()) + 1
            votes = np.zeros((n, K))
            np.add.at(votes, (fa[:, 0], a[fa[:, 1]]), 1)
            np.add.at(votes, (fa[:, 1], a[fa[:, 0]]), 1)
            best = votes.argmax(1)
            change = ~painted & (votes.max(1) >= 2) & (best != a)
            a[change] = best[change]
    return a, {"specks_cleared": int(removed), "faces_filled": filled,
               "coverage_pct": round(100.0 * float((a >= 0).mean()), 2)}
