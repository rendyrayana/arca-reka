"""Flat cuts: split the solid scan with planes, one cut at a time (a binary space partition).

Each cut is a plane chosen from the segmentation: it is fitted to the boundary between two segmented
parts, then tilted and shifted to keep anchors whole and to match the segmentation. Every cut face is
flat, so the two sides always come apart along the plane normal and glue flush.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .printing import PrintSettings, Part, cap_part, _to_manifold, _from_manifold, mf

W_ANCHOR = 6.0        # anchor area cut weighs this much more than segmentation mismatch
W_ISLAND = 0.04       # cost of each extra piece a cut makes on one side
MAX_ANCHOR_CUT = 0.05  # a cut may not cut more than this share of the piece's anchor area
MAX_MISMATCH = 0.12
TINY = 0.004          # bits smaller than this share of the model are given to a neighbour


def _cone(n, deg, k):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u); v = np.cross(n, u)
    t = np.radians(deg)
    return [np.cos(t) * n + np.sin(t) * (np.cos(p) * u + np.sin(p) * v)
            for p in np.linspace(0, 2 * np.pi, k, endpoint=False)]


def _candidates(C, f, lab, pair_pts, diag):
    """Planes fitted to each label-pair boundary, plus tilts and shifts."""
    out = []
    for pts in pair_pts:
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        n0 = vt[2]
        dirs = [n0] + _cone(n0, 10, 6) + _cone(n0, 22, 8) + _cone(n0, 40, 8)
        for n in dirs:
            for t in (-0.03, -0.012, 0, 0.012, 0.03):
                out.append((n, float(n @ c) + t * diag))
    return out


def _score(C, A, lab, anc, f, labs, cand, major):
    """Cheap score from the surface only: segmentation mismatch + anchor cut (both as area shares)."""
    N = np.array([n for n, _ in cand]); D = np.array([d for _, d in cand])
    side = (C[f] @ N.T - D) > 0                          # faces x candidates
    a = A[f]
    li = np.searchsorted(labs, lab[f])
    H = np.zeros((len(f), len(labs))); H[np.arange(len(f)), li] = a
    pos = H.T @ side; tot = H.sum(0)[:, None]; neg = tot - pos
    mis = np.minimum(pos, neg).sum(0) / a.sum()
    lab_pos = pos > neg
    mj = np.isin(labs, major)
    ok = lab_pos[mj].any(0) & (~lab_pos[mj]).any(0)    # each side must keep a whole segmented part
    cut = np.zeros(len(cand))
    if anc is not None:
        g = anc[f]; m = g >= 0
        if m.any():
            ua = np.unique(g[m]); gi = np.searchsorted(ua, g[m])
            G = np.zeros((m.sum(), len(ua))); G[np.arange(m.sum()), gi] = a[m]
            gp = G.T @ side[m]; gt = G.sum(0)[:, None]
            cut = np.minimum(gp, gt - gp).sum(0) / max(gt.sum(), 1e-12)
    s = mis + W_ANCHOR * cut
    s[~ok] = np.inf
    return s, mis, cut


def _major_labels(f, lab, A, total_area):
    """Segmented parts that mostly live in this piece."""
    out = []
    for l in np.unique(lab[f]):
        if A[f][lab[f] == l].sum() >= 0.5 * total_area[l]:
            out.append(l)
    return out


def flat_parts(mesh: trimesh.Trimesh, labels: np.ndarray, st: PrintSettings, anchor=None, log=None):
    V = np.asarray(mesh.vertices, float); F = np.asarray(mesh.faces, np.int64)
    lab = np.asarray(labels); anc = None if anchor is None else np.asarray(anchor)
    scale = st.height_mm / float(np.ptp(V[:, st.up_axis]))
    W = _to_manifold(cap_part(V, F))
    if W is None:
        raise RuntimeError("the scan could not be closed into a solid")
    C = V[F].mean(1); A = mesh.area_faces
    diag = float(np.linalg.norm(np.ptp(V, 0)))
    total_area = {l: A[lab == l].sum() for l in np.unique(lab)}
    K = len(total_area)
    vol0 = W.volume()
    # boundary edges between segmented parts (midpoints), per label pair
    fa = mesh.face_adjacency; ea = mesh.face_adjacency_edges
    la, lb = lab[fa[:, 0]], lab[fa[:, 1]]
    bnd = la != lb
    mid = V[ea[bnd]].mean(1); bfa = fa[bnd]
    pk = np.minimum(la[bnd], lb[bnd]) * 1000 + np.maximum(la[bnd], lb[bnd])

    pieces = [{"M": W, "f": np.arange(len(F))}]
    cuts = []
    for it in range(3 * K):
        if len(pieces) >= K + 4:
            break
        # the piece holding the most segmented parts gets the next cut
        best_i, best_L = None, []
        for i, p in enumerate(pieces):
            if p.get("done"):
                continue
            L = _major_labels(p["f"], lab, A, total_area)
            if len(L) > len(best_L):
                best_i, best_L = i, L
        if best_i is None or len(best_L) < 2:
            break
        P = pieces[best_i]; f = P["f"]
        inP = np.zeros(len(F), bool); inP[f] = True
        labs = np.unique(lab[f])
        sel = inP[bfa[:, 0]] & inP[bfa[:, 1]]
        pair_pts = []
        for k in np.unique(pk[sel]):
            a, b = divmod(int(k), 1000)
            if a in best_L and b in best_L:
                pts = mid[sel & (pk == k)]
                if len(pts) >= 8:
                    pair_pts.append(pts)
        if not pair_pts:
            P["done"] = True; continue
        cand = _candidates(C, f, lab, pair_pts, diag)
        s, mis, cut = _score(C, A, lab, anc, f, labs, cand, best_L)
        order = np.argsort(s)[:8]
        best = None
        for j in order:                                   # real cut for the best few: count islands
            if not np.isfinite(s[j]):
                break
            n, d = cand[j]
            hi, lo_ = P["M"].split_by_plane(n.tolist(), d)
            comps = [c for M in (hi, lo_) for c in M.decompose() if c.volume() > TINY * vol0]
            nhi = sum(1 for c in hi.decompose() if c.volume() > TINY * vol0)
            nlo = sum(1 for c in lo_.decompose() if c.volume() > TINY * vol0)
            if nhi == 0 or nlo == 0:
                continue
            total = s[j] + W_ISLAND * (nhi + nlo - 2)
            if best is None or total < best[0]:
                best = (total, j, hi, lo_)
        if best is None or cut[best[1]] > MAX_ANCHOR_CUT or mis[best[1]] > MAX_MISMATCH:
            P["done"] = True; continue          # no clean cut left here: keep this piece whole
        _, j, hi, lo_ = best
        n, d = cand[j]
        cuts.append({"normal": [round(float(x), 3) for x in n], "mismatch_pct": round(100 * float(mis[j]), 2),
                     "anchor_cut_pct": round(100 * float(cut[j]), 2)})
        if log:
            log(f"cut {len(cuts)}: mismatch {100 * mis[j]:.1f}%  anchor cut {100 * cut[j]:.2f}%")
        new = []
        for M in (hi, lo_):
            for c in M.decompose():
                if c.volume() > 1e-12 * vol0:
                    new.append({"M": c})
        pieces = pieces[:best_i] + pieces[best_i + 1:] + new
        _assign_faces(pieces, C, F, V)
        pieces = _merge_tiny(pieces, vol0)
        _assign_faces(pieces, C, F, V)

    # part ids: the segmented part each piece mostly holds (unique), else a spare id
    used, parts = set(), []
    piece_of = np.full(len(F), -1)
    for i, p in enumerate(pieces):
        piece_of[p["f"]] = i
    for i, p in enumerate(pieces):
        f = p["f"]
        if len(f):
            ls, ar = np.unique(lab[f], return_inverse=True)
            dom = int(ls[np.bincount(ar, weights=A[f]).argmax()])
        else:
            dom = -1
        idx = dom if dom >= 0 and dom not in used else max(list(used) + list(total_area) + [0]) + 1
        used.add(idx)
        p["index"] = idx
        parts.append(Part(idx, _from_manifold(p["M"])))
    lo = V.min(0)
    for p in parts:
        p.mesh.apply_translation(-lo); p.mesh.apply_scale(scale)
    info = []
    for p, pc in zip(parts, pieces):
        m = p.mesh
        info.append({"part": p.index + 1, "faces": int(len(m.faces)), "watertight": bool(m.is_watertight),
                     "pieces": 1, "volume_cm3": round(float(abs(m.volume)) / 1000, 2),
                     "size_mm": [round(float(x), 1) for x in m.extents]})
    fit = _fit_report(lab, piece_of, anc, A)
    return parts, {"mode": "flat", "scale_mm_per_unit": scale, "height_mm": st.height_mm,
                   "parts": info, "joints": [], "cuts": cuts, "fit": fit, "_piece_of": piece_of}


def _assign_faces(pieces, C, F, V):
    """Each scan face goes to the piece whose surface is nearest its centre."""
    pts, own = [], []
    for i, p in enumerate(pieces):
        mm = p["M"].to_mesh(); P = np.asarray(mm.vert_properties)[:, :3]
        T = np.asarray(mm.tri_verts)
        S = np.vstack([P, P[T].mean(1)])               # vertices and triangle centres
        pts.append(S); own.append(np.full(len(S), i))
    tree = cKDTree(np.vstack(pts)); own = np.concatenate(own)
    _, k = tree.query(C)
    who = own[k]
    for i, p in enumerate(pieces):
        p["f"] = np.flatnonzero(who == i)


def _merge_tiny(pieces, vol0):
    """Bits a cut leaves stranded join the piece they touch most closely."""
    big = [p for p in pieces if p["M"].volume() > TINY * vol0]
    small = [p for p in pieces if p["M"].volume() <= TINY * vol0]
    for s in small:
        sv = np.asarray(s["M"].to_mesh().vert_properties)[:, :3]
        best, bd = None, np.inf
        for b in big:
            bv = np.asarray(b["M"].to_mesh().vert_properties)[:, :3]
            d = cKDTree(bv).query(sv)[0].min()
            if d < bd:
                best, bd = b, d
        if best is not None:
            best["M"] = best["M"] + s["M"]
    return big


def _fit_report(lab, piece_of, anc, A):
    from sklearn.metrics import adjusted_rand_score
    out = {"ari_vs_segmentation": round(float(adjusted_rand_score(lab, piece_of)), 4)}
    if anc is not None:
        cut_area, tot, split = 0.0, 0.0, 0
        for g in np.unique(anc[anc >= 0]):
            m = anc == g
            ps, ar = np.unique(piece_of[m], return_inverse=True)
            w = np.bincount(ar, weights=A[m])
            cut_area += w.sum() - w.max(); tot += w.sum()
            split += int(w.sum() - w.max() > 0.02 * w.sum())
        out.update(anchor_area_cut_pct=float(round(100 * cut_area / max(tot, 1e-12), 2)), anchors_split=split)
    return out
