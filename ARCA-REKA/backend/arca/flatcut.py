"""Flat cuts: split the solid scan with planes, one cut at a time (a binary space partition).

Each cut is a plane chosen from the segmentation: it is fitted to the boundary between two segmented
parts, then tilted and shifted to keep anchors whole and to match the segmentation. Every cut face is
flat, so the two sides always come apart along the plane normal and glue flush.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree
import manifold3d as mf

from .printing import PrintSettings, Part, cap_part, _to_manifold, _from_manifold, mf

W_ANCHOR = 6.0        # anchor area cut weighs this much more than segmentation mismatch
W_ISLAND = 0.04       # cost of each extra piece a cut makes on one side
MAX_ANCHOR_CUT = 0.05  # a cut may not cut more than this share of the piece's anchor area
MAX_MISMATCH = 0.12
ANCHOR_TOL = 0.03    # a plane may graze at most 1% of any one anchor (its border strip)
MIN_SLAB_MM = 2.0   # flat cuts may not move slabs thinner than this between parts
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
            worst = (np.minimum(gp, gt - gp) / np.maximum(gt, 1e-12)).max(0)
            ok &= worst <= ANCHOR_TOL                    # a plane may not cut into any anchor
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
    if anc is not None and (anc >= 0).mean() > 0.9:  # anchors cover the model: they are the parts
        from .anchorfill import clean_anchors
        anc, _ = clean_anchors(mesh, anc)
        lab = anc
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

    # pieces no plane could split cleanly: split them along the anchor borders instead
    if anc is not None:
        from .printing import build_parts
        exact, _ = build_parts(mesh, lab, st, lab)
        lo0 = V.min(0)
        E = {}
        for ep in exact:
            M = _to_manifold(ep.mesh)
            if M is not None:
                E[ep.index] = M.scale([1 / scale] * 3).translate(lo0.tolist())
        out = []
        for p in pieces:
            L = _major_labels(p["f"], lab, A, total_area)
            if len(L) < 2:
                out.append(p); continue
            subs = []
            for k in np.unique(lab[p["f"]]):
                if k in E:
                    for c in (p["M"] ^ E[k]).decompose():
                        if c.volume() > 1e-9 * vol0:
                            subs.append({"M": c, "curved": True})
            if sum(1 for q in subs if q["M"].volume() > TINY * vol0) < 2:
                out.append(p); continue
            out += subs
        pieces = _merge_tiny(out, vol0)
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
                   "parts": info, "joints": [], "cuts": cuts, "fit": fit}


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


def flat_from_anchors(mesh: trimesh.Trimesh, anchor: np.ndarray, st: PrintSettings, tol=0.01, log=None):
    """Parts = anchor regions. Start from cuts that follow the anchor borders exactly, then make each
    joint between two neighbours flat wherever one plane separates them without cutting either anchor
    by more than `tol` of its area. Joints no plane can make stay curved."""
    from .anchorfill import clean_anchors
    from .printing import build_parts
    V = np.asarray(mesh.vertices, float); F = np.asarray(mesh.faces, np.int64)
    lab, _ = clean_anchors(mesh, np.asarray(anchor))
    scale = st.height_mm / float(np.ptp(V[:, st.up_axis]))
    lo0 = V.min(0)
    exact, _ = build_parts(mesh, lab, st, lab)
    E = {}
    for ep in exact:
        M = _to_manifold(ep.mesh)
        if M is not None:
            E[ep.index] = M.scale([1 / scale] * 3).translate(lo0.tolist())
    C = V[F].mean(1); A = mesh.area_faces
    diag = float(np.linalg.norm(np.ptp(V, 0)))
    fa = mesh.face_adjacency; ea = mesh.face_adjacency_edges
    la, lb = lab[fa[:, 0]], lab[fa[:, 1]]
    bnd = la != lb
    mid = V[ea[bnd]].mean(1)
    pk = np.minimum(la[bnd], lb[bnd]) * 1000 + np.maximum(la[bnd], lb[bnd])
    keys, cnt = np.unique(pk, return_counts=True)
    joints = []
    for k in keys[np.argsort(-cnt)]:
        a, b = divmod(int(k), 1000)
        pts = mid[pk == k]
        if len(pts) < 8 or a not in E or b not in E:
            continue
        fa_ = np.flatnonzero(lab == a); fb_ = np.flatnonzero(lab == b)
        ff = np.r_[fa_, fb_]; isa = np.r_[np.ones(len(fa_), bool), np.zeros(len(fb_), bool)]
        cand = _candidates(C, ff, lab, [pts], diag)
        N = np.array([n for n, _ in cand]); D = np.array([d for _, d in cand])
        side = (C[ff] @ N.T - D) > 0
        w = A[ff][:, None]
        Aa, Ab = A[fa_].sum(), A[fb_].sum()
        a_hi = (w * side)[isa].sum(0) / Aa            # share of a above the plane
        b_hi = (w * side)[~isa].sum(0) / Ab
        # a above & b below, or the other way round
        c1 = np.maximum(1 - a_hi, b_hi); c2 = np.maximum(a_hi, 1 - b_hi)
        cost = np.minimum(c1, c2)
        j = int(np.argmin(cost))
        info = {"pair": [a + 1, b + 1], "flat": False, "anchor_cut_pct": round(100 * float(cost[j]), 2)}
        # the plane only acts near this joint: a box around the joint's border loop, plus a margin
        pad = 0.15 * float(np.ptp(pts, 0).max()) + 3.0 / scale
        R = mf.Manifold.cube((np.ptp(pts, 0) + 2 * pad).tolist()).translate((pts.min(0) - pad).tolist())
        Ua, Ub = E[a] ^ R, E[b] ^ R
        U = Ua + Ub; uv = max(U.volume(), 1e-15)
        thin = MIN_SLAB_MM / scale
        for j in np.argsort(cost)[:12]:                    # best planes first; skip any that leave fins
            if cost[j] > tol:
                break
            n, d = cand[j]
            if c2[j] < c1[j]:
                n, d = -n, -d                              # make "above" the side of a
            hi, lo_ = U.split_by_plane(n.tolist(), d)
            pa = [c for c in hi.decompose() if c.volume() > 1e-9 * uv]
            pb = [c for c in lo_.decompose() if c.volume() > 1e-9 * uv]
            if not pa or not pb:
                continue
            ia = int(np.argmax([c.volume() for c in pa])); ib = int(np.argmax([c.volume() for c in pb]))
            # stray bits: only crumbs may change sides, never real chunks
            if any(c.volume() > 0.002 * uv for i, c in enumerate(pa) if i != ia) or \
               any(c.volume() > 0.002 * uv for i, c in enumerate(pb) if i != ib):
                continue
            ra, rb = pa[ia], pb[ib]
            for i, c in enumerate(pa):
                if i != ia:
                    rb = rb + c
            for i, c in enumerate(pb):
                if i != ib:
                    ra = ra + c
            # material that changes hands must be a real block, not a thin fin or wedge
            moved = [c for D in (ra - Ua, rb - Ub) for c in D.decompose() if c.volume() > 1e-6 * uv]
            if any(2 * c.volume() / max(c.surface_area(), 1e-15) < thin / 2 for c in moved):
                continue
            ma, mb = (E[a] - R) + ra, (E[b] - R) + rb
            if sum(1 for c in ma.decompose() if c.volume() > 0.002 * uv) != 1 or \
               sum(1 for c in mb.decompose() if c.volume() > 0.002 * uv) != 1:
                continue
            E[a], E[b] = ma, mb
            info.update(flat=True, anchor_cut_pct=round(100 * float(cost[j]), 2))
            break
        joints.append(info)
        if log:
            log(f"joint {a + 1}/{b + 1}: {'flat' if info['flat'] else 'curved'} (best plane cuts {info['anchor_cut_pct']}%)")
    # loose crumbs (a part's smaller islands) join the neighbouring part they sit closest to
    for k in list(E):
        comps = sorted(E[k].decompose(), key=lambda c: -c.volume())
        if len(comps) < 2:
            continue
        E[k] = comps[0]
        for c in comps[1:]:
            cv = np.asarray(c.to_mesh().vert_properties)[:, :3]
            best, bd = None, np.inf
            for o in E:
                if o == k:
                    continue
                ov = np.asarray(E[o].to_mesh().vert_properties)[:, :3]
                dd = cKDTree(ov).query(cv)[0].min()
                if dd < bd:
                    best, bd = o, dd
            if best is not None:
                E[best] = E[best] + c
    parts = []
    for k in sorted(E):
        m = _from_manifold(E[k]); m.apply_translation(-lo0); m.apply_scale(scale)
        parts.append(Part(int(k), m))
    info = [{"part": p.index + 1, "faces": int(len(p.mesh.faces)), "watertight": bool(p.mesh.is_watertight),
             "pieces": sum(1 for c in E[p.index].decompose() if c.volume() > 1e-9),
             "volume_cm3": round(float(abs(p.mesh.volume)) / 1000, 2),
             "size_mm": [round(float(x), 1) for x in p.mesh.extents]} for p in parts]
    nflat = sum(j["flat"] for j in joints)
    return parts, {"mode": "flat", "scale_mm_per_unit": scale, "height_mm": st.height_mm, "parts": info,
                   "joints": [], "contacts": joints, "flat_joints": nflat, "curved_joints": len(joints) - nflat}
