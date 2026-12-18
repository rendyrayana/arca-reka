"""Peg-and-socket joints on the faces where two finished parts touch (any cut mode).

For each pair of touching parts: find the shared face, take its mean normal as the peg axis, and put
the peg where the face is widest (farthest from its edge). The peg grows from the larger part into the
smaller one; the smaller part gets a socket with a clearance. A peg is placed only where the socket
keeps a solid wall all round inside its part. Large shared faces get a second peg so parts can't twist.
Works in millimetres on the finished parts.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .printing import Part, _to_manifold, _from_manifold, _cylinder, mf

CONTACT_MM = 0.25      # surfaces closer than this count as touching
MIN_CONTACT_MM2 = 40.0


def _contact(ma: trimesh.Trimesh, mb: trimesh.Trimesh, rng):
    """Triangles of a lying on b's surface, facing b."""
    lo = np.maximum(ma.bounds[0], mb.bounds[0]) - 1; hi = np.minimum(ma.bounds[1], mb.bounds[1]) + 1
    if np.any(lo > hi):
        return None
    Ca = ma.triangles_center
    near = np.all((Ca > lo) & (Ca < hi), axis=1)
    if near.sum() < 3:
        return None
    n = int(min(max(mb.area / 0.15, 2000), 400000))
    pts, fid = trimesh.sample.sample_surface(mb, n, seed=int(rng.integers(1 << 30)))
    d, j = cKDTree(pts).query(Ca[near])
    Nb = mb.face_normals[fid[j]]
    Na = ma.face_normals[near]
    ok = (d < CONTACT_MM) & (np.einsum("ij,ij->i", Na, Nb) < -0.7)
    idx = np.flatnonzero(near)[ok]
    return idx if len(idx) else None


def _sites(ma, tri):
    """Contact triangle centres with their distance to the contact patch's edge."""
    F = ma.faces[tri]
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    edge = u[c == 1]
    C = ma.triangles_center[tri]
    if not len(edge):
        return C, np.full(len(C), 1e9)
    em = ma.vertices[edge].mean(1)
    return C, cKDTree(em).query(C)[0]


SIZES = {"small": (2.5, 1.2), "medium": (4.0, 1.5), "large": (6.0, 2.0)}       # max, min radius (mm)
SHAPES = {"round": 48, "hex": 6, "square": 4}                                   # sides; flat sides stop a part turning


def add_pegs(parts: list[Part], clearance_mm=0.2, wall_mm=1.2, count="auto", size="medium", shape="round"):
    max_r, min_r = SIZES[size]
    seg = SHAPES[shape]
    k = 1.0 / np.cos(np.pi / seg)          # circumradius so a flat-sided peg is as thick as the round one
    n_max = 3 if count == "auto" else int(count)
    rng = np.random.default_rng(0)
    M = {p.index: _to_manifold(p.mesh) for p in parts}
    mesh = {p.index: p.mesh for p in parts}
    keys = sorted(M)
    report = []
    for ia, a in enumerate(keys):
        for b in keys[ia + 1:]:
            if M[a] is None or M[b] is None:
                continue
            tri = _contact(mesh[a], mesh[b], rng)
            if tri is None:
                continue
            area = float(mesh[a].area_faces[tri].sum())
            if area < MIN_CONTACT_MM2:
                continue
            nrm = (mesh[a].face_normals[tri] * mesh[a].area_faces[tri, None]).sum(0)
            nrm /= np.linalg.norm(nrm) + 1e-12                     # out of a, into b
            peg_on, sock_in = (a, b) if M[a].volume() >= M[b].volume() else (b, a)
            axis = nrm if peg_on == a else -nrm                     # from the peg part into the socket part
            C, bd = _sites(mesh[a], tri)
            order = np.argsort(-bd)
            placed = []
            for want in range(1, n_max + 1):
                if count == "auto" and want > (2 if area >= 400 else 1):
                    break
                done = False
                for i in order[:60]:
                    p = C[i]
                    if any(np.linalg.norm(p - q) < (4 * max_r + 6 if count == "auto" else 2 * (q_r + wall_mm + clearance_mm) + 2 * max_r) for q, q_r in placed):
                        continue
                    for r in np.arange(min(max_r, bd[i] - wall_mm - clearance_mm), min_r - 1e-6, -0.5):
                        L = float(min(2.2 * max_r, max(3.0, 2 * r)))
                        shell = _cylinder(p, axis, r + clearance_mm + wall_mm, 0.0, L + clearance_mm + wall_mm)
                        base = _cylinder(p, -axis, r + wall_mm, 0.0, 2.0 + wall_mm)
                        if (shell ^ M[sock_in]).volume() < 0.96 * shell.volume():
                            continue
                        if (base ^ M[peg_on]).volume() < 0.96 * base.volume():
                            continue
                        peg = _cylinder(p, axis, k * r, -2.0, L, seg)
                        sock = _cylinder(p, axis, k * (r + clearance_mm), -0.01, L + clearance_mm, seg)
                        M[sock_in] = M[sock_in] - sock
                        M[peg_on] = M[peg_on] + (peg - M[sock_in])
                        placed.append((p, r))
                        report.append({"pair": [a + 1, b + 1], "ok": True, "peg_on": peg_on + 1, "socket_in": sock_in + 1,
                                       "diameter_mm": round(2 * float(r), 1), "depth_mm": round(L, 1), "shape": shape})
                        done = True
                        break
                    if done:
                        break
                if not done:
                    break
            if not placed:
                report.append({"pair": [a + 1, b + 1], "ok": False,
                               "why": "contact too small or too thin for a peg" if area < 200 else "no room for a socket wall"})
    out = []
    for p in parts:
        out.append(Part(p.index, _from_manifold(M[p.index]) if M[p.index] is not None else p.mesh))
    return out, report
