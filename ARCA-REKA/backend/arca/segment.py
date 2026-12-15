"""Anchor-guided spectral segmentation.

All maths comes from `evalref.py`, a byte-identical copy of the paper's
evaluation code (Data/Eval/arcareka_eval.py). This module only generalises
the anchor list (any names/colours) and the core-ring choice:

    rings[a] given  -> use it (Barong: 1 for genital, necklace, right hand)
    else            -> 1 if the anchor has < 500 faces, else 3
"""
import numpy as np
from . import evalref as ev

ALGORITHM = "anchor-guided spectral v1"
PARAMS = {"eta_convex": 0.2, "eta_concave": 1.0, "mustlink": 50,
          "core_rings": "per-anchor; default 3 (1 if <500 faces)",
          "random_state": 0, "assign_labels": "cluster_qr"}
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


def anchor_guided_segment(mesh, anchor, K, rings=None):
    core, used = anchor_cores(mesh, anchor, rings)
    labels = ev.spectral(ev.build_graph(mesh, core), K)
    return labels, core, used


def plain_spectral(mesh, K):
    return ev.spectral(ev.build_graph(mesh), K)
