"""Metrics: thin wrappers around evalref (paper Section 7), generalised to any anchor count."""
import numpy as np
from sklearn.metrics import adjusted_rand_score
from . import evalref as ev


def r1(mesh, anchor, L, trim, A=None):
    """Same rule as evalref.r1 (skip anchors with < 20 faces left after trimming),
    but over whatever anchors are present. Returns (cut %, n split, n scored, per-anchor)."""
    A = ev.adjacency(mesh) if A is None else A
    area = mesh.area_faces
    per = {}
    for i in np.unique(anchor[anchor >= 0]):
        m = ev.erode(A, anchor == i, trim)
        if area[m].sum() == 0 or m.sum() < 20:
            continue
        a = np.bincount(L[m], weights=area[m])
        per[int(i)] = 1 - a.max() / a.sum()
    v = np.array(list(per.values()))
    return 100 * v.mean(), int((v > 0.05).sum()), len(v), per


def evaluate(mesh, anchor, L, ref=None):
    A = ev.adjacency(mesh)
    row = {}
    for t in (0, 3, 6):
        c, s, n, _ = r1(mesh, anchor, L, t, A)
        row[f"anchor_area_cut_pct_trim{t}"], row[f"anchors_split_trim{t}"], row[f"anchors_scored_trim{t}"] = c, s, n
    row["smallest_part_pct"] = ev.smallest_part_pct(mesh, L)
    if ref is not None and not np.array_equal(L, ref):
        row["ARI"] = adjusted_rand_score(ref, L)
        row["boundary_F1"] = ev.boundary_f1(mesh, L, ref)
    return row


def coverage(mesh, anchor):
    seen = anchor != -2
    return 100 * seen.mean(), 100 * mesh.area_faces[seen].sum() / mesh.area
