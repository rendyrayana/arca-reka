"""Anchor definitions, colour key and anchors.json I/O."""
import json
import numpy as np

# Barong colour key (spec Section 5). Order = anchor id.
BARONG_KEY = [
    ("left wing", "#FF0000"),
    ("right wing", "#00C000"),
    ("head (face/mask)", "#0000FF"),
    ("hair / mane", "#FFFF00"),
    ("necklace", "#FF00FF"),
    ("left hand", "#00FFFF"),
    ("right hand", "#FF8000"),
    ("left leg", "#8000FF"),
    ("right leg", "#008080"),
    ("tail", "#804000"),
    ("genital", "#FF0080"),
    ("upper base", "#80FF00"),
    ("lower base", "#0080FF"),
]

# Ring overrides used in the Barong evaluation (spec Section 4 note):
# 1 ring for genital, necklace, right hand; general rule otherwise.
BARONG_RING_OVERRIDES = {"genital": 1, "necklace": 1, "right hand": 1}


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def default_rings(n_faces):
    """General rule for new artifacts: 1 ring if < 500 faces, else 3."""
    return 1 if n_faces < 500 else 3


def to_json(mesh_name, n_faces, anchor, defs, method, paint_seconds=None,
            rings=None, unseen=None):
    out = {"mesh": mesh_name, "n_faces": int(n_faces), "anchors": [],
           "method": method, "paint_seconds": paint_seconds}
    for i, (name, color) in enumerate(defs):
        a = {"id": i, "name": name, "color": color,
             "faces": np.flatnonzero(anchor == i).tolist()}
        if rings and name in rings:
            a["core_rings"] = int(rings[name])
        out["anchors"].append(a)
    if unseen is None:
        unseen = anchor == -2
    out["unseen_faces"] = np.flatnonzero(unseen).tolist()
    return out


def from_json(d):
    """Returns (anchor array, defs, ring overrides by id)."""
    anchor = np.full(d["n_faces"], -1, dtype=int)
    defs, rings = [], {}
    for i, a in enumerate(d["anchors"]):
        anchor[np.asarray(a["faces"], dtype=int)] = i
        defs.append((a["name"], a["color"]))
        if "core_rings" in a:
            rings[i] = int(a["core_rings"])
    return anchor, defs, rings


def save(path, d):
    with open(path, "w") as f:
        json.dump(d, f)
