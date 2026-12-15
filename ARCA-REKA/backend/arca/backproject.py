"""Four-view back-projection. Uses evalref's renderer and voting rules exactly
(matplotlib Agg painter's order, L1 colour < 30, alpha > 128, argmax ties),
generalised to any anchor key. Returns -1 = seen/unpainted, -2 = never seen."""
import numpy as np
from PIL import Image
from . import evalref as ev

VIEW_NAMES = list(ev.VIEWS)


def _face_index_buffer(T, m):
    """evalref.face_index_buffer with one change: figsize gets +1e-9 in so matplotlib
    versions that truncate (w/200*200 -> 1980.9999) still give the intended pixel size.
    The data-to-pixel mapping differs from the original by < 1e-6 px."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    h, hs, dax, ds = m["h_axis"], m["h_sign"], m["depth_axis"], m["depth_sign"]
    w, hp = m["px"]; ext = m["extent"]; Fn = len(T)
    P = np.stack([T[:, :, h] * hs, T[:, :, 1]], -1)
    o = np.argsort(T[:, :, dax].mean(1) * ds)
    ids = np.arange(1, Fn + 1)
    rgb = np.stack([(ids >> 16) & 255, (ids >> 8) & 255, ids & 255], 1) / 255
    fig = plt.figure(figsize=(w / 200 + 1e-9, hp / 200 + 1e-9), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.add_collection(PolyCollection(P[o], facecolors=rgb[o], edgecolors="none", antialiased=False))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(np.int64); plt.close(fig)
    fid = (buf[:, :, 0] << 16) | (buf[:, :, 1] << 8) | buf[:, :, 2]
    fid[fid > Fn] = 0
    assert fid.shape == (hp, w), (fid.shape, (hp, w))
    return fid


def view_meta(mesh):
    return ev.view_meta(mesh.vertices)


def face_index_buffer(mesh, view):
    """0-based face id per pixel, -1 = background. Row 0 = top."""
    return _face_index_buffer(mesh.vertices[mesh.faces], view_meta(mesh)[view]) - 1


def backproject(mesh, layers, colors):
    """layers: {view: path or RGBA array}; colors: list of '#RRGGBB' in anchor order."""
    T = mesh.vertices[mesh.faces]; Fn = len(T); meta = view_meta(mesh)
    hexs = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors])
    A = len(colors)
    votes = np.zeros((Fn, A + 1))
    for v, src in layers.items():
        fid = _face_index_buffer(T, meta[v])
        lay = src if isinstance(src, np.ndarray) else np.asarray(Image.open(src).convert("RGBA"))
        lay = lay.astype(int)
        assert lay.shape[:2] == fid.shape, (v, lay.shape, fid.shape)
        lab_px = np.full(fid.shape, A)
        for i, c in enumerate(hexs):
            lab_px[(lay[:, :, 3] > 128) & (np.abs(lay[:, :, :3] - c).sum(2) < 30)] = i
        vis = fid > 0
        np.add.at(votes, (fid[vis] - 1, lab_px[vis]), 1)
    seen = votes.sum(1) > 0
    lab = np.where(seen, votes.argmax(1), -2)
    lab[lab == A] = -1
    return lab
