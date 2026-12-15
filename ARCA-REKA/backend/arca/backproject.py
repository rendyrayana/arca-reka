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


def backproject(mesh, layers, colors, fids=None):
    """layers: {view: path or RGBA array}; colors: list of '#RRGGBB' in anchor order.
    fids: optional {view: 1-based face-id buffer} cache (from _face_index_buffer)."""
    T = mesh.vertices[mesh.faces]; Fn = len(T); meta = view_meta(mesh)
    hexs = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors])
    A = len(colors)
    votes = np.zeros((Fn, A + 1))
    for v, src in layers.items():
        fid = fids[v] if fids is not None else _face_index_buffer(T, meta[v])
        lay = src if isinstance(src, np.ndarray) else np.asarray(Image.open(src).convert("RGBA"))
        assert lay.shape[:2] == fid.shape, (v, lay.shape, fid.shape)
        # same rule as evalref (alpha > 128, L1 < 30, later colours win), evaluated only on
        # visible pixels; votes counted with bincount instead of np.add.at (identical counts)
        vis = fid > 0
        f_vis = fid[vis].astype(np.int64) - 1
        px = lay[vis]
        lab_px = np.full(len(f_vis), A, dtype=np.int64)
        painted = np.flatnonzero(px[:, 3] > 128)
        if len(painted):
            rgb = px[painted, :3].astype(np.int16)
            for i, c in enumerate(hexs):
                lab_px[painted[np.abs(rgb - c).sum(1) < 30]] = i
        votes += np.bincount(f_vis * (A + 1) + lab_px, minlength=Fn * (A + 1)).reshape(Fn, A + 1)
    seen = votes.sum(1) > 0
    lab = np.where(seen, votes.argmax(1), -2)
    lab[lab == A] = -1
    return lab


def shaded_view(mesh, fid, view):
    """Grey Lambert shading of the face-id buffer, RGBA uint8 (background transparent)."""
    ax_d, sd = ev.VIEWS[view][2], ev.VIEWS[view][3]
    n = mesh.face_normals
    shade = 0.35 + 0.6 * np.abs(n[:, ax_d] * sd)
    g = np.zeros(fid.shape + (4,), dtype=np.uint8)
    vis = fid > 0
    val = (shade[fid[vis] - 1] * 235).astype(np.uint8)
    g[vis, 0] = val; g[vis, 1] = val; g[vis, 2] = val; g[vis, 3] = 255
    return g
