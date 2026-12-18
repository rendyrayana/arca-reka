"""Printable parts: split the solid scan into one closed solid per part, add joints, export.

The segmentation labels surface faces. To print, the inside of the model must be split too:
the scan is closed into one solid, every interior point goes to the part whose surface is nearest,
and the solid is cut along those borders with exact mesh booleans. The outer surface keeps the
scan's full detail; the hidden inner cut faces are smooth shared surfaces, rounded over about 3 mm.

Joints: for each pair of touching parts, a round peg grows out of the bigger part and a matching
socket (peg + clearance) is cut into the smaller one, at the point of their shared inner face with
the most room (deep inside the model and clear of any third part). The biggest peg up to 8 mm
whose peg and socket wall fit is used; if none fits, the pair gets no joint and the report says why.

None of this changes the segmentation or the evaluation; it only reads the labels.
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np
import trimesh

try:
    import manifold3d as mf
except ImportError:  # joints need manifold3d; capping does not
    mf = None


@dataclass
class PrintSettings:
    height_mm: float = 200.0     # model height (Y extent) after scaling
    joints: bool = False
    clearance_mm: float = 0.2    # socket radius and depth minus peg
    wall_mm: float = 1.2         # minimum material around a socket
    up_axis: int = 1
    smooth_mm: float = 3.0       # how much the inner cut faces are smoothed (at print size)
    voxels: int = 160            # interior grid along the longest side (cut surfaces only)


@dataclass
class Part:
    index: int
    mesh: trimesh.Trimesh
    joints: list = field(default_factory=list)


# ------------------------------------------------------------------ capping
def _boundary_edges(faces: np.ndarray) -> np.ndarray:
    """Directed boundary edges (u, v) as they appear in their single face."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def _edge_components(edges: np.ndarray) -> list[np.ndarray]:
    """Group boundary edges into connected loops (by shared vertices)."""
    if not len(edges):
        return []
    verts, inv = np.unique(edges, return_inverse=True)
    inv = inv.reshape(-1, 2)
    parent = np.arange(len(verts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in inv:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(verts))])
    comp = roots[inv[:, 0]]
    return [np.flatnonzero(comp == r) for r in np.unique(comp)]


def _drop_nonmanifold(F: np.ndarray) -> np.ndarray:
    """Remove faces on edges shared by more than two faces (scan fins); the cap closes the gap."""
    for _ in range(5):
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        bad = (cnt[inv.ravel()] > 2).reshape(3, -1).any(0)
        if not bad.any():
            break
        F = F[~bad]
    return F


def cap_part(V: np.ndarray, F: np.ndarray) -> trimesh.Trimesh:
    """Close a surface into a solid: drop specks and fins, then give each remaining hole a fan of
    triangles from its centre, wound to match (the Barong scan has a few small holes)."""
    m = trimesh.Trimesh(V, F, process=False)
    m.merge_vertices()
    # drop specks (scan debris) smaller than 1% of the part
    bodies = m.split(only_watertight=False)
    if len(bodies) > 1:
        keep = [b for b in bodies if len(b.faces) >= 0.01 * len(m.faces)]
        m = trimesh.util.concatenate(keep)
        m.merge_vertices()
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    F = _drop_nonmanifold(F)
    edges = _boundary_edges(F)
    newV, newF = [V], [F]
    n = len(V)
    for comp in _edge_components(edges):
        e = edges[comp]
        c = V[np.unique(e)].mean(0)
        newV.append(c[None])
        # reversed boundary edge + centre keeps the winding consistent with the shell
        newF.append(np.column_stack([e[:, 1], e[:, 0], np.full(len(e), n)]))
        n += 1
    out = trimesh.Trimesh(np.vstack(newV), np.vstack(newF), process=False)
    out.merge_vertices()
    if out.volume < 0:
        out.invert()
    return out


# ------------------------------------------------------------------ joints
def _to_manifold(m: trimesh.Trimesh):
    mesh = mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                   tri_verts=np.asarray(m.faces, np.uint32))
    try:
        M = mf.Manifold(mesh)
    except Exception:
        return None
    return M if M.status() == mf.Error.NoError and not M.is_empty() else None


def _from_manifold(M) -> trimesh.Trimesh:
    mm = M.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)


def _cylinder(p0: np.ndarray, axis: np.ndarray, r: float, h0: float, h1: float, seg: int = 48):
    """Cylinder of radius r along unit axis, from p0 + h0*axis to p0 + h1*axis."""
    cyl = mf.Manifold.cylinder(h1 - h0, r, r, seg).translate([0, 0, h0])
    z = np.array([0, 0, 1.0])
    v = np.cross(z, axis)
    s, c = np.linalg.norm(v), float(np.dot(z, axis))
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    else:
        k = v / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + s * K + (1 - c) * K @ K
    T = np.hstack([R, np.asarray(p0, float)[:, None]])
    return cyl.transform(T.tolist())


def _joint_sites(lab, inside, depth, lo, h):
    """Per pair of touching parts (a < b): the point on their shared internal face that lies
    deepest inside the model, the local direction from a into b there, and that depth."""
    sites = {}
    K = int(lab.max()) + 1
    for ax in range(3):
        A = np.moveaxis(lab, ax, 0); I = np.moveaxis(inside, ax, 0); D = np.moveaxis(depth, ax, 0)
        m = (A[:-1] != A[1:]) & I[:-1] & I[1:]
        if not m.any():
            continue
        idx = np.argwhere(m)
        la, lb = A[:-1][m], A[1:][m]
        dd = np.minimum(D[:-1][m], D[1:][m])
        pts = idx.astype(float); pts[:, 0] += 0.5          # midway between the two grid points
        order = [ax] + [d for d in range(3) if d != ax]      # moveaxis keeps the other axes in order
        P = np.empty((len(idx), 3)); P[:, order] = pts
        P = lo + P * h
        sign = np.where(la < lb, 1.0, -1.0)
        key = np.minimum(la, lb) * K + np.maximum(la, lb)
        for kk in np.unique(key):
            s_ = key == kk
            sites.setdefault(int(kk), []).append((P[s_], dd[s_], ax, sign[s_]))
    # distance to every other part: from the edge voxels of each part's region (inside the model)
    from scipy.spatial import cKDTree
    edge = np.zeros(lab.shape, bool)
    for ax in range(3):
        d = np.diff(lab, axis=ax) != 0
        sl0 = [slice(None)] * 3; sl0[ax] = slice(0, -1)
        sl1 = [slice(None)] * 3; sl1[ax] = slice(1, None)
        edge[tuple(sl0)] |= d; edge[tuple(sl1)] |= d
    trees = {}
    for k in range(K):
        q = np.argwhere(edge & inside & (lab == k))
        if len(q):
            trees[k] = cKDTree(lo + q * h)
    out = {}
    for kk, chunks in sites.items():
        P = np.vstack([c[0] for c in chunks]); dd = np.concatenate([c[1] for c in chunks])
        a_, b_ = kk // K, kk % K
        for k, t in trees.items():           # room = depth, but also clear of any third part
            if k not in (a_, b_):
                dd = np.minimum(dd, t.query(P, workers=-1)[0])
        N = np.zeros((len(P), 3)); i0 = 0
        for c in chunks:
            N[i0:i0 + len(c[0]), c[2]] = c[3]; i0 += len(c[0])
        j = int(np.argmax(dd))
        near = np.linalg.norm(P - P[j], axis=1) <= max(2.5 * dd[j], 3 * h)
        n = N[near].sum(0)
        if np.linalg.norm(n) < 1e-9:
            continue
        out[(kk // K, kk % K)] = (P[j], n / np.linalg.norm(n), float(dd[j]), int(len(P)))
    return out


def add_joints(Ms, sites, st: PrintSettings, scale: float):
    """Peg on the bigger part, socket in the smaller one, per touching pair."""
    report = []
    vol = {k: M.volume() for k, M in Ms.items()}
    cl, wall = st.clearance_mm / scale, st.wall_mm / scale
    for (a, b), (p, n, D, area) in sorted(sites.items()):
        rec = {"pair": [a + 1, b + 1]}
        peg_on, sock_in, d = (a, b, n) if vol[a] >= vol[b] else (b, a, -n)
        # biggest peg (and its wall) that fits in the clear space D around the point
        fit = None
        for r_mm in np.arange(4.0, 1.49, -0.5):
            r = r_mm / scale
            rho = r + cl + wall
            if rho >= D:
                continue
            depth = min(np.sqrt(D * D - rho * rho) - cl - wall, 8.0 / scale)
            if depth < max(1.5 * r, 3.0 / scale):
                continue
            peg = _cylinder(p, d, r, -depth, depth)
            shell = _cylinder(p, d, rho, -depth - cl - wall, depth + cl + wall)
            fa = (peg ^ Ms[peg_on]).volume() / peg.volume()
            fb = (peg ^ Ms[sock_in]).volume() / peg.volume()
            fw = (shell ^ (Ms[a] + Ms[b])).volume() / shell.volume()
            if fa >= 0.35 and fb >= 0.35 and fa + fb >= 0.97 and fw >= 0.97:
                fit = (r, depth, peg); break
        if fit is None:
            why = f"contact too thin ({2 * D * scale:.0f} mm)" if D * scale < 6 else "no room for a peg clear of other parts"
            report.append({**rec, "ok": False, "why": why}); continue
        r, depth, peg = fit
        hole = _cylinder(p, d, r + cl, -depth - cl, depth + cl)
        Ms[peg_on] = Ms[peg_on] + (peg - Ms[sock_in])        # only the half that sticks out
        Ms[sock_in] = Ms[sock_in] - hole
        report.append({**rec, "ok": True, "peg_on": peg_on + 1, "socket_in": sock_in + 1,
                       "diameter_mm": round(2 * r * scale, 1), "depth_mm": round(depth * scale, 1),
                       "at": [float(x) for x in p], "axis": [float(x) for x in d]})
    return report


# ------------------------------------------------------------------ build + export
GROW = 0.1


def _volume_cells(V, F, labels, n_vox, sigma_vox=0.6, anchor=None):
    """Split space into one closed cell per part: every grid point goes to the part whose surface
    face is nearest (a Voronoi split by label). Two neighbouring cells meet in the same place
    (their smoothed indicators sum to 1); the small leftovers at triple junctions are resolved by
    subtraction and sliver merging in build_parts."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    lo, hi = V.min(0), V.max(0)
    h = float((hi - lo).max()) / n_vox
    lo, hi = lo - 3 * h, hi + 3 * h
    axes = [np.arange(lo[d], hi[d] + h, h) for d in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    _, idx = cKDTree(V[F].mean(1)).query(G, workers=-1)
    lab = labels[idx].reshape(len(axes[0]), len(axes[1]), len(axes[2]))
    # inside test and depth from the nearest face (sign by its outward normal)
    cen = V[F].mean(1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    dist = np.linalg.norm(G - cen[idx], axis=1)
    inside = (((G - cen[idx]) * nrm[idx]).sum(1) < 0).reshape(lab.shape)
    depth = dist.reshape(lab.shape)
    raw = lab.copy()
    # next to an anchor the cut follows the segmentation exactly (no smoothing, no thinning)
    near = np.zeros(lab.shape, bool)
    if anchor is not None:
        near = ((anchor[idx] >= 0) & (dist < 3 * h)).reshape(lab.shape)
    # smooth every part's region, then give each point to the part with the most weight there:
    # two neighbours meet where their smoothed weights are equal, one shared smooth face
    ks = np.unique(labels)
    from scipy.ndimage import binary_opening, generate_binary_structure
    ball = generate_binary_structure(3, 1)
    for _ in range(2):
        Sm = np.stack([gaussian_filter((lab == k).astype(np.float32), sigma_vox) for k in ks])
        order2 = np.argsort(Sm, axis=0)
        best, second = order2[-1], order2[-2]
        lab = ks[best]
        # strands thinner than ~2 cells (where three parts meet) go to the next strongest part
        thin = np.zeros(lab.shape, bool)
        for i, k in enumerate(ks):
            m_ = lab == k
            thin |= m_ & ~binary_opening(m_, ball, iterations=1)
        thin &= ~near
        if not thin.any():
            break
        lab = np.where(thin, ks[second], lab)
    Sm = np.stack([gaussian_filter((lab == k).astype(np.float32), sigma_vox) for k in ks])
    for i, k in enumerate(ks):
        Sm[i][near] = (raw[near] == k)
    best = Sm.argmax(0)
    lab = ks[best]
    top2 = np.sort(Sm, axis=0)[-2:]
    cells = {}
    for i, k in enumerate(ks):
        other = np.where(best == i, top2[0], top2[1])     # strongest other part at each point
        g = np.pad(Sm[i] - other, 1, constant_values=-1)
        # cut a little outside the balance line (about one cell) so that cells overlap instead of
        # leaving thin gap tubes where three parts meet; build_parts gives overlaps to one part
        v, f, _, _ = marching_cubes(g, -GROW, spacing=(h, h, h))
        m = trimesh.Trimesh(v + lo - h, f, process=False)
        m.merge_vertices()
        if m.volume < 0:
            m.invert()
        cells[int(k)] = _to_manifold(m)
    return cells, h, (lab, inside, depth, lo)


def build_parts(mesh: trimesh.Trimesh, labels: np.ndarray, st: PrintSettings, anchor=None):
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, np.int64)
    labels = np.asarray(labels)
    scale = st.height_mm / float(np.ptp(V[:, st.up_axis]))
    if mf is None:
        raise RuntimeError("manifold3d is required for solid parts")
    W = _to_manifold(cap_part(V, F))          # the whole scan as one closed solid
    if W is None:
        raise RuntimeError("the scan could not be closed into a solid")
    h0 = float(np.ptp(V, axis=0).max()) / st.voxels
    anchor = None if anchor is None else np.asarray(anchor)
    cells, h, grid = _volume_cells(V, F, labels, st.voxels, max(0.6, st.smooth_mm / scale / h0), anchor)
    order = sorted(cells)
    taken, Ms = None, {}
    for k in order:                                   # each part = model inside its own cell
        P = W ^ cells[k]
        if taken is not None:
            P = P - taken                             # overlaps go to the earlier part
        taken = P if taken is None else taken + P
        Ms[k] = P
    # gaps where three cells meet: each leftover bit joins the part it sits closest to
    rest = W - taken
    Ms = _give_bits(Ms, [c for c in rest.decompose() if c.volume() > 1e-12])
    Ms, moved = _merge_slivers(Ms)
    joints = add_joints(Ms, _joint_sites(*grid[:3], grid[3], h), st, scale) if st.joints else []
    parts = [Part(k, _from_manifold(Ms[k])) for k in order]
    lo = V.min(0)
    for p in parts:
        p.mesh.apply_translation(-lo)
        p.mesh.apply_scale(scale)
    info = []
    for p in parts:
        m = p.mesh
        pieces = sum(1 for c in Ms[p.index].decompose() if c.volume() > 1e-9)
        info.append({"part": p.index + 1, "faces": int(len(m.faces)), "watertight": bool(m.is_watertight),
                     "pieces": pieces, "volume_cm3": round(float(abs(m.volume)) / 1000, 2),
                     "size_mm": [round(float(x), 1) for x in m.extents]})
    return parts, {"scale_mm_per_unit": scale, "height_mm": st.height_mm, "voxel_mm": round(h * scale, 2),
                   "slivers_merged": moved, "parts": info, "joints": joints}


def _give_bits(Ms, bits):
    """Union each loose bit into the part with the nearest surface."""
    from scipy.spatial import cKDTree
    if not bits:
        return Ms
    trees = {k: cKDTree(np.asarray(M.to_mesh().vert_properties)[:, :3]) for k, M in Ms.items()}
    for c in bits:
        pts = np.asarray(c.to_mesh().vert_properties)[:, :3]
        best = min((t.query(pts)[0].mean(), j) for j, t in trees.items())[1]
        Ms[best] = Ms[best] + c
    return Ms


def _merge_slivers(Ms, keep=0.02):
    """Loose bits smaller than `keep` of their part join the part they sit closest to."""
    from scipy.spatial import cKDTree
    main, bits = {}, []
    for k, M in Ms.items():
        comps = sorted(M.decompose(), key=lambda c: -c.volume())
        main[k] = comps[0]
        for c in comps[1:]:
            if c.volume() < keep * comps[0].volume():
                bits.append((k, c))
            else:
                main[k] = main[k] + c                 # a real second piece stays with its part
    trees = {k: cKDTree(np.asarray(M.to_mesh().vert_properties)[:, :3]) for k, M in main.items()}
    for k, c in bits:
        pts = np.asarray(c.to_mesh().vert_properties)[:, :3]
        best = min((t.query(pts)[0].min(), j) for j, t in trees.items() if j != k)[1]
        main[best] = main[best] + c
    return main, len(bits)


def _readme(stem, report, st):
    ok = [j for j in report["joints"] if j.get("ok")]
    lines = [f"ARCA-REKA print kit: {stem}", "",
             f"Model height: {st.height_mm:.0f} mm. Units: millimetres.",
             f"Parts: {len(report['parts'])}. Each part is a closed solid; print with normal infill.",
             f"Joints: {len(ok)} peg-and-socket joints, clearance {st.clearance_mm} mm." if st.joints else "Joints: none.",
             ""]
    for j in report["joints"]:
        if j.get("ok"):
            lines.append(f"  Part {j['peg_on']:02d} peg -> Part {j['socket_in']:02d} socket  "
                         f"(⌀{j['diameter_mm']} mm, {j['depth_mm']} mm deep)")
        elif j.get("pair"):
            lines.append(f"  Parts {j['pair'][0]:02d}/{j['pair'][1]:02d}: no joint ({j['why']})")
    lines += ["", "Part sizes (x, y, z mm):"]
    lines += [f"  Part {p['part']:02d}: {p['size_mm']}  {p['volume_cm3']} cm³"
              + ("" if p["watertight"] else "  (not fully closed: check in your slicer)") for p in report["parts"]]
    return "\n".join(lines) + "\n"


def _slug(name):
    """A part name safe for a file name: letters, digits, dashes."""
    s = re.sub(r"[^A-Za-z0-9]+", "-", str(name)).strip("-").lower()
    return s[:40]


def _part_label(p, names):
    n = _slug((names or {}).get(p.index + 1, ""))
    return f"part_{p.index + 1:02d}" + (f"_{n}" if n else "")


def export_zip(parts, report, stem, st, names=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in parts:
            z.writestr(f"{stem}_{_part_label(p, names)}.stl", p.mesh.export(file_type="stl"))
        z.writestr("README.txt", _readme(stem, report, st))
    return buf.getvalue()


def export_3mf(parts, stem, names=None) -> bytes:
    scene = trimesh.Scene()
    for p in parts:
        nm = str((names or {}).get(p.index + 1, ""))[:40]
        scene.add_geometry(p.mesh, geom_name=f"{stem}_{_part_label(p, names)}",
                           node_name=f"Part {p.index + 1:02d}" + (f" {nm}" if nm else ""))
    return scene.export(file_type="3mf")
