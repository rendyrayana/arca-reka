"""ARCA-REKA FastAPI server.

Run:  cd backend && ../.venv/bin/python -m uvicorn arca.api:app --port 8765
Env:  ARCA_DATA = folder with Model/ (and optional Eval/, Anchors/), default ARCA-REKA/data.
"""
import base64, io, json, os, time
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from .mesh_io import load_mesh
from . import anchors as an
from .segment import anchor_guided_segment, plain_spectral, ALGORITHM, PARAMS
from .metrics import r1, coverage
from . import evalref as ev
from . import backproject as bp

DATA = Path(os.environ.get("ARCA_DATA", Path(__file__).resolve().parents[2] / "data"))
FRONT = Path(__file__).resolve().parents[2] / "frontend"
app = FastAPI(title="ARCA-REKA")


def mesh_path(name):
    p = (DATA / "Model" / name).resolve()
    if p.parent != (DATA / "Model").resolve() or p.suffix.lower() != ".obj" or not p.exists():
        raise HTTPException(404, f"mesh not found: {name}")
    return p


@lru_cache(maxsize=4)
def get_mesh(name):
    m = load_mesh(mesh_path(name))
    return m, ev.adjacency(m)


@app.get("/api/meshes")
def meshes():
    return sorted(p.name for p in (DATA / "Model").glob("*.obj") if "Segmented" not in p.name)


@app.get("/api/mesh/{name}")
def mesh_bin(name: str):
    """Binary: uint32 nV, uint32 nF, float32 V[nV*3], uint32 F[nF*3]. Face order = trimesh process=False."""
    m, _ = get_mesh(name)
    V = np.ascontiguousarray(m.vertices, dtype=np.float32)
    F = np.ascontiguousarray(m.faces, dtype=np.uint32)
    head = np.array([len(V), len(F)], dtype=np.uint32)
    return Response(head.tobytes() + V.tobytes() + F.tobytes(), media_type="application/octet-stream")


@app.get("/api/anchors/{name}")
def default_anchors(name: str):
    """Saved evaluation anchors if present (Barong), else an empty list."""
    m, _ = get_mesh(name)
    stem = name.split()[0].lower()
    p = DATA / "Eval" / f"{stem}_anchors_eval.npy"
    if not p.exists():
        return {"mesh": name, "n_faces": len(m.faces), "anchors": [], "method": "mesh"}
    a = np.load(p)
    return an.to_json(name, len(m.faces), a, an.BARONG_KEY, "views", rings=an.BARONG_RING_OVERRIDES)


class Anchor(BaseModel):
    name: str
    color: str
    faces: list[int]
    core_rings: int | None = None


class SegmentReq(BaseModel):
    mesh: str
    K: int = 13
    anchors: list[Anchor]
    baseline: bool = False


@app.post("/api/segment")
def segment(req: SegmentReq):
    if not 2 <= req.K <= 40:
        raise HTTPException(400, "K must be 2..40")
    m, A0 = get_mesh(req.mesh)
    F = len(m.faces)
    anchor = np.full(F, -1)
    rings = {}
    for i, a in enumerate(req.anchors):
        f = np.asarray(a.faces, dtype=int)
        f = f[(f >= 0) & (f < F)]
        anchor[f] = i
        if a.core_rings is not None:
            rings[i] = a.core_rings
    t = time.time()
    if req.baseline or not req.anchors:
        labels, used = plain_spectral(m, req.K), {}
    else:
        labels, _, used = anchor_guided_segment(m, anchor, req.K, rings)
    secs = time.time() - t
    met = {"seconds": secs, "smallest_part_pct": float(ev.smallest_part_pct(m, labels))}
    if (anchor >= 0).any():
        for trim in (0, 3, 6):
            c, s, n, per = r1(m, anchor, labels, trim, A0)
            met[f"trim{trim}"] = {"cut_pct": float(c), "split": s, "scored": n,
                                  "per_anchor": {req.anchors[k].name: 100 * float(v) for k, v in per.items()}}
            if trim == 0:
                met["per_anchor_cut_pct"] = met["trim0"]["per_anchor"]
    return {"mesh": req.mesh, "K": req.K,
            "algorithm": ALGORITHM + (" (baseline, no anchors)" if req.baseline else ""),
            "params": PARAMS, "core_rings_used": {req.anchors[k].name: r for k, r in used.items()},
            "labels": labels.tolist(), "metrics": met}


# ---------------------------------------------------------------- four views (spec Section 5)
@lru_cache(maxsize=1)
def view_fids(name):
    m, _ = get_mesh(name)
    T = m.vertices[m.faces]
    meta = bp.view_meta(m)
    return {v: bp._face_index_buffer(T, meta[v]).astype(np.int32) for v in bp.VIEW_NAMES}


def png_bytes(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def artifact_file(name, suffix):
    """Data/Anchors/<Stem>_<suffix>.png if present (e.g. Barong_front_anchors.png)."""
    stem = name.split()[0]
    p = DATA / "Anchors" / f"{stem}_{suffix}.png"
    return p if p.exists() else None


@app.get("/api/views/{name}")
def views_meta(name: str):
    m, _ = get_mesh(name)
    meta = bp.view_meta(m)
    return {v: {"px": meta[v]["px"], "extent": meta[v]["extent"],
                "has_draft": artifact_file(name, f"{v}_anchors") is not None} for v in bp.VIEW_NAMES}


@app.get("/api/view_image/{name}/{view}")
def view_image(name: str, view: str):
    """Grey reference picture for painting. Uses the artifact's own grey PNG if present."""
    if view not in bp.VIEW_NAMES:
        raise HTTPException(404)
    p = artifact_file(name, view)
    if p:
        return FileResponse(p, media_type="image/png")
    m, _ = get_mesh(name)
    return Response(png_bytes(bp.shaded_view(m, view_fids(name)[view], view)), media_type="image/png")


@app.get("/api/view_layer/{name}/{view}")
def view_layer(name: str, view: str):
    p = artifact_file(name, f"{view}_anchors") if view in bp.VIEW_NAMES else None
    if not p:
        raise HTTPException(404, "no draft layer")
    return FileResponse(p, media_type="image/png")


class BackprojectReq(BaseModel):
    mesh: str
    colors: list[str]
    layers: dict[str, str]   # view -> PNG data URL (all four views should be sent)


@app.post("/api/backproject")
def backproject_api(req: BackprojectReq):
    m, _ = get_mesh(req.mesh)
    meta = bp.view_meta(m)
    fids = view_fids(req.mesh)
    layers = {}
    for v, url in req.layers.items():
        if v not in bp.VIEW_NAMES:
            raise HTTPException(400, f"unknown view {v}")
        raw = base64.b64decode(url.split(",", 1)[-1])
        arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))
        w, h = meta[v]["px"]
        if arr.shape[:2] != (h, w):
            raise HTTPException(400, f"{v}: layer is {arr.shape[1]}x{arr.shape[0]}, expected {w}x{h}")
        layers[v] = arr
    t = time.time()
    lab = bp.backproject(m, layers, req.colors, fids={v: fids[v] for v in layers})
    seen = lab != -2
    return {"anchor": lab.tolist(), "seconds": time.time() - t,
            "coverage_faces_pct": 100 * float(seen.mean()),
            "coverage_area_pct": 100 * float(m.area_faces[seen].sum() / m.area)}


# ---------------------------------------------------------------- autosaved sessions
SESSIONS = Path(os.environ.get("ARCA_SESSIONS", Path(__file__).resolve().parents[2] / "out" / "sessions"))


def session_dir(name):
    mesh_path(name)   # validates the name
    d = SESSIONS / Path(name).stem.replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.get("/api/session/{name}")
def get_session(name: str):
    p = session_dir(name) / "session.json"
    if not p.exists():
        return {"exists": False}
    import json
    d = json.loads(p.read_text())
    d["exists"] = True
    d["layers"] = [v for v in bp.VIEW_NAMES if (p.parent / f"layer_{v}.png").exists()]
    return d


@app.put("/api/session/{name}")
@app.post("/api/session/{name}")   # POST for navigator.sendBeacon on page close
async def put_session(name: str, request: Request):
    body = await request.body()
    d = session_dir(name)
    tmp = d / "session.json.tmp"
    tmp.write_bytes(body)
    tmp.replace(d / "session.json")      # atomic: a crash never leaves half a file
    return {"saved": time.time()}


@app.delete("/api/session/{name}")
def reset_session(name: str):
    """Start over: the current session is kept as a backup folder, not deleted."""
    d = session_dir(name)
    if any(d.iterdir()):
        d.rename(d.with_name(d.name + time.strftime("_backup_%Y%m%d_%H%M%S")))
    return {"reset": True}


class LayerReq(BaseModel):
    data: str   # PNG data URL, or "" to remove


@app.put("/api/session/{name}/layer/{view}")
def put_layer(name: str, view: str, req: LayerReq):
    if view not in bp.VIEW_NAMES:
        raise HTTPException(404)
    p = session_dir(name) / f"layer_{view}.png"
    if not req.data:
        p.unlink(missing_ok=True)
    else:
        p.write_bytes(base64.b64decode(req.data.split(",", 1)[-1]))
    return {"saved": time.time()}


@app.get("/api/session/{name}/layer/{view}")
def get_layer(name: str, view: str):
    p = session_dir(name) / f"layer_{view}.png"
    if view not in bp.VIEW_NAMES or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/")
def index():
    return FileResponse(FRONT / "index.html")


# ------------------------------------------------------------------ 3D print kit
from collections import OrderedDict
import uuid
from . import printing as pr

PRINT_KITS: "OrderedDict[str, dict]" = OrderedDict()   # last few builds, in memory


class CleanReq(BaseModel):
    mesh: str
    anchor: list[int]
    fill: bool = True


@app.post("/api/anchors/clean")
def anchors_clean(req: CleanReq):
    from .anchorfill import clean_anchors
    m, _ = get_mesh(req.mesh)
    if len(req.anchor) != len(m.faces):
        raise HTTPException(400, "anchor must have one entry per face")
    a, rep = clean_anchors(m, np.asarray(req.anchor), fill=req.fill)
    return {"anchor": a.tolist(), **rep}


class PrintReq(BaseModel):
    mesh: str
    labels: list[int]
    height_mm: float = 200.0
    joints: bool = False
    clearance_mm: float = 0.2
    smooth_mm: float = 3.0
    labels_are_anchors: bool = False
    flat_tol: float = 0.03              # flat cuts: most of one anchor a plane may cut (share of its area)
    mode: str = "flat"                  # flat: planar cuts; smooth: cuts follow the segmentation
    anchor: list[int] | None = None     # anchor id per face (-1 none): cuts stay exact next to anchors


@app.post("/api/print")
def build_print(req: PrintReq):
    m, _ = get_mesh(req.mesh)
    L = np.asarray(req.labels)
    if len(L) != len(m.faces):
        raise HTTPException(400, f"labels has {len(L)} entries, the scan has {len(m.faces)} faces")
    if not (20 <= req.height_mm <= 2000) or not (0 <= req.clearance_mm <= 1):
        raise HTTPException(400, "height must be 20-2000 mm and clearance 0-1 mm")
    st = pr.PrintSettings(height_mm=req.height_mm, joints=False, clearance_mm=req.clearance_mm,
                         smooth_mm=min(max(req.smooth_mm, 0.0), 10.0))
    t = time.time()
    try:
        A = np.asarray(req.anchor) if req.anchor is not None and len(req.anchor) == len(L) else None
        if req.mode == "anchors":                 # parts = anchor regions, cut exactly on anchor borders
            from .anchorfill import clean_anchors
            if A is None or (A >= 0).sum() == 0:
                raise RuntimeError("paint anchors first")
            a, _ = clean_anchors(m, A)
            parts, report = pr.build_parts(m, a, st, a)
        elif req.mode == "planes":                # whole planes straight through (may cut anchors)
            from .flatbsp import flat_parts as bsp
            from .anchorfill import clean_anchors
            if A is not None and (A >= 0).mean() > 0.9 and req.labels_are_anchors:
                a, _ = clean_anchors(m, A)
                parts, report = bsp(m, a, st, a)
            else:
                parts, report = bsp(m, L, st, A)
        elif req.mode == "flat":
            from .flatcut import flat_parts, flat_from_anchors
            if A is not None and (A >= 0).mean() > 0.9:    # anchors cover the model: parts = anchors
                parts, report = flat_from_anchors(m, A, st, tol=min(max(req.flat_tol, 0.0), 1.0))
            else:
                parts, report = flat_parts(m, L, st, A)
        else:
            parts, report = pr.build_parts(m, L, st, A)
    except RuntimeError as e:
        raise HTTPException(422, str(e))
    report["seconds"] = round(time.time() - t, 1)
    token = uuid.uuid4().hex[:12]
    PRINT_KITS[token] = {"parts": parts, "report": report, "stem": Path(req.mesh).stem.replace(" ", "_"),
                         "st": st, "lo": np.asarray(m.vertices).min(0)}
    while len(PRINT_KITS) > 4:
        PRINT_KITS.popitem(last=False)
    return _plain({"token": token, **report})


class PegReq(BaseModel):
    clearance_mm: float = 0.2
    wall_mm: float = 1.2
    count: str = "auto"          # auto, 1, 2, 3 pegs per joint
    size: str = "medium"         # small, medium, large
    shape: str = "round"         # round, hex, square


@app.post("/api/print/{token}/pegs")
def print_pegs(token: str, req: PegReq):
    """Add peg-and-socket joints to a filled kit; makes a new kit (the plain one stays)."""
    import copy, dataclasses
    from .pegs import add_pegs
    k = _kit(token)
    if not (0 <= req.clearance_mm <= 1):
        raise HTTPException(400, "clearance must be 0-1 mm")
    t = time.time()
    from .pegs import SIZES, SHAPES
    if req.count not in ("auto", "1", "2", "3") or req.size not in SIZES or req.shape not in SHAPES:
        raise HTTPException(400, "unknown peg option")
    parts, joints = add_pegs(k["parts"], clearance_mm=req.clearance_mm, wall_mm=req.wall_mm,
                             count=req.count, size=req.size, shape=req.shape)
    report = copy.deepcopy(k["report"]); report["joints"] = joints
    report["seconds"] = round(time.time() - t, 1)
    st = dataclasses.replace(k["st"], joints=True, clearance_mm=req.clearance_mm, wall_mm=req.wall_mm)
    new = uuid.uuid4().hex[:12]
    PRINT_KITS[new] = {**k, "parts": parts, "report": report, "st": st}
    while len(PRINT_KITS) > 4:
        PRINT_KITS.popitem(last=False)
    return _plain({"token": new, **report})


def _plain(x):
    """numpy numbers and arrays inside a report, as plain JSON values."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def _kit(token):
    k = PRINT_KITS.get(token)
    if k is None:
        raise HTTPException(404, "print kit expired: make the printable parts again")
    return k


def _names(names: str | None):
    """Optional part names from the page: JSON {"1": "Face", ...}; anything malformed is ignored."""
    if not names: return None
    try:
        d = json.loads(names)
        return {int(i): str(v) for i, v in d.items()} if isinstance(d, dict) else None
    except (ValueError, TypeError):
        return None


@app.get("/api/print/{token}/kit.zip")
def print_zip(token: str, names: str | None = None):
    k = _kit(token)
    return Response(pr.export_zip(k["parts"], k["report"], k["stem"], k["st"], _names(names)), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{k["stem"]}_print_kit.zip"'})


@app.get("/api/print/{token}/kit.3mf")
def print_3mf(token: str, names: str | None = None):
    k = _kit(token)
    return Response(pr.export_3mf(k["parts"], k["stem"], _names(names)), media_type="model/3mf",
                    headers={"Content-Disposition": f'attachment; filename="{k["stem"]}_print_kit.3mf"'})


@app.get("/api/print/{token}/preview")
def print_preview(token: str):
    """All solid parts in the scan's own coordinates: uint32 nV, nF, float32 V, uint32 F, uint8 part per face."""
    k = _kit(token)
    s, lo = k["report"]["scale_mm_per_unit"], k["lo"]
    Vs, Fs, P, off = [], [], [], 0
    for p in k["parts"]:
        Vs.append(np.asarray(p.mesh.vertices) / s + lo)
        Fs.append(np.asarray(p.mesh.faces) + off)
        P.append(np.full(len(p.mesh.faces), p.index, np.uint8))
        off += len(p.mesh.vertices)
    V, F, P = np.vstack(Vs).astype(np.float32), np.vstack(Fs).astype(np.uint32), np.concatenate(P)
    head = np.array([len(V), len(F)], np.uint32).tobytes()
    return Response(head + V.tobytes() + F.tobytes() + P.tobytes(), media_type="application/octet-stream")


app.mount("/", StaticFiles(directory=FRONT), name="static")
