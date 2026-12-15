"""ARCA-REKA FastAPI server.

Run:  cd backend && ../.venv/bin/python -m uvicorn arca.api:app --port 8765
Env:  ARCA_DATA = folder with Model/ (and optional Eval/), default the JVAD Data folder.
"""
import os, time
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .mesh_io import load_mesh
from . import anchors as an
from .segment import anchor_guided_segment, plain_spectral, ALGORITHM, PARAMS
from .metrics import r1, coverage
from . import evalref as ev

DATA = Path(os.environ.get("ARCA_DATA", "/Users/rendyrayana/Paper 3/JVAD/Data"))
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
            met[f"trim{trim}"] = {"cut_pct": float(c), "split": s, "scored": n}
            if trim == 0:
                met["per_anchor_cut_pct"] = {req.anchors[k].name: 100 * float(v) for k, v in per.items()}
    return {"mesh": req.mesh, "K": req.K,
            "algorithm": ALGORITHM + (" (baseline, no anchors)" if req.baseline else ""),
            "params": PARAMS, "core_rings_used": {req.anchors[k].name: r for k, r in used.items()},
            "labels": labels.tolist(), "metrics": met}


@app.get("/")
def index():
    return FileResponse(FRONT / "index.html")


app.mount("/", StaticFiles(directory=FRONT), name="static")
