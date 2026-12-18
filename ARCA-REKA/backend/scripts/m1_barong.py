"""M1: Barong end-to-end through the tool's modules.

1. Back-project the draft anchor PNGs and compare with the evaluation's saved anchors.
2. Segment K=13 (anchor-guided + plain) on the saved evaluation anchors; compare with Table 4.
3. Export anchors.json / labels.json and a report.

usage: python scripts/m1_barong.py [DATA_DIR] [OUT_DIR]
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arca.mesh_io import load_mesh
from arca import anchors as an
from arca.backproject import backproject, VIEW_NAMES
from arca.segment import anchor_guided_segment, plain_spectral, PARAMS, ALGORITHM
from arca.metrics import evaluate, coverage

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "data")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "out" / "barong")
OUT.mkdir(parents=True, exist_ok=True)
K, MESH = 13, "Barong Clean.obj"
TABLE4 = {  # README_eval.md, re-run 2026-12-15
    "spectral_plain": {"anchor_area_cut_pct_trim6": 16.74, "anchors_split_trim6": 5, "ARI": 0.4892, "boundary_F1": 0.5161, "smallest_part_pct": 3.15},
    "anchor_guided": {"anchor_area_cut_pct_trim6": 3.64, "anchors_split_trim6": 1, "ARI": 0.6669, "boundary_F1": 0.6501, "smallest_part_pct": 2.68},
}

mesh = load_mesh(DATA / "Model" / MESH)
F = len(mesh.faces)
names = [n for n, _ in an.BARONG_KEY]
colors = [c for _, c in an.BARONG_KEY]
ref_anchor = np.load(DATA / "Eval" / "barong_anchors_eval.npy")
manual = np.load(DATA / "Eval" / "barong_manual_labels.npy")
lines = [f"# M1 Barong report (K={K})", ""]

# 1. back-projection check
t = time.time()
try:
    bp = backproject(mesh, {v: DATA / "Anchors" / f"Barong_{v}_anchors.png" for v in VIEW_NAMES}, colors)
    agree = (bp == ref_anchor).mean()
    lines += [f"Back-projection ({time.time() - t:.1f}s): identical to saved eval anchors: "
              f"{np.array_equal(bp, ref_anchor)}; per-face agreement {agree:.4%}"]
except AssertionError as e:
    lines += [f"Back-projection could not run in this environment: render size mismatch {e}"]
cf, ca = coverage(mesh, ref_anchor)
lines += [f"Coverage (eval anchors): {cf:.2f}% faces / {ca:.2f}% area", ""]

# 2. segmentation on the evaluation anchors
rings = {names.index(n): r for n, r in an.BARONG_RING_OVERRIDES.items()}
t = time.time(); guided, core, used = anchor_guided_segment(mesh, ref_anchor, K, rings=rings); tg = time.time() - t
t = time.time(); plain = plain_spectral(mesh, K); tp = time.time() - t
res = {"spectral_plain": evaluate(mesh, ref_anchor, plain, manual),
       "anchor_guided": evaluate(mesh, ref_anchor, guided, manual)}
lines += [f"Runtime: anchor-guided {tg:.1f}s, plain {tp:.1f}s", "",
          "| method | metric | tool | Table 4 |", "|---|---|---|---|"]
for meth, row in res.items():
    for k, v in row.items():
        lines.append(f"| {meth} | {k} | {v:.4g} | {TABLE4[meth].get(k, '')} |")

# 3. exports
an.save(OUT / "anchors.json", an.to_json(MESH, F, ref_anchor, an.BARONG_KEY, "views",
                                         rings=an.BARONG_RING_OVERRIDES))
with open(OUT / "labels.json", "w") as f:
    json.dump({"mesh": MESH, "K": K, "algorithm": ALGORITHM, "params": PARAMS,
               "core_rings_used": {names[a]: r for a, r in used.items()},
               "labels": guided.tolist()}, f)
report = "\n".join(lines)
(OUT / "report.md").write_text(report)
print(report)
