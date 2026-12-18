# ARCA-REKA — Anchor-Guided Segmentation Tool: Build Spec

**Name.** ARCA-REKA = *arca* (Indonesian: statue, sacred figure — the artifact and its heritage) + *reka* (as in *reka ulang*, reconstruction — the act of reconstructing and reassembling): a framework that guides the understanding and reconstruction of artifacts. "ARCA-REKA" names both the framework (rules, manuscript Section 4) and this tool (Section 6).

For: Paper 3 JVAD extension (`JVAD_manuscript_draft.docx`, Sections 6–7).
Author: Rendy R. H. Putra. Spec written 2026-12-15.

## 1. Purpose

A research prototype in which a designer **paints anchors** (features that must not be cut) on a 3D-scanned sacred artifact, and the tool **segments the scan automatically** around them into K parts.

The paper evaluates this exact algorithm, so the tool must run the **same algorithm and settings** as the evaluation (Section 4). The tool is shown in the paper as one screenshot figure (Figure 6) plus a short workflow description (Section 6.1).

Out of scope for this version: joints, wall thickness, watertight/printable parts (rule R5), and any claim that the tool knows what is sacred.

## 2. User workflow (manuscript Section 6.1)

1. **Load** a scan (OBJ; ~60–70k faces).
2. **Paint anchors**: each feature gets its own colour (one anchor = one colour).
3. **Set K** (number of parts; default 13; rule R4 range 11–14).
4. **Segment** → parts shown in distinct colours, anchors outlined.
5. **Repaint and re-segment** as needed.
6. **Export** per-face labels (and anchors) for later joint design and fabrication.

## 3. Features

### Must have
- Load OBJ; orbit, pan and zoom.
- Anchor painting in one of two modes:
  - **(a) on the mesh**: a brush with adjustable radius selects faces; an eraser;
  - **(b) on four orthographic views** (front, back, left, right): paint on 2D images, then back-project (Section 5). This is the method used for Barong in the paper, and it gives cleaner edges.
- An anchor list: name, colour, face count; rename, delete, hide.
- K input and a Segment button. Runtime target: under 10 s for a 65k-face mesh.
- Part view: colour per part, anchor outlines on top, and a toggle between the anchor view and the part view.
- Export `labels.json`, `anchors.json` and a coloured PLY/OBJ.
- Import anchors (so the four-view PNG layers from `Data/Anchors/` can be loaded).

### Nice to have
- **Timer**: logs total time spent painting anchors. Needed for paper Section 7.4 (designer effort).
- Show live metrics after segmenting: % anchor area cut and anchors split (Section 6).
- Side-by-side comparison with a loaded manual segmentation (ARI, boundary F1).
- Export per-part OBJ files.

### Suggested stack
A web app (Three.js frontend) with a Python backend (FastAPI) that runs the segmentation in numpy, scipy and scikit-learn. Keeping the backend in Python means it reuses the evaluation code exactly. A pure-JS spectral clustering would differ numerically from the paper's results.

## 4. Segmentation algorithm (must match the paper exactly)

Input: mesh (V, F), per-face anchor labels `anchor[f] ∈ {-1, 0..A-1}`, K.

1. **Face graph.** Nodes = faces. Edges = face adjacency (shared edge). Use `trimesh` (`face_adjacency`, `face_adjacency_angles`, `face_adjacency_convex`).
2. **Edge distance:**
   - `dgeo = |c_i − c_j|`, where c is the face centroid.
   - `dang = η·(1 − cos θ)`, where θ is the dihedral angle; η = 0.2 if the edge is convex, 1.0 if concave.
   - `d = 0.5·dgeo/mean(dgeo) + 0.5·dang/mean(dang)`.
   - `w = exp(−d / mean(d))`.
3. **Anchor core.** Erode each anchor by **3 face rings** (1 ring for small anchors: genital, necklace, right hand on Barong). Rule for new artifacts: use 1 ring if the anchor has fewer than ~500 faces. Erosion = remove faces that have a non-anchor neighbour, repeated N times.
4. **Must-link.** For each edge whose two faces are in the **same anchor core**, multiply w by **50**.
5. **Fragments.** If the graph has more than one connected component (scan specks), add bridge edges from each face to its 3 nearest neighbouring centroids in other components, with weight = mean(w). Symmetrise.
6. **Cluster.** `sklearn.cluster.SpectralClustering(n_clusters=K, affinity='precomputed', assign_labels='cluster_qr', random_state=0).fit_predict(A)`.

Reference implementation (from the evaluation):

```python
import numpy as np, scipy.sparse as sp, trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import SpectralClustering

def anchor_guided_segment(mesh, anchor, K, mustlink=50.0):
    F = len(mesh.faces); C = mesh.triangles_center
    adj = mesh.face_adjacency; ang = mesh.face_adjacency_angles; conv = mesh.face_adjacency_convex
    dang = np.where(conv, 0.2, 1.0) * (1 - np.cos(ang))
    dgeo = np.linalg.norm(C[adj[:, 0]] - C[adj[:, 1]], axis=1)
    d = 0.5 * dgeo / dgeo.mean() + 0.5 * dang / (dang.mean() + 1e-12)
    w = np.exp(-d / d.mean())
    # anchor cores
    A0 = sp.coo_matrix((np.ones(2*len(adj)), (np.r_[adj[:,0], adj[:,1]], np.r_[adj[:,1], adj[:,0]])), shape=(F, F)).tocsr()
    core = np.full(F, -1)
    for a in np.unique(anchor[anchor >= 0]):
        m = anchor == a
        rings = 1 if m.sum() < 500 else 3
        for _ in range(rings):
            m = m & ~(A0 @ (~m).astype(float) > 0)
        core[m] = a
    same = (core[adj[:, 0]] == core[adj[:, 1]]) & (core[adj[:, 0]] >= 0)
    w = w.copy(); w[same] *= mustlink
    A = sp.coo_matrix((np.r_[w, w], (np.r_[adj[:,0], adj[:,1]], np.r_[adj[:,1], adj[:,0]])), shape=(F, F)).tocsr()
    # bridge fragments
    cc = connected_components(A)[1]
    _, nn = cKDTree(C).query(C, k=4)
    br = np.array([(i, j) for i in range(F) for j in nn[i, 1:] if cc[i] != cc[j]])
    if len(br):
        A = A + sp.coo_matrix((np.full(len(br), w.mean()), (br[:, 0], br[:, 1])), shape=(F, F)).tocsr()
        A = A.maximum(A.T)
    return SpectralClustering(K, affinity='precomputed', assign_labels='cluster_qr',
                              random_state=0).fit_predict(A)
```

Note: on Barong, the evaluation used fixed ring counts per anchor name (3; 1 for genital, necklace and right hand). The `< 500 faces` rule is the general version; check that it gives the same cores on Barong (genital 157, right hand 495, necklace 1132 faces, so the necklace would get 3 rings under the rule but got 1 in the evaluation). **Decide on one rule and use it in both the tool and the final evaluation.**

## 5. Four-view anchor painting and back-projection (manuscript Section 6.2)

- Render four **orthographic** views; the vertical axis is the model's +Y:
  - front: looking from +Z (screen x = +X);
  - back: from −Z (screen x = −X);
  - left: from −X (screen x = −Z);
  - right: from +X (screen x = +Z).
- Extent = model bounding box + 0.03 padding; 2000 px wide, height in proportion. The existing PNGs in `Data/Anchors/` use exactly this setup (metadata below).
- For each view, also render a **face-index buffer** (colour = face id + 1, no antialiasing, painter's order or a z-buffer).
- For each painted pixel (alpha > 128, colour within 30 of an anchor colour): vote (face visible at that pixel → anchor). Each face takes the anchor with the most votes; faces seen but not painted = −1; faces never seen = unlabelled.
- Barong coverage: 94.2% of faces / 88.5% of area seen in at least one view. Report this for every artifact.

Anchor colour key (used in `Data/Anchors/Barong_anchor_colour_key.txt`):

| Anchor | Colour |
|---|---|
| left wing | #FF0000 |
| right wing | #00C000 |
| head (face/mask) | #0000FF |
| hair / mane | #FFFF00 |
| necklace | #FF00FF |
| left hand | #00FFFF |
| right hand | #FF8000 |
| left leg | #8000FF |
| right leg | #008080 |
| tail | #804000 |
| genital | #FF0080 |
| upper base | #80FF00 |
| lower base | #0080FF |

"Left" and "right" are as seen in the front view (the viewer's left and right).

Barong view metadata (scan coordinates):
- front: extent x [−0.4954, 0.4954], y [−0.4910, 0.4906], 2000 × 1981 px
- back: same extent mirrored, 2000 × 1981 px
- left / right: extent z [0.2023, 0.7199] (mirrored for left), y as above, 2000 × 3793 px

## 6. File formats

`anchors.json`
```json
{"mesh": "Barong Clean.obj", "n_faces": 65607,
 "anchors": [{"id": 0, "name": "left wing", "color": "#FF0000", "faces": [12, 13, ...]}],
 "method": "views|mesh", "paint_seconds": 1234}
```

`labels.json`
```json
{"mesh": "Barong Clean.obj", "K": 13, "algorithm": "anchor-guided spectral v1",
 "params": {"eta_convex": 0.2, "eta_concave": 1.0, "mustlink": 50, "core_rings": "3 (1 if <500 faces)", "random_state": 0},
 "labels": [3, 3, 7, ...]}
```

Face ids are indices into the OBJ face list **as loaded without reprocessing** (`trimesh.load(..., process=False)`). Do not merge vertices or reorder faces, or the ids will not match the evaluation.

## 7. Evaluation hooks (manuscript Section 7)

The tool's exports feed the evaluation script directly. Metrics:
- **R1:** per anchor, area-weighted share of anchor faces not on the majority part; mean over anchors; split if > 5%; at trims of 0, 3 and 6 rings.
- **ARI** against the manual labels (faces).
- **Boundary F1** against the manual labels; boundary = midpoints of edges between differently labelled faces; tolerance 2% of the bounding-box diagonal.
- **Smallest part** % of area.

Barong pilot results (draft anchors, trim 6) for sanity-checking the tool's output:

| Method | Anchor area cut | Anchors split | ARI | Boundary F1 |
|---|---|---|---|---|
| Manual | 3.8% | 3 | – | – |
| Spectral (no anchors) | 16.7% | 5 | 0.489 | 0.516 |
| **Anchor-guided** | **3.6%** | **1** | **0.667** | **0.650** |

If the tool's anchor-guided result on Barong (same anchors, K = 13) differs much from these numbers, the implementation differs from the evaluation.

## 8. Data on disk (author's Mac)

- `Paper 3/JVAD/Data/Model/Barong Clean.obj`: the clean scan (ZBrush export; 32,794 V / 65,607 F; 20 bodies, 19 of them 1–2-face specks).
- `Paper 3/JVAD/Data/Model/Barong Segmented.obj`: the manual 13 parts (Blender export, scale ×0.01; to align, scale ×100.04 and run ICP).
- `Paper 3/JVAD/Data/Model/*.fbx`: all four artifacts, assembled and exploded (manual parts with joints).
- `Paper 3/JVAD/Data/Anchors/`: the four grey views of Barong, draft anchor layers (`*_anchors.png`) and the colour key.
- Clean scans of Hampatong Biji, Patong Dayak and Patong Laki Asmat: on the external SSD (still needed).

## 9. What the paper needs from the tool

- [ ] **Figure 6:** a screenshot of the tool with Barong anchors painted and the resulting parts (clean, readable at print size, captions ≥ 8 pt).
- [ ] An interface description for Section 6.1: platform, painting mode(s), controls (3–5 sentences).
- [ ] **Painting time** per artifact (timer), for Section 7.4.
- [ ] Exported `anchors.json` for all four artifacts (tidied anchors), for the final evaluation.
- [ ] Confirmation that the tool's Barong result reproduces the evaluation numbers (Section 7).
- [ ] The final settled rule for core rings (Section 4 note).
