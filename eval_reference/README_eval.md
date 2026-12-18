# ARCA-REKA: Barong evaluation reference

Everything needed to reproduce the Barong pilot (manuscript Table 4) exactly. `arcareka_eval.py` was re-run on 2026-12-15 against the saved data and reproduces every number below.

## Files

| File | What |
|---|---|
| `arcareka_eval.py` | Back-projection, segmentation (plain and anchor-guided), metrics, CLI |
| `align_manual.py` | Procedure that produced the manual labels (not bit-reproducible; see below) |
| `barong_anchors_eval.npy` / `.json` | Exact per-face anchor labels used (65,607 faces) |
| `barong_manual_labels.npy` | Exact per-face manual part labels used (0–12) |
| Anchor PNG layers | `Data/Anchors/Barong_{front,back,left,right}_anchors.png` (the draft layers; byte-identical to those used) |

Run:
```
python arcareka_eval.py --mesh "Data/Model/Barong Clean.obj" --anchors-dir Data/Anchors \
  --anchors-npy barong_anchors_eval.npy --manual barong_manual_labels.npy
```

Face ids: index into the OBJ faces as loaded by `trimesh.load(path, force="mesh", process=False)`. `barong_anchors_eval.npy` values: 0–12 = anchor index (order below), −1 = seen in at least one view but unpainted, −2 = hidden in all four views.

## Reproduced results (re-run 2026-12-15)

| | Plain spectral | Anchor-guided | Manual |
|---|---|---|---|
| Anchor area cut, trim 0 / 3 / 6 (%) | 25.12 / 20.07 / 16.74 | 8.05 / 3.93 / 3.64 | 19.15 / 8.94 / 3.77 |
| Anchors split (>5%), trim 0 / 3 / 6 | 10 / 8 / 5 | 3 / 1 / 1 | 10 / 8 / 3 |
| Anchors scored, trim 0 / 3 / 6 | 13 / 13 / **12** | 13 / 13 / **12** | 13 / 13 / **12** |
| ARI vs manual | 0.4892 | 0.6669 | – |
| Boundary F1 vs manual | 0.5161 | 0.6501 | – |
| Smallest part (% area) | 3.15 | 2.68 | 1.00 |

**Note for the manuscript:** at trim 6 only 12 anchors are scored. The genital anchor (157 faces) has fewer than 20 faces left after 6 erosion rings and is skipped. Table 4's "Anchors split (of 13)" should read "of 12" at trim 6.

## Anchor face counts (back-projection of the draft layers)

left wing 8292 · right wing 8835 · head (face/mask) 2830 · hair / mane 7086 · necklace 1132 · left hand 1369 · right hand 495 · left leg 1947 · right leg 1955 · tail 2876 · genital 157 · upper base 7318 · lower base 5640.
Unpainted but seen: 11,859 faces; never seen: 3,816 faces. Coverage: 94.18% of faces, 88.49% of area.

## Back-projection settings (answers to the build questions)

- **Colour match:** L1 distance, |ΔR| + |ΔG| + |ΔB| < 30, against the key colour.
- **Alpha:** used; a pixel counts only if alpha > 128. Unpainted pixels are transparent.
- **Visibility:** painter's algorithm, not a z-buffer. Faces are sorted by `np.argsort(mean vertex depth along the view axis × depth sign)` (numpy default quicksort, not stable) and drawn back to front with matplotlib `PolyCollection`, `antialiased=False`, `edgecolors='none'`. Depth = the mean of the three vertices' coordinates (equivalent to the centroid).
- **Rendering / pixel mapping:** matplotlib Agg, figure size px/200 in at 200 dpi, one axes filling the figure `[0,0,1,1]`, axis off, `xlim = extent[0:2]`, `ylim = extent[2:4]`. Row 0 of the buffer is the top of the image (max Y), so y is flipped. Pixel-centre or corner sampling is whatever Agg rasterisation does; it was not set explicitly.
- **Face id encoding:** RGB = id + 1 (24-bit), passed as floats /255; decoded ids > n_faces are set to 0.
- **Votes:** one vote per visible pixel per view, summed over the four views, with one extra "unpainted" column. Ties are broken by `np.argmax` (lowest index; anchors come before "unpainted", in key order).
- **Cleanup after voting:** none. No smoothing, island removal or largest-component step.
- **Extent:** bounding box ± 0.03; width 2000 px; height = int(2000 × y-span / x-span).

## Segmentation settings

- Edge weights as in spec Section 4 (η = 0.2 convex / 1.0 concave; d = 0.5·dgeo/mean + 0.5·dang/(mean + 1e-12); w = exp(−d/mean d)).
- **Anchor cores:** erosion by 3 rings, but by **1 ring for the anchors named genital, necklace and right hand** (fixed by name in the evaluation, not by a size threshold).
- Must-link × 50. Bridges: 3 nearest neighbours by `cKDTree.query(k=4)` (self excluded) where connected components differ, weight = mean(w) of the (post-must-link) weights, then `A.maximum(A.T)`.
- `SpectralClustering(13, affinity='precomputed', assign_labels='cluster_qr', random_state=0)`; `eigen_solver` left at the default (None).

## Environment

Python 3.13.18; numpy 2.5.3; scipy 1.18.1; scikit-learn 1.9.1; trimesh 5.2.3; matplotlib 3.11.2; Pillow 13.0.0. Cloud container, x86_64, 2 CPU cores.
Runtime on 65,607 faces: plain spectral 1.3 s, anchor-guided 1.0 s (graph build + clustering); back-projection of four views 10.8 s.

## Manual labels

Not bit-reproducible. The original run sampled surface points without a seed (60,000 ICP points; max(3000, faces/10) per part for label transfer). Use `barong_manual_labels.npy`. Recorded fit: scale 100.042, ICP median distance 0.61% of the bounding-box diagonal, transfer distance median 0.0066 (99th percentile 0.018). Part order = object order in `Barong Segmented.obj`.
