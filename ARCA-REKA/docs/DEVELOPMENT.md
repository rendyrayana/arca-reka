# ARCA-REKA

Anchor-guided segmentation tool. A designer marks the culturally significant features (anchors) of a
scanned artifact. The tool then computes the K-part segmentation automatically, without cutting
through those marks.

## Backend (M1)

```
# Python 3.13 (3.9 is ~300x slower on spectral clustering, same labels)
uv venv --python 3.13 .venv && VIRTUAL_ENV=.venv uv pip install -r backend/requirements.txt
cd backend && ../.venv/bin/python scripts/m1_barong.py "/path/to/JVAD/Data"
```

- `arca/evalref.py`: a byte-identical copy of the paper's evaluation code (`Data/Eval/arcareka_eval.py`).
  All the maths comes from here, so the tool and the paper agree.
- `arca/segment.py`: works with any anchor list. Each anchor's core rings use its override if one is set
  (Barong: 1 ring for genital, necklace and right hand), else 1 ring for anchors under 500 faces and 3 otherwise.
- `arca/backproject.py`: four-view back-projection with the evaluation's rules.
- `arca/metrics.py`: R1 (trims 0/3/6), smallest part, ARI and boundary F1 against manual labels.
- Outputs go to `out/barong/`: `anchors.json`, `labels.json`, `report.md`.

Data is read-only and never written.

## Web app (M2)

```
cd backend && ../.venv/bin/python -m uvicorn arca.api:app --port 8765
```
Open http://localhost:8765. It loads the scan and its saved anchors. Set K and press Segment
(about 0.7 s for Barong). You can switch between the anchor and part views and export
anchors.json, labels.json and a coloured PLY.

## Painting anchors (M3)

- **+ New anchor** adds an anchor and switches to the Brush. Click a row to make it the active anchor.
  Click a name to rename it, the swatch to recolour it, ● to hide or show it and × to delete it.
- **Brush (B)** and **Eraser (E)**: left-drag paints. The brush spreads only over connected surface within
  its radius, so it doesn't bleed through thin parts. Right-drag rotates, `[` and `]` change the size,
  ⌘/Ctrl+Z undoes and Shift+⌘/Ctrl+Z redoes.
- **Don't paint over other anchors** is on by default.
- **Timer (⏱):** counts time spent in Brush or Eraser mode while the tab is visible. It is saved as
  `paint_seconds` in anchors.json (for manuscript Section 7.4).

## Four-view painting (M4)

**View → Four views** shows orthographic Front, Back, Left and Right pictures, laid out as in spec Section 5.
- **Pictures and layers:** the grey pictures come from `Data/Anchors/<Stem>_<view>.png` if they exist,
  otherwise they are rendered. **Load draft layers** loads the artifact's `*_anchors.png` files.
- **Painting:** the brush paints flat, fully opaque anchor colours with no antialiasing, in the colour of the
  active anchor. It uses the same size slider and keys as the 3D brush. The wheel zooms and right-drag pans.
- **Project to mesh** sends all four layers to the backend, which back-projects them with the evaluation's
  rules (painter's-order face-id buffer, L1 < 30, alpha > 128). The result reports coverage, and faces
  never seen stay unanchored and are listed as `unseen_faces` in anchors.json.
  For Barong's draft layers this gives 94.2% / 88.5% coverage and matches `barong_anchors_eval.npy`
  on all but 3 faces (differences come from the matplotlib version).
- **Save PNGs** downloads the four layers.

## Figure 6 (M5)

- **View → Side by side** shows anchors (left) and parts (right) with one shared camera. This is the
  default view after segmenting.
- **Camera buttons** (bottom left): Front, Back, Left, Right and ¾.
- **Figure panel:**
  - outline thickness in screen pixels;
  - panel text scale (100–175%);
  - **Figure mode**, which hides help text, file buttons and the camera bar;
  - **Save 3D view PNG** at ×2–×4 resolution, with pane titles and the part legend drawn into the image.
- **Legibility at print size:** text size in pt = label px ÷ (image px per mm) ÷ 0.353.
  Labels in the saved PNG are 3.2% of the image height. For example, a 3000 × 2460 export printed
  170 mm wide has 79 px labels at 17.6 px/mm, which is about 12.7 pt (the legend is about 10 pt).
  The 8 pt minimum holds for the legend down to about 135 mm print width (titles: about 110 mm).

## Workflow UI

The app follows the designer's three steps, shown in the top bar (keys 1, 2, 3):

1. **Mark anchors:** the anchor list comes first. Click a row to make it active, double-click to rename,
   and hover to highlight it on the model. Each row has buttons to show it on the model, hide it and
   delete it. Painting tools (rotate, brush, eraser, undo, redo) float on the left of the view, and a
   brush bar at the top shows the active anchor and the size. *Paint on* switches between the 3D model
   and the four views.
2. **Segment:** set the number of parts (11–14 recommended) and press Segment. The result card says
   how many anchors stayed whole and lists each anchor as *whole*, *cut x%* or *too small to score*;
   click one to fly to it. The paper's R1 table is under *Evaluation details*.
3. **Review & export:** Anchors, Parts or Side by side; Explode; outline width; exports; figure image
   and figure mode.

**Autosave:** anchors, the active anchor, K, the painting timer and four-view layers are saved to
`out/sessions/<scan>/` as you work, and on page close. Reloading restores them. *More options → Start over*
keeps the old session as a backup folder. Deleting anchors, clearing a view, importing and resetting
the timer show an **Undo** toast instead of a confirmation dialog. Press **?** for shortcuts.

## 3D print kit

**Workflow:** 1 Mark anchors → 2 Segment → 3 Fill (closed solid parts; Cuts: follow anchors, flat anchor-safe, flat whole planes, or smooth) → 4 Joints (pegs, optional) → 5 Export (STL zip / 3MF, data files, figure image).

**Joints** (`backend/arca/pegs.py`) work on any filled kit: for each pair of touching parts it finds the shared face, uses its mean normal as the peg axis and places the peg where the face is widest; the larger part gets the peg, the smaller one a socket with the chosen clearance. A peg is kept only where the socket keeps a 1.2 mm wall inside its part; shared faces over 400 mm² get a second peg so parts can't twist. Barong, 11 anchors, whole planes: 26 pegs on 20 of 23 touching pairs in about 2 s.

**Cuts: Flat (default).** `backend/arca/flatcut.py` cuts the closed solid with planes, one at a time. Each plane is fitted to the boundary between two segmented parts, then tilted (up to 40°) and shifted to minimise segmentation mismatch plus 6× the anchor area it cuts; each side must keep at least one whole segmented part. A piece is left whole when no cut stays under 5% anchor cut and 12% mismatch, so the kit can have fewer than K parts. Every cut face is flat, so parts glue flush and slide apart along the plane normal. Barong, K=13, eval anchors: 11 parts in about 9 s, ARI 0.78 against the segmentation, 6.1% of anchor area cut. The older smooth mode below is still available under Cuts.

*Review & export → 3D print* turns the segmentation into parts you can print and assemble.

- **Solid parts.** The segmentation labels the surface, so the inside has to be split too. The scan
  is closed into one solid, each interior point goes to the part whose surface is nearest, and the
  solid is cut along those borders with exact mesh booleans (manifold3d). The outer surface keeps the
  scan's full detail. The hidden faces where two parts meet are **one shared smooth surface**
  (rounded over 1.5 / 3 / 5 mm, setting *Inner faces*), so the two sides mate closely. Thin strands
  where three parts meet are folded into a neighbour, and every part comes out in one piece.
  **Next to an anchor the cut is not smoothed**: it follows the segmentation's seam exactly, so the
  kit cuts no more of any anchor than the segmentation does (checked on Barong: every anchor within
  0.3 percentage points of the segmentation).
- **Joints.** For each touching pair, a round peg grows out of the bigger part and a socket
  (peg + clearance) is cut into the smaller one, at the point of their shared face with the most room.
  The peg is up to 8 mm across and is sized so the peg and a 1.2 mm socket wall stay inside the model
  and clear of other parts. Pairs that only touch along a thin strip get no joint; the panel lists why.
- **Settings.** Model height (default 200 mm), joints on or off, fit (0.1 / 0.2 / 0.3 mm clearance), inner-face smoothing.
- **Export.** STL per part in a ZIP (with a README listing every joint and part size) or one 3MF with
  named parts. Units are millimetres.
- *Show solid parts* swaps the Parts view to the printable solids, which also explode.

On Barong at K = 13: 13 closed one-piece parts, 30 joints, about 784 cm³ at 200 mm, built in about 11 s.
Flat planar cuts were tried and dropped: on Barong only 11 of 37 contacts could be flat without
crossing an anchor or splitting a part, because most contacts wrap around limbs. The segmentation and the paper's numbers are unchanged; the kit only reads the labels.
