# ARCA-REKA

> From 3D scan to anchor-safe print kit. A tool that splits scanned heritage artifacts into printable parts without cutting through the features that matter, then fills them as solids and adds peg joints.

<!-- demo video: edit this README on GitHub and drag the MP4 here; GitHub turns it into a user-attachments link -->

**[Project Page](https://rendyrayana.my.id/arca-reka/)** · [Rendy Rayana](https://rendyrayana.my.id)

## Overview

ARCA-REKA (*arca*: statue; *reka*: design) turns a 3D scan of a cultural artifact into a kit of parts that can be 3D-printed and reassembled. A designer or conservator first paints **anchors**, the features that must never be cut (a face, a hand, an ornament). The tool then segments the scan into K parts around those anchors, closes each part into a solid, adds peg-and-socket joints on the faces where parts meet, and exports a print-ready kit.

## Workflow

1. **Mark anchors:** paint the protected features on the 3D model, or on four orthographic views that are back-projected onto the mesh. *Clean & fill gaps* removes specks and grows the anchors until they cover the whole scan.
2. **Segment:** split the scan into K parts with anchor-aware spectral clustering. Anchors stay whole, and the result is shown next to the anchors in a side-by-side view.
3. **Fill:** turn every part into a closed, watertight solid at the chosen print height. Cuts can follow the anchor borders exactly, use flat planes that respect the anchors, use whole flat planes through the statue, or be smoothed.
4. **Joints:** add pegs on one part and matching sockets in its neighbour wherever two parts touch. Choose pegs per joint, size, shape (round, hexagon or square) and fit clearance. Pegs are placed only where the socket keeps a solid wall.
5. **Export:** the kit as STL (zip) or 3MF, plus anchors, labels, a coloured PLY and figure images.

## Features

- Anchor painting with brush and eraser, undo and redo, per-anchor colours and names, and a painting timer for user studies
- Four-view painting with back-projection to the mesh
- Anchor-aware segmentation with metrics: share of each anchor that is cut, smallest part, ARI and boundary F1 against manual labels
- Solid parts with four cut modes and a flatness setting
- Peg-and-socket joints on shared faces, with per-joint count, size, shape and fit
- Floating view bar: anchors, parts or side by side; surface or solid; explode; outline width
- Figure mode and high-resolution image export for papers

## Requirements

- Python 3.13 (3.9 works but spectral clustering is much slower)
- A modern browser with WebGL2

## Getting Started

ARCA-REKA runs locally: a small Python server does the geometry, and the app opens in your browser.

```bash
git clone https://github.com/rendyrayana/arca-reka
cd arca-reka/ARCA-REKA
python3.13 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
```

Put your scans as `.obj` files in `ARCA-REKA/data/Model/`, then start the app:

```bash
.venv/bin/python -m uvicorn arca.api:app --app-dir backend --port 8765
```

Open `http://localhost:8765` and pick a scan from the menu at the top. Your anchors are saved automatically in `ARCA-REKA/out/`. To keep scans somewhere else, set `ARCA_DATA` to a folder that has a `Model/` subfolder. On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

Developer notes are in [ARCA-REKA/docs/DEVELOPMENT.md](ARCA-REKA/docs/DEVELOPMENT.md).

## Tech Stack

| Library / Tool | Role |
|---|---|
| [Three.js](https://threejs.org) | 3D view, painting, exploded and side-by-side views |
| [FastAPI](https://fastapi.tiangolo.com) | Local backend for segmentation and print kits |
| [trimesh](https://trimesh.org) | Mesh loading and analysis |
| [scikit-learn](https://scikit-learn.org) / [SciPy](https://scipy.org) | Spectral clustering, graphs, k-d trees |
| [manifold3d](https://github.com/elalish/manifold) | Solid booleans for cuts, pegs and sockets |
| [scikit-image](https://scikit-image.org) | Voxel surfaces for smooth cuts |

## Status

Research software accompanying a paper on anchor-guided segmentation of cultural artifacts for 3D printing. Feedback and issues welcome.

## License

[MIT](LICENSE)

## Links

- **Project Page:** [rendyrayana.my.id/arca-reka](https://rendyrayana.my.id/arca-reka/)
- **GitHub:** [github.com/rendyrayana/arca-reka](https://github.com/rendyrayana/arca-reka)
- **More projects:** [rendyrayana.my.id](https://rendyrayana.my.id)
