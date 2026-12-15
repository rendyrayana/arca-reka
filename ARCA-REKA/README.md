# ARCA-REKA

Anchor-guided segmentation tool. A designer marks the culturally significant features (anchors) of a
scanned artifact. The tool then computes the K-part segmentation automatically, without cutting
through those marks.

## Backend (M1)

```
python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt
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
