"""Manual-label transfer used for the Barong evaluation: the designer's 13 printed parts
(Blender OBJ, x0.01 scale) are registered onto the clean scan and each scan face takes
the label of the nearest part.

NOT bit-reproducible: the original run used unseeded random surface sampling
(trimesh .sample) for both the ICP source points and the label-transfer points.
The labels actually used in the evaluation are saved as barong_manual_labels.npy;
use that file. This script documents the procedure (a seed is added here so future
runs are repeatable, but they will not match the saved file face-for-face).

Original run: ICP median distance 0.0084 (0.61% of bbox diagonal 1.388), 95th pct 0.0678;
label-transfer distance median 0.0066, 99th pct 0.0180; face counts per part:
[1919, 1052, 8967, 2157, 5866, 3017, 3326, 2358, 5436, 8630, 9386, 2338, 11155].
"""
import sys
import numpy as np, trimesh
from scipy.spatial import cKDTree

def align_and_transfer(clean_path, seg_path, seed=0):
    np.random.seed(seed)                                   # original run: no seed
    clean = trimesh.load(clean_path, force='mesh', process=False)
    scene = trimesh.load(seg_path, split_object=True, group_material=False, process=False)
    parts = [scene.geometry[k] for k in scene.geometry]   # part index = order in the OBJ
    allp = trimesh.util.concatenate(parts)
    s = np.median(clean.extents / allp.extents)           # 100.042 for Barong
    T0 = np.eye(4); T0[:3, :3] *= s; T0[:3, 3] = clean.bounds.mean(0) - s * allp.bounds.mean(0)
    src = allp.sample(60000)
    M, _, _ = trimesh.registration.icp(trimesh.transform_points(src, T0), clean, max_iterations=60,
                                       threshold=1e-7, scale=True, reflection=False)
    T = M @ T0
    pts, lab = [], []
    for i, p in enumerate(parts):
        q = trimesh.transform_points(p.sample(max(3000, len(p.faces) // 10)), T)
        pts.append(q); lab.append(np.full(len(q), i))
    pts, lab = np.vstack(pts), np.concatenate(lab)
    d, ii = cKDTree(pts).query(clean.triangles_center)
    return lab[ii], d

if __name__ == '__main__':
    labels, d = align_and_transfer(sys.argv[1], sys.argv[2])
    print('faces per part', np.bincount(labels).tolist(), 'median dist', np.median(d))
    np.save(sys.argv[3] if len(sys.argv) > 3 else 'manual_labels_rerun.npy', labels)
