"""Mesh loading. Always process=False so face ids match the evaluation."""
import trimesh


def load_mesh(path):
    return trimesh.load(str(path), process=False, force="mesh")
