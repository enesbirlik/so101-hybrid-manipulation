#!/usr/bin/env python3
"""Convex decomposition (CoACD) of the jaw meshes for MuJoCo, cached in ~/so101_data/sim/collision.

MuJoCo collides a mesh as its convex hull; the hull of a jaw fills the space the cube goes into and
pushes it out. CoACD splits each jaw into convex parts that keep the inner faces (~1 min per mesh).
    ~/.venvs/mujoco/bin/python so101_sim/scripts/make_collision.py [--force]
"""

import argparse
import os
import sys

import coacd
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from so101_sim.scene import CACHE  # noqa: E402

MESHES = ["pg_finger_scoop_left", "pg_finger_scoop_right", "pg_body"]   # the two fingers; the body on gripper_link


def mesh_dir():
    if os.environ.get("SO101_DESCRIPTION_DIR"):
        return os.path.join(os.environ["SO101_DESCRIPTION_DIR"], "meshes")
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("so101_description"), "meshes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.03, help="CoACD concavity threshold (smaller: more parts)")
    a = ap.parse_args()
    out = CACHE / "collision"
    os.makedirs(out, exist_ok=True)
    for name in MESHES:
        if not a.force and any(p.name.startswith(name + "_") for p in out.iterdir()):
            print(f"{name}: cached")
            continue
        for old in out.glob(f"{name}_*.stl"):
            old.unlink()
        mesh = trimesh.load(os.path.join(mesh_dir(), name + ".stl"))
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=a.threshold,
                                max_convex_hull=16, preprocess_resolution=60)
        for i, (v, f) in enumerate(parts):
            trimesh.Trimesh(v, f).export(str(out / f"{name}_{i:02d}.stl"))
        print(f"{name}: {len(parts)} parts")


if __name__ == "__main__":
    main()
