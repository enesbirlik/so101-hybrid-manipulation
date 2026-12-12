#!/usr/bin/env python3
"""Render the wrist camera at the LOOK pose and run the real cube detector on the frame.

Pass: every cube in view is found where the scene put it (a few mm, a degree or two). Run in the
MuJoCo venv with ROS sourced (xacro, ament index):
    MUJOCO_GL=egl ~/.venvs/mujoco/bin/python so101_sim/scripts/check_camera.py [--save out.jpg]
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from so101_sim import camera, scene  # noqa: E402

PERCEPTION = get_package_share_directory("so101_perception")
sys.path.insert(0, os.path.join(PERCEPTION, "..", "..", "lib", "so101_perception"))
import cube_detection as cd  # noqa: E402

LOOK_DEG = [0.0, -74.3, 41.4, 90.0, -85.0]   # fast_pick.LOOK_DEG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="")
    ap.add_argument("--fovy", type=float, default=90.0)
    a = ap.parse_args()

    cfg = os.path.join(PERCEPTION, "config")
    hand_eye = yaml.safe_load(open(os.path.join(cfg, "wrist_camera_hand_eye.yaml")))
    urdf = scene.resolve_packages(scene.urdf_from_xacro())
    cubes = [scene.Cube(0, 0.22, -0.05, math.radians(10)), scene.Cube(1, 0.26, 0.04, math.radians(-25)),
             scene.Cube(2, 0.18, 0.06, 0.0)]
    model, info = scene.build(urdf, cubes, hand_eye, camera_fovy_deg=a.fovy)
    sim = scene.Sim(model)
    sim.set_joints(dict(zip(scene.ARM, np.radians(LOOK_DEG))) | {"gripper": 0.0})
    sim.step(0.3)
    K, D, size = camera.load_fisheye(os.path.join(cfg, "wrist_camera_fisheye.yaml"))
    cam = camera.FisheyeCamera(model, K, D, size)
    print(f"collision split: {info['split_collision']}, fisheye coverage {cam.coverage:.3f}")
    img = cam.render(sim.d)
    if a.save:
        cv2.imwrite(a.save, img)

    det = cd.MarkerDetector().detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    print("markers:", sorted(i for i, _ in det))
    R_wc, t_wc = scene.optical_pose(model, sim.d)
    est = cd.cube_estimates(cd.marker_poses(det, K, D), R_wc, t_wc, table_z=0.0)
    worst = 0.0
    for e in est:
        truth, yaw, _ = sim.cube_pose(f"cube_{e.cube}")
        dxy = np.linalg.norm(e.centre[:2] - truth[:2]) * 1000
        dyaw = math.degrees((e.yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)
        worst = max(worst, dxy)
        print(f"cube_{e.cube}: est ({e.centre[0]*100:.1f}, {e.centre[1]*100:.1f}) cm yaw {math.degrees(e.yaw):.1f} | "
              f"truth ({truth[0]*100:.1f}, {truth[1]*100:.1f}) yaw {math.degrees(yaw):.1f} | err {dxy:.1f} mm {dyaw:+.1f} deg, "
              f"faces {len(e.faces)}, reproj {e.reproj_px:.2f} px")
    cam.close()
    if not est:
        sys.exit("no cube found")
    print(f"worst centre error {worst:.1f} mm")


if __name__ == "__main__":
    main()
