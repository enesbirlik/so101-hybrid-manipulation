#!/usr/bin/env python3
"""Run the sock and cube detector on a saved top camera image and write an annotated overlay.

    python3 table_objects_image.py IMAGE [--reference EMPTY.jpg] [--out OVERLAY.jpg]
        [--joints pan,lift,elbow,wrist,roll,gripper]        # deg: cut the arm out by its model as well
        [--drift-from CALIB.npz [--write-calibration NEW.yaml]]

--drift-from: an image of the calibration (a top_camera_held_calib.py .npz, or a picture). Says how far the
camera has turned since; with --write-calibration the turned calibration goes to NEW.yaml. It never touches
config/top_camera.yaml: that file is measured, and changing it is the user's decision.

The camera frames show a home: keep the overlays out of the repository.
"""

import argparse
import os

import cv2
import numpy as np
import yaml

import cube_detection as cd
import table_objects as to
from camera_drift import camera_drift, corrected_rotation

CONFIG = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "config")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def config_file(name):
    path = os.path.join(CONFIG, name)
    if not os.path.exists(path):                 # installed
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory("so101_perception"), "config", name)
    return path


def quaternion(R):
    """Rotation matrix -> x, y, z, w."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--reference")
    ap.add_argument("--out")
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--joints")
    ap.add_argument("--drift-from")
    ap.add_argument("--write-calibration")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    path = a.calibration or config_file("top_camera.yaml")
    with open(path) as f:
        calib = yaml.safe_load(f)
    cam = to.Camera.from_calibration(calib, img.shape[1])

    if a.drift_from:
        if a.drift_from.endswith(".npz"):
            then = np.load(a.drift_from)["images"][0]
        else:
            then = cv2.imread(a.drift_from, cv2.IMREAD_GRAYSCALE)
        d = camera_drift(then, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cam.K)
        if d is None:
            raise SystemExit("too few points in common with the calibration image")
        now = to.Camera(cam.K, corrected_rotation(cam.R, d), cam.t)
        print(f"camera turned {d.degrees:.2f} deg since the calibration image (x {np.degrees(d.rotvec[0]):+.2f}, "
              f"y {np.degrees(d.rotvec[1]):+.2f}, z {np.degrees(d.rotvec[2]):+.2f}; {d.points} points, "
              f"{d.residual_px:.2f} px; image moved {d.shift_px[0]:+.1f}, {d.shift_px[1]:+.1f} px)"
              + ("" if d.reliable else "  NOT RELIABLE"))
        for xy in ((0.20, 0.0), (0.20, 0.15), (0.20, -0.15), (0.28, 0.0)):
            px, _ = now.project([[*xy, 0.015]])
            ray = cam.R @ np.linalg.inv(cam.K) @ [*px[0], 1.0]
            seen = cam.t + ray * (0.015 - cam.t[2]) / ray[2]
            print(f"  an object at x {xy[0] * 100:.0f} y {xy[1] * 100:+.0f} cm is placed "
                  f"{(seen[0] - xy[0]) * 1000:+.1f}, {(seen[1] - xy[1]) * 1000:+.1f} mm off by the old calibration")
        if a.write_calibration:
            q = quaternion(now.R)
            new = dict(calib)               # the detection below still uses the calibration given
            new["rotation"] = {k: round(float(v), 6) for k, v in zip("xyzw", q)}
            new["method"] = f"{calib.get('method', '')}; turned {d.degrees:.2f} deg by table_objects_image.py --drift-from"
            with open(a.write_calibration, "w") as f:
                yaml.safe_dump(new, f, sort_keys=False)
            print(f"wrote {a.write_calibration}")

    det = to.TableObjectDetector(calib, cd.load_cube_geometry(config_file("cubes_wood_tags.yaml")),
                                 reference=cv2.imread(a.reference) if a.reference else None)
    arm = None
    if a.joints:
        import xacro
        from ament_index_python.packages import get_package_share_directory
        from arm_mask import ArmModel
        urdf = xacro.process_file(os.path.join(get_package_share_directory("so101_description"), "urdf", "so101.urdf.xacro"))
        q = dict(zip(JOINTS, np.radians([float(v) for v in a.joints.split(",")])))
        arm = ArmModel(urdf.toxml()).mask(q, to.Camera.from_calibration(calib, img.shape[1]), img.shape, margin_px=8)
    r = det.detect(img, arm=arm)
    for e in r.cubes:
        print(f"cube_{e.cube}: x {e.centre[0] * 100:.1f} y {e.centre[1] * 100:.1f} z {e.centre[2] * 100:.1f} cm, "
              f"yaw {np.degrees(e.yaw):+.0f} deg, confidence {e.confidence:.2f}")
    for i, s in enumerate(r.socks):
        print(f"sock {i + 1}: score {s.score:.2f}, {s.area_cm2:.0f} cm2" + (", maybe two" if s.maybe_two else "")
              + (", partly hidden" if s.occluded else ""))
        for name, g in zip(("best", "second"), s.grasps):
            print(f"  {name}: x {g.xy[0] * 100:.1f} y {g.xy[1] * 100:.1f} cm (radius {np.hypot(*g.xy) * 100:.1f}), "
                  f"jaws close along {np.degrees(g.yaw):+.0f} deg, fabric {g.width * 1000:.0f} mm, {g.score:.2f}"
                  + (", pinch from above" if g.pinch else ""))
    if a.out:
        cv2.imwrite(a.out, to.draw(img, det, r))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
