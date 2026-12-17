#!/usr/bin/env python3
"""Pose and focal length of the fixed top camera from the ArUco cubes the wrist camera tracks.

    ros2 launch so101_moveit_config demo.launch.py use_mock_hardware:=false camera:=true cubes:=tags \\
        top_camera:=true
    python3 so101_perception/scripts/top_camera_calib.py --scan            # writes config/top_camera.yaml

Needs the cubes on the table, seen by both cameras, and the arm at the LOOK pose. --scan turns only
shoulder_pan at the LOOK height (the other joints stay where they are; it refuses when the arm is not
at LOOK) so the wrist camera tracks every cube; without it the cubes /cubes/tracked has now are used.

How: ArUco markers in the top image (DICT_4X4_100, one id per cube, the same sticker on every face) are
matched to the tracked cube poses. Each marker is one of the cube's top or four side faces, turned by one
of four quarter turns: starting from a rough guess of the mount, every marker takes the face and turn
that projects best, the pose is solved again from all corners, and markers far off the fit are dropped
(a cube the wrist camera placed wrong). The focal length is swept and the best fit kept; no lens
distortion (the C270's is small at 640x360). The first fit of 2026-12-15 put the arm's TF frames onto
the arm in the image (--overlay saves that picture to ~/so101_data, never into the repo).

The camera sits where --guess says roughly (eye and look-at point, m, base_link): planar scenes have a
mirrored second solution, and the guess picks the right one.
"""
import argparse
import itertools
import json
import math
import os
import time

import cv2
import numpy as np
import yaml

EDGE, MARKER = 0.030, 0.020
LOOK = (0.0, -74.3, 41.4, 90.0, -85.0)     # deg, pick_place overview0
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FRAMES = ["base_link", "shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link",
          "gripper_frame_link"]


def faces(c):
    """(centre, u, v) of the top and the 4 side faces of an upright cube (x, y, z, yaw)."""
    x, y, z, yaw = c
    ex = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    ey = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    o = np.array([x, y, z])
    out = [(o + ez * EDGE / 2, ex, ey)]
    for nrm, u in ((ex, ey), (-ex, -ey), (ey, -ex), (-ey, ex)):
        out.append((o + nrm * EDGE / 2, u, ez))
    return out


def corners3d(face, rot):
    c, u, v = face
    sq = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
    sq = sq[rot:] + sq[:rot]
    return np.array([c + (a * u + b * v) * MARKER / 2 for a, b in sq])


def K_of(f, w, h):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def look_at_R(eye, at):
    """base_link -> camera rotation (rows: camera x right, y down, z forward), no roll."""
    zc = (at - eye) / np.linalg.norm(at - eye)
    xc = np.cross(zc, [0, 0, 1.0])
    xc /= np.linalg.norm(xc)
    return np.vstack([xc, np.cross(zc, xc), zc])


def solve(img, cubes, guess, focals):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    if hasattr(cv2.aruco, "ArucoDetector"):                  # OpenCV >= 4.7
        cs, ids, _ = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers(g)
    else:                                                    # Ubuntu 24.04's 4.6
        cs, ids, _ = cv2.aruco.detectMarkers(g, dic, parameters=cv2.aruco.DetectorParameters_create())
    if ids is None:
        raise SystemExit("no ArUco marker in the top camera image")
    h, w = g.shape
    obs = [(int(i), c.reshape(4, 2)) for c, i in zip(cs, ids.ravel()) if f"cube_{int(i)}" in cubes]
    known = sorted({i for i, _ in obs})
    if len(known) < 4:
        raise SystemExit(f"only {len(known)} cubes both tracked and seen by the top camera; need 4+")
    eye0, at0 = np.array(guess[:3]), np.array(guess[3:])
    R0 = look_at_R(eye0, at0)
    best = None
    for f in focals:
        K = K_of(f, w, h)
        P = np.array([cubes[f"cube_{i}"][:3] for i in known])
        p = np.array([np.mean([c.mean(0) for j, c in obs if j == i], 0) for i in known])
        rv, _ = cv2.Rodrigues(R0)
        ok, rv, tv = cv2.solvePnP(P, p, K, None, rv, (-R0 @ eye0).reshape(3, 1), useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        for _ in range(3):
            P3, p2 = [], []
            for i, c in obs:
                fs = faces(cubes[f"cube_{i}"])
                cand = []
                for fi, rot in itertools.product(range(5), range(4)):
                    X = corners3d(fs[fi], rot)
                    q, _ = cv2.projectPoints(X, rv, tv, K, None)
                    cand.append((np.linalg.norm(q.reshape(4, 2) - c, axis=1).mean(), X))
                P3.append(min(cand, key=lambda t: t[0])[1])
                p2.append(c)
            q_all = [cv2.projectPoints(X, rv, tv, K, None)[0].reshape(4, 2) for X in P3]
            e_m = np.array([np.linalg.norm(q - c, axis=1).mean() for q, c in zip(q_all, p2)])
            keep = e_m <= max(3.0, 3 * np.median(e_m))
            P3 = np.concatenate([X for X, k in zip(P3, keep) if k])
            p2 = np.concatenate([c for c, k in zip(p2, keep) if k])
            ok, rv, tv = cv2.solvePnP(P3, p2, K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        q, _ = cv2.projectPoints(P3, rv, tv, K, None)
        err = np.linalg.norm(q.reshape(-1, 2) - p2, axis=1)
        if best is None or np.median(err) < best["median"]:
            best = dict(median=float(np.median(err)), max=float(err.max()), f=float(f), rv=rv, tv=tv,
                        points=len(p2), markers=len(obs), cubes=len(known), w=w, h=h)
    return best


def quat_xyzw(Rm):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    t = np.trace(Rm)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return [(Rm[2, 1] - Rm[1, 2]) / s, (Rm[0, 2] - Rm[2, 0]) / s, (Rm[1, 0] - Rm[0, 1]) / s, 0.25 * s]
    i = int(np.argmax(np.diag(Rm)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + Rm[i, i] - Rm[j, j] - Rm[k, k]) * 2
    q = [0.0, 0.0, 0.0, (Rm[k, j] - Rm[j, k]) / s]
    q[i] = 0.25 * s
    q[j] = (Rm[j, i] + Rm[i, j]) / s
    q[k] = (Rm[k, i] + Rm[i, k]) / s
    return q


def grab(scan, seconds=1.5):
    import rclpy
    import tf2_ros
    from builtin_interfaces.msg import Duration
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from vision_msgs.msg import Detection3DArray

    rclpy.init()
    n = rclpy.create_node("top_camera_calib")
    tb = tf2_ros.Buffer()
    tf2_ros.TransformListener(tb, n)
    tracked, imgs, js = {}, [], {}

    def on_tr(m):
        for d in m.detections:
            if d.results:
                p, o = d.bbox.center.position, d.bbox.center.orientation
                tracked.setdefault(d.results[0].hypothesis.class_id, []).append(
                    (p.x, p.y, p.z, 2 * math.atan2(o.z, o.w)))

    def on_img(m):
        if len(imgs) < 10:
            imgs.append(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy())

    n.create_subscription(Detection3DArray, "/cubes/tracked", on_tr, 10)
    n.create_subscription(Image, "/top_camera/image_raw", on_img, qos_profile_sensor_data)
    n.create_subscription(JointState, "/joint_states", lambda m: js.update(zip(m.name, m.position)), 10)
    pub = n.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)

    def spin(s):
        t = time.time()
        while time.time() - t < s:
            rclpy.spin_once(n, timeout_sec=0.05)

    t0 = time.time()
    while not js and time.time() - t0 < 5.0:        # discovery
        spin(0.2)
    if scan:
        if not js:
            raise SystemExit("no /joint_states")
        look = [math.radians(v) for v in LOOK]
        off = max(abs(js[j] - v) for j, v in zip(ARM[1:], look[1:]))
        if off > math.radians(8):
            raise SystemExit(f"the arm is {math.degrees(off):.0f} deg away from the LOOK height: press LOOK first")
        for pan in (15, 30, -20, -35, 0):          # only the base turns
            pub.publish(JointTrajectory(joint_names=ARM, points=[JointTrajectoryPoint(
                positions=[math.radians(pan)] + look[1:], time_from_start=Duration(sec=2))]))
            spin(5.0)
    else:
        spin(seconds)
    imgs.clear()
    spin(seconds)
    if not imgs:
        raise SystemExit("no image on /top_camera/image_raw")
    img = np.median(np.stack(imgs), 0).astype(np.uint8)
    cubes = {}
    for k, v in tracked.items():
        a = np.array(v)
        yaw = float(np.median((a[:, 3] + math.pi / 4) % (math.pi / 2) - math.pi / 4))
        cubes[k] = [float(np.median(a[:, 0])), float(np.median(a[:, 1])), float(np.median(a[:, 2])), yaw]
    frames = {}
    for fr in FRAMES:
        try:
            t = tb.lookup_transform("base_link", fr, rclpy.time.Time()).transform.translation
            frames[fr] = [t.x, t.y, t.z]
        except tf2_ros.TransformException:
            pass
    n.destroy_node()
    rclpy.try_shutdown()
    return img, cubes, frames


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", action="store_true", help="turn the base at the LOOK height to track every cube")
    ap.add_argument("--guess", default="0.55,-0.6,0.55,0.15,0.2,0",
                    help="rough eye and look-at point of the camera, m (front right of the arm)")
    ap.add_argument("--focal", default="500:1100:10", help="focal sweep at the published size, px (lo:hi:step)")
    ap.add_argument("--out", default=os.path.join(here, "..", "config", "top_camera.yaml"))
    ap.add_argument("--overlay", action="store_true", help="also save the image with the arm's TF frames drawn in")
    a = ap.parse_args()

    img, cubes, frames = grab(a.scan)
    lo, hi, st = (float(v) for v in a.focal.split(":"))
    b = solve(img, cubes, [float(v) for v in a.guess.split(",")], np.arange(lo, hi + st / 2, st))
    R, _ = cv2.Rodrigues(b["rv"])
    eye = (-R.T @ b["tv"]).ravel()
    Rc = R.T                                          # camera axes in base_link
    axis = Rc[:, 2]
    vert = np.array([0, 0, 1.0]) - axis * axis[2]
    vert /= np.linalg.norm(vert)
    up_img = -Rc[:, 1]
    roll = math.degrees(math.atan2(np.dot(np.cross(vert, up_img), axis), np.dot(vert, up_img)))
    at = eye + axis * (-eye[2] / axis[2])
    fovy = math.degrees(2 * math.atan(b["h"] / 2 / b["f"]))
    print(f"{b['markers']} markers on {b['cubes']} cubes, {b['points']} corners kept; reprojection median "
          f"{b['median']:.2f} px, max {b['max']:.2f} px")
    print(f"f {b['f']:.0f} px at {b['w']}x{b['h']} (vertical fov {fovy:.1f} deg); eye {np.round(eye, 3).tolist()} m, "
          f"looks at {np.round(at, 3).tolist()} on the table, roll {roll:.1f} deg")
    doc = {
        "measured": time.strftime("%Y-%m-%d"),
        "method": "so101_perception/scripts/top_camera_calib.py (ArUco cubes tracked by the wrist camera)",
        "image_width": b["w"], "image_height": b["h"],
        "camera_matrix": {"rows": 3, "cols": 3, "data": K_of(b["f"], b["w"], b["h"]).ravel().tolist()},
        "distortion_model": "none",
        "reprojection_px": {"median": round(b["median"], 2), "max": round(b["max"], 2), "corners": b["points"]},
        "parent_frame": "base_link", "child_frame": "top_camera_optical_frame",
        "translation": dict(zip("xyz", (round(float(v), 4) for v in eye))),
        "rotation": dict(zip("xyzw", (round(float(v), 6) for v in quat_xyzw(Rc)))),
        "sim": {"top_camera": ",".join(f"{v:.4f}" for v in list(eye) + list(at)),
                "top_roll_deg": round(roll, 2), "top_fovy_deg": round(fovy, 2), "top_size": f"{b['w']}x{b['h']}"},
    }
    out = os.path.abspath(a.out)
    with open(out, "w") as f:
        f.write("# Fixed top camera (Logitech C270): intrinsics at the published size and pose in base_link.\n"
                "# Measured, not edited by hand: run the script again after moving the camera.\n")
        yaml.safe_dump(doc, f, sort_keys=False)
    print(f"written {out}")
    if a.overlay and frames:
        K = K_of(b["f"], b["w"], b["h"])
        q, _ = cv2.projectPoints(np.array(list(frames.values())), b["rv"], b["tv"], K, None)
        q = q.reshape(-1, 2)
        vis = img.copy()
        for p0, p1 in zip(q[:-1], q[1:]):
            cv2.line(vis, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (255, 0, 255), 2)
        for p in q:
            cv2.circle(vis, tuple(int(v) for v in p), 4, (0, 255, 255), -1)
        png = os.path.expanduser("~/so101_data/top_camera_overlay.jpg")   # a room picture: not in the repo
        cv2.imwrite(png, vis)
        print(f"overlay {png}")


if __name__ == "__main__":
    main()
