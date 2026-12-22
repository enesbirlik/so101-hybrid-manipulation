#!/usr/bin/env python3
"""Pose and focal length of the fixed top camera from a cube the ARM HOLDS, without the wrist camera.

    python3 top_camera_held_calib.py collect OUT.npz [--poses 16]     # MOVES THE ARM, cube in the jaws
    python3 top_camera_held_calib.py solve OUT.npz --rough ROUGH.json [--write]

collect: the arm holds a stickered wooden cube and visits poses in the air over the work area
(>= 6 cm clear of the table, the held cube counted in, no folded poses). At rest in each one the
measured joints and the markers in the camera image are saved, plus the cubes standing on the table.

solve: unknowns are the camera pose, its focal length, how the cube sits in the jaws (6 numbers, so the
grip need not be known) and x, y, yaw of every cube standing on the table. The arm's forward
kinematics fixes position and scale; the standing cubes are upright at table height and fix the tilt.
The marker is the same on all faces, turned any way, so every marker takes the face and quarter turn
that projects best, re-chosen in every round. --rough is a first camera pose, good to a few cm.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import top_camera_calib as tc  # noqa: E402

W, H = 1280, 720
EDGE = tc.EDGE
DEVICE = "/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_200901010001-video-index0"
F_SPEC = 1411.0           # px at 1280: the C270's 55 deg diagonal view (data sheet); the prior of the focal length
ARM_NOISE_PX = 4.0       # the arm's own error (2-4 mm) in the image; the standing cubes are ~1 px


def K_of(f):
    return tc.K_of(f, W, H)


def project(P, cam, f):
    return cv2.projectPoints(np.asarray(P, float).reshape(-1, 3), cam[:3], cam[3:6], K_of(f), None)[0].reshape(-1, 2)


def detect(gray):
    A = cv2.aruco
    p = A.DetectorParameters_create() if hasattr(A, "DetectorParameters_create") else A.DetectorParameters()
    p.cornerRefinementMethod, p.cornerRefinementWinSize = A.CORNER_REFINE_SUBPIX, 3
    d = A.getPredefinedDictionary(A.DICT_4X4_100)
    c, i = (A.ArucoDetector(d, p).detectMarkers(gray) if hasattr(A, "ArucoDetector")
            else A.detectMarkers(gray, d, parameters=p))[:2]
    return [] if i is None else [(int(k), x.reshape(4, 2).astype(float)) for k, x in zip(i.ravel(), c)]


def held_faces():
    """24 marker placements (6 faces x 4 quarter turns) as 4x3 corners in the cube's own frame."""
    out = [tc.corners3d(f, r) for f in tc.faces((0, 0, 0, 0)) for r in range(4)]
    ex, ey, ez = np.eye(3)
    return np.array(out + [tc.corners3d((-ez * EDGE / 2, ex, -ey), r) for r in range(4)])


HELD = held_faces()


def table_faces(c, z):
    return np.array([tc.corners3d(f, r) for f in tc.faces((c[0], c[1], z, c[2])) for r in range(4)])


def held_world(T_hand, g):
    """The 24 placements in base_link; g = rotation vector + position of the cube in the hand frame."""
    P = HELD.reshape(-1, 3) @ cv2.Rodrigues(np.asarray(g[:3], float))[0].T + g[3:6]
    return (P @ T_hand[:3, :3].T + T_hand[:3, 3]).reshape(-1, 4, 3)


def best(P24, c, cam, f):
    q = project(P24, cam, f).reshape(-1, 4, 2)
    e = np.linalg.norm(q - c, axis=2).mean(1)
    return int(np.argmin(e))


def ground(px, cam, f, z):
    R = cv2.Rodrigues(np.asarray(cam[:3], float))[0]
    d, o = R.T @ np.linalg.inv(K_of(f)) @ np.r_[px, 1.0], -R.T @ cam[3:6]
    return (o + d * (z - o[2]) / d[2])[:2]


def init_table(obs, cam, f, z):
    out = {}
    for i in sorted({i for i, _ in obs}):
        cs = [c for j, c in obs if j == i]
        xy, b = ground(np.mean([c.mean(0) for c in cs], 0), cam, f, z), None
        for yaw, dx, dy in itertools.product(np.radians(np.arange(-45, 45, 7.5)), (-.015, 0, .015), (-.015, 0, .015)):
            P = table_faces((xy[0] + dx, xy[1] + dy, yaw), z)
            q = project(P, cam, f).reshape(-1, 4, 2)
            e = sum(np.linalg.norm(q - c, axis=2).mean(1).min() for c in cs)
            if b is None or e < b[0]:
                b = (e, (xy[0] + dx, xy[1] + dy, yaw))
        out[i] = b[1]
    return out


def init_grip(T, held, cam, f):
    """Cube in the hand from single markers: IPPE pose -> cube centre behind the face; the frame of
    one marker serves as the cube's frame (any of its 24 turns is as good). Best-scoring candidate."""
    R_bc, half = cv2.Rodrigues(np.asarray(cam[:3], float))[0], EDGE / 2
    sq = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * tc.MARKER / 2
    cand = []
    for k, c in held:
        n, rs, ts, _ = cv2.solvePnPGeneric(sq, c.reshape(-1, 1, 2), K_of(f), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        for r, t in zip(rs, ts):
            Rc = cv2.Rodrigues(r)[0]
            Rw, pw = R_bc.T @ Rc, R_bc.T @ (Rc @ [0, 0, -half] + t.ravel() - cam[3:6])
            Rh = T[k][:3, :3].T
            cand.append(np.r_[cv2.Rodrigues(Rh @ Rw)[0].ravel(), Rh @ (pw - T[k][:3, 3])])
    centre = np.median([g[3:6] for g in cand], 0)

    def score(g):
        g = np.r_[g[:3], centre]
        return np.median([np.linalg.norm(project(held_world(T[k], g), cam, f).reshape(-1, 4, 2) - c, axis=2).mean(1).min()
                          for k, c in held])
    return np.r_[min(cand, key=score)[:3], centre]


def solve(T, held, table, table_z, cam0, f0, rounds=6):
    """T: hand poses (4x4 in base_link); held: [(pose index, 4x2 corners)]; table: [(cube id, corners)]."""
    z, tab = table_z + EDGE / 2, init_table(table, cam0, f0, table_z + EDGE / 2)
    ids = sorted(tab)
    x = np.r_[cam0, math.log(f0), init_grip(T, held, cam0, f0), *[tab[i] for i in ids]]
    use = np.ones(len(held), bool)
    for it in range(rounds):
        cam, f = x[:6], math.exp(x[6])
        ah = [best(held_world(T[k], x[7:13]), c, cam, f) for k, c in held]
        at = [best(table_faces(x[13 + 3 * ids.index(i):][:3], z), c, cam, f) for i, c in table]

        def parts(v):
            cam, f = v[:6], math.exp(v[6])
            h = np.array([project(held_world(T[k], v[7:13])[a], cam, f) - c for (k, c), a in zip(held, ah)])
            t = np.array([project(table_faces(v[13 + 3 * ids.index(i):][:3], z)[a], cam, f) - c
                          for (i, c), a in zip(table, at)]).reshape(-1, 4, 2)
            return h, t

        def res(v):
            h, t = parts(v)
            return np.r_[(h[use] / ARM_NOISE_PX).ravel(), t.ravel() / max(1.0, len(table) / 6), (v[6] - math.log(F_SPEC)) / 0.03]
        x = least_squares(res, x, loss="soft_l1", x_scale="jac").x
        h, t = parts(x)
        eh, et = np.linalg.norm(h, axis=2).mean(1), np.linalg.norm(t, axis=2).mean(1)
        if it >= 2:
            use = eh <= max(10.0, 3 * np.median(eh))
    R = cv2.Rodrigues(x[:3])[0]
    f = math.exp(x[6])
    # how far the held cube's centre is from where the arm says, seen across the camera ray [mm]
    dist = [np.linalg.norm(R @ held_world(T[k], x[7:13]).mean((0, 1)) + x[3:6]) for k, _ in held]
    return dict(cam=x[:6], f=f, R=R, eye=-R.T @ x[3:6], grip=x[7:13], cubes={i: x[13 + 3 * n:][:3] for n, i in enumerate(ids)},
                held_px=eh, table_px=et, used=use, held_mm=eh * np.array(dist) / f * 1000)


# ------------------------------------------------------------------------------------ the arm
def sample_poses(model, grip, n, q0, seed=3, wanted=None):
    """n arm poses over the work area, each reachable from the one before (straight joint-space path)."""
    rng, D = np.random.default_rng(seed), math.radians
    lo, hi = np.array([-28, -50, -5, 20, -60.0]), np.array([28, 0, 35, 85, 60.0])
    from so101_manipulation.kinematics import within_limits
    good = []
    while len(good) < 6 * n:
        q = np.radians(rng.uniform(lo, hi))
        p = model.tip(q)
        if 0.16 < math.hypot(p[0], p[1]) < 0.33 and p[2] < 0.20 and not within_limits(list(q)) \
                and model.lowest_with_load(q, grip, 0.03) - model.table_z > 0.06 \
                and (wanted is None or wanted(q)):
            good.append(q)
    out, cur = [], np.asarray(q0)
    pts = []           # spread: farthest-point choice on joints + tip
    feat = np.array([np.r_[g / D(40), model.tip(g) / 0.08] for g in good])
    idx = [0]
    while len(idx) < n:
        idx.append(int(np.argmax(np.min(np.linalg.norm(feat[:, None] - feat[idx], axis=2), axis=1))))
    pts = [good[i] for i in idx]
    while pts:
        k = int(np.argmin([np.max(np.abs(p - cur)) for p in pts]))
        q = pts.pop(k)
        if model.path_clearance(list(cur), list(q), grip, 0.03) > 0.05:
            out.append(q)
            cur = q
    return out


def collect(a):
    import threading
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from ament_index_python.packages import get_package_prefix
    from sensor_msgs.msg import JointState
    from so101_manipulation.kinematics import ArmModel
    sys.path.insert(0, os.path.join(get_package_prefix("so101_bringup"), "lib", "so101_bringup"))
    import so101_gain_bench as gb
    model = ArmModel()
    cap = cv2.VideoCapture(a.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit("camera busy or missing (stop top_camera.launch.py first)")

    def image():
        F = []
        for k in range(9):                     # the first ones were buffered while the arm moved
            ok, f = cap.read()
            if ok and k >= 4:
                F.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        return np.median(np.stack(F), 0).astype(np.uint8)

    rclpy.init()
    n = gb.make_node()(camera=False)
    js = {}
    n.create_subscription(JointState, "/joint_states", lambda m: js.update(zip(m.name, m.position)), 10)
    ex = MultiThreadedExecutor(3)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    n.wait_state()
    time.sleep(0.5)
    grip = js["gripper"]
    q0 = [js[j] for j in gb.ARM]
    # first straight up from wherever the cube was lifted to, never lower than it hangs now
    up = gb.POSES["mid"]
    now = model.lowest_with_load(q0, grip, 0.03)
    if model.path_clearance(q0, up, grip, 0.03) < min(now, 0.05) - 0.005:
        raise SystemExit("no clear way up from here: lift the cube first")
    n.move_to(up, speed=0.4)
    wanted = None
    if a.seen_with:                       # a first solution tells which poses turn a marker to the camera
        w = json.load(open(a.seen_with))
        cam, eye, seen = np.array(w["cam"]), np.array(w["eye"]), np.array(w["seen"], int)

        def wanted(q):
            P = held_world(model.hand(q), w["grip"])[seen]
            m = P.mean(1)
            nrm = np.cross(P[:, 0] - P[:, 1], P[:, 2] - P[:, 1])
            nrm *= np.sign(np.einsum("ij,ij->i", nrm, m - held_world(model.hand(q), w["grip"]).mean((0, 1))))[:, None]
            c = np.einsum("ij,ij->i", nrm, eye - m) / np.linalg.norm(nrm, axis=1) / np.linalg.norm(eye - m, axis=1)
            px = project(m, cam, w["f"])
            inside = (px > 50).all(1) & (px[:, 0] < W - 50) & (px[:, 1] < H - 50)
            return bool((inside & (c > 0.5)).sum() >= min(2, len(seen)))
    poses = sample_poses(model, grip, a.poses, up, a.seed, wanted)
    if len(poses) < 8:
        raise SystemExit(f"only {len(poses)} safe poses found")
    print(f"{len(poses)} poses, gripper {math.degrees(grip):.1f} deg", flush=True)
    Q, M, imgs = [], [], []
    try:
        for q in poses:
            n.move_to(list(q), speed=0.8)
            time.sleep(0.5)
            if abs(js["gripper"] - grip) > math.radians(1.5):
                print("the jaws moved: cube lost, stopping")
                break
            img = image()
            Q.append([js[j] for j in gb.ARM])
            M.append(detect(img))
            imgs.append(img)
            print(f"  {len(Q):2d} {np.degrees(Q[-1]).round(0)}  markers {[i for i, _ in M[-1]]}", flush=True)
    finally:
        np.savez_compressed(a.file, q=np.array(Q), table_z=model.table_z, hand=np.array([model.hand(q) for q in Q]),
                            markers=json.dumps([[(i, c.tolist()) for i, c in m] for m in M]), images=np.array(imgs))
        print("saved", a.file)
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()


def do_solve(a):
    ds = [np.load(f) for f in a.file]
    d = {"hand": np.concatenate([x["hand"] for x in ds]), "table_z": ds[0]["table_z"]}
    M = [[(int(i), np.array(c)) for i, c in m] for x in ds for m in json.loads(str(x["markers"]))]
    held = [(k, c) for k, m in enumerate(M) for i, c in m if i == a.held]
    table = [(i, c) for m in M for i, c in m if i != a.held]
    rough = json.load(open(a.rough))
    r = solve(d["hand"], held, table, float(d["table_z"]), np.array(rough["x"]), rough["f"])
    print(f"held: {len(held)} markers in {len({k for k, _ in held})} poses, {int(r['used'].sum())} used, "
          f"median {np.median(r['held_px'][r['used']]):.1f} px = {np.median(r['held_mm'][r['used']]):.1f} mm, "
          f"max {r['held_mm'][r['used']].max():.1f} mm")
    print(f"table: {len(table)} markers, median {np.median(r['table_px']):.2f} px, max {np.max(r['table_px']):.2f} px")
    print(f"f {r['f']:.0f} px at {W}, eye {r['eye'].round(4)}")
    for k, v in r["cubes"].items():
        print(f"  cube_{k}: {v[0] * 100:.1f}, {v[1] * 100:.1f} cm, yaw {math.degrees(v[2]):.0f}")
    if a.save:
        seen = sorted({best(held_world(d["hand"][k], r["grip"]), c, r["cam"], r["f"]) for k, c in held})
        json.dump(dict(cam=r["cam"].tolist(), x=r["cam"].tolist(), f=r["f"], eye=r["eye"].tolist(), grip=r["grip"].tolist(), seen=seen), open(a.save, "w"))
        print("marker placements seen:", seen)
    # leave poses out: does the answer hold?
    ks = sorted({k for k, _ in held})
    pts = np.array([[x, y, 0.0] for x in (.18, .25, .32) for y in (-.12, 0, .12)])
    sh = []
    for part in (ks[::2], ks[1::2]):
        s = solve(d["hand"], [h for h in held if h[0] in part], table, float(d["table_z"]), r["cam"], r["f"])
        sh.append([ground(px, s["cam"], s["f"], 0.0) for px in project(pts, r["cam"], r["f"])])
    dd = np.linalg.norm(np.array(sh[0]) - np.array(sh[1]), axis=1) * 1000
    print(f"half-split check: the two halves of the poses place a table point {dd.mean():.1f} mm apart (max {dd.max():.1f})")
    if a.write:
        write(r, a.out)


def write(r, out):
    import yaml
    fs = r["f"] / 2
    doc = {"measured": time.strftime("%Y-%m-%d"), "method": "so101_perception/scripts/top_camera_held_calib.py (cube held by the arm)",
           "image_width": W // 2, "image_height": H // 2,
           "camera_matrix": {"rows": 3, "cols": 3, "data": tc.K_of(fs, W // 2, H // 2).ravel().tolist()},
           "distortion_model": "none",
           "reprojection_px": {"held_median": round(float(np.median(r["held_px"][r["used"]])), 2),
                               "table_median": round(float(np.median(r["table_px"])), 2)},
           "parent_frame": "base_link", "child_frame": "top_camera_optical_frame",
           "translation": dict(zip("xyz", (round(float(v), 4) for v in r["eye"]))),
           "rotation": dict(zip("xyzw", (round(float(v), 6) for v in tc.quat_xyzw(r["R"].T))))}
    with open(out, "w") as f:
        f.write("# Fixed top camera (Logitech C270): intrinsics at the published size and pose in base_link.\n"
                "# Measured, not edited by hand: run the script again after moving the camera.\n")
        yaml.safe_dump(doc, f, sort_keys=False)
    print("written", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("file")
    c.add_argument("--poses", type=int, default=16)
    c.add_argument("--seed", type=int, default=3)
    c.add_argument("--seen-with", help="solution file of an earlier solve: choose poses that show markers")
    c.add_argument("--device", default=DEVICE)
    s = sub.add_parser("solve")
    s.add_argument("file", nargs="+", help="collect files of ONE grip (the cube not re-grasped in between)")
    s.add_argument("--save", help="solution file for collect --seen-with")
    s.add_argument("--held", type=int, required=True, help="id of the cube in the jaws")
    s.add_argument("--rough", required=True, help='{"x": [rvec, tvec], "f": px at 1280}')
    s.add_argument("--write", action="store_true")
    s.add_argument("--out", default=os.path.expanduser("~/so101_data/top_camera.yaml"))
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else do_solve(a)


if __name__ == "__main__":
    main()
