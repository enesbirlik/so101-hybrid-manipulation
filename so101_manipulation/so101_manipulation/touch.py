#!/usr/bin/env python3
"""Feel for the surface without a camera: the closed jaws go straight down until they touch, then up again.

    so101_touch 24 0                  # one point [cm, base_link]
    so101_touch 18 0  24 0  29 0 --repeat 2

Contact = shoulder_lift and elbow_flex fall behind their commands faster than they do in free air. The height is that
of the lowest point of the hand by the MEASURED joints when that rise began (at the stop the arm has already
flexed 2-3 mm further). The arm never commands more than --below-mm under the
expected surface, so a missed contact ends there with a gentle push.

Heights are good to a few mm (play and flex under load are not in the encoders): for finding a surface
or an object's top, not for calibrating table_z (that comes from the ruler). Raw data: ~/so101_data/touch/.
MOVES THE REAL ARM. Run it only while the pick node is idle (checked); keep cubes 5 cm away."""
import argparse
import json
import math
import os
import threading
import time

import numpy as np

JOINTS = ["shoulder_lift", "elbow_flex"]


class ContactRise:
    """Contact from the tracking lags of a steady descent: the table pushes shoulder_lift and elbow_flex
    behind their commands together, so the signal is the SUM of the two (signed), and contact is a rise of
    more than `limit_deg` over its median `far_s`..`near_s` ago, `n` samples in a row. Compared with a
    moment ago, not with the start: far out the shoulder sticks and turns round on the way down, and its lag
    creeps by 0.8 deg/s in free air (contact: ~2 deg/s; read as contact 13 mm up, 2026-12-22)."""

    def __init__(self, limit_deg=0.65, skip_s=0.3, far_s=0.6, near_s=0.3, n=3):
        self.limit, self.skip_s, self.far_s, self.near_s, self.n = limit_deg, skip_s, far_s, near_s, n
        self.t, self.x, self.hits, self.rise = [], [], 0, 0.0

    def update(self, t, lift_deg, elbow_deg):
        """t [s] since the descent began -> contact?"""
        self.t.append(t)
        self.x.append(lift_deg + elbow_deg)
        if t < self.skip_s + self.far_s:
            return False
        a = np.array(self.t)
        before = np.array(self.x)[(a >= t - self.far_s) & (a <= t - self.near_s)]
        if not len(before):
            return False
        self.rise = float(np.median(self.x[-3:]) - np.median(before))
        self.hits = self.hits + 1 if self.rise > self.limit else 0
        return self.hits >= self.n


def onset(t, lag, last_s=1.0):
    """Index of the sample where the lag signal (up to the stop) began to climb: the best fit of a straight
    line (free air, with its drift) with one bend, over the last `last_s`."""
    t, lag = np.asarray(t, float), np.asarray(lag, float)
    first = int(np.searchsorted(t, t[-1] - last_s))
    best = (np.inf, len(t) - 1)
    for k in range(first + 5, len(t) - 3):
        A = np.column_stack([np.ones(len(t) - first), t[first:], np.maximum(0.0, t[first:] - t[k])])
        x, *_ = np.linalg.lstsq(A, lag[first:], rcond=None)
        e = float(np.sum((A @ x - lag[first:]) ** 2))
        if e < best[0]:
            best = (e, k)
    return best[1]


def descent(planner, model, xy, start_h, end_h, grip, step=0.004):
    """Joint poses straight down over xy, jaws vertical; heights are the hand's lowest point's."""
    poses, prev = [], None
    for h in np.arange(start_h, end_h - 1e-6, -step):
        r = planner.solve(np.asarray(xy, float), float(h), None, grip, 0.5, vertical_weight=1.0,
                          roll_hint=0.0 if prev is None else prev[4], seeds=None if prev is None else [prev],
                          roll_weight=0.05)
        if r.pos_err_mm > 3.0 or r.tilt_deg > 25.0:
            raise SystemExit(f"no vertical descent at ({xy[0] * 100:.0f}, {xy[1] * 100:.0f}) cm: off {r.pos_err_mm:.0f} mm, "
                             f"lean {r.tilt_deg:.0f} deg at {h * 100:.1f} cm")
        prev = r.q
        poses.append(np.asarray(r.q, float))
    return poses


TRAVEL_H, TRAVEL_MIN = 0.07, 0.04     # m: between points the hand is this high, and never lower (cubes: 3 cm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xy", type=float, nargs="+", help="x y [x y ...] in cm")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--surface-mm", type=float, default=0.0, help="expected height of the surface above the table")
    ap.add_argument("--from-cm", type=float, default=4.5, help="the descent starts this high above it")
    ap.add_argument("--below-mm", type=float, default=12.0, help="how far under the expected surface it may be commanded")
    ap.add_argument("--speed-mm-s", type=float, default=20.0)
    ap.add_argument("--limit-deg", type=float, default=0.65, help="lag rise that counts as contact")
    ap.add_argument("--dry-run", action="store_true", help="plan only")
    a = ap.parse_args()
    if len(a.xy) % 2:
        raise SystemExit("give x y pairs")
    points = np.array(a.xy).reshape(-1, 2) / 100
    from .grasp import GraspPlanner
    from .kinematics import ArmModel
    model, grip = ArmModel(), math.radians(3.0)
    planner = GraspPlanner(model)
    plans = [descent(planner, model, xy, a.surface_mm / 1000 + a.from_cm / 100, (a.surface_mm - a.below_mm) / 1000, grip) for xy in points]
    high = [descent(planner, model, xy, max(TRAVEL_H, a.surface_mm / 1000 + 0.05), max(TRAVEL_H, a.surface_mm / 1000 + 0.05),
                    grip)[0] for xy in points]
    print(f"{len(points)} point(s) planned", flush=True)
    if a.dry_run:
        return

    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String
    from .arm_owner import ArmOwner
    from .motion import Motion
    rclpy.init()
    node, node_state = rclpy.create_node("so101_touch"), {}
    node.create_subscription(String, "/cube_pick_place/state", lambda m: node_state.update(json.loads(m.data)),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    owner, motion = ArmOwner(node), Motion(node, ReentrantCallbackGroup())
    ex = MultiThreadedExecutor(3)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    out, results = [], []

    def go(points_, speed=None, times=None, **kw):
        r = motion.run("arm", points_, speed, times, **kw)
        if not r.ok and not r.stopped:
            raise SystemExit(f"arm: {r.error}")
        return r

    try:
        if not motion.ready():
            raise SystemExit("no joint states or controllers (is the control stack running?)")
        time.sleep(1.5)                  # the pick node's latched state
        if node_state.get("state", "idle") != "idle" or node_state.get("held"):
            raise SystemExit("the pick node is busy or holds a cube: not moving the arm")
        if taken := owner.taken_after_discovery():
            raise SystemExit(f"{taken}: not moving the arm")
        for k in range(a.repeat):
            for xy, poses, over in zip(points, plans, high):
                q = np.asarray(motion.q_arm())
                if model.path_clearance(q, over, grip) < TRAVEL_MIN:
                    raise SystemExit("the way to the point comes too close to the table: go to LOOK first")
                go([over], 0.6)
                go([poses[0]], 0.4)
                motion.run("gripper", [[grip]], times=[0.5])
                bias = motion.trim_arm(poses[0])
                watch, log = ContactRise(limit_deg=a.limit_deg), []
                step_s = 0.004 / (a.speed_mm_s / 1000)
                t0 = time.monotonic()

                def monitor(samples):
                    hit = False
                    for s in samples:
                        lags = [math.degrees(s.ref[j] - s.fb[j]) for j in JOINTS]
                        log.append([s.t - t0] + lags + [s.fb[j] for j in motion.joints["arm"]])
                        hit = hit or watch.update(s.t - t0, *lags)
                    return hit

                r = go(poses[1:], times=[step_s * (i + 1) for i in range(len(poses) - 1)], monitor=monitor,
                       settle=False, bias=bias, through=True)
                h = stop = float(np.median([model.lowest(row[-5:], grip)[1] for row in log[-3:]]))
                if r.stopped:
                    h = model.lowest(log[onset([row[0] for row in log], [row[1] + row[2] for row in log])][-5:], grip)[1]
                time.sleep(0.1)
                i = int(np.argmin([abs(model.lowest(p, grip)[1] - stop) for p in poses]))
                go(poses[:i][::-1] or [poses[0]], 0.15, through=True)
                go([over], 0.4)
                results.append(h if r.stopped else math.nan)
                out.append({"xy": xy.tolist(), "contact": bool(r.stopped), "height_mm": h * 1000, "stop_mm": stop * 1000, "rise": watch.rise, "log": log})
                print(f"({xy[0] * 100:.0f}, {xy[1] * 100:.0f}) cm: " + (
                    f"contact at {h * 1000:+.1f} mm (lag +{watch.rise:.1f} deg, stopped at {stop * 1000:+.1f})" if r.stopped else
                    f"NO contact down to {h * 1000:+.1f} mm"), flush=True)
        H = np.array(results).reshape(a.repeat, -1) * 1000
        if a.repeat > 1:
            print("spread per point [mm]: " + ", ".join(f"{np.ptp(c):.1f}" for c in H.T))
        if np.isfinite(H).any():
            print(f"heights over the table (model): mean {np.nanmean(H):+.1f} mm, {np.nanmin(H):+.1f} .. {np.nanmax(H):+.1f}")
    finally:
        if out:
            d = os.path.expanduser("~/so101_data/touch")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, time.strftime("%Y%m%d_%H%M%S") + ".json"), "w") as f:
                json.dump(out, f)
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
