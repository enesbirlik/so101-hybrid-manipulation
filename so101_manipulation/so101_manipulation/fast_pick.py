#!/usr/bin/env python3
"""One-shot fast pick and place (no refine, no hover trim, no contact zone): about 3 s.

    so101_fast_pick 53 22 -14            # cube_53 -> (22, -14) cm, base_link
    so101_fast_pick 53 22 -14 --scale 2  # the same chain at half speed

The arm goes to the LOOK pose first (not timed) and takes a fresh detection of the cube. Then one
timed chain: straight to the cube's hover and on down to the grasp, close when the MEASURED joints
have arrived, lift as soon as the jaws have stopped, check the grip on the way, carry, put down,
open, up. A grip check that fails stops the carry: the arm goes back up and opens (no cube dragged
across the table).

What the pick node does and this skips: the close-up refine, the hover trim, the contact watch in
the descent, the soft close, clutter checks. Use it on a clear table with known cubes; it is a
demonstration of the speed the arm has, not a replacement for the pick node.
MOVES THE REAL ARM. Run it only while the pick node is idle (checked)."""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LOOK_DEG = [0.0, -74.3, 41.4, 90.0, -85.0]   # the pick node's overview0


def finite_difference_velocities(points, times):
    """Velocities for a JointTrajectory through `points` (first = the present pose at t 0) at `times`:
    central differences inside, zero at the end, so the controller's spline does not stop at the
    inner points."""
    P = [np.asarray(p, float) for p in points]
    T = list(times)
    v = []
    for k in range(1, len(P)):
        if k == len(P) - 1:
            v.append(np.zeros_like(P[k]))
        else:
            v.append((P[k + 1] - P[k - 1]) / (T[k + 1] - T[k - 1]))
    return v


BIAS_FILE = os.path.expanduser("~/.local/state/so101_fast_pick/bias.json")


def bias_at(points, xy, power=2.0):
    """Static joint error to add to a command near table point `xy` [m]: inverse-distance weighted over
    the calibration points [{"xy": [x, y], "err": [5 rad]}] (the nearest one alone when it is < 5 mm)."""
    if not points:
        return np.zeros(len(ARM))
    xy = np.asarray(xy, float)
    d = np.array([np.linalg.norm(np.asarray(p["xy"]) - xy) for p in points])
    errs = np.array([p["err"] for p in points], float)
    if d.min() < 0.005:
        return errs[int(d.argmin())]
    w = 1.0 / d ** power
    return (w[:, None] * errs).sum(0) / w.sum()


def calibration_grid():
    """Table points [m] for --calibrate: where cubes are usually picked and put."""
    return [(x, y) for x in (0.17, 0.21, 0.25, 0.29) for y in (-0.12, 0.0, 0.12)]


def retreat_times(heights, total_s, slow=1.0, clear_h=0.035):
    """When each pose of the retreat after a release is due [s]: evenly spread over total_s, the legs that start
    with the jaw tips lower than clear_h taking `slow` times as long. heights: tip height of the release pose and
    of every retreat pose [m].
    Going up at full speed the wrist trails the command by 2-4.5 deg, the lift and the elbow by 1-2 deg the other
    way: the commanded tip rises straight up, the measured one swings 5-10 mm forward while it is still beside
    the cube, and the fixed jaw pushes the cube (MuJoCo + SO101SimServo, 2026-12-24)."""
    n = len(heights) - 1
    dt = [total_s / n * (slow if heights[k] < clear_h else 1.0) for k in range(n)]
    return [sum(dt[:k + 1]) for k in range(n)]


def grip_held(measured_deg, hold_deg, margin_deg=2.0):
    """Empty jaws stop about 1 deg above their command (servo deadband); a cube keeps them well
    above it (30 mm wooden cube: ~12 deg at a hold command of ~8.5)."""
    return measured_deg > hold_deg + margin_deg


def grip_state(measured_deg, hold_deg, max_deg=13.5, margin_deg=2.0):
    """'empty', 'held', or 'skewed': jaws stopped wider than a square grip of the cube allows (30 mm cube
    held face to face: 11.6-12.9 deg). A cube caught across an edge stopped the jaws at 14.8 deg
    and fell out in the carry, 2 of 3 times (2026-12-11)."""
    if not grip_held(measured_deg, hold_deg, margin_deg):
        return "empty"
    return "skewed" if measured_deg > max_deg else "held"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cube", nargs="?", help="cube number or cube_<k>")
    ap.add_argument("x", type=float, nargs="?", help="place x, cm")
    ap.add_argument("y", type=float, nargs="?", help="place y, cm")
    ap.add_argument("--calibrate", action="store_true",
                    help="measure the arm's static error over a grid of table points 5 cm up (not over cubes: "
                         "the path is checked) and save it; the fast chain adds it to its commands")
    ap.add_argument("--no-bias", action="store_true", help="ignore the saved calibration")
    ap.add_argument("--scale", type=float, default=1.0, help="time scale of the chain (2 = half speed)")
    ap.add_argument("--hold-deg", type=float, default=8.5, help="gripper command while holding (torque-limited)")
    ap.add_argument("--open-deg", type=float, default=30.0)
    ap.add_argument("--torque", type=float, default=300.0, help="gripper torque limit during the grasp, 0.1 %%")
    ap.add_argument("--hover-deg", type=float, default=2.0,
                    help="the descent starts once every joint is this near the hover pose and still")
    ap.add_argument("--arrive-deg", type=float, default=2.5, help="close / open when every arm joint is this near the pose")
    ap.add_argument("--max-grip-deg", type=float, default=13.5,
                    help="jaws stopped wider than this = the cube is caught across an edge (30 mm cube: 11.6-12.9 deg square)")
    ap.add_argument("--retries", type=int, default=1, help="new attempts (fresh LOOK detection) after a skewed grip")
    ap.add_argument("--release-back-mm", type=float, default=0.0,
                    help="the jaws back off this far toward the fixed jaw before rising off the placed cube. 4 mm "
                         "dragged the cube along with the fixed jaw by 10-21 mm in the fast chain; 0 gave 2-7 mm "
                         "(camera, cube in the jaws vs after the release, 2026-12-12)")
    ap.add_argument("--release-slow", type=float, default=1.0,
                    help="the hand leaves the placed cube this many times slower until the jaw tips are 3.5 cm up "
                         "(1 = as before). In sim the wrist's lag at full speed swings the fixed jaw into the cube; "
                         "to be measured on the real arm")
    ap.add_argument("--release-deg", type=float, default=20.0,
                    help="the hand leaves the placed cube only after the jaws opened this far")
    ap.add_argument("--closeup-s", type=float, default=0.6,
                    help="look at the cube again from the hover stop for up to this long and re-aim the descent "
                         "(0 = off). The LOOK estimate alone left the hand 1-1.5 cm off in 5 of 12 runs (2026-12-11)")
    ap.add_argument("--closeup-settle-s", type=float, default=0.12,
                    help="frames taken earlier than this after the hover stop are not used (motion blur)")
    ap.add_argument("--closeup-min-shift-mm", type=float, default=2.0, help="re-aim only when the close-up moved more")
    ap.add_argument("--clear-cm", type=float, default=6.5,
                    help="refuse a target with another cube's centre closer than this (the fixed jaw needs room "
                         "beside the cube: a neighbour 7 cm off got the placed cube dragged against it, 2026-12-12)")
    ap.add_argument("--probe-release", action="store_true",
                    help="debug: look at the cube on the table before opening the jaws (adds ~0.5 s)")
    ap.add_argument("--preclose-deg", type=float, default=0.0,
                    help="jaws close to this on the last part of the way down (0 = off). 20 (~40 mm, 5 mm each side of a "
                         "30 mm cube) saved ~0.3 s but, with the 5-9 mm position error of the untrimmed chain, landed a jaw on "
                         "the cube's edge: grips caught across an edge in most runs (2026-12-11)")
    a = ap.parse_args()
    S = a.scale
    if not a.calibrate and (a.cube is None or a.x is None or a.y is None):
        ap.error("cube, x and y are needed (or --calibrate)")
    cube = "" if a.cube is None else a.cube if a.cube.startswith("cube_") else f"cube_{a.cube}"

    import rclpy
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTrajectoryControllerState
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray, String
    from trajectory_msgs.msg import JointTrajectoryPoint
    from vision_msgs.msg import Detection3DArray

    from so101_manipulation.cube_tracker import cube_topics
    from so101_manipulation.grasp import GraspPlanner
    from so101_manipulation.kinematics import ArmModel

    rclpy.init()
    n = rclpy.create_node("so101_fast_pick")
    det, state, grip, node_state = {}, {}, {}, {}

    raw = {}
    frames = []     # per-frame detections of the cube: (wall time received, xy, yaw)

    def on_raw(m):
        for d in m.detections:
            if d.results and d.results[0].hypothesis.class_id == cube:
                p = d.results[0].pose.pose
                q = p.orientation
                xy, yaw = np.array([p.position.x, p.position.y]), 2 * math.atan2(q.z, q.w)
                raw.update(xy=xy, yaw=yaw, t=time.time())
                frames.append((time.time(), xy, yaw))
                del frames[:-40]

    others = {}     # every other tracked cube: name -> (xy, wall time)

    def on_tracked(m):
        """The detector's filtered track (what the pick node uses): a steadier yaw than one raw frame,
        whose side-face markers gave grips caught across an edge (2026-12-11)."""
        now = n.get_clock().now().nanoseconds * 1e-9
        for d in m.detections:
            if d.results and d.results[0].hypothesis.class_id != cube:
                p = d.results[0].pose.pose.position
                others[d.results[0].hypothesis.class_id] = (np.array([p.x, p.y]), time.time())
            if d.results and d.results[0].hypothesis.class_id == cube:
                age = now - (d.header.stamp.sec + d.header.stamp.nanosec * 1e-9)
                if age < 0.5:
                    p = d.results[0].pose.pose
                    q = p.orientation
                    det.update(xy=np.array([p.position.x, p.position.y]), yaw=2 * math.atan2(q.z, q.w),
                               t=time.time(), source="tracked")

    def on_js(m):
        if "gripper" in m.name:
            grip["deg"] = math.degrees(m.position[m.name.index("gripper")])

    tracked_topic, detections_topic, top = cube_topics(n)
    if top:
        a.closeup_s = 0.0      # the arm over the cube hides most of it from the top camera: no close-up
        print("no wrist camera: the top camera's cubes, no close-up", flush=True)
    n.create_subscription(Detection3DArray, tracked_topic, on_tracked, 10)
    n.create_subscription(Detection3DArray, detections_topic, on_raw, 10)
    n.create_subscription(JointState, "/joint_states", on_js, 50)
    n.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state",
                          lambda m: state.update(names=list(m.joint_names), q=list(m.feedback.positions)), 10)
    n.create_subscription(String, "/cube_pick_place/state", lambda m: node_state.update(json.loads(m.data)),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    arm = ActionClient(n, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
    grp = ActionClient(n, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")
    tq = n.create_publisher(Float64MultiArray, "/gripper_torque_controller/commands", 10)
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    def dur(t):
        return Duration(sec=int(t), nanosec=int((t % 1) * 1e9))

    def q_arm():
        return np.array(state["q"])[[state["names"].index(j) for j in ARM]]

    def arm_goal(points, times):
        P = [q_arm()] + [np.asarray(p, float) for p in points]
        T = [0.0] + list(times)
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = ARM
        for p, v, t in zip(P[1:], finite_difference_velocities(P, T), T[1:]):
            g.trajectory.points.append(JointTrajectoryPoint(positions=list(p), velocities=list(v), time_from_start=dur(t)))
        return arm.send_goal_async(g)

    def grip_to(deg, t):
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = ["gripper"]
        g.trajectory.points.append(JointTrajectoryPoint(positions=[math.radians(deg)], velocities=[0.0],
                                                        time_from_start=dur(t)))
        return grp.send_goal_async(g)

    def wait_done(fut, timeout=10.0):
        end = time.time() + timeout
        while not fut.done() and time.time() < end:
            time.sleep(0.005)
        if not fut.done():
            return "no answer"
        r = fut.result().get_result_async()
        while not r.done() and time.time() < end:
            time.sleep(0.005)
        return r.result().result.error_code if r.done() else "timeout"

    def arrive(target, tol_deg, tmax, still_deg=0.2, window=0.03):
        """the measured arm is within tol_deg of `target` AND has stopped (no joint moved more than
        still_deg for `window` s): closing / opening on a hand still settling put cubes 3-7 mm off"""
        end, last, t_still = time.time() + tmax, q_arm(), time.time()
        while time.time() < end:
            q = q_arm()
            if np.max(np.abs(np.degrees(q - last))) > still_deg:
                last, t_still = q, time.time()
            if np.max(np.abs(np.degrees(q - np.asarray(target)))) < tol_deg and time.time() - t_still >= window:
                return True
            time.sleep(0.003)
        return False

    def jaws_open(deg, tmax):
        """the measured gripper has opened to `deg` (the jaws are off the cube's faces)"""
        end = time.time() + tmax
        while time.time() < end:
            if grip.get("deg", 0.0) >= deg:
                return True
            time.sleep(0.005)
        return False

    def jaws_settled(tmax=0.5, still_deg=0.15, window=0.04):
        """the gripper has stopped moving (on the cube or on its command)"""
        end, last, t_last = time.time() + tmax, grip.get("deg", 0.0), time.time()
        while time.time() < end:
            time.sleep(0.005)
            g = grip.get("deg", 0.0)
            if abs(g - last) > still_deg:
                last, t_last = g, time.time()
            elif time.time() - t_last >= window and g < a.open_deg - 5.0:
                return True
        return False

    def close_up(since, tmax, agree_mm=3.0, n_min=2):
        """Median of the per-frame detections received after `since` once n_min of them agree within
        agree_mm (the tracked filter still holds the far view). None when the cube is not seen in time."""
        end = since + tmax
        while time.time() < end:
            obs = [(xy, yaw) for t, xy, yaw in list(frames) if t >= since]
            if len(obs) >= n_min:
                xs = np.array([o[0] for o in obs])
                med = np.median(xs, axis=0)
                if np.max(np.linalg.norm(xs - med, axis=1)) * 1000 <= agree_mm:
                    yaws = np.array([o[1] for o in obs])
                    # yaw mod 90 deg (square cube): average on the 4x circle
                    yaw = math.atan2(np.mean(np.sin(4 * yaws)), np.mean(np.cos(4 * yaws))) / 4
                    return med, yaw, len(obs)
            time.sleep(0.01)
        return None

    def calibrate():
        """Static error (plan - measured) at each grid point 5 cm up, approached from 8 cm like the descent."""
        from so101_manipulation.grasp import GraspPlanner
        from so101_manipulation.kinematics import ArmModel
        m = ArmModel()
        pl = GraspPlanner(m)
        grip_rad = math.radians(a.open_deg)
        wait_done(grip_to(a.open_deg, 0.4), 3)
        points, prev = [], q_arm()
        for xy in calibration_grid():
            hi = pl.solve(np.array(xy), 0.08, None, grip_rad, 0.5, roll_hint=0.0, roll_weight=0.05)
            lo = pl.solve(np.array(xy), 0.05, None, grip_rad, 0.5, roll_hint=hi.roll, seeds=[hi.q], roll_weight=0.05)
            if max(hi.pos_err_mm, lo.pos_err_mm) > 3.0:
                print(f"  ({xy[0] * 100:.0f}, {xy[1] * 100:.0f}) cm: out of reach, skipped", flush=True)
                continue
            if m.path_clearance(prev, hi.q, grip_rad) < 0.045:
                raise SystemExit(f"the path to ({xy[0] * 100:.0f}, {xy[1] * 100:.0f}) cm comes too low: stopped")
            T = max(1.0, float(np.max(np.abs(q_arm() - np.asarray(hi.q)))) / 0.6)
            wait_done(arm_goal([hi.q, lo.q], [T, T + 0.8]), T + 5)
            time.sleep(0.8)
            qs = []
            for _ in range(10):
                qs.append(q_arm())
                time.sleep(0.02)
            err = np.asarray(lo.q) - np.mean(qs, axis=0)
            err[4] = 0.0          # wrist_roll: no gravity load
            points.append({"xy": [round(xy[0], 3), round(xy[1], 3)], "err": [round(float(v), 5) for v in err]})
            print(f"  ({xy[0] * 100:.0f}, {xy[1] * 100:.0f}) cm: error lift {math.degrees(err[1]):+.2f} elbow "
                  f"{math.degrees(err[2]):+.2f} wrist {math.degrees(err[3]):+.2f} pan {math.degrees(err[0]):+.2f} deg",
                  flush=True)
            prev = lo.q
            wait_done(arm_goal([hi.q], [0.6]), 4)
            prev = hi.q
        look = np.radians(LOOK_DEG)
        wait_done(arm_goal([look], [max(1.5, float(np.max(np.abs(q_arm() - look))) / 0.8)]), 8)
        os.makedirs(os.path.dirname(BIAS_FILE), exist_ok=True)
        with open(BIAS_FILE, "w") as f:
            json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "height_m": 0.05, "points": points}, f, indent=1)
        worst = max((max(abs(math.degrees(v)) for v in p["err"]) for p in points), default=0.0)
        print(f"OK | {len(points)} points | largest error {worst:.2f} deg | saved {BIAS_FILE}", flush=True)
        return {"calibrated": len(points)}

    out = dict(cube=cube, target_cm=[a.x, a.y], scale=S)
    try:
        if not (arm.wait_for_server(5.0) and grp.wait_for_server(5.0)):
            raise SystemExit("trajectory controllers not available (is the stack running?)")
        t_end = time.time() + 3.0
        while "q" not in state and time.time() < t_end:
            time.sleep(0.02)
        t_end = time.time() + 2.0      # the pick node's latched state: checked before it arrived, a held
        while not node_state and time.time() < t_end:   # cube went unnoticed (2026-12-11)
            time.sleep(0.02)
        if node_state.get("state", "idle") != "idle":
            raise SystemExit(f"the pick node is busy ({node_state.get('action')}): not moving the arm")
        held = node_state.get("held") or node_state.get("holding")
        if held:
            # the camera sees a held cube as if it stood on the table: going for it opened the jaws
            # and dropped it (2026-12-11)
            raise SystemExit(f"the pick node holds {held}: place it first")
        if a.calibrate:
            out.update(calibrate(), ok=True)
            return
        bias_points = []
        if not a.no_bias and os.path.exists(BIAS_FILE):
            with open(BIAS_FILE) as f:
                bias_points = json.load(f).get("points", [])
        # --- LOOK and a fresh detection (not timed) ---
        look = np.radians(LOOK_DEG)
        if np.max(np.abs(np.degrees(q_arm() - look))) > 3.0:
            T = max(1.5, float(np.max(np.abs(q_arm() - look))) / 0.8)
            wait_done(arm_goal([look], [T]), T + 5)
        time.sleep(0.4)
        det.clear()
        t_end = time.time() + 3.0
        while ("t" not in det or time.time() - det["t"] > 0.3) and time.time() < t_end:
            time.sleep(0.02)
        if "xy" not in det and "xy" in raw and time.time() - raw["t"] < 1.0:
            det.update(raw, source="detections")
        if "xy" not in det:
            raise SystemExit(f"{cube} not seen from the LOOK pose")
        tgt = np.array([a.x, a.y]) / 100
        near = sorted((float(np.linalg.norm(xy - tgt)) * 100, k) for k, (xy, _) in others.items())
        if near and near[0][0] < a.clear_cm:
            raise SystemExit(f"target ({a.x}, {a.y}) cm is {near[0][0]:.1f} cm from {near[0][1]} "
                             f"(needs {a.clear_cm:.1f} cm): not placing there")
        m = ArmModel()
        pl = GraspPlanner(m)
        pick, why = pl.plan_cube(det["xy"], det["yaw"], math.radians(a.open_deg), hover_h=0.06, hover_min_h=0.05,
                                 grasp_h=0.011)
        if pick is None:
            raise SystemExit(f"no grasp for {cube}: {why}")
        place, why = pl.plan_cube(np.array([a.x, a.y]) / 100, 0.0, math.radians(a.hold_deg), hover_h=0.07,
                                  hover_min_h=0.05, grasp_h=0.015)
        if place is None:
            raise SystemExit(f"no place pose at ({a.x}, {a.y}) cm: {why}")
        c1 = m.path_clearance(q_arm(), pick.hover.q, math.radians(a.open_deg))
        c2 = m.path_clearance(pick.hover.q, place.hover.q, math.radians(a.hold_deg), 0.03)
        if c1 < 0.04 or c2 < 0.01:
            raise SystemExit(f"path too low (LOOK->hover {c1 * 100:.1f} cm, carry {c2 * 100:.1f} cm)")
        out["seen_cm"] = [round(float(v) * 100, 1) for v in det["xy"]]
        out["yaw_deg"] = round(math.degrees(det["yaw"]), 1)
        out["source"] = det.get("source")
        if "yaw" in raw:
            out["raw_yaw_deg"] = round(math.degrees(raw["yaw"]), 1)
        print(f"{cube} at ({out['seen_cm'][0]}, {out['seen_cm'][1]}) cm -> ({a.x}, {a.y}) cm", flush=True)
        tq.publish(Float64MultiArray(data=[a.torque]))
        log = []
        t0 = time.time()

        def mark(k):
            log.append((k, round(time.time() - t0, 2)))

        # the commands carry the calibrated static error (the targets of arrive() stay the plan's)
        b_pick, b_place = bias_at(bias_points, det["xy"]), bias_at(bias_points, np.array([a.x, a.y]) / 100)
        out["bias_deg"] = [round(float(v), 2) for v in np.degrees(b_pick)[:4]]
        # --- down to the cube ---
        down = [np.asarray(r.q) + b_pick for r in pick.descent]
        nd = len(down)
        grip_to(a.open_deg, 0.25 * S)
        # A real stop over the cube, then straight down. One spline through the hover cut the corner,
        # and with the servos trailing the reference at speed the hand came in on a slant and hit the
        # cube's near edge from above (seen by the user, 2026-12-11).
        arm_goal([pick.hover.q], [0.6 * S])
        arrive(pick.hover.q, a.hover_deg, 0.6 + S, window=0.02)
        mark("over cube")
        first = 0.3 * S / nd
        if a.closeup_s > 0:
            cu = close_up(time.time() + a.closeup_settle_s, a.closeup_settle_s + a.closeup_s)
            if cu is None:
                out["closeup"] = "not seen"
                mark("close-up: not seen")
            else:
                xy2, yaw2, nobs = cu
                shift = float(np.linalg.norm(xy2 - det["xy"]) * 1000)
                out["closeup"] = dict(cm=[round(float(v) * 100, 1) for v in xy2], shift_mm=round(shift, 1),
                                      yaw_deg=round(math.degrees(yaw2), 1), frames=nobs)
                dyaw = math.degrees((yaw2 - det["yaw"] + math.pi / 4) % (math.pi / 2) - math.pi / 4)
                out["closeup"]["dyaw_deg"] = round(dyaw, 1)
                if abs(dyaw) > 10.0:     # a side-face marker gives a wrong yaw: keep the LOOK one
                    yaw2 = det["yaw"]
                if a.closeup_min_shift_mm < shift <= 40.0:
                    re, why = pl.plan_cube(xy2, yaw2, math.radians(a.open_deg), hover_h=0.06, hover_min_h=0.05,
                                           grasp_h=0.011)
                    if re is not None:
                        pick = re
                        b_pick = bias_at(bias_points, xy2)
                        down = [np.asarray(r.q) + b_pick for r in pick.descent]
                        nd = len(down)
                        first = 0.3 * S / nd + 0.15 * S      # the hand also moves sideways on the first leg
                        out["closeup"]["reaimed"] = True
                    else:
                        out["closeup"]["why"] = why
                elif shift > 40.0:
                    raise SystemExit(f"close-up {shift:.0f} mm from the LOOK estimate: wrong cube or bad calibration")
                mark(f"close-up {shift:.1f} mm")
        arm_goal(down, [first + 0.3 * S * k / nd for k in range(nd)])
        if a.preclose_deg > 0:
            grip_to(max(a.preclose_deg, a.hold_deg), 0.25 * S)     # the jaws come in while the hand goes down
        time.sleep(0.2 * S)
        ok = arrive(pick.grasp.q, a.arrive_deg, 0.8)
        mark("at cube" if ok else "at cube (late)")
        grip_to(a.hold_deg, 0.15 * S)
        jaws_settled()
        mark("closed")
        # --- carry with a grip check on the way ---
        pdown = [np.asarray(r.q) + b_place for r in place.descent]
        npd = len(pdown)
        carry = arm_goal([pick.hover.q, place.hover.q], [0.25 * S, 0.75 * S])     # stops over the target
        time.sleep(0.2 * S)
        g = grip.get("deg", 0.0)
        out["grip_deg"] = round(g, 2)
        gs = grip_state(g, a.hold_deg, a.max_grip_deg)
        if gs == "skewed":
            # caught across an edge: put it back down where it was, let go, and try again from LOOK
            mark("SKEWED")
            arm_goal([pick.hover.q] + down, [0.25 * S] + [0.25 * S + 0.3 * S * (k + 1) / nd for k in range(nd)])
            arrive(pick.grasp.q, a.arrive_deg, 1.0 + S)
            grip_to(a.open_deg, 0.15 * S)
            jaws_open(a.release_deg, 0.6)
            up = pl.backed_retreat(pick, math.radians(a.open_deg), a.release_back_mm / 1000, 0.035)
            wait_done(arm_goal(up, [0.35 * S * (k + 1) / len(up) for k in range(len(up))]), 5)
            out.update(ok=False, regrip=True, why=f"jaws at {g:.1f} deg (> {a.max_grip_deg}): caught across an edge, "
                                                  "put back", steps=log)
            return
        if gs == "empty":
            mark("MISS")
            arm_goal([pick.hover.q], [0.3 * S])          # replaces the carry
            time.sleep(0.35 * S)
            wait_done(grip_to(a.open_deg, 0.2 * S), 3)
            out.update(ok=False, why=f"jaws at {g:.1f} deg after the close: nothing held", steps=log)
            return
        mark("held")
        arrive(place.hover.q, a.hover_deg, 0.8 + S, window=0.02)
        mark("over target")
        arm_goal(pdown, [0.3 * S * (k + 1) / npd for k in range(npd)])
        time.sleep(0.2 * S)
        ok = arrive(place.grasp.q, a.arrive_deg, 0.8 + 1.0 * S)
        mark("at target" if ok else "at target (late)")
        # where the cube is let go: between the jaw tips (measured joints), and which way the fixed jaw sits
        qr = q_arm()
        fx, mv = m.tips(qr, math.radians(grip.get("deg", a.hold_deg)))[1:]
        u = (fx - mv)[:2] / max(1e-9, float(np.linalg.norm((fx - mv)[:2])))
        out["release_gap_cm"] = [round(float(v) * 100, 2) for v in ((fx + mv) / 2)[:2]]
        out["fixed_jaw_dir"] = [round(float(v), 3) for v in u]
        # Release: the jaws must be clear of the cube before the hand moves, and the hand leaves straight
        # up along the descent line. Leaving at once, in one joint-space move, swept the half-open jaws
        # sideways and pushed the cube up to 1.4 cm off its target (user, 2026-12-11).
        if a.probe_release:      # debug: where the camera sees the cube while it still sits in the jaws
            seen = close_up(time.time() + 0.15, 1.0)
            out["held_seen_cm"] = None if seen is None else [round(float(v) * 100, 1) for v in seen[0]]
        grip_to(a.open_deg, 0.15 * S)
        opened = jaws_open(a.release_deg, 0.6)
        mark("released" if opened else "released (late)")
        up = pl.backed_retreat(place, math.radians(a.open_deg), a.release_back_mm / 1000, 0.035)
        hs = [float(m.tip(q)[2]) - m.table_z for q in [place.grasp.q] + up]
        code = wait_done(arm_goal(up, retreat_times(hs, 0.35 * S, a.release_slow)), 5)
        mark("done")
        out.update(ok=code == 0, total_s=log[-1][1], steps=log)
        # where the cube really stands, seen from above right after the release (not timed): tells a cube
        # pushed on the release apart from a LOOK estimate that is off at that spot
        if a.closeup_s > 0:
            seen = close_up(time.time() + 0.15, 0.8)
            if seen is not None:
                out["placed_seen_cm"] = [round(float(v) * 100, 1) for v in seen[0]]
    finally:
        tq.publish(Float64MultiArray(data=[1000.0]))
        if "ok" in out and not out.get("calibrated"):
            print(("OK" if out["ok"] else "MISS") + " | " +
                  " | ".join(f"{k} {v:.2f}s" for k, v in out.get("steps", [])) +
                  (f" | {out['why']}" if "why" in out else ""), flush=True)
            d = os.path.expanduser(os.environ.get("SO101_FAST_PICK_DIR", "~/so101_data/fast_pick"))   # sim runs: elsewhere
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "log.jsonl"), "a") as f:
                f.write(json.dumps(dict(out, wall=time.time())) + "\n")
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()
        if out.get("regrip") and a.retries > 0:     # here: a `return` in the chain skips anything after finally
            print(f"retrying ({a.retries} left)", flush=True)
            argv = [x for i, x in enumerate(sys.argv) if not (x == "--retries" or (i > 0 and sys.argv[i - 1] == "--retries"))]
            os.execv(sys.executable, [sys.executable] + argv + ["--retries", str(a.retries - 1)])


if __name__ == "__main__":
    main()
