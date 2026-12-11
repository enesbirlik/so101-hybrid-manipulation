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
    ap.add_argument("cube", help="cube number or cube_<k>")
    ap.add_argument("x", type=float, help="place x, cm")
    ap.add_argument("y", type=float, help="place y, cm")
    ap.add_argument("--scale", type=float, default=1.0, help="time scale of the chain (2 = half speed)")
    ap.add_argument("--hold-deg", type=float, default=8.5, help="gripper command while holding (torque-limited)")
    ap.add_argument("--open-deg", type=float, default=30.0)
    ap.add_argument("--torque", type=float, default=300.0, help="gripper torque limit during the grasp, 0.1 %%")
    ap.add_argument("--arrive-deg", type=float, default=2.5, help="close / open when every arm joint is this near the pose")
    ap.add_argument("--max-grip-deg", type=float, default=13.5,
                    help="jaws stopped wider than this = the cube is caught across an edge (30 mm cube: 11.6-12.9 deg square)")
    ap.add_argument("--retries", type=int, default=1, help="new attempts (fresh LOOK detection) after a skewed grip")
    ap.add_argument("--release-back-mm", type=float, default=4.0,
                    help="the jaws back off this far toward the fixed jaw before rising off the placed cube")
    ap.add_argument("--release-deg", type=float, default=20.0,
                    help="the hand leaves the placed cube only after the jaws opened this far")
    ap.add_argument("--preclose-deg", type=float, default=0.0,
                    help="jaws close to this on the last part of the way down (0 = off). 20 (~40 mm, 5 mm each side of a "
                         "30 mm cube) saved ~0.3 s but, with the 5-9 mm position error of the untrimmed chain, landed a jaw on "
                         "the cube's edge: grips caught across an edge in most runs (2026-12-11)")
    a = ap.parse_args()
    S = a.scale
    cube = a.cube if a.cube.startswith("cube_") else f"cube_{a.cube}"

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

    from so101_manipulation.grasp import GraspPlanner
    from so101_manipulation.kinematics import ArmModel

    rclpy.init()
    n = rclpy.create_node("so101_fast_pick")
    det, state, grip, node_state = {}, {}, {}, {}

    raw = {}

    def on_raw(m):
        for d in m.detections:
            if d.results and d.results[0].hypothesis.class_id == cube:
                p = d.results[0].pose.pose
                q = p.orientation
                raw.update(xy=np.array([p.position.x, p.position.y]), yaw=2 * math.atan2(q.z, q.w), t=time.time())

    def on_tracked(m):
        """The detector's filtered track (what the pick node uses): a steadier yaw than one raw frame,
        whose side-face markers gave grips caught across an edge (2026-12-11)."""
        now = n.get_clock().now().nanoseconds * 1e-9
        for d in m.detections:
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

    n.create_subscription(Detection3DArray, "/cubes/tracked", on_tracked, 10)
    n.create_subscription(Detection3DArray, "/cubes/detections", on_raw, 10)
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

    def arrive(target, tol_deg, tmax):
        end = time.time() + tmax
        while time.time() < end:
            if np.max(np.abs(np.degrees(q_arm() - np.asarray(target)))) < tol_deg:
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

    out = dict(cube=cube, target_cm=[a.x, a.y], scale=S)
    try:
        if not (arm.wait_for_server(5.0) and grp.wait_for_server(5.0)):
            raise SystemExit("trajectory controllers not available (is the stack running?)")
        t_end = time.time() + 3.0
        while "q" not in state and time.time() < t_end:
            time.sleep(0.02)
        if node_state.get("state", "idle") != "idle":
            raise SystemExit(f"the pick node is busy ({node_state.get('action')}): not moving the arm")
        if node_state.get("holding"):
            raise SystemExit(f"the pick node holds {node_state['holding']}: place it first")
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

        # --- down to the cube ---
        down = [r.q for r in pick.descent]
        nd = len(down)
        grip_to(a.open_deg, 0.25 * S)
        arm_goal([pick.hover.q] + down, [0.6 * S] + [0.6 * S + 0.3 * S * (k + 1) / nd for k in range(nd)])
        time.sleep(0.6 * S)
        if a.preclose_deg > 0:
            grip_to(max(a.preclose_deg, a.hold_deg), 0.25 * S)     # the jaws come in while the hand goes down
        time.sleep(0.25 * S)
        ok = arrive(pick.grasp.q, a.arrive_deg, 0.8)
        mark("at cube" if ok else "at cube (late)")
        grip_to(a.hold_deg, 0.15 * S)
        jaws_settled()
        mark("closed")
        # --- carry with a grip check on the way ---
        pdown = [r.q for r in place.descent]
        npd = len(pdown)
        carry = arm_goal([pick.hover.q, place.hover.q] + pdown,
                         [0.25 * S, 0.75 * S] + [0.75 * S + 0.3 * S * (k + 1) / npd for k in range(npd)])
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
        grip_to(a.open_deg, 0.15 * S)
        opened = jaws_open(a.release_deg, 0.6)
        mark("released" if opened else "released (late)")
        up = pl.backed_retreat(place, math.radians(a.open_deg), a.release_back_mm / 1000, 0.035)
        code = wait_done(arm_goal(up, [0.35 * S * (k + 1) / len(up) for k in range(len(up))]), 5)
        mark("done")
        out.update(ok=code == 0, total_s=log[-1][1], steps=log)
    finally:
        tq.publish(Float64MultiArray(data=[1000.0]))
        if "ok" in out:
            print(("OK" if out["ok"] else "MISS") + " | " +
                  " | ".join(f"{k} {v:.2f}s" for k, v in out.get("steps", [])) +
                  (f" | {out['why']}" if "why" in out else ""), flush=True)
            d = os.path.expanduser("~/so101_data/fast_pick")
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
