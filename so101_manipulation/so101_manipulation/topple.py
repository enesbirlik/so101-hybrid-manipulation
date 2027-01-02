#!/usr/bin/env python3
"""Knock a stack of cubes over with the closed jaws.

    so101_topple 54                 # the stack that holds cube_54, pushed toward the middle of the table
    so101_topple 54 --dir out       # ... pushed away from the base ('in', 'out', 'left', 'right', 'mid')

From the LOOK pose the stack is found (every cube within 2.5 cm of the named one) and its top read.
The closed jaws come down straight beside the stack, on the side away from the push, to the height of
the top cube's middle, and sweep `--through-cm` along a straight line through the stack. Then the hand
goes up and back to LOOK, and the cubes are reported where they landed.

The default push ('mid') is sideways toward y = 0, so the cubes stay inside the reach of the arm; the
path is checked against the table (and the start point against other cubes) before anything moves.
MOVES THE REAL ARM. Run it only while the pick node is idle (checked)."""
import argparse
import json
import math
import threading
import time

import numpy as np

from so101_manipulation.fast_pick import ARM, LOOK_DEG, finite_difference_velocities

STACK_RADIUS = 0.025     # m, cubes this close (xy) to the named one belong to its stack
EDGE = 0.03              # m, cube edge
JAW_HALF = 0.015         # m, half the width of the closed fingers seen along the push
TIP_UNDER = 0.008        # m, the finger tips go this far under the middle of the cube they push


def push_direction(stack_xy, mode):
    """Unit xy vector of the push. 'mid': sideways toward the y = 0 line, 'in' / 'out': toward /
    away from the base, 'left' / 'right': +y / -y."""
    xy = np.asarray(stack_xy, float)
    radial = xy / max(1e-9, float(np.linalg.norm(xy)))
    side = np.array([-radial[1], radial[0]])           # +90 deg from radial (to the arm's left)
    if mode == "out":
        return radial
    if mode == "in":
        return -radial
    if mode == "left":
        return side
    if mode == "right":
        return -side
    return side if xy[1] < 0 else -side                 # 'mid': toward y = 0


def push_line(stack_xy, top_centre_h, direction, through=0.075, standoff=None, step=0.01):
    """(start, end, points) of the sweep: xy of the gap between the closed jaws, height of the jaw tips.
    Starts `standoff` before the stack's near face (default: half a cube + the jaws + 1.5 cm), ends
    `through` later."""
    d = np.asarray(direction, float)
    standoff = EDGE / 2 + JAW_HALF + 0.015 if standoff is None else standoff
    start = np.asarray(stack_xy, float) - d * standoff
    end = start + d * through
    n = max(2, int(round(through / step)) + 1)
    return start, end, [start + (end - start) * k / (n - 1) for k in range(n)], float(top_centre_h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cube", help="any cube of the stack (number or cube_<k>)")
    ap.add_argument("--dir", default="mid", choices=["mid", "in", "out", "left", "right"])
    ap.add_argument("--through-cm", type=float, default=7.5, help="length of the sweep from its start")
    ap.add_argument("--push-s", type=float, default=0.6, help="duration of the sweep")
    ap.add_argument("--grip-deg", type=float, default=3.0, help="jaws closed to this (not into the stop)")
    ap.add_argument("--levels", default="all", choices=["all", "top"],
                    help="sweep every level from the top down (loose cubes: a push at the top only takes the top one off)")
    a = ap.parse_args()
    cube = a.cube if a.cube.startswith("cube_") else f"cube_{a.cube}"

    import rclpy
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTrajectoryControllerState
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectoryPoint
    from vision_msgs.msg import Detection3DArray

    from so101_manipulation.cube_tracker import cube_topics
    from so101_manipulation.grasp import GraspPlanner
    from so101_manipulation.kinematics import ArmModel

    rclpy.init()
    n = rclpy.create_node("so101_topple")
    cubes, state, node_state = {}, {}, {}

    def on_det(m):
        for d in m.detections:
            if d.results:
                p = d.results[0].pose.pose.position
                cubes[d.results[0].hypothesis.class_id] = (np.array([p.x, p.y, p.z]), time.time())

    n.create_subscription(Detection3DArray, cube_topics(n)[1], on_det, 10)
    n.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state",
                          lambda m: state.update(names=list(m.joint_names), q=list(m.feedback.positions)), 10)
    n.create_subscription(String, "/cube_pick_place/state", lambda m: node_state.update(json.loads(m.data)),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    arm = ActionClient(n, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
    grp = ActionClient(n, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    def dur(t):
        return Duration(sec=int(t), nanosec=int((t % 1) * 1e9))

    def q_arm():
        return np.array(state["q"])[[state["names"].index(j) for j in ARM]]

    def wait_done(fut, timeout):
        end = time.time() + timeout
        while not fut.done() and time.time() < end:
            time.sleep(0.005)
        if not fut.done():
            return "no answer"
        r = fut.result().get_result_async()
        while not r.done() and time.time() < end:
            time.sleep(0.005)
        return r.result().result.error_code if r.done() else "timeout"

    def move(points, times):
        P = [q_arm()] + [np.asarray(p, float) for p in points]
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = ARM
        for p, v, t in zip(P[1:], finite_difference_velocities(P, [0.0] + list(times)), times):
            g.trajectory.points.append(JointTrajectoryPoint(positions=list(p), velocities=list(v), time_from_start=dur(t)))
        code = wait_done(arm.send_goal_async(g), times[-1] + 5)
        if code != 0:
            raise SystemExit(f"arm move failed ({code})")

    def jaws(deg, t):
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = ["gripper"]
        g.trajectory.points.append(JointTrajectoryPoint(positions=[math.radians(deg)], velocities=[0.0],
                                                        time_from_start=dur(t)))
        wait_done(grp.send_goal_async(g), t + 3)

    def look_and_read():
        look = np.radians(LOOK_DEG)
        if np.max(np.abs(np.degrees(q_arm() - look))) > 3.0:
            move([look], [max(1.5, float(np.max(np.abs(q_arm() - look))) / 0.8)])
        time.sleep(0.5)
        cubes.clear()
        time.sleep(1.0)
        return {k: v[0] for k, v in cubes.items() if time.time() - v[1] < 1.0}

    try:
        if not (arm.wait_for_server(5.0) and grp.wait_for_server(5.0)):
            raise SystemExit("trajectory controllers not available (is the stack running?)")
        t_end = time.time() + 3.0
        while "q" not in state and time.time() < t_end:
            time.sleep(0.02)
        t_end = time.time() + 2.0      # the pick node's latched state (a held cube must stop us)
        while not node_state and time.time() < t_end:
            time.sleep(0.02)
        if node_state.get("state", "idle") != "idle" or node_state.get("held") or node_state.get("holding"):
            raise SystemExit("the pick node is busy or holds a cube: not moving the arm")
        seen = look_and_read()
        target, toppled, m, pl = cube, set(), ArmModel(), None
        pl = GraspPlanner(m)
        for rnd in range(3):        # loose cubes can stay on each other: look again, sweep what still stands
            cube = target
            if cube not in seen:
                raise SystemExit(f"{cube} not seen from the LOOK pose")
            base = seen[cube][:2]
            stack = {k: v for k, v in seen.items() if np.linalg.norm(v[:2] - base) < STACK_RADIUS}
            xy = np.mean([v[:2] for v in stack.values()], axis=0)
            top = max(v[2] for v in stack.values())          # centre height of the top cube
            others = {k: v for k, v in seen.items() if k not in stack}
            d = push_direction(xy, a.dir)
            levels = sorted({round(float(v[2]), 3) for v in stack.values()}, reverse=True)
            if a.levels == "top":
                levels = levels[:1]
            start = push_line(xy, top, d, a.through_cm / 100)[0]
            print(f"stack of {len(stack)} at ({xy[0] * 100:.1f}, {xy[1] * 100:.1f}) cm: {sorted(stack)}, levels "
                  f"{[round(z * 100, 1) for z in levels]} cm; push {a.dir} ({d[0]:+.2f}, {d[1]:+.2f})", flush=True)
            for k, v in others.items():
                if np.linalg.norm(v[:2] - start) < EDGE / 2 + JAW_HALF + 0.01:
                    raise SystemExit(f"{k} stands where the jaws come down: try another --dir")
            grip = math.radians(a.grip_deg)
            sweeps = []
            for h in levels:          # every sweep planned before the first move
                start, end, line, h = push_line(xy, h, d, a.through_cm / 100)
                tip = h - TIP_UNDER
                targets = [(start, tip + 0.025)] + [(p, tip) for p in line] + [(end, tip + 0.03)]
                poses, prev = [], None
                for p_xy, hh in targets:
                    # the jaws may lean (weak verticality): a closed paddle pushes as well leaning, and a stack
                    # ~27 cm out is out of vertical reach at its top's height (vertical reach ends ~9 cm up)
                    r = pl.solve(p_xy, hh, None, vertical_weight=1.0, roll_hint=0.0 if prev is None else prev[4],
                                 seeds=None if prev is None else [prev], roll_weight=0.05)
                    if r.pos_err_mm > 3.0 or r.tilt_deg > 30.0 or abs(r.roll) > pl.roll_limit + 1e-6:
                        raise SystemExit(f"no hand pose at ({p_xy[0] * 100:.1f}, {p_xy[1] * 100:.1f}) cm, {hh * 100:.1f} cm "
                                         f"(off {r.pos_err_mm:.0f} mm, lean {r.tilt_deg:.0f} deg): try another --dir")
                    poses.append(np.asarray(r.q))
                    prev = r.q
                if min(m.lowest(q, grip)[1] for q in poses) < 0.005:
                    raise SystemExit(f"the sweep at {h * 100:.1f} cm would come within 5 mm of the table")
                sweeps.append((h, poses))
            jaws(a.grip_deg, 0.5)
            for h, poses in sweeps:
                above, down, sweep, up = poses[0], poses[1], poses[2:-1], poses[-1]
                move([above], [max(1.0, float(np.max(np.abs(q_arm() - above))) / 0.8)])
                move([down], [0.6])
                time.sleep(0.15)
                t0 = time.time()
                move(sweep, [a.push_s * (k + 1) / len(sweep) for k in range(len(sweep))])
                print(f"swept {a.through_cm:.1f} cm at {h * 100:.1f} cm in {time.time() - t0:.2f} s", flush=True)
                move([up], [0.5])
            toppled |= set(stack)
            seen = look_and_read()
            still = [k for k in toppled if k in seen and seen[k][2] > EDGE * 0.85]
            if not still:
                break
            target = max(still, key=lambda k: seen[k][2])
            print(f"still stacked: {sorted(still)}: again", flush=True)
        for k in sorted(toppled):
            if k in seen:
                p = seen[k]
                print(f"  {k}: ({p[0] * 100:.1f}, {p[1] * 100:.1f}) cm, centre {p[2] * 100:.1f} cm", flush=True)
            else:
                print(f"  {k}: not seen (fell out of view?)", flush=True)
    finally:
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
