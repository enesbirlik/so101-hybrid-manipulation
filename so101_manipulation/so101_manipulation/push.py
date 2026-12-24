#!/usr/bin/env python3
"""Push a cube over the table to a point without gripping it (non-prehensile, "planar pushing").

    so101_push 57 25 -10             # cube_57 to (25, -10) cm
    so101_push 57 25 -10  18 12      # ... through these points, in this order

The nearly closed jaws stand upright behind the cube, one jaw left and one right of the push line. The
~18 mm gap between them is narrower than the cube, so it is pushed at two points: it turns until its face
lies flat on both jaws and then follows, where a single fingertip would let it spin away. Pulling a cube
toward the base is the same push from its far side. After every push the camera is asked where the cube
is; what is left is corrected by another, shorter push. Other cubes are pushed around, not into.

The cube ends turned with a face along the last push: its yaw is not controlled.
MOVES THE REAL ARM. Run it only while the pick node is idle (checked)."""
import argparse
import json
import math
import os
import signal
import threading
import time
from dataclasses import dataclass

import numpy as np

EDGE = 0.03                   # m, cube edge
GRIP = math.radians(3.0)      # jaws: ~18 mm free between them, a 30 mm cube cannot get in
TIP_H = 0.018                 # m, fixed jaw tip over the table; the lowest point of the hand is ~8 mm under it
OVER_H = 0.075                # m, tip height above the start point and after the push
APPROACH = 0.012              # m, free space between the jaws and the cube when they come down
BACK_OFF = 0.015              # m, straight back before going up, so the jaws do not drag the cube
CORRIDOR = 0.05               # m, other cubes stay this far (centre) from the line of the push
TRAVEL_MIN = 0.045            # m, the hand's lowest point between pushes (cubes: 3 cm)
SLIP = 0.015                  # m sideways off the push line: the cube has slipped off the jaws
DWELL = 0.25                  # s at the end of a push: the joints are 2-3 deg behind while moving
JOINT_SPEED = 0.6             # rad/s, fastest joint during the push
R_HAND = (0.125, 0.335)       # m from base_link: where the jaws may stand


class PushError(Exception):
    pass


@dataclass
class Push:
    """One straight push: hand positions (xy between the jaws) and the unit direction."""
    start: np.ndarray
    end: np.ndarray
    d: np.ndarray


def half_extent(yaw, d, edge=EDGE):
    """How far a cube turned by `yaw` reaches from its centre along the unit direction d."""
    a = yaw - math.atan2(d[1], d[0])
    return edge / 2 * (abs(math.cos(a)) + abs(math.sin(a)))


def push_line(cube_xy, yaw, goal_xy, reach):
    """`reach`: how far the jaws stick out ahead of the point between them, along the push [m]."""
    cube_xy, goal_xy = np.asarray(cube_xy, float), np.asarray(goal_xy, float)
    v = goal_xy - cube_xy
    n = float(np.linalg.norm(v))
    if n < 1e-4:
        raise PushError("the cube is already there")
    d = v / n
    return Push(cube_xy - d * (half_extent(yaw, d) + reach + APPROACH), goal_xy - d * (EDGE / 2 + reach), d)


def segment_distance(p, a, b):
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    s = float(np.clip((p - a) @ ab / max(1e-12, float(ab @ ab)), 0.0, 1.0))
    return float(np.linalg.norm(p - a - s * ab))


def leg_problem(cube_xy, yaw, goal_xy, others, reach=0.008):
    """'' when a straight push cube -> goal keeps clear of the other cubes and inside the reach band."""
    p = push_line(cube_xy, yaw, goal_xy, reach)
    for name, xy in others.items():
        if segment_distance(xy, p.start, goal_xy) < CORRIDOR:
            return f"{name} is in the way"
    for q in (p.start, p.end):
        if not R_HAND[0] <= float(np.linalg.norm(q)) <= R_HAND[1]:
            return f"the jaws would have to stand at ({q[0] * 100:.0f}, {q[1] * 100:.0f}) cm, out of reach"
    # a line between two points of the ring can still cross its hole (the base)
    if segment_distance((0.0, 0.0), p.start, goal_xy) < R_HAND[0]:
        return "the push would run too close to the base"
    return ""


def route(cube_xy, yaw, goal_xy, others, can=lambda a, yaw, b: True, step=0.03, tries=12):
    """Points to push the cube to, ending at the goal: [goal], or one detour point and the goal (the
    shortest that works). `can(from, yaw, to)`: the arm has poses for that push."""
    cube_xy, goal_xy = np.asarray(cube_xy, float), np.asarray(goal_xy, float)
    why = leg_problem(cube_xy, yaw, goal_xy, others)
    if not why:
        if can(cube_xy, yaw, goal_xy):
            return [goal_xy]
        why = "the arm has no pose for the straight push"
    found = []
    for x in np.arange(0.0, 0.32, step):
        for y in np.arange(-0.30, 0.301, step):
            via = np.array([x, y])
            a, b = float(np.linalg.norm(via - cube_xy)), float(np.linalg.norm(via - goal_xy))
            if min(a, b) < 0.03:
                continue
            along = math.atan2(*(via - cube_xy)[::-1])      # the first push lines the cube up
            if not leg_problem(cube_xy, yaw, via, others) and not leg_problem(via, along, goal_xy, others):
                found.append((a + b, x, y, along))
    for _, x, y, along in sorted(found)[:tries]:
        via = np.array([x, y])
        if can(cube_xy, yaw, via) and can(via, along, goal_xy):
            return [via, goal_xy]
    raise PushError(f"no way to ({goal_xy[0] * 100:.0f}, {goal_xy[1] * 100:.0f}) cm: {why}")


def slipped(cube_xy, start, d, limit=SLIP):
    """The cube has left the line of the push (sideways)?"""
    v = np.asarray(cube_xy, float) - start
    return abs(float(v[0] * d[1] - v[1] * d[0])) > limit


def push_times(poses, speed, step, joint_speed=JOINT_SPEED):
    """time_from_start of poses[1:], `step` m apart: `speed` m/s, slower where a joint would exceed
    joint_speed (an almost straight arm: 1 cm along its reach is ~15 deg of elbow)."""
    dq = np.max(np.abs(np.diff(np.asarray(poses, float), axis=0)), axis=1)
    return list(np.cumsum(np.maximum(step / speed, dq / joint_speed)))


class HandReach:
    """How far the hand's surface sticks out ahead of the point between the jaws, at cube height."""

    def __init__(self, model):
        from .clutter import CLUTTER_LINKS
        self.m = model
        self.parts = [(chain, hull) for name, chain, hull in model.links if name in CLUTTER_LINKS]

    def __call__(self, q, grip, d, xy):
        from scipy.spatial import ConvexHull
        far = -math.inf
        for chain, P in self.parts:
            T = chain.forward(self.m.qdict(q, grip))
            W = P @ T[:3, :3].T + T[:3, 3]
            z = W[:, 2] - self.m.table_z
            low = W[z <= EDGE]
            if not len(low):
                continue
            # the hull cut at the cube's top: its edges that cross that height
            cut = []
            for tri in ConvexHull(P).simplices:
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    a, b = tri[i], tri[j]
                    if (z[a] - EDGE) * (z[b] - EDGE) < 0:
                        cut.append(W[a] + (EDGE - z[a]) / (z[b] - z[a]) * (W[b] - W[a]))
            pts = np.vstack([low] + ([np.array(cut)] if cut else []))
            far = max(far, float(np.max((pts[:, :2] - xy) @ d)))
        if not math.isfinite(far):
            raise PushError("the hand does not reach down to the cube")
        return far


class PushPlanner:
    def __init__(self, model=None):
        from .grasp import GraspPlanner
        from .kinematics import ArmModel
        self.m = model or ArmModel()
        self.ik = GraspPlanner(self.m)
        self.reach = HandReach(self.m)

    def pose(self, xy, h, yaw, seed=None, lean_max=15.0):
        r = self.ik.solve(xy, h, yaw, GRIP, 0.5, vertical_weight=20.0, roll_hint=0.0 if seed is None else seed[4],
                          seeds=None if seed is None else [seed])
        if r.pos_err_mm > 2.0 or r.tilt_deg > lean_max or r.close_err_deg > 8.0:
            return None
        return np.asarray(r.q, float)

    def plan(self, cube_xy, yaw, goal_xy, extra=0.0, step=0.01):
        """dict(over, down, line, back, up, push) of arm poses; `extra`: learned correction of the jaws' reach."""
        d = np.asarray(goal_xy, float) - cube_xy
        d = d / max(1e-9, float(np.linalg.norm(d)))
        best = None
        for side in (1, -1):              # the jaws are the same turned by 180 deg; the wrist is not
            close = math.atan2(d[1], d[0]) + side * math.pi / 2
            reach = 0.008
            for _ in range(2):            # where the jaws stand depends on how far they stick out there
                p = push_line(cube_xy, yaw, goal_xy, reach + extra)
                q0 = self.pose(p.start, TIP_H, close)
                if q0 is None:
                    break
                reach = self.reach(q0, GRIP, d, p.start)
            if q0 is None:
                continue
            p = push_line(cube_xy, yaw, goal_xy, reach + extra)
            n = max(2, int(math.ceil(float(np.linalg.norm(p.end - p.start)) / step)) + 1)
            line, q = [], q0
            for s in np.linspace(0, 1, n):
                q = self.pose(p.start + s * (p.end - p.start), TIP_H, close, q)
                if q is None:
                    break
                line.append(q)
            if q is None:
                continue
            over, up = self.pose(p.start, OVER_H, close, line[0]), self.pose(p.end - d * BACK_OFF, OVER_H, close, line[-1])
            back = self.pose(p.end - d * BACK_OFF, TIP_H, close, line[-1])
            if over is None or up is None or back is None:
                continue
            P = np.array(line)
            if np.max(np.abs(np.diff(P, axis=0))) > 0.35 or min(self.m.lowest(v, GRIP)[1] for v in line + [back]) < 0.005:
                continue
            cost = float(np.max(np.abs(P[:, 4])))
            if best is None or cost < best[0]:
                best = (cost, dict(over=over, down=line[0], line=line[1:], back=back, up=up, push=p, reach=reach))
        if best is None:
            raise PushError(f"no hand pose for the push to ({goal_xy[0] * 100:.1f}, {goal_xy[1] * 100:.1f}) cm")
        return best[1]


    def can(self, cube_xy, yaw, goal_xy):
        try:
            self.plan(cube_xy, yaw, goal_xy)
        except PushError:
            return False
        return True


def number(name):
    return name if name.startswith("cube_") else f"cube_{name}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cube", help="number or cube_<k>")
    ap.add_argument("xy", type=float, nargs="+", help="x y [x y ...] in cm, base_link")
    ap.add_argument("--speed-cm-s", type=float, default=6.0, help="speed of the push")
    ap.add_argument("--tol-mm", type=float, default=6.0, help="good enough at the last point")
    ap.add_argument("--tries", type=int, default=4, help="pushes per point at most")
    ap.add_argument("--stop-lag-deg", type=float, default=6.0, help="a joint this far behind its command: something blocks")
    ap.add_argument("--dry-run", action="store_true", help="look, plan and print; the arm does not move")
    a = ap.parse_args()
    if len(a.xy) % 2:
        raise SystemExit("give x y pairs")
    goals, cube = np.array(a.xy).reshape(-1, 2) / 100, number(a.cube)

    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    from vision_msgs.msg import Detection3DArray

    from .arm_owner import ArmOwner
    from .cube_tracker import cube_topics, quarter_median
    from .fast_pick import LOOK_DEG
    from .kinematics import ARM
    from .motion import Motion, MotionError

    # Ctrl-C must still be able to stop the arm: rclpy keeps running until `finally`
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node, node_state, seen, lock = rclpy.create_node("so101_push"), {}, {}, threading.Lock()

    def on_det(m):
        with lock:
            for d in m.detections:
                if d.results:
                    p, o = d.results[0].pose.pose.position, d.results[0].pose.pose.orientation
                    seen.setdefault(d.results[0].hypothesis.class_id, []).append(
                        (time.monotonic(), p.x, p.y, p.z, math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y ** 2 + o.z ** 2))))

    node.create_subscription(Detection3DArray, cube_topics(node)[1], on_det, 10)
    node.create_subscription(String, "/cube_pick_place/state", lambda m: node_state.update(json.loads(m.data)),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    owner, motion = ArmOwner(node), Motion(node, ReentrantCallbackGroup(), min_move_s=0.4)
    ex = MultiThreadedExecutor(3)
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    planner, log, extra, code = PushPlanner(), [], -0.004, 1      # first pushes ended 2-9 mm short
    where = lambda p: f"({p[0] * 100:.1f}, {p[1] * 100:.1f}) cm"  # noqa: E731

    def go(points, speed=None, times=None, **kw):
        r = motion.run("arm", points, speed, times, **kw)
        if not r.ok and not r.stopped:
            raise PushError(f"arm: {r.error}")
        return r

    def travel(q, speed=1.0):
        now = np.asarray(motion.q_arm())
        if min(planner.m.path_clearance(now, q, g) for g in (GRIP, motion.grip())) < TRAVEL_MIN:
            raise PushError("the way there comes too close to the table or a cube: go to LOOK first")
        go([q], speed, settle=False)

    def rise():
        """Straight up first when the hand is still down (after a STOP in the middle of a push)."""
        q = np.asarray(motion.q_arm())
        if planner.m.lowest(q, motion.grip())[1] >= TRAVEL_MIN:
            return
        up = planner.pose((planner.m.tip(q) + planner.m.gap_offset(q, GRIP))[:2], OVER_H,
                          math.atan2(*planner.ik.close_dir(q)[:2][::-1]), q, 30.0)
        if up is None or motion.grip() > math.radians(6.0):
            raise PushError("the hand is down at the table: go to LOOK first")
        go([up], 0.5, settle=False)

    def look(toward, move=True, known=None):
        """The hand up and turned away from `toward`; -> {cube: (xy, z, yaw)} from fresh frames."""
        if move:
            q = np.radians(LOOK_DEG)
            y = (known if known is not None else toward)[1]       # away from the cube itself once it is known
            side = planner.ik.pan_sign * (-1.0 if y > 0 else 1.0)
            q[0] = side * math.radians(40)
            rise()
            travel(q)
            if abs(motion.grip() - GRIP) > math.radians(1.0):      # up here: a cube may stand by the jaws below
                motion.run("gripper", [[GRIP]], times=[0.6], settle=False)
            time.sleep(0.3)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
            with lock:
                got = {k: np.array([s[1:] for s in v if s[0] > t0 + 0.2]) for k, v in seen.items()}
            if time.monotonic() - t0 > 1.0 and len(got.get(cube, ())) >= 8:
                break
        return {k: (np.median(v[:, :2], axis=0), float(np.median(v[:, 2])), quarter_median(v[:, 3])[0])
                for k, v in got.items() if len(v) >= 3}

    def find(toward, move=True):
        with lock:
            last = seen.get(cube, [])[-1:]
        cubes = look(toward, move, last[0][1:3] if last else None)
        if cube not in cubes:
            raise PushError(f"{cube} not seen")
        z0 = cubes[cube][1]
        if any(z > z0 + 0.01 for _, z, _ in cubes.values()) or z0 > EDGE:
            raise PushError("a cube stands on another one: not pushing next to a stack")
        return cubes[cube][0], cubes[cube][2], {k: v[0] for k, v in cubes.items() if k != cube}

    def one_push(xy, yaw, to):
        nonlocal extra
        p = planner.plan(xy, yaw, to, extra)
        push, line = p["push"], p["line"]
        travel(p["over"])
        bias = motion.trim_arm(p["over"])
        go([p["down"]], 0.5, bias=bias, settle=False)
        worst, start, lost = [0.0, ""], {}, []
        t0 = time.monotonic()

        def monitor(samples):
            for s in samples:
                for j in ARM[:3]:
                    lag = math.degrees(s.ref[j] - s.fb[j])
                    off = abs(lag - start.setdefault(j, lag))
                    if off > worst[0]:
                        worst[:] = [off, j]
            with lock:       # the camera, when the hand does not hide the cube: 3 frames in a row beside the line
                new = [v[1:3] for v in seen.get(cube, [])[-3:] if v[0] > t0 + 0.3]
            if len(new) == 3 and all(slipped(v, push.start, push.d) for v in new):
                lost.append(new[-1])
            return bool(lost) or worst[0] > a.stop_lag_deg

        length = float(np.linalg.norm(push.end - push.start))
        times = push_times([p["down"]] + line, a.speed_cm_s / 100, length / len(line))
        r = go(line, times=times, monitor=monitor, bias=bias, settle=False, through=True)
        took = time.monotonic() - t0
        if not r.stopped:
            time.sleep(DWELL)
            go([p["back"]], 0.6, bias=bias, settle=False)
            go([p["up"]], 0.8, bias=bias, settle=False)
            return push, took, worst[0], False
        # stopped on the way: the same way out, from where the jaws are
        q = np.asarray(motion.q_arm())
        at = push.start + push.d * float(np.clip((planner.m.tip(q) + planner.m.gap_offset(q, GRIP))[:2] @ push.d - push.start @ push.d, 0, length))
        close = math.atan2(*planner.ik.close_dir(q)[:2][::-1])
        back = planner.pose(at - push.d * BACK_OFF, TIP_H, close, q)
        up = planner.pose(at - push.d * BACK_OFF, OVER_H, close, q)
        if back is None or up is None:
            raise PushError("stopped during the push, and no way up from here: the hand stays down")
        go([back], 0.6, bias=bias, settle=False)
        go([up], 0.8, bias=bias, settle=False)
        if not lost:
            raise PushError(f"something blocks the push ({worst[1]} {worst[0]:.1f} deg behind): stopped")
        print("the cube slipped off the jaws: stopped, looking again", flush=True)
        return push, took, worst[0], True

    try:
        if not motion.ready():
            raise PushError("no joint states or controllers (is the control stack running?)")
        time.sleep(1.5)                  # the pick node's latched state
        if node_state.get("state", "idle") != "idle" or node_state.get("held") or node_state.get("holding"):
            raise PushError("the pick node is busy or holds a cube: not moving the arm")
        if not a.dry_run and (taken := owner.taken_after_discovery()):
            raise PushError(f"{taken}: not moving the arm")
        if a.dry_run:
            code = 0
            xy, yaw, others = find(goals[0], move=False)
            for g in goals:
                for to in route(xy, yaw, g, others, planner.can):
                    p = planner.plan(xy, yaw, to)
                    print(f"{cube} {where(xy)} -> {where(to)}: jaws from {where(p['push'].start)} to "
                          f"{where(p['push'].end)}, reach {p['reach'] * 1000:.0f} mm", flush=True)
                    xy, yaw = to, math.atan2(p["push"].d[1], p["push"].d[0])
            return
        t_all = time.monotonic()
        xy, yaw, others = find(goals[0])
        done = 0
        for gi, g in enumerate(goals):
            tol = a.tol_mm / 1000 if gi == len(goals) - 1 else max(0.012, a.tol_mm / 1000)
            for _ in range(a.tries):
                if np.linalg.norm(xy - g) <= tol:
                    break
                to = route(xy, yaw, g, others, planner.can)[0]
                before = xy
                push, took, lag, slip = one_push(xy, yaw, to)
                xy, yaw, others = find(to)
                done += 1
                e = xy - to
                along, side = float(e @ push.d), float(e[1] * push.d[0] - e[0] * push.d[1])
                log.append(dict(cube=cube, start=before.tolist(), goal=to.tolist(), end=xy.tolist(), yaw=yaw, along_mm=along * 1000,
                                side_mm=side * 1000, extra_mm=extra * 1000, push_s=took, lag_deg=lag, slipped=slip))
                print(f"push {done}: {where(before)} -> {where(xy)}, wanted {where(to)}: {along * 1000:+.1f} mm along, "
                      f"{side * 1000:+.1f} mm to the left ({took:.1f} s, lag {lag:.1f} deg)", flush=True)
                if slip:
                    continue
                if np.linalg.norm(xy - before) < 0.3 * np.linalg.norm(to - before) and np.linalg.norm(to - before) > 0.02:
                    raise PushError("the cube hardly moved: not trying again")
                if abs(side) < 0.01:        # a cube that slid off says nothing about the jaws' reach
                    extra = float(np.clip(extra + along, -0.01, 0.01))   # how far ahead of the model the cube really sits
            else:
                if np.linalg.norm(xy - g) > tol:
                    raise PushError(f"still {np.linalg.norm(xy - g) * 1000:.0f} mm off {where(g)} after {a.tries} pushes")
        print(f"{cube} at {where(xy)}, {np.linalg.norm(xy - goals[-1]) * 1000:.1f} mm off, {done} push(es), "
              f"{time.monotonic() - t_all:.0f} s", flush=True)
        code = 0
    except (PushError, MotionError) as e:
        print(f"push failed: {e}", flush=True)
    except KeyboardInterrupt:
        print("push stopped", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)       # a second Ctrl-C must not cut the stop short
        motion.stop_all()
        if log:
            d = os.path.expanduser("~/so101_data/push")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, time.strftime("%Y%m%d_%H%M%S") + ".json"), "w") as f:
                json.dump(log, f, indent=1)
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
