"""The arm's part of the sorting task: grasp and drop plans, the descent that feels the table, the closing move that
feels the object, and the ways back up. Used by sort_node.py from one action thread at a time.

Between places the arm moves with MoveIt (moveit_client.py); the last centimetres are straight lines from the grasp
planner (grasp.py), sent through motion.Motion like the pick node does. Every wait checks for a cancel; a cancel stops
the arm where it is and leaves the gripper as it is.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import clutter as cl
from . import soft_grasp as sg
from . import sort_feel as sf
from .grasp import GraspPlanner
from .kinematics import ARM, within_limits
from .motion import MotionError
from .sort_book import CUBE, SOCK, close_yaws, shifted, variants_left
from .touch import ContactRise

NAN = float("nan")
TIP_TO_LOWEST = 0.0068     # the open hand's lowest point is this far under the fixed jaw's tip frame, jaws vertical [m]


class SortFail(Exception):
    """One attempt ends here. outcome: what goes into the log and the action result."""

    def __init__(self, outcome, message):
        super().__init__(message)
        self.outcome = outcome


@dataclass
class Descent:
    index: int            # plan.descent point nearest to where the hand ended
    contact: bool
    low_mm: float         # lowest point of the hand above the table there (measured joints)
    rise_deg: float


@dataclass
class Grip:
    """What the closing move ended with."""
    feel: object          # FeelResult
    held: bool            # the standing grip: jaws above where empty ones stop, or squeezing current
    why: str
    command_deg: float
    measured_deg: float
    params: object        # SoftGraspParams the standing grip was judged with
    curve: list           # [t, command, measured, load %, current A]


class Skills:
    def __init__(self, node, params, model, motion, hook, moveit):
        """node: for logging and is_mock; params: the node's parameters (SimpleNamespace)."""
        self.node, self.p, self.m, self.motion, self.hook, self.moveit = node, params, model, motion, hook, moveit
        p = params
        roll = math.radians(p.roll_limit_deg)
        common = dict(roll_limit=roll, max_tilt_deg=p.max_tilt_deg, allow_tilt=p.allow_tilt)
        self.planner = GraspPlanner(model, min_clearance=0.003, freeze_lift_tilt_deg=6.0, **common)
        self.planner.roll_map()
        # the sock planner may command the jaw tips a little under the table: that is how the table is felt
        self.press_planner = GraspPlanner(model, min_clearance=-p.sock_press_mm / 1000 - 0.0015, freeze_lift_tilt_deg=6.0, **common)
        self.press_planner._roll_map = self.planner._roll_map
        self.footprint = cl.HandFootprint(model)
        self.make_feel, self.feel_name = sf.load_feel(p.feel_source)
        self.floor_nominal = math.radians(sg.gap_angle_deg(p.cube_edge_mm - 1.5, sg.SoftGraspParams()))
        self.bias = None

    # --- small things -------------------------------------------------------------------------------

    def pause(self, secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.motion.check_cancel()
            time.sleep(0.01)

    def grip_sample(self):
        """(command, measured) of the gripper [deg]."""
        got = self.motion.samples_since("gripper", time.monotonic() - 0.5)
        if not got:
            g = math.degrees(self.motion.grip())
            return g, g
        return math.degrees(got[-1].ref["gripper"]), math.degrees(got[-1].fb["gripper"])

    def height(self) -> float:
        """Lowest point of the hand above the table, measured joints [m]."""
        return self.m.lowest(self.motion.q_arm(), self.motion.grip())[1]

    def hand_xy(self):
        """Middle of the jaw gap over the table, or None before the first joint state."""
        try:
            q, g = self.motion.q_arm(), self.motion.grip()
        except KeyError:
            return None
        return (self.m.tip(q) + self.m.gap_offset(q, g))[:2]

    def open_deg(self, kind, size) -> float:
        if kind == SOCK:
            return self.p.sock_open_deg
        return sg.approach_open_deg(float(max(size[0], size[1])) * 1000, self.p.cube_open_deg, 11.5, 55.0)

    def gripper_to(self, deg):
        dur = max(0.3, abs(math.degrees(self.motion.grip()) - deg) / self.p.open_speed_deg_s)
        r = self.motion.run("gripper", [[math.radians(deg)]], times=[dur])
        if not r.ok:
            raise MotionError(r.error)

    def line(self, points, speed, bias=None):
        """One move through `points` without stops, `speed` rad/s on the joint that moves furthest."""
        q = np.asarray(self.motion.q_arm(), float) - (0.0 if bias is None else bias)
        d = [float(np.max(np.abs(np.asarray(b, float) - np.asarray(a, float)))) for a, b in zip([q] + points[:-1], points)]
        cum = np.cumsum(np.maximum(d, 1e-4))
        total = max(self.motion.min_move_s, cum[-1] / speed)
        r = self.motion.run("arm", points, times=[float(total * c / cum[-1]) for c in cum], bias=bias, through=True)
        if not r.ok:
            raise MotionError(f"arm move failed: {r.error}")

    # --- plans ------------------------------------------------------------------------------------------

    def obstacles(self, others, xy):
        """The other objects as boxes for the jaws; a sock counts smaller, brushing its edge does no harm."""
        out = []
        for name, (xyz, size, yaw, kind) in others.items():
            foot = float(max(size[0], size[1])) - (2 * self.p.sock_soft_mm / 1000 if kind == SOCK else 0.0)
            out.append(cl.Obstacle(name, np.array(xyz[:2], float), float(yaw), float(max(size[2], 0.01)), max(0.01, foot)))
        return cl.near(out, xy)

    def hovers(self, grasp_h, top):
        """Hover heights to try (fixed jaw tip above the table), highest first. Vertical reach ends ~9 cm up."""
        want = max(self.p.hover_height, top + 0.03) + self.dry_rise()
        return [h for h in np.arange(want, grasp_h + 0.0199, -0.005)] or [grasp_h + 0.02]

    def dry_rise(self) -> float:
        return self.p.dry_height if self.p.dry else 0.0

    def plan_pick(self, obj, kind, used, others):
        """(plan, variant name): the first grasp not tried on this object yet that the arm can reach."""
        p, base = self.p, self.dry_rise()
        if kind == SOCK:
            planner, grasp_h = self.press_planner, base + TIP_TO_LOWEST - (0.0 if p.dry else p.sock_press_mm / 1000)
        else:
            planner, grasp_h = self.planner, base + min(p.cube_grasp_height, 0.45 * float(obj.size[2]))
        full = self.open_deg(kind, obj.size)
        hover = self.hovers(grasp_h, float(obj.size[2]))
        why = []
        # every variant straight down first: a leaning one costs seconds of planning, and grips worse
        for tilt in ((False, True) if p.allow_tilt else (False,)):
            for name, turn, shift in variants_left(kind, used):
                xy = shifted(obj.xy, shift)
                obst = self.obstacles(others, xy)
                groups = [None] if name == "best" and kind == CUBE else self.pairs(close_yaws(kind, obj.yaw, turn))
                for yaws in (groups[:1] if tilt else groups):
                    def plan_fn(open_deg, accept):
                        planner.allow_tilt = tilt
                        return planner.plan_cube(xy, obj.yaw, math.radians(open_deg), hover[0], hover[-1], grasp_h, 0.01, 0.5,
                                                 close_yaws=yaws, cube_bottom=base, edge=2 * p.cube_grasp_height if kind == SOCK
                                                 else float(obj.size[2]), accept=accept)
                    plan, msg, _ = cl.plan_among(plan_fn, self.footprint, obst, full, min(full, p.min_open_deg),
                                                 p.clutter_margin_mm / 1000, float(max(obj.size[:2])))
                    self.motion.check_cancel()
                    if plan is not None:
                        return plan, name
                    why.append(f"{name}: {msg}")
        raise SortFail("unreachable", f"no grasp for {obj.id}: " + " | ".join(why[:3]))

    @staticmethod
    def pairs(yaws):
        return [yaws[i:i + 2] for i in range(0, len(yaws), 2)]

    def plan_place(self, held, points, others, pile_top):
        """(plan, xy, free?) for the first drop point that works. pile_top(xy) = height of what lies there [m]."""
        p = self.p
        grip = math.radians(held["command_deg"])
        why = []
        for xy, free in points[: int(p.place_points)]:
            self.motion.check_cancel()
            top = 0.0 if free else pile_top(xy)
            release_h = top + (held["grasp_h"] + 0.002 if held["kind"] == CUBE else p.sock_release_height)
            if p.dry:
                release_h = p.dry_height + TIP_TO_LOWEST
            obst = self.obstacles(others, xy) if free else []
            acc = cl.make_accept(self.footprint, obst, [held["command_deg"]], p.clutter_margin_mm / 1000,
                                 float(max(held["size"][:2])) if held["kind"] == CUBE else 0.03,
                                 release_deg=cl.openings(held["open_deg"], p.min_open_deg, obst)) if obst else None
            pan = math.atan2(xy[1], xy[0])
            for yaws, tilted in (([None], False), ([pan + math.radians(30 * k) for k in range(6)], False), ([None], True)):
                if tilted and not p.allow_tilt:
                    continue
                plan, more = self.planner.plan_vertical(xy, yaws, grip, self.hovers(release_h, top), release_h, 0.01, 0.5,
                                                        prefer_roll=self.motion.q_arm()[4], tilted=tilted, accept=acc)
                if plan is not None:
                    plan.release_deg = plan.release_deg or held["open_deg"]
                    return plan, xy, free
                why += more[:1]
        raise SortFail("place_failed", f"no drop point in the {held['kind']} zone works: " + " | ".join(why[:3] or ["zone full"]))

    # --- up and away --------------------------------------------------------------------------------------

    def rise_poses(self, dz, step=0.005):
        """Poses straight up by `dz` from here, the hand's lean and roll kept (as so101_lift does). Shorter when the
        arm cannot go further."""
        q = np.asarray(self.motion.q_arm(), float)
        T = self.m.hand(q)
        tip, lean = self.m.tip(q), self.planner.lean_of(T[:3, :3], self.planner.pan_sign * q[0])
        out = []
        for h in np.arange(step, dz + 1e-6, step):
            def miss(x):
                qx = np.r_[q[0], x, q[4]]
                return np.r_[(self.m.tip(qx) - tip - [0, 0, h]) * 1000,
                             (self.planner.lean_of(self.m.hand(qx)[:3, :3], self.planner.pan_sign * qx[0]) - lean) * 1000]
            r = least_squares(miss, q[1:4])
            q = np.r_[q[0], r.x, q[4]]
            if np.linalg.norm(r.fun[:3]) > 3.0 or within_limits(q, self.motion.roll_limit):
                break
            out.append(q)
        return out

    def ensure_clear(self, holding) -> bool:
        """MoveIt refuses to plan with the hand on the table (a cancel or a missed contact leaves it there): open the
        jaws when they are half closed around something nobody recorded, then go straight up. True if it moved."""
        if self.height() >= self.p.clear_height:
            return False
        if not holding and math.degrees(self.motion.grip()) < self.p.cube_open_deg - 2:
            self.gripper_to(self.p.cube_open_deg)
            self.hook.restore()
        up = self.rise_poses(self.p.clear_height - self.height() + 0.02)
        if not up:
            raise SortFail("error", "the hand is at the table and cannot go straight up from here")
        self.line(up, self.p.lift_speed)
        return True

    def transfer(self, goal, boxes, near=None, held=None, grip_deg=None):
        """MoveIt move to a joint goal among `boxes` ({name: (xyz, size, yaw)}). When it finds nothing, once more
        without the boxes within 9 cm of `near` (a crowded zone: the hover is above them anyway), and after
        a start in collision once more from 3 cm higher. Returns the path."""
        def show(b):
            if held is None:
                self.moveit.set_scene(b)
            else:
                self.moveit.set_scene(b, *self.held_box(held))
        grip = None if grip_deg is None else math.radians(grip_deg)
        show(boxes)
        try:
            path = self.moveit.plan(goal, grip=grip)
        except MotionError as e:
            if getattr(e, "start_collision", False):
                up = self.rise_poses(0.03)
                self.log(f"{e}: up {len(up) * 5} mm first")
                if up:
                    self.line(up, self.p.lift_speed)
            elif near is None:
                raise
            else:
                self.log(f"{e}: again without the objects next to the goal")
            show({k: v for k, v in boxes.items() if near is None or np.linalg.norm(np.asarray(v[0])[:2] - near) > 0.09})
            path = self.moveit.plan(goal, grip=grip)
        self.moveit.execute(path)
        return path

    def held_box(self, held):
        """(size, centre in gripper_link) of what hangs in the jaws. The approach direction is -z of gripper_link."""
        c = self.planner.hand_point(math.radians(held["measured_deg"]))
        below = held["below"]                       # how far it reaches under the jaw tips
        h = below + 0.015
        w = float(min(max(held["size"][:2]), 0.05))
        return [w, w, h], c + np.array([0.0, 0.0, 0.015 - h / 2])

    def log(self, text):
        self.node.get_logger().info(text)

    # --- down ------------------------------------------------------------------------------------------

    def descend(self, plan) -> Descent:
        """Down plan.descent in one move: brisk to `slow_zone` above the end, then at the speed the contact watch was
        tuned for (touch.py, 20 mm/s). Contact stops the arm. The command never goes below the
        plan's last pose, so a contact that is missed ends in a push of at most sock_press_mm."""
        p = self.p
        self.bias = self.motion.trim_arm(plan.hover.q, 0.5, 1, 5.0)
        pts, hs = [r.q for r in plan.descent], list(plan.heights)
        times, t, prev, t_slow = [], 0.25, plan.hover_h, None
        for h in hs:
            slow = prev <= hs[-1] + p.slow_zone + 1e-6
            if slow and t_slow is None:
                t_slow = t
            t += max(abs(prev - h), 0.002) / (p.slow_speed if slow else p.descend_speed)
            times.append(t)
            prev = h
        base = self.motion.mean_lag("shoulder_lift", 15)
        watch, state = ContactRise(limit_deg=p.contact_rise_deg), {"wide": 0.0}
        t0 = time.monotonic()

        def monitor(samples):
            for s in samples:
                lift, elbow = (math.degrees(s.ref[j] - s.fb[j]) for j in ("shoulder_lift", "elbow_flex"))
                state["wide"] = max(state["wide"], lift - base)
                if lift - base > p.contact_wide_deg:
                    return True
                if t_slow is not None and s.t - t0 >= t_slow and watch.update(s.t - t0 - t_slow, lift, elbow):
                    return True
            return False
        r = self.motion.run("arm", pts, times=times, monitor=monitor, bias=self.bias, through=True, settle=False)
        if not r.ok and not r.stopped:
            raise MotionError(f"descent failed: {r.error}")
        tip = self.m.tip(self.motion.q_arm())[2] - self.m.table_z
        i = int(np.argmin([abs(h - tip) for h in hs]))
        return Descent(i, r.stopped, self.height() * 1000, max(watch.rise, 0.0))

    def ease(self, plan, d: Descent):
        """After the table was felt: 1.5 mm up from there, so the closing jaws do not scrape along it (the moving
        jaw swings 0.6 mm lower than the fixed one on its way)."""
        hs = np.array([plan.hover_h] + list(plan.heights))
        Q = np.array([plan.hover.q] + [r.q for r in plan.descent])
        h = float(self.m.tip(self.motion.q_arm())[2] - self.m.table_z) + 0.0015
        q = [float(np.interp(-h, -hs, Q[:, k])) for k in range(len(ARM))]
        r = self.motion.run("arm", [q], times=[0.4], bias=self.bias, settle=False)
        if not r.ok:
            raise MotionError(r.error)

    def back_up(self, plan, i, wait_open=None):
        """From descent point i to the hover, the way the plan came (tilted grasps: along the jaw axis)."""
        if wait_open is not None:
            self.gripper_to(wait_open)
            self.hook.restore()
        self.line(plan.retreat_poses(i), self.p.lift_speed, bias=self.bias)

    # --- the closing move -------------------------------------------------------------------------------------

    def prepare_grip(self):
        """At the hover, before anything is between the jaws: the low torque limit, confirmed by readback. Only then may
        the gripper be commanded below the width of what it holds."""
        self.hook.set_grasp_limit(self.p.grip_torque_limit)
        if not self.hook.enabled:
            raise SortFail("error", "grip_torque_limit must be > 0: the closing goes below the object's width")
        ok, why = self.hook.lower(is_mock=self.node.is_mock is True)
        if not ok:
            raise SortFail("error", f"{why}: not closing the jaws")
        self.motion.gripper_floor = math.radians(self.p.close_end_deg)
        return why

    def close(self, kind) -> Grip:
        """Close slowly to close_end_deg or until the jaws are held back, with the feel watching; then hold."""
        p = self.p
        feel = self.make_feel()
        # the servo trails a fast ramp by a few degrees: there, and until that has settled, the watch is wider
        stop, stop_fast = sf.BlockWatch(p.max_blocked_deg), sf.BlockWatch(3 * p.max_blocked_deg)
        start = math.degrees(self.motion.grip())
        traj = sf.closing_trajectory(start, p.close_end_deg, p.close_slow_from_deg, p.close_speed_deg_s, p.open_speed_deg_s)
        curve, blocked = [], False
        t0 = last = time.monotonic()
        t_slow = traj[0][2] + 0.3 if start > p.close_slow_from_deg + 1.0 else 0.0
        gh = self.motion.send_async("gripper", [[math.radians(a)] for a, _, _ in traj], [t for _, _, t in traj],
                                    velocities=[[math.radians(v)] for _, v, _ in traj])
        done, done_at = gh.get_result_async(), None
        while not blocked and time.monotonic() - t0 < traj[-1][2] + 3.0:
            self.motion.check_cancel()
            for s in self.motion.samples_since("gripper", last):
                last = s.t
                cmd, meas = math.degrees(s.ref["gripper"]), math.degrees(s.fb["gripper"])
                cur = self.motion.gripper_current_ma(0.05) / 1000
                row = (s.t - t0, cmd, meas, self.motion.gripper_load(), cur)
                curve.append(row)
                if row[0] < t_slow:
                    blocked = stop_fast.update(cmd, meas)
                else:                                         # also the feel's baseline is the slow part only
                    feel.update(*row)
                    blocked = stop.update(cmd, meas) or bool(getattr(feel, "firm", False))
                if blocked:
                    break
            if done.done():
                done_at = done_at or time.monotonic()
                if time.monotonic() - done_at > 0.3:
                    break
            time.sleep(0.005)
        result = feel.result()
        cmd, meas = self.grip_sample()
        # hold as what it felt like; unsure: as what the camera said
        hold_as = result.label if result.label in (CUBE, SOCK) else kind
        hold = sf.hold_command(hold_as, cmd, meas, p.close_end_deg, {CUBE: p.cube_squeeze_deg, SOCK: p.sock_squeeze_deg})
        self.motion.run("gripper", [[math.radians(hold)]], times=[0.15], settle=False)
        self.pause(0.4)
        P = sg.SoftGraspParams(held_current_ma=p.held_current_ma)
        _, g = self.grip_sample()
        held, why = sg.held(g, hold, P, self.motion.gripper_current_ma(0.3))
        if g > p.close_slow_from_deg:
            held, why = False, f"the jaws stopped at {g:.0f} deg, wider than anything to pick"
        return Grip(result, held, why, hold, g, P, curve)

    def still_held(self, held):
        """(held?, why) of the standing grip now."""
        return sg.held(self.grip_sample()[1], held["command_deg"], held["params"], self.motion.gripper_current_ma(0.3))

    def lost(self, held) -> bool:
        return sg.lost(self.grip_sample()[1], held["command_deg"], held["measured_deg"], held["params"],
                       self.motion.gripper_current_ma(0.3))

    def release(self, plan, i, deg, back_mm):
        """Open the jaws, give the servo its normal torque back, and leave upwards."""
        self.gripper_to(deg)
        self.hook.restore()
        self.motion.gripper_floor = self.floor_nominal
        # a cube: draw the fixed jaw off its face before rising, or it gets pushed
        up = self.planner.backed_retreat(plan, math.radians(deg), back_mm / 1000, 0.035, i)
        self.line(up, self.p.lift_speed, bias=self.bias)


__all__ = ["Skills", "SortFail", "Descent", "Grip", "CUBE", "SOCK", "NAN"]
