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
from .feel import FeelParams
from .feel_close import CloseParams, FeelClose, FeelError, RosGripper
from .grasp import GraspPlanner, contact_watch
from .kinematics import ARM, within_limits
from .motion import MotionError, clamp_arm
from .moveit_client import PlanError
from .sort_book import CUBE, SOCK, close_yaws, shifted, variants_left
from .touch import ContactRise

NAN = float("nan")
WATCH_ARMS_S = 0.9         # ContactRise needs this long at a steady speed before it can tell a contact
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
    close: object         # feel_close.CloseResult


class Planner(GraspPlanner):
    """GraspPlanner that a cancel interrupts: a plan takes seconds on a loaded machine."""

    def __init__(self, check_cancel, *a, **kw):
        self.check_cancel = check_cancel
        super().__init__(*a, **kw)

    def solve(self, *a, **kw):
        self.check_cancel()
        return super().solve(*a, **kw)

    def solve_pose(self, *a, **kw):
        self.check_cancel()
        return super().solve_pose(*a, **kw)


class Skills:
    def __init__(self, node, params, model, motion, moveit, callback_group=None):
        """node: for logging; params: the node's parameters (SimpleNamespace)."""
        self.node, self.p, self.m, self.motion, self.moveit = node, params, model, motion, moveit
        p = params
        roll = math.radians(p.roll_limit_deg)
        common = dict(roll_limit=roll, max_tilt_deg=p.max_tilt_deg, allow_tilt=p.allow_tilt)
        self.planner = Planner(motion.check_cancel, model, min_clearance=0.003, freeze_lift_tilt_deg=6.0, **common)
        self.planner.roll_map()
        # the sock planner may command the jaw tips a little under the table: that is how the table is felt
        self.press_planner = Planner(motion.check_cancel, model, min_clearance=-p.sock_press_mm / 1000 - 0.0015,
                                     freeze_lift_tilt_deg=6.0, **common)
        self.press_planner._roll_map = self.planner._roll_map
        self.footprint = cl.HandFootprint(model)
        self.floor_nominal = math.radians(sg.gap_angle_deg(p.cube_edge_mm - 1.5, sg.SoftGraspParams()))
        self.grip = RosGripper(node, motion, callback_group)
        self.feel = FeelParams()                 # its floor is measured (empty and thin fabric differ there): not a parameter
        # never used as a `with` block: leaving it relaxes the grip, and the object is carried from one action to the next
        self.hand = FeelClose(self.grip, CloseParams(
            speed_deg_s=p.close_speed_deg_s, open_speed_deg_s=p.open_speed_deg_s, torque_limit=p.grip_torque_limit,
            max_lead_deg=p.max_lead_deg, hold_lead_deg=p.hold_lead_deg), self.feel)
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

    def free_jaws(self, deg):
        """Open the jaws, then give the gripper its torque back. When that cannot be shown to be safe the limit
        stays low (FeelClose says so): the next pick lowers it anyway."""
        self.gripper_to(deg)
        self.hand.make_safe()
        self.motion.gripper_floor = self.floor_nominal

    def raised(self, q, dz):
        """The pose with the jaw tip `dz` [m] higher than at `q`: pan, roll and the hand's lean kept. None: out of reach."""
        q = np.asarray(q, float)
        tip, lean = self.m.tip(q), self.planner.lean_of(self.m.hand(q)[:3, :3], self.planner.pan_sign * q[0])

        def miss(x):
            qx = np.r_[q[0], x, q[4]]
            return np.r_[(self.m.tip(qx) - tip - [0, 0, dz]) * 1000,
                         (self.planner.lean_of(self.m.hand(qx)[:3, :3], self.planner.pan_sign * qx[0]) - lean) * 1000]
        r = least_squares(miss, q[1:4])
        up = np.r_[q[0], r.x, q[4]]
        return None if np.linalg.norm(r.fun[:3]) > 3.0 or within_limits(up, self.motion.roll_limit) else up

    def commands(self, points, bias, floor):
        """Planned poses -> what the servos are told: plus `bias` (their static error), but by FK never with any point
        of the hand under `floor` [m above the table]. The command decides how hard a hand that meets the table
        without anybody noticing is pressed on it, so this holds for the command, not for the plan. On the real arm the
        bias RAISES the command (lift and elbow hang 1-2 deg low): the hand itself ends 2-6 mm lower than `floor`."""
        grip, out = self.motion.grip(), []
        for p in points:
            q = clamp_arm(np.asarray(p, float) + (0.0 if bias is None else bias), self.motion.roll_limit)
            for _ in range(3):
                short = floor - self.m.lowest(q, grip)[1]
                if short <= 1e-4:
                    break
                q = self.raised(q, short + 1e-4)
                if q is None:
                    raise SortFail("error", f"cannot keep the hand {floor * 1000:.0f} mm over the table here")
            else:
                raise SortFail("error", f"cannot keep the hand {floor * 1000:.0f} mm over the table here")
            out.append(q)
        return out

    def line(self, points, speed, bias=None):
        """One move through `points` without stops, `speed` rad/s on the joint that moves furthest. With `bias` (near
        the table) never commanded under it."""
        q = np.asarray(self.motion.q_arm(), float)
        if bias is not None:
            points = self.commands(points, bias, 0.0)
        d = [float(np.max(np.abs(np.asarray(b, float) - np.asarray(a, float)))) for a, b in zip([q] + points[:-1], points)]
        cum = np.cumsum(np.maximum(d, 1e-4))
        total = max(self.motion.min_move_s, cum[-1] / speed)
        r = self.motion.run("arm", points, times=[float(total * c / cum[-1]) for c in cum], through=True)
        if not r.ok:
            raise MotionError(f"arm move failed: {r.error}")

    # --- plans ------------------------------------------------------------------------------------------

    def obstacles(self, others, xy):
        """The other objects as boxes for the jaws. Of a sock only the part round its grasp point: brushing the rest
        does no harm, and its size is the extent of the whole sock, not centred on that point."""
        out = []
        for name, (xyz, size, yaw, kind) in others.items():
            foot = float(max(size[0], size[1]))
            foot = min(foot, self.p.sock_core_mm / 1000) if kind == SOCK else foot
            out.append(cl.Obstacle(name, np.array(xyz[:2], float), float(yaw), float(max(size[2], 0.01)), foot))
        return cl.near(out, xy)

    def hovers(self, grasp_h, top):
        """Hover heights to try (fixed jaw tip above the table), highest first. Vertical reach ends ~9 cm up. None is
        so low that the hand could reach something `watch_above_mm` tall before the contact watch is armed."""
        lowest = max(grasp_h + 0.02, TIP_TO_LOWEST + self.p.watch_above_mm / 1000 + WATCH_ARMS_S * self.p.slow_speed + 0.002)
        want = max(self.p.hover_height, top + 0.03, lowest)
        return list(np.arange(want, lowest - 1e-6, -0.005))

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
            for name, turn, shift in variants_left(kind, used, obj.second is not None):
                at, yaw = obj.second if name == "second" else (obj.xy, obj.yaw)
                xy = shifted(at, shift)
                obst = self.obstacles(others, xy)
                groups = [None] if name == "best" and kind == CUBE else self.pairs(close_yaws(kind, yaw, turn))
                for yaws in (groups[:1] if tilt else groups):
                    def plan_fn(open_deg, accept):
                        planner.allow_tilt = tilt
                        return planner.plan_cube(xy, yaw, math.radians(open_deg), hover[0], hover[-1], grasp_h, 0.01, 0.5,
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
                if more and "position off" in more[0]:         # not a matter of the closing direction
                    break
        raise SortFail("place_failed", f"no drop point in the {held['kind']} zone works: " + " | ".join(why[:3] or ["zone full"]))

    # --- up and away --------------------------------------------------------------------------------------

    def rise_poses(self, dz, step=0.005):
        """Poses straight up by `dz` from here, the hand's lean and roll kept (as so101_lift does). Shorter when the
        arm cannot go further."""
        q, out = self.motion.q_arm(), []
        for _ in np.arange(step, dz + 1e-6, step):
            q = self.raised(q, step)
            if q is None:
                break
            out.append(q)
        return out

    def ensure_clear(self, holding) -> bool:
        """MoveIt refuses to plan with the hand on the table (a cancel or a missed contact leaves it there): open the
        jaws when they are half closed around something nobody recorded, then go straight up. True if it moved."""
        if self.height() >= self.p.clear_height:
            return False
        if not holding and math.degrees(self.motion.grip()) < self.p.cube_open_deg - 2:
            self.free_jaws(self.p.cube_open_deg)
        up = self.rise_poses(self.p.clear_height - self.height() + 0.02)
        if not up:
            raise SortFail("error", "the hand is at the table and cannot go straight up from here")
        self.line(up, self.p.lift_speed)
        return True

    def transfer(self, goal, boxes, near=None, held=None, grip_deg=None):
        """MoveIt move to a joint goal among `boxes` ({name: (xyz, size, yaw)}). Returns the path. When it finds none:
        - something is touched before the move (a sock hangs from the jaws over a cube): from up to 3 cm higher, then
          without the objects still touched; the table and the arm itself always count;
        - without the boxes within 9 cm of `near` (a crowded zone: the hover is above them anyway)."""
        def attempt():
            self.moveit.set_scene(boxes, *(self.held_box(held) if held is not None else ()))
            return self.moveit.plan(goal, grip=None if grip_deg is None else math.radians(grip_deg))
        boxes, rose, crowd, k = dict(boxes), False, near is not None, 0
        while True:
            try:
                path = attempt()
                break
            except PlanError as e:
                k += 1
                touched = set(boxes) & e.touching
                if e.start_collision and not rose:
                    rose, up = True, self.rise_poses(0.03)
                    self.log(f"{e}: up {len(up) * 5} mm first")
                    if up:
                        self.line(up, self.p.lift_speed)
                elif touched and k < 4:                 # as high as it goes: leaving is all that is left to do
                    self.log(f"{e}: leaving without regard to {', '.join(sorted(touched))}")
                    boxes = {n: v for n, v in boxes.items() if n not in touched}
                elif crowd:
                    crowd = False
                    self.log(f"{e}: again without the objects next to the goal")
                    boxes = {n: v for n, v in boxes.items() if np.linalg.norm(np.asarray(v[0])[:2] - near) > 0.09}
                else:
                    raise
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

    def contact_signal(self, plan):
        """{joint: sign} of the tracking lags that rise together when the hand meets something on this way down.
        Straight down: lift and elbow (touch.py). Leaning: the joint that feels it best (grasp.contact_watch)."""
        if plan.line is None:
            return {"shoulder_lift": 1.0, "elbow_flex": 1.0}
        return dict([contact_watch(self.m, plan)])

    def descend(self, plan, floor) -> Descent:
        """Down plan.descent in one move at the speed the contact watch was tuned for (touch.py, 20 mm/s). Contact stops
        the arm. The watch needs WATCH_ARMS_S of steady motion; hovers() starts high enough for that, and
        until then only a lag of contact_wide_deg stops. No command goes with the hand under `floor` [m above the
        table], the servos' correction included: a contact that is missed ends in a push of at most that."""
        p = self.p
        self.bias = self.motion.trim_arm(plan.hover.q, 0.5, 1, p.descent_bias_max_deg)
        hs = list(plan.heights)
        pts = self.commands([r.q for r in plan.descent], self.bias, floor)
        times, t, prev, start = [], 0.25, plan.hover_h, 0.25
        for h in hs:
            t += max(abs(prev - h), 0.002) / p.slow_speed
            times.append(t)
            prev = h
        signal = self.contact_signal(plan)
        base = {j: self.motion.mean_lag(j, 15) for j in signal}
        watch = ContactRise(limit_deg=p.contact_rise_deg)
        t0 = time.monotonic()

        def monitor(samples):
            for s in samples:
                lag = {j: k * math.degrees(s.ref[j] - s.fb[j]) for j, k in signal.items()}
                if any(v - signal[j] * base[j] > p.contact_wide_deg for j, v in lag.items()):
                    return True
                if s.t - t0 >= start and watch.update(s.t - t0 - start, sum(lag.values()), 0.0):
                    return True
            return False
        r = self.motion.run("arm", pts, times=times, monitor=monitor, through=True, settle=False)
        if not r.ok and not r.stopped:
            raise MotionError(f"descent failed: {r.error}")
        tip = self.m.tip(self.motion.q_arm())[2] - self.m.table_z
        i = int(np.argmin([abs(h - tip) for h in hs]))
        return Descent(i, r.stopped, self.height() * 1000, max(watch.rise, 0.0))

    def ease(self, plan, up=0.0):
        """After a descent, contact or not: command the height the hand really has (plus `up`), so nothing keeps
        pressing down through a contact that was missed. (commands() allows no command under the table; with the real
        arm's sag that does not lift the hand: it stays where it is, also on a table a little lower than table_z.)"""
        hs = np.array([plan.hover_h] + list(plan.heights))
        Q = np.array([plan.hover.q] + [r.q for r in plan.descent])
        h = float(self.m.tip(self.motion.q_arm())[2] - self.m.table_z) + up
        q = [float(np.interp(-h, -hs, Q[:, k])) for k in range(len(ARM))]
        r = self.motion.run("arm", self.commands([q], self.bias, 0.0), times=[0.4], settle=False)
        if not r.ok:
            raise MotionError(r.error)

    def back_up(self, plan, i, wait_open=None):
        """From descent point i to the hover, the way the plan came (tilted grasps: along the jaw axis)."""
        if wait_open is not None:
            self.free_jaws(wait_open)
        self.line(plan.retreat_poses(i), self.p.lift_speed, bias=self.bias)

    # --- the closing move -------------------------------------------------------------------------------------

    def prepare_grip(self):
        """At the hover, before anything is between the jaws: the low torque limit, confirmed by readback. Only then may
        the gripper be commanded below the width of what it holds."""
        self.hand.lowered = True                 # from the first publish on, whatever the readback says
        if not self.grip.set_limit(self.p.grip_torque_limit):
            raise SortFail("error", "the low gripper torque limit is not confirmed: not closing the jaws")
        self.motion.gripper_floor = math.radians(self.feel.floor_deg)
        return f"gripper torque limit {self.p.grip_torque_limit:.0f} (x0.1 %) confirmed"

    def close(self) -> Grip:
        """Brisk to close_slow_from_deg, then FeelClose down to a firm grip or the floor. The object stays held, the
        torque limit stays low until free_jaws()."""
        p = self.p
        if self.grip_sample()[1] > p.close_slow_from_deg + 1.0:
            self.motion.run("gripper", [[math.radians(p.close_slow_from_deg)]], settle=False,
                            times=[(self.grip_sample()[1] - p.close_slow_from_deg) / p.open_speed_deg_s + 0.2])
            self.pause(0.2)
        try:
            r = self.hand.close()
        except FeelError as e:
            raise SortFail("error", f"closing: {e}")
        if r.stopped_by in ("telemetry", "torque_limit"):
            raise SortFail("error", f"the close was stopped: {r.stopped_by}")
        if math.isnan(r.hold_deg):
            cmd, g = self.grip_sample()
            return Grip(r.feel, False, f"nothing stopped the jaws ({g:.1f} deg)", cmd, g, r)
        self.pause(0.4)
        g = self.standing()
        held, why = self.gripped(r.hold_deg, g)
        if g > p.close_slow_from_deg:
            held, why = False, f"the jaws stopped at {g:.0f} deg, wider than anything to pick"
        return Grip(r.feel, held, why, r.hold_deg, g, r)

    def standing(self, secs=0.15) -> float:
        """Measured gripper angle, mean of the last `secs` (~15 samples): a thin sock holds the jaws only 0.35 deg (4
        encoder ticks) further open than nothing does."""
        got = [math.degrees(s.fb["gripper"]) for s in self.motion.samples_since("gripper", time.monotonic() - secs)]
        return float(np.mean(got)) if got else self.grip_sample()[1]

    def soft_grip(self) -> sg.SoftGraspParams:
        return sg.SoftGraspParams(held_current_ma=self.p.held_current_ma)

    def gripped(self, command_deg, measured_deg):
        """(held?, why) of jaws standing at `measured_deg`. At the floor of the close the angle alone decides: the
        servo draws 12-14 mA there with empty jaws, 17-19 mA on two layers of a sock (real arm, 2026-12-24)."""
        if command_deg > self.feel.floor_deg + 0.5:
            return sg.held(measured_deg, command_deg, self.soft_grip(), self.motion.gripper_current_ma(0.3))
        over = measured_deg - command_deg
        ok = over > self.feel.rest_sock_deg
        return ok, f"the jaws rest {over:.2f} deg above the floor ({'more' if ok else 'not more'} than empty ones)"

    def still_held(self, held):
        """(held?, why) of the standing grip now."""
        return self.gripped(held["command_deg"], self.standing())

    def lost(self, held) -> bool:
        """Has what was held left the jaws? (DropWatch wants this for drop_confirm_s without a break.)"""
        if held["command_deg"] <= self.feel.floor_deg + 0.5:
            return not self.gripped(held["command_deg"], self.standing())[0]
        return sg.lost(self.standing(), held["command_deg"], held["measured_deg"], self.soft_grip(),
                       self.motion.gripper_current_ma(0.3))

    def release(self, plan, i, deg, back_mm):
        """Open the jaws, give the servo its normal torque back, and leave upwards."""
        self.free_jaws(deg)
        # a cube: draw the fixed jaw off its face before rising, or it gets pushed
        up = self.planner.backed_retreat(plan, math.radians(deg), back_mm / 1000, 0.035, i)
        self.line(up, self.p.lift_speed, bias=self.bias)


__all__ = ["Skills", "SortFail", "Descent", "Grip", "CUBE", "SOCK", "NAN"]
