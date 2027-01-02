"""The classical planner that takes over from a policy: finishes the pick and place from the present arm pose.

Pure planning (GraspPlanner's IK, no ROS, no motion): from the joints, the gripper angle, the cube's pose and the
target it makes the arm paths; takeover.py runs them. The cube pose comes from the caller: the ground truth in the
simulator (for clean recovery data), perception on the real arm.

fast_pick always starts from the LOOK pose. A policy stops anywhere, often with the jaws beside or around the cube, so
the first leg is planned from there:

- to the lowest pose of the descent line that the present pose can go to directly: a hand hanging 3 cm over the cube
  goes straight on down, one that is off to the side goes over the cube first;
- never through the cube or the table: when the joint-space path would bring a jaw tip near the cube (or the arm
  near the table), the hand first rises where it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from so101_manipulation.fast_pick import retreat_times
from so101_manipulation.grasp import WEIGHT_TILTED, GraspPlan, GraspPlanner


@dataclass
class ExpertParams:
    open_deg: float = 119.0          # as so101_fast_pick
    hold_deg: float = 62.0
    hover_h: float = 0.06
    hover_min_h: float = 0.05
    grasp_h: float = 0.006
    place_hover_h: float = 0.07
    place_h: float = 0.010
    edge_m: float = 0.030            # cube
    tip_margin_m: float = 0.016      # the middle of a finger tip passes the cube at least this far off (30 mm wide)
    table_margin_m: float = 0.008    # lowest point of the arm on a free path
    rise_h: float = 0.055            # the finger tips rise to this before moving sideways near the cube
    direct_xy_m: float = 0.006       # gap this well over the cube ...
    direct_yaw_deg: float = 8.0      # ... and turned this well: straight on down from here
    speed_deg_s: float = 60.0        # fastest joint on the free legs (the demos' speed at scale 1.5)
    min_leg_s: float = 0.35
    release_slow: float = 2.0        # the first cm off the placed cube, see fast_pick.retreat_times
    descent_s: float = 0.45          # hover to grasp (scaled by the length that is left)


@dataclass
class Path:
    name: str
    points: list                     # joint vectors [rad], without the start
    times: list                      # s from the start, one per point

    @property
    def end(self):
        return self.points[-1]


@dataclass
class PickPlan:
    plan: GraspPlan
    paths: list = field(default_factory=list)       # [rise], approach, descend
    entry: int = 0                                  # 0 = over the hover, k = straight to descent point k


def gap_point(model, q, grip):
    """(middle of the jaw gap xy, height of the finger tips above the table) as GraspPlanner.solve aims them."""
    _, right, left = model.tips(q, grip)
    mid = (right + left) / 2
    return np.array([mid[0], mid[1], mid[2] - model.table_z])


class Expert:
    def __init__(self, planner: GraspPlanner, params: ExpertParams | None = None):
        self.pl, self.m, self.p = planner, planner.m, params or ExpertParams()

    # --- free moves

    def leg_time(self, a, b):
        return max(self.p.min_leg_s, math.degrees(float(np.max(np.abs(np.asarray(b) - np.asarray(a))))) / self.p.speed_deg_s)

    def cube_gap(self, q, grip, cube_xy):
        """Horizontal distance [m] of the nearer finger tip from the cube's faces' circle, inf when both tips are
        above the cube's top."""
        _, right, left = self.m.tips(q, grip)
        top = self.m.table_z + self.p.edge_m + 0.005
        d = [float(np.linalg.norm(t[:2] - cube_xy)) - self.p.edge_m / math.sqrt(2) for t in (right, left) if t[2] < top]
        return min(d) if d else math.inf

    def blocked(self, a, b, grip, cube_xy=None, n=25):
        """Why the joint-space move a -> b is not free ('' = free)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        for s in np.linspace(0, 1, n):
            q = a + s * (b - a)
            if self.m.lowest(q, grip)[1] < self.p.table_margin_m and s > 0.1:
                return "table"
            if cube_xy is not None and self.cube_gap(q, grip, cube_xy) < self.p.tip_margin_m:
                return "cube"
        return ""

    def rise(self, q, grip, to_h=None):
        """Joint path straight up from q until the finger tips are `to_h` over the table ([] = already there), or None.
        At the edge of the reach the jaws keep the lean they have: straightening there swings the wrist 23-39 deg."""
        for lean_weight in (WEIGHT_TILTED, 0.0):
            up = self._rise(q, grip, self.p.rise_h if to_h is None else to_h, lean_weight)
            if up is not None:
                return up
        return None

    def _rise(self, q, grip, to_h, lean_weight):
        x, y, h = gap_point(self.m, q, grip)
        out, prev = [], np.asarray(q, float)
        lo = self.pl.lo + 1e-3
        hi = self.pl.hi - 1e-3
        for z in list(np.arange(h + 0.01, to_h, 0.01)) + ([to_h] if h < to_h - 1e-3 else []):
            r = self.pl.solve((x, y), z, None, lean_weight, roll_hint=float(prev[4]),
                              seeds=[np.clip(prev, lo, hi)], roll_weight=0.5)
            if r.pos_err_mm > 6.0 or np.max(np.abs(r.q - prev)) > math.radians(12):
                return None
            out.append(r.q)
            prev = r.q
        return out

    def _to(self, q, grip, goal, cube_xy, name):
        """[Path] from q to goal: direct when that is free, else rise first. None when neither is."""
        if not self.blocked(q, goal, grip, cube_xy):
            return [Path(name, [goal], [self.leg_time(q, goal)])]
        up = self.rise(q, grip)
        if not up:
            return None
        if self.blocked(up[-1], goal, grip, cube_xy):
            return None
        t = self.leg_time(q, up[-1])
        return [Path("rise", up, [t * (k + 1) / len(up) for k in range(len(up))]),
                Path(name, [goal], [self.leg_time(up[-1], goal)])]

    # --- the two halves of the job

    def _entry(self, plan: GraspPlan, q, grip, xy):
        """Lowest descent point the hand can go on down from: 0 = the hover."""
        g = gap_point(self.m, q, grip)
        # directions of the closing: mod 90 deg does not matter here, the plan has one roll
        dyaw = abs(math.degrees(q[4] - plan.hover.roll)) if plan.line is None else 180.0
        if np.linalg.norm(g[:2] - np.asarray(xy)) > self.p.direct_xy_m or dyaw > self.p.direct_yaw_deg:
            return 0
        below = [k + 1 for k, h in enumerate(plan.heights) if h <= g[2] - 0.004]
        if g[2] >= plan.hover_h - 0.004:
            return 0
        return below[0] if below else len(plan.descent)

    def _down(self, plan, entry):
        pts = [r.q for r in plan.descent[entry:]]
        if not pts:
            return []
        T = self.p.descent_s * max(0.35, len(pts) / max(1, len(plan.descent)))
        return [Path("descend", pts, [T * (k + 1) / len(pts) for k in range(len(pts))])]

    def pick(self, q, grip_deg, cube_xy, cube_yaw):
        """-> (PickPlan, '') or (None, why). The jaws open on the way (to open_deg)."""
        p = self.p
        wide = math.radians(p.open_deg)
        plan, why = self.pl.plan_cube(cube_xy, cube_yaw, wide, hover_h=p.hover_h, hover_min_h=p.hover_min_h,
                                      grasp_h=p.grasp_h)
        if plan is None:
            return None, why
        jaws_open = grip_deg > p.open_deg - 5.0
        entry = self._entry(plan, q, math.radians(grip_deg), cube_xy) if jaws_open else 0
        if entry:
            goal = plan.descent[entry - 1].q
            return PickPlan(plan, [Path("approach", [goal], [self.leg_time(q, goal)])] + self._down(plan, entry), entry), ""
        paths = self._to(np.asarray(q, float), wide, plan.hover.q, np.asarray(cube_xy, float), "approach")
        if paths is None:
            return None, "no free way from the present pose to over the cube"
        return PickPlan(plan, paths + self._down(plan, 0), 0), ""

    def place(self, q, target_xy, picked: GraspPlan | None = None):
        """Holding the cube at q: up, over the target, down. -> (PickPlan, '') or (None, why). `picked`: the plan
        the cube was just picked with; the lift then goes back along its descent."""
        p = self.p
        hold = math.radians(p.hold_deg)
        plan, why = self.pl.plan_cube(target_xy, 0.0, hold, hover_h=p.place_hover_h, hover_min_h=p.hover_min_h,
                                      grasp_h=p.place_h)
        if plan is None:
            return None, why
        q = np.asarray(q, float)
        entry = self._entry(plan, q, hold, target_xy)
        if entry:
            goal = plan.descent[entry - 1].q
            return PickPlan(plan, [Path("approach", [goal], [self.leg_time(q, goal)])] + self._down(plan, entry), entry), ""
        paths, h = [], gap_point(self.m, q, hold)[2]
        if h < p.rise_h - 0.01:
            up = self.rise(q, hold) if picked is None else picked.retreat_poses()
            if up is None:
                return None, "no way up from the present pose"
            t = self.leg_time(q, up[-1])
            paths.append(Path("rise", up, [t * (k + 1) / len(up) for k in range(len(up))]))
            q = up[-1]
        if self.m.path_clearance(q, plan.hover.q, hold, load_below=0.02) < 0.005:
            return None, "the carry comes too low"
        paths.append(Path("carry", [plan.hover.q], [self.leg_time(q, plan.hover.q)]))
        return PickPlan(plan, paths + self._down(plan, 0), 0), ""

    def retreat(self, plan: GraspPlan):
        """Joint path back up from the grasp / release point with the jaws open."""
        pts = plan.retreat_poses()
        T = max(0.5, self.leg_time(plan.grasp.q, pts[-1]))
        hs = [float(self.m.tip(q)[2]) - self.m.table_z for q in [plan.grasp.q] + pts]
        return Path("retreat", pts, retreat_times(hs, T, self.p.release_slow))
