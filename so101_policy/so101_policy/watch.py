"""Notices when a running policy is stuck or has gone wrong, from what the real arm can measure.

No simulator truth in here and no ROS: joints and jaw tip come from /joint_states and forward kinematics, the
gripper from its command against its measured angle, and the cube position (optional) from perception.

    w = PolicyWatch(WatchParams())
    ev = w.update(t, grip_deg, grip_cmd_deg, point, cube_xy=None, held=None)     # every tick
    if ev and ev.fault: hand over to the classical planner

`point` is the middle of the jaw gap in base_link [m], z above the table. Events:

    hover        open jaws, the hand has not left a small ball for hover_s (it hangs over or beside the cube)
    no_progress  open jaws, but the approach drags on: no closing within approach_s, or (with a cube position) the
                 hand has not come closer to the grasp point for progress_s. Catches bobbing, which hover does not
    empty_grip   the jaws closed all the way to their command: nothing between them
    skewed       the jaws stopped wider than a square grip of the cube allows (caught across an edge)
    dropped      a held cube is gone: the jaws closed on in the air, or opened high above the table
    carry_stall  holding, but the hand hangs still, or the carry takes longer than carry_s
    released     (no fault) the held cube was let go near the table: the policy has finished its task

held / empty follow fast_pick.grip_state: empty jaws stop ~1 deg above the command, a 30 mm cube holds them well
above it. That needs a command below the cube's stall angle; with a floor on the gripper command near that angle
(run_policy --grip-min-deg 67) pass `held` from another source (the closing curve, feel.py) instead.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class WatchParams:
    # parallel gripper: a 30 mm cube stops the fingers at ~70 deg by design, not measured yet
    closed_cmd_deg: float = 71.0     # a command below this = the jaws are being closed
    held_margin_deg: float = 2.0     # measured - command above this = something between the jaws
    max_grip_deg: float = 73.5       # wider than this while squeezing = caught across an edge
    open_deg: float = 80.0           # measured above this = let go
    grip_window_s: float = 0.30      # the jaws moved less than grip_still_deg for this long = stopped
    grip_still_deg: float = 0.5
    lost_deg: float = 1.0            # held, then this much below the angle it was held at = the cube is gone
    # approach
    hover_radius_m: float = 0.012    # the demos' own stop over the cube is ~0.9 s
    hover_s: float = 2.0
    approach_s: float = 7.0          # the demos close 2.5-3 s after the start
    progress_m: float = 0.005
    progress_s: float = 3.5
    # carry
    carry_hover_s: float = 2.0
    carry_s: float = 7.0             # demos: ~2 s from the grip to the release
    release_h_m: float = 0.045       # let go below this = put down, above = dropped


@dataclass
class Event:
    kind: str
    t: float
    holding: bool                    # the cube was in the jaws when it fired
    detail: dict = field(default_factory=dict)

    @property
    def fault(self) -> bool:
        return self.kind != "released"


class PolicyWatch:
    def __init__(self, params: WatchParams | None = None):
        self.p = params or WatchParams()
        self.reset()

    def reset(self):
        self.phase = "approach"      # approach -> holding -> done
        self.t0 = None               # start of the present phase
        self.track = deque()         # (t, point)
        self.grips = deque()         # (t, measured deg)
        self.held_deg = None         # where the jaws stopped on the cube
        self.best = None             # (distance to the grasp point, when it was reached)
        self.event = None            # the first event; the watch is over after it

    # --- helpers

    def _still(self, t, window, radius):
        """The hand stayed within `radius` of its mean over the last `window` s."""
        if t - self.t0 < window or t - self.track[0][0] < window:
            return False
        P = np.array([p for s, p in self.track if s >= t - window])
        return len(P) > 2 and float(np.linalg.norm(P - P.mean(0), axis=1).max()) <= radius

    def _jaws_stopped(self, t):
        if t - self.grips[0][0] < self.p.grip_window_s:
            return False
        g = [v for s, v in self.grips if s >= t - self.p.grip_window_s]
        return len(g) > 1 and max(g) - min(g) <= self.p.grip_still_deg

    def _fire(self, kind, t, holding, **detail):
        self.event = Event(kind, t, holding, {k: round(float(v), 3) for k, v in detail.items()})
        return self.event

    # --- one tick

    def update(self, t, grip_deg, grip_cmd_deg, point, cube_xy=None, held=None):
        """-> Event the first time something is noticed, else None (always None afterwards)."""
        if self.event is not None:
            return None
        p = self.p
        point = np.asarray(point, float)
        if not (math.isfinite(grip_deg) and math.isfinite(grip_cmd_deg) and np.isfinite(point).all()):
            return None                                  # no measurement: the caller's watchdog deals with that
        self.t0 = t if self.t0 is None else self.t0
        self.track.append((t, point))
        self.grips.append((t, float(grip_deg)))
        keep = max(p.hover_s, p.carry_hover_s) + 1.0
        while self.track[0][0] < t - keep:
            self.track.popleft()
        while self.grips[0][0] < t - 2.0:
            self.grips.popleft()

        h = float(point[2])
        closing = grip_cmd_deg <= p.closed_cmd_deg
        gap = grip_deg - grip_cmd_deg
        if self.phase == "approach":
            if closing and self._jaws_stopped(t):
                has = gap > p.held_margin_deg if held is None else bool(held)
                if not has:
                    return self._fire("empty_grip", t, False, grip_deg=grip_deg, h_m=h)
                if grip_deg > p.max_grip_deg:
                    return self._fire("skewed", t, True, grip_deg=grip_deg, h_m=h)
                self.phase, self.t0, self.held_deg = "holding", t, grip_deg
                return None
            if closing:
                return None                              # on their way: judged once they have stopped
            if self._still(t, p.hover_s, p.hover_radius_m):
                return self._fire("hover", t, False, h_m=h)
            if t - self.t0 > p.approach_s:
                return self._fire("no_progress", t, False, h_m=h)
            if cube_xy is not None:
                d = float(np.linalg.norm(point - np.array([cube_xy[0], cube_xy[1], 0.006])))
                if self.best is None or d < self.best[0] - p.progress_m:
                    self.best = (d, t)
                elif t - self.best[1] > p.progress_s:
                    return self._fire("no_progress", t, False, h_m=h, distance_m=d)
            return None

        # holding
        if grip_deg > p.open_deg:
            if h <= p.release_h_m:
                return self._fire("released", t, False, h_m=h)
            return self._fire("dropped", t, False, h_m=h)
        # the angle too: a command on its way back up to open passes close to the measured angle
        lost = (gap <= p.held_margin_deg and grip_deg < self.held_deg - p.lost_deg) if held is None else not held
        if closing and lost and self._jaws_stopped(t):
            return self._fire("dropped", t, False, grip_deg=grip_deg, h_m=h)
        if self._still(t, p.carry_hover_s, p.hover_radius_m):
            return self._fire("carry_stall", t, True, h_m=h)
        if t - self.t0 > p.carry_s:
            return self._fire("carry_stall", t, True, h_m=h)
        return None
