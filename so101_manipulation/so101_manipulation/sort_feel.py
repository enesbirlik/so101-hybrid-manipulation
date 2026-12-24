"""The closing move of the sorting task, watched by touch (no ROS).

The label comes from so101_manipulation.feel.GripFeel, developed on its own branch; load_feel() takes it when it is
there and SimpleFeel otherwise, which has the same interface and only looks at how the jaws are held back:
a rigid object stops them, cloth lets them follow the command part of the way, nothing lets them through.

How hard the jaws may push here (a cube was crushed on 2026-11-22):
- the command may go below the object's width only while the low torque limit is confirmed (the node checks
  that before it lowers its gripper floor);
- even then the closing ends as soon as the feel calls the grip firm, or the jaws are `max_blocked_deg` behind their
  command whatever the feel says, and the command stays `squeeze` below where they stand (hold_command).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import soft_grasp as sg


@dataclass
class FeelResult:
    label: str = "unsure"                 # empty | cube | sock | unsure
    confidence: float = 0.0
    features: dict = field(default_factory=dict)


@dataclass
class SimpleFeelParams:
    blocked_deg: float = 1.2              # jaws this far behind the command (over the free lag) = something is there
    follow_rigid: float = 0.35            # from there on a cube's jaws follow the command at most this much ...
    follow_soft: float = 0.5              # ... cloth lets them follow at least this much
    cube_deg: tuple = (9.0, 16.0)         # jaw angle where a 30 mm cube stops them (12.6 nominal)


class SimpleFeel:
    """Stand-in for GripFeel: same update() / result()."""

    def __init__(self, params=None):
        self.p = params if isinstance(params, SimpleFeelParams) else SimpleFeelParams()
        self.rows = []

    def update(self, t_s, command_deg, measured_deg, load_pct=math.nan, current_a=math.nan):
        self.rows.append((t_s, command_deg, measured_deg, load_pct, current_a))

    def result(self) -> FeelResult:
        p, n = self.p, len(self.rows)
        if n < 10:
            return FeelResult("unsure", 0.0, {"samples": n})
        lag = [m - c for _, c, m, _, _ in self.rows]
        free = sorted(lag[: max(5, n // 4)])[max(5, n // 4) // 2]          # median of the first quarter: still open
        first = next((i for i in range(n - 2) if all(v - free > p.blocked_deg for v in lag[i:i + 3])), None)
        f = {"samples": n, "free_lag_deg": free, "end_blocked_deg": lag[-1] - free, "final_deg": self.rows[-1][2]}
        if first is None:
            return FeelResult("empty", 0.9, f)
        travel = self.rows[first][1] - self.rows[-1][1]
        follow = (self.rows[first][2] - self.rows[-1][2]) / travel if travel > 0.3 else 0.0
        f.update(contact_deg=self.rows[first][2], follow=follow)
        if follow <= p.follow_rigid and p.cube_deg[0] <= self.rows[-1][2] <= p.cube_deg[1]:
            return FeelResult("cube", 0.85, f)
        if follow >= p.follow_soft:
            return FeelResult("sock", 0.85, f)
        return FeelResult("unsure", 0.4, f)


def load_feel(source="auto"):
    """(factory() -> feel object, its name). source: auto (feel.py if it exists), feel, simple."""
    if source not in ("auto", "feel", "simple"):
        raise ValueError(f"feel_source '{source}': auto, feel or simple")
    if source != "simple":
        try:
            from . import feel
        except ImportError:
            if source == "feel":
                raise
        else:
            params = next((getattr(feel, n) for n in ("GripFeelParams", "FeelParams", "Params") if hasattr(feel, n)), None)
            return (lambda: feel.GripFeel(params() if params else None)), "feel.GripFeel"
    return SimpleFeel, "SimpleFeel (stand-in)"


def closing_trajectory(start_deg, end_deg, slow_from_deg, slow_deg_s, fast_deg_s, gap_zero_mm=13.0, gap_per_deg_mm=1.35):
    """[(angle deg, velocity deg/s, time s)]: fast to slow_from_deg, then a steady slow close to end_deg."""
    # soft_grasp's ramp with its floor put at end_deg and its slow part starting at slow_from_deg
    P = sg.SoftGraspParams(closing_speed_deg_s=slow_deg_s, edge_mm=gap_zero_mm + gap_per_deg_mm * end_deg, squeeze_mm=0.0,
                           window_deg=0.0, gap_zero_mm=gap_zero_mm, gap_per_deg_mm=gap_per_deg_mm)
    ramp, _ = sg.close_ramp(start_deg, slow_from_deg, P, fast_deg_s, 0.0)
    return sg.ramp_trajectory(start_deg, ramp, P)


class BlockWatch:
    """True once the jaws are more than `max_blocked_deg` behind the command for `samples` in a row."""

    def __init__(self, max_blocked_deg, samples=3):
        self.limit, self.samples, self.hits = max_blocked_deg, samples, 0

    def update(self, command_deg, measured_deg) -> bool:
        self.hits = self.hits + 1 if measured_deg - command_deg > self.limit else 0
        return self.hits >= self.samples


def hold_command(kind, command_deg, measured_deg, end_deg, squeeze_deg) -> float:
    """Gripper command to hold with: `squeeze_deg[kind]` below where the jaws stand, never below the
    end of the closing move, never tighter than the close itself went."""
    return max(end_deg, command_deg, measured_deg - squeeze_deg.get(kind, 0.0))
