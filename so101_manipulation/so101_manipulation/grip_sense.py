"""What the parallel gripper's servo tells about the object between its fingers: width, force, stiffness (no ROS).

Design: the pinion (pitch radius 13.5 mm) drives both racks, so a torque T gives T / (2 r) on each finger and the gap
changes by 0.4712 mm per degree. The ST3215 is rated 30 kg cm stalled at 12 V (data sheet), and its load
register is the motor's duty in %, so at standstill 1 % of load is at most 1.09 N per finger. That is the IDEAL
figure: the rack's friction is not in it, and no force was measured. The old rotating jaw reached ~98 mm from
its axis: 0.30 N per %. The same torque limit now presses ~3.6 times harder.

Measured on the real gripper, empty, 2027-01-01 (sweep at 13.2 deg/s, 20 % torque limit, servo P 32):
  load in free travel   4.0 % at 5.3 deg/s, 6.2 +- 0.5 % at 13.2, the same over the whole travel in both directions:
                        no tight spot
  top speed             32 deg/s at a 12 % torque limit, 70 at 25 % (2027-01-02)
                        -> friction ~2 %, back-EMF 1 % per 3 deg/s (the data sheet's 45 rpm would give 2.7)
  load per position error  0.78 % per tick at P 32 = 0.39 at P 16 (the stack's gain) = 4.4 % per degree; the old
                        gripper's squeeze log of 2026-11-22 has 4.5 at P 16
  finger on finger      standing still (2027-01-02, three runs alike): 4 -> 13.6 % load moves the fingers by 4 encoder
                        ticks (0.17 mm): ~53 N/mm. The stepwise motion is friction, so this is rough

So the width is good to a few tenths of a mm once the zero is known, a force step of ~2 % (2 N) can be told from
noise, and nothing stiffer than the gripper itself can be told apart: wood and metal both read "hard".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PINION_R_M = 0.0135
STALL_NM = 2.94                                        # 30 kg cm at 12 V, data sheet
N_PER_PCT = 0.01 * STALL_NM / (2 * PINION_R_M)         # per finger, ideal
MM_PER_DEG = math.radians(2 * PINION_R_M * 1000)
RIBS_MM = 3.0                                          # both fingers; the flat tips have none
NO_LOAD_DEG_S = 300.0                                  # fitted to the two top speeds and two free loads above
FRICTION_PCT = 2.0
LOAD_PER_DEG_P1 = 4.4 / 16                             # % per degree of position error, per unit of P gain
GRIPPER_N_PER_MM = 53.0                                # the gripper's own stiffness, finger on finger
# between the classes, N/mm: first guesses, to be set from the objects measured with it
SOFT_BELOW, HARD_ABOVE = 4.0, 40.0


def free_load_pct(speed_deg_s: float) -> float:
    """Load of the empty gripper moving at this speed."""
    return FRICTION_PCT + 100.0 * abs(speed_deg_s) / NO_LOAD_DEG_S


def top_speed_deg_s(torque_limit_pct: float) -> float:
    """Fastest the empty gripper can move under a torque limit."""
    return max(0.0, (torque_limit_pct - FRICTION_PCT) / 100.0 * NO_LOAD_DEG_S)


def force_n(load_pct: float, speed_deg_s: float = 0.0) -> float:
    """Squeezing force per finger (ideal, an upper bound) from the load while closing or holding."""
    return max(0.0, abs(load_pct) - free_load_pct(speed_deg_s)) * N_PER_PCT


def hold_force_n(squeeze_deg: float, torque_limit_pct: float, p_gain: float = 16) -> float:
    """Force on a hard object with the command `squeeze_deg` below the angle where it stopped the fingers."""
    return force_n(min(torque_limit_pct, squeeze_deg * LOAD_PER_DEG_P1 * p_gain))


def gap_mm(angle_deg: float, zero_deg: float = 0.0, ribs: bool = True) -> float:
    """Distance between the fingers, `zero_deg` = where they touch each other."""
    return (angle_deg - zero_deg) * MM_PER_DEG - (RIBS_MM if ribs else 0.0)


@dataclass
class Felt:
    width_mm: float           # unloaded: the gap extrapolated to zero force
    stiffness_n_mm: float     # of the object alone; inf = not softer than the gripper itself
    kind: str                 # "empty", "soft", "medium", "hard" or "unsure"
    force_n: float            # the hardest squeeze of the test
    fit_mm: float             # rms of the line through the steps


def analyse(angles_deg, loads_pct, zero_deg=0.0, ribs=True, gripper_n_mm=GRIPPER_N_PER_MM, empty_mm=1.0) -> Felt:
    """Width and stiffness from squeeze steps taken at standstill, loads rising from contact. Both the
    object and the gripper give under the force: d(gap)/dF = 1/k_object + 1/k_gripper."""
    F = np.array([force_n(v) for v in loads_pct])
    g = np.array([gap_mm(a, zero_deg, ribs) for a in angles_deg])
    use = F > 0
    if use.sum() < 3 or np.ptp(F[use]) < 2.0:
        return Felt(float(g[0]) if len(g) else math.nan, math.nan, "unsure", float(F.max(initial=0.0)), math.nan)
    F, g = F[use], g[use]
    slope, w = np.polyfit(F, g, 1)
    rms = float(np.sqrt(np.mean((g - (slope * F + w)) ** 2)))
    if w + (RIBS_MM if ribs else 0.0) < empty_mm:      # the flat tips met: nothing between them
        return Felt(float(w), math.nan, "empty", float(F.max()), rms)
    give = -slope - 1.0 / gripper_n_mm                 # mm/N of the object
    k = math.inf if give <= 1.0 / (4 * HARD_ABOVE) else 1.0 / give
    kind = "soft" if k < SOFT_BELOW else "hard" if k > HARD_ABOVE else "medium"
    return Felt(float(w), k, kind, float(F.max()), rms)


def gripper_stiffness(angles_deg, loads_pct) -> float:
    """N/mm of the gripper itself, from the same steps taken finger on finger (empty)."""
    F = np.array([force_n(v) for v in loads_pct])
    g = np.array([gap_mm(a, 0.0, False) for a in angles_deg])
    if (F > 0).sum() < 3:
        return math.nan
    s = np.polyfit(F[F > 0], g[F > 0], 1)[0]
    return -1.0 / s if s < 0 else math.nan
