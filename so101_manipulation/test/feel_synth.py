"""Synthetic gripper closing curves for the tests: a position loop pressing on an object, with the noise measured on
the real arm (2026-11-22: free blocked 0.43 +-0.09 deg, 0.088 deg ticks, load = 1.3 + 4.54 x blocked +-0.35 %,
current ~ 6 mA + 0.34 mA x load^2 in 6.5 mA steps). The objects' stiffness is a GUESS, except `paper` (fitted to the
crushed paper cube of that day). Not a test file; fake_object.py uses the objects as well."""

import math

import numpy as np

TICK = 360 / 4096
KP, LOAD0 = 4.54, 1.3
FREE, FREE_STD = 0.43, 0.085


def wall(contact, k=20.0):
    """rigid: `k` %/deg is the flex of the printed jaws (from the wooden cube's contact and hold angles)"""
    return lambda x: k * max(0.0, contact - x)


def paper(contact=14.0):
    return wall(contact, 2.4)


def sock(contact, soft_deg=5.0, f0=1.0, solid=None):
    """force grows exponentially with the compression: f0 (e^(d / soft_deg) - 1); `solid`: angle where it is a wall"""
    def force(x):
        d = max(0.0, contact - x)
        return f0 * (math.exp(min(d / soft_deg, 20)) - 1) + (20.0 * max(0.0, solid - x) if solid is not None else 0.0)
    return force


def rest_angle(cmd, force, free=FREE, limit=100.0):
    """where the jaws stand: the servo's push KP (x - cmd - free) balances the object's force"""
    if force is None or force(cmd + free) <= 0:
        return cmd + free
    lo, hi = cmd + free, 120.0
    for _ in range(40):
        x = (lo + hi) / 2
        if min(limit, KP * (x - cmd - free)) < force(x):
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


class Jaws:
    """One gripper: step(t, cmd) -> (measured, load, current)."""

    def __init__(self, force=None, seed=0, limit=20.0, bump=0.0, slip_at=None, freeze=None):
        self.force, self.rng, self.limit = force, np.random.default_rng(seed), limit
        self.bump, self.slip_at, self.freeze = bump, slip_at, freeze
        self.last, self.x = None, None

    def step(self, t, cmd):
        if self.freeze and self.freeze[0] <= t < self.freeze[1] and self.last:
            return self.last                                    # a failed bus read repeats the last state
        force = self.force
        if self.slip_at is not None and cmd < self.slip_at:
            force = None                                        # it slid out of the jaws
        free = FREE + self.rng.normal(0, FREE_STD)
        if self.bump and 16 < cmd < 18:
            free += self.bump                                   # pushing the cube along the table first
        x = rest_angle(cmd, force, free, self.limit)
        x = round(x / TICK) * TICK
        load = round((LOAD0 + KP * (x - cmd) + self.rng.normal(0, 0.35)) / 0.4) * 0.4
        load = max(-self.limit, min(self.limit, load))
        cur = max(0, round((6 + 0.34 * load ** 2 * self.rng.normal(1, 0.15)) / 6.5 + self.rng.normal(0, 0.4))) * 0.0065
        self.last = (x, load, cur)
        return self.last


def close(feel, jaws, start=30.0, floor=-9.0, speed=6.0, rate=50.0, settle=0.4, stop=True, mangle=None):
    """Ramp the command down into `feel` until it is firm or at the floor; `mangle(k, sample)` edits samples."""
    t = k = 0
    while True:
        cmd = max(floor, start - speed * t)
        s = (t, cmd, *jaws.step(t, cmd))
        if mangle:
            s = mangle(k, s)
        if s is not None:
            feel.update(*s)
        if (stop and feel.firm) or t > (start - floor) / speed + settle:
            return feel.result()
        k += 1
        t = k / rate
