#!/usr/bin/env python3
"""A model of one ST3215 joint as the arm really moves it, for a simulator that behaves like the real arm.

The ideal simulated joint (mock_components, Gazebo's PID) follows its command exactly. The real one does
not: its goal is a whole tick, it sticks in gear friction until the error reaches a breakaway that grows
with the gravity load, then moves at a speed set by the servo's P loop until the error is small again, and
the position comes back a tick-rounded, slightly late reading. That gap is what made moves planned on the
ideal model come out differently on the arm.

Model, per joint, stepped at 1 kHz:
  goal   g = round((ref + host offset) / tick)                      ticks, what the bus sends
  sag    the loaded P loop settles sag * moment_arm_cm ticks short of g
  stuck  stays put until |g - x| >= breakaway(dir) = max(1, base - k * moment_arm_cm * dir)
  moving v = clip(kp * (g - x), +-vmax); sticks again once |g - x| < kinetic * breakaway
  read   fb = round(x / tick), `delay` samples late

Fitted to recorded joint sweeps (ref vs fb at 100 Hz) with scripts/fit_servo_model.py.
"""

import math
from dataclasses import dataclass, field

import numpy as np

TICK = 2 * math.pi / 4096
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def gravity_arm_cm(joint, lift, elbow, wrist):
    """Horizontal moment arm of the load the joint lifts (same fit as so101_hardware/friction_offset.hpp)."""
    if joint == "shoulder_lift":
        return 100.0 * (0.0985 * np.cos(lift - 1.3269) + 0.0764 * np.cos(lift + elbow - 0.0535)
                        + 0.0244 * np.cos(lift + elbow + wrist + 0.0001))
    if joint == "elbow_flex":
        return 100.0 * (0.1112 * np.cos(lift + elbow - 0.0526) + 0.0367 * np.cos(lift + elbow + wrist))
    return np.zeros_like(np.asarray(lift, float))


@dataclass
class ServoParams:
    kp: float = 20.0          # 1/s: speed per unit error while moving
    vmax: float = 3.0         # rad/s
    base: float = 4.0         # breakaway with no load, ticks
    k: float = 0.0            # breakaway per cm of moment arm against gravity, ticks/cm
    kinetic: float = 0.3      # moving stops once the error is below this fraction of the breakaway
    delay: int = 1            # read-back delay, 10 ms samples
    sag: float = 0.0          # steady-state P-loop error under gravity, ticks per cm of moment arm (+: sags low)

    def as_dict(self):
        return dict(kp=self.kp, vmax=self.vmax, base=self.base, k=self.k, kinetic=self.kinetic, delay=self.delay,
                    sag=self.sag)


IDEAL = ServoParams(kp=1e4, vmax=100.0, base=0.0, k=0.0, kinetic=0.0, delay=0)


@dataclass
class ServoState:
    x: float
    moving: bool = False
    hist: list = field(default_factory=list)


def simulate(params, ref, arm_cm, x0=None, dt=0.01, sub=10, quantize=True):
    """Joint positions read back for a reference series `ref` (rad, one per dt), with the gravity moment arm
    `arm_cm` per sample (0 for joints without gravity load). Returns fb (rad)."""
    ref = np.asarray(ref, float)
    arm_cm = np.broadcast_to(np.asarray(arm_cm, float), ref.shape)
    x = float(ref[0] if x0 is None else x0)
    moving = False
    h = dt / sub
    out = np.empty_like(ref)
    for i in range(len(ref)):
        g = round(ref[i] / TICK) * TICK if quantize else ref[i]
        g -= params.sag * arm_cm[i] * TICK          # where the loaded servo settles instead of the goal
        for _ in range(sub):
            e = g - x
            d = 1 if e > 0 else -1
            br = max(1.0, params.base - params.k * arm_cm[i] * d) * TICK if params.base > 0 else 0.0
            if not moving and abs(e) >= br and abs(e) > 0:
                moving = True
            if moving:
                if abs(e) < params.kinetic * br or abs(e) < 0.5 * TICK:
                    moving = False
                else:
                    v = max(-params.vmax, min(params.vmax, params.kp * e))
                    step = v * h
                    x += step if abs(step) < abs(e) else e
        out[i] = round(x / TICK) * TICK if quantize else x
    if params.delay > 0:
        out = np.concatenate([np.full(params.delay, out[0]), out[:-params.delay]])
    return out


def load_sweep(path):
    """A recorded sweep (so101_gain_bench jsonl): meta, joint names, t, ref (N x 5), fb (N x 5)."""
    import json
    lines = open(path).read().splitlines()
    head = json.loads(lines[0])
    s = [json.loads(line) for line in lines[1:] if line.startswith('{"k": "s"')]
    t = np.array([r["t"] for r in s])
    return head.get("meta", {}), head["names"], t - t[0], np.array([r["ref"] for r in s]), np.array([r["fb"] for r in s])


def arm_for(joint, names, q):
    li, ei, wi = (names.index(j) for j in ("shoulder_lift", "elbow_flex", "wrist_flex"))
    return gravity_arm_cm(joint, q[:, li], q[:, ei], q[:, wi])


def metrics(ref, fb_real, fb_sim):
    """Errors that matter for the task: tracking error of the model vs the arm, and lag statistics."""
    err = fb_sim - fb_real
    lag_real, lag_sim = ref - fb_real, ref - fb_sim
    v_real = np.abs(np.diff(fb_real)) < 0.5 * TICK
    v_sim = np.abs(np.diff(fb_sim)) < 0.5 * TICK
    return dict(rms_deg=float(np.degrees(np.sqrt(np.mean(err ** 2)))),
                max_deg=float(np.degrees(np.max(np.abs(err)))),
                lag_real_deg=float(np.degrees(np.mean(np.abs(lag_real)))),
                lag_sim_deg=float(np.degrees(np.mean(np.abs(lag_sim)))),
                still_real=float(np.mean(v_real)), still_sim=float(np.mean(v_sim)))
