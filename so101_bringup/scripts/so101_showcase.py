#!/usr/bin/env python3
"""A show routine for the real arm: one smooth, repeatable choreography, looped, with a repeatability number.

    so101_showcase.py                       # check only: speeds, accelerations, clearance (no motion)
    so101_showcase.py --go [--loops 3] [--scale 1.0]          # MOVES THE ARM

Sweeps left-right, a figure of eight in the air, up-down waves, the tip standing still in the air while
the arm moves around it, four crisp stops on the corners of a square, and two claps of the jaws. The
path is defined for the tip (pan angle, reach, height, pitch), blended with minimum-jerk profiles and
turned into joint angles at 50 Hz, so every joint is smooth. The slow band where the servos stick-slip
(below ~0.1 rad/s) is only crossed at the turning points.

Before moving, the whole path is checked: joint limits, speed, acceleration, and the hand's lowest
point >= --clearance above the table. --scale 2 = half speed. With --loops >= 2 the measured joints at the
stops of all loops are compared: the spread of the tip is the arm's repeatability as its encoders see it
(play in the gears is not in it). Recording: ~/so101_data/showcase/<time>.npz
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
D = math.radians
DT = 0.02
# how late each servo follows a moving goal (2026-12-22, best time shift of the first run): sent this much earlier
DELAY = [0.13, 0.08, 0.12, 0.09, 0.16]
VMAX, AMAX = 2.2, 14.0          # rad/s, rad/s^2 (ST3215 at 12 V: ~3 rad/s)
HOME = (0.0, 0.27, 0.145, 45.0, 0.0, 12.0)      # pan deg, reach m, height m, pitch deg (90 = down), roll deg, gripper deg


def mj(s):
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


class Path:
    """Task-space samples (pan, reach, height, pitch, roll, gripper), appended piece by piece."""

    def __init__(self, start):
        self.x, self.stops, self.marks = [np.array(start, float)], [], []

    def to(self, T, **kw):
        a, b = self.x[-1], self.x[-1].copy()
        for k, v in kw.items():
            b["pan reach height pitch roll grip".split().index(k)] = v
        for s in np.arange(1, round(T / DT) + 1) * DT / T:
            self.x.append(a + (b - a) * mj(s))

    def hold(self, T, stop=False):
        self.x += [self.x[-1].copy()] * round(T / DT)
        if stop:
            self.stops.append(len(self.x) - 1)

    def wave(self, T, fun):
        """fun(phase 0..1) -> offsets from here; starts and ends at zero offset, eased in time."""
        a = self.x[-1].copy()
        n = round(T / DT)
        for k in range(1, n + 1):
            s, e = k / n, 0.12
            # constant speed in the middle, minimum-jerk run-up and run-out
            u = np.interp(s, *_ease(e))
            self.x.append(a + np.array(fun(u), float))

    def mark(self, name):
        self.marks.append((name, (len(self.x) - 1) * DT))


def _ease(e, n=400):
    s = np.linspace(0, 1, n)
    v = np.minimum(mj(s / e), mj((1 - s) / e))
    c = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)])
    return s, c / c[-1]


def choreography():
    p, w = Path(HOME), 2 * math.pi
    p.mark("left-right sweeps")
    p.wave(6.4, lambda u: (45 * math.sin(2 * w * u), 0.02 * (1 - math.cos(4 * w * u)) / 2,
                           -0.03 * (1 - math.cos(4 * w * u)) / 2, 0, -50 * math.sin(2 * w * u), 0))
    p.mark("figure of eight")
    p.wave(6.0, lambda u: (26 * math.sin(2 * w * u), 0, 0.045 * math.sin(4 * w * u), 0, 0, 0))
    p.mark("up-down waves")
    p.wave(5.6, lambda u: (0, -0.03 * (1 - math.cos(2 * w * u)) / 2, 0.12 * (1 - math.cos(2 * w * u)) / 2,
                           -38 * (1 - math.cos(2 * w * u)) / 2, 0, 0))
    p.mark("tip stands still")
    p.wave(6.0, lambda u: (0, 0, 0, 20 * math.sin(2 * w * u) - 10 * (1 - math.cos(2 * w * u)) / 2, 0, 0))
    p.mark("square, crisp stops")
    for pan, h in ((-22, 0.19), (22, 0.19), (22, 0.10), (-22, 0.10), (-22, 0.19)):
        p.to(0.7, pan=pan, height=h)
        p.hold(0.4, stop=True)
    p.to(0.7, pan=0, height=HOME[2])
    p.mark("claps")
    for _ in range(2):
        p.to(0.3, grip=38)
        p.to(0.3, grip=HOME[5])
    p.hold(0.3, stop=True)
    return p


def solve_ik(model, X):
    """lift, elbow for the tip's reach and height; wrist_flex from the pitch. Newton, warm-started."""
    def fk(l, e, pitch):
        t = model.tip([0.0, l, e, pitch - l - e, 0.0])
        return np.array([t[0], t[2] - model.table_z])
    q, out = np.array([D(-30), D(20)]), []
    for pan, r, h, pitch, roll, _ in X:
        want = np.array([r, h])
        for _ in range(30):
            f = fk(*q, D(pitch))
            if np.abs(f - want).max() < 1e-6:
                break
            J = np.column_stack([(fk(q[0] + 1e-5, q[1], D(pitch)) - f) / 1e-5, (fk(q[0], q[1] + 1e-5, D(pitch)) - f) / 1e-5])
            q = q + np.clip(np.linalg.solve(J, want - f), -0.1, 0.1)
        else:
            raise SystemExit(f"no joint solution at reach {r:.3f}, height {h:.3f}, pitch {pitch:.0f}")
        out.append([D(pan), q[0], q[1], D(pitch) - q[0] - q[1], D(roll)])
    return np.array(out)


def check(model, Q, G, scale, clearance):
    from so101_manipulation.kinematics import within_limits
    v = np.abs(np.gradient(Q, DT * scale, axis=0))
    a = np.abs(np.gradient(np.gradient(Q, DT * scale, axis=0), DT * scale, axis=0))
    low = min(model.lowest(list(q), D(g))[1] - 0.0 for q, g in zip(Q[::5], G[::5]))
    print("  joint      range deg        max rad/s  max rad/s^2")
    for k, j in enumerate(ARM):
        print(f"  {j:14s}{math.degrees(Q[:, k].min()):6.0f} ..{math.degrees(Q[:, k].max()):4.0f}   {v[:, k].max():6.2f}   {a[:, k].max():6.1f}")
    print(f"  lowest point of the hand {low * 100:.1f} cm above the table")
    bad = [w for w in (within_limits(list(q)) for q in Q) if w]
    if bad:
        raise SystemExit(f"outside the joint limits: {bad[0]}")
    if v.max() > VMAX or a.max() > AMAX:
        raise SystemExit(f"too fast (limits {VMAX} rad/s, {AMAX} rad/s^2): use a larger --scale")
    if low < clearance:
        raise SystemExit(f"comes closer than {clearance * 100:.0f} cm to the table")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="move the real arm")
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0, help="time scale, 2 = half speed (>= 0.8)")
    ap.add_argument("--no-lead", action="store_true", help="do not send the joints early by their servo delay")
    ap.add_argument("--clearance", type=float, default=0.05, help="m above the table")
    a = ap.parse_args()
    if a.scale < 0.8:
        raise SystemExit("--scale must be >= 0.8")
    from so101_manipulation.kinematics import ArmModel
    model, p = ArmModel(), choreography()
    X = np.array(p.x)
    Q, G = solve_ik(model, X), X[:, 5]
    print(f"one loop {len(Q) * DT * a.scale:.1f} s: " + ", ".join(f"{n} ({t * a.scale:.0f} s)" for n, t in p.marks))
    check(model, Q, G, a.scale, a.clearance)
    if not a.go:
        print("check only; --go moves the arm")
        return
    run(model, Q, G, p.stops, a)


def path_start(t, ref, sent, dt):
    """When the controller began `sent`, by the best fit of its reference. (The first change of the
    reference comes up to 0.3 s late on a path that starts slowly, and read as a tracking error.)"""
    guess, S = t[np.argmax(np.abs(ref - ref[0]).max(1) > 1e-4)] - dt, np.arange(len(sent)) * dt
    k = np.arange(0, len(sent), 3)
    return min((guess + o for o in np.arange(-0.8, 0.1, 0.005)),
               key=lambda b: np.abs(np.column_stack([np.interp(b + S[k], t, ref[:, j]) for j in range(5)]) - sent[k]).mean())


def run(model, Q, G, stops, a):
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    import so101_gain_bench as gb
    rclpy.init()
    n = gb.make_node()(camera=False)
    ex = MultiThreadedExecutor(3)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    out = os.path.expanduser(f"~/so101_data/{getattr(a, "kind", "showcase")}/{time.strftime('%Y%m%d_%H%M%S')}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def goal(names, P, dt):
        g = n.FJT.Goal()
        g.trajectory.joint_names = names
        V = np.gradient(P, dt, axis=0)
        V[0] = V[-1] = 0
        for k in range(len(P)):
            g.trajectory.points.append(n.Point(positions=P[k].tolist(), velocities=V[k].tolist(), time_from_start=n.dur(0.1 + k * dt)))
        return g
    try:
        n.wait_state()
        n.move_to(list(Q[0]), speed=0.6)
        n.send(n.grip, goal(["gripper"], np.array([[D(G[0])]] * 30), 0.02), 5)
        P, GG, dt, L = np.tile(Q, (a.loops, 1)), np.tile(G, a.loops), DT * a.scale, len(Q)
        # every joint gets its own path early by its delay, so all of them arrive together
        s, end = np.arange(len(P)) * dt, (len(P) - 1) * dt
        S = np.arange(0.0, end + max(DELAY) + dt, dt)
        sent = np.column_stack([np.interp(S - max(DELAY) + d, s, P[:, k]) for k, d in enumerate(DELAY)]) if not a.no_lead else P
        lead = 0.0 if a.no_lead else max(DELAY)
        time.sleep(0.5)
        n.start_rec()
        n.grip.send_goal_async(goal(["gripper"], np.radians(GG)[:, None], dt))
        code = n.send(n.arm, goal(ARM, sent, dt), len(sent) * dt + 15)
        time.sleep(0.6)
        rec = n.stop_rec()
        names = list(n.wait_state().joint_names)
        order = [names.index(j) for j in ARM]
        t = np.array([s[0] for s in rec["state"]])
        ref = np.array([s[1] for s in rec["state"]])[:, order]
        fb = np.array([s[3] for s in rec["state"]])[:, order]
        np.savez_compressed(out, t=t, ref=ref, fb=fb, code=code, scale=a.scale, loops=a.loops, stops=np.array(stops), loop_points=L)
        t0 = path_start(t, ref, sent, dt)      # the first point of the sent path
        plan_t = t0 + lead + s                 # when the arm should be at each point of P
        k = np.arange(0, len(P), 3)
        real = np.column_stack([np.interp(plan_t[k], t, fb[:, j]) for j in range(5)])
        e = np.array([np.linalg.norm(model.tip(q) - model.tip(w)) for q, w in zip(real, P[k])]) * 1000
        print(f"done, code {code}; tip off the plan while moving: median {np.median(e):.1f} mm, 95 % {np.percentile(e, 95):.1f} mm, max {e.max():.1f} mm")
        pts = np.array([[model.tip(np.median(fb[np.abs(t - min(plan_t[lp * L + i], t[-1] - 0.05)) < 0.04], 0)) for i in stops] for lp in range(a.loops)])
        if a.loops > 1:
            dev = np.linalg.norm(pts - pts.mean(0), axis=2) * 1000
            print(f"repeatability at {len(stops)} stops x {a.loops} loops (encoders): mean {dev.mean():.2f} mm, max {dev.max():.2f} mm")
        print("saved", out)
    finally:
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
