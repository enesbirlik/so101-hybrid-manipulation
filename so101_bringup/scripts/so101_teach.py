#!/usr/bin/env python3
"""Teach a motion by hand, then let the arm repeat it.

    so101_teach.py record NAME               # TORQUE OFF: hold the arm, move it, hold it still 2 s to finish
    so101_teach.py play NAME                 # check only: length, speeds, clearance (no motion)
    so101_teach.py play NAME --go [--loops 3] [--slow 1.5]        # MOVES THE ARM
    so101_teach.py list

record: after a countdown the servos let go (support the arm!). The recording starts by itself with the
first movement and ends when the arm is held still for 2 s; then the torque comes back on, so keep holding
until it says so. Both hands stay free for the arm. The gripper is recorded too.
play: the hand's jitter is filtered out, the motion is slowed down if a joint would be too fast, and the
whole path, with the way from the present pose to its start, is checked against the joint limits and the
table before anything moves. The gripper repeats the angles it had: it does not squeeze an object.
Motions: ~/so101_data/teach/NAME.npz
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from so101_showcase import AMAX, ARM, DT, VMAX, check, mj  # noqa: E402

DIR = os.path.expanduser("~/so101_data/teach")
MOVE_RAD, STILL_RAD, STILL_S = 0.03, 0.02, 2.0     # what counts as moving / as held still, on any joint
SMOOTH_S = 0.08                                    # sigma of the jitter filter
RETURN_RAD_S = 0.6                                 # way back to the start between loops


def finished(t, Q):
    """(first moving sample, True once the arm moved and was then still for STILL_S)."""
    moved = np.flatnonzero(np.abs(Q - Q[0]).max(1) > MOVE_RAD)
    if not len(moved):
        return None, False
    w = t >= t[-1] - STILL_S
    return moved[0], bool(t[-1] - t[moved[0]] > STILL_S and np.ptp(Q[w], axis=0).max() < STILL_RAD)


def clean(t, Q):
    """Recorded samples (arm + gripper, rad) -> the motion at DT without its still ends, jitter filtered,
    starting and ending at rest."""
    move = np.abs(Q - Q[0]).max(1) > MOVE_RAD / 2
    still = np.abs(Q - Q[-1]).max(1) > STILL_RAD
    a = t[np.argmax(move)] - 0.2
    b = t[len(t) - 1 - np.argmax(still[::-1])] + 0.2
    s = np.arange(max(a, t[0]), min(b, t[-1]), DT)
    P = np.column_stack([np.interp(s, t, Q[:, k]) for k in range(Q.shape[1])])
    n = round(4 * SMOOTH_S / DT)
    g = np.exp(-0.5 * (np.arange(-n, n + 1) * DT / SMOOTH_S) ** 2)
    pad = np.vstack([np.repeat(P[:1], 2 * n, 0), P, np.repeat(P[-1:], 2 * n, 0)])   # still ends: no step at the start
    return np.column_stack([np.convolve(c, g / g.sum(), "same") for c in pad.T])[n:-n]


def time_scale(P):
    """>= 1: how much slower the motion must run to stay 20 % below the speed and acceleration limits."""
    v = np.abs(np.gradient(P, DT, axis=0))
    a = np.abs(np.gradient(np.gradient(P, DT, axis=0), DT, axis=0))
    return max(1.0, v.max() / (0.8 * VMAX), math.sqrt(a.max() / (0.8 * AMAX)))


def blend(a, b, speed):
    """Minimum-jerk joint move a -> b."""
    T = max(0.6, 1.9 * float(np.abs(b - a).max()) / speed)
    return a + (b - a) * mj(np.arange(1, round(T / DT) + 1) * DT / T)[:, None]


def record(a):
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import JointState
    from so101_teach_check import Teach
    rclpy.init()
    node, rows, names = Teach(), [], ARM + ["gripper"]
    node.create_subscription(JointState, "/joint_states",
                             lambda m: rows.append([time.monotonic()] + [m.position[m.name.index(j)] for j in names]), 100)
    ex = MultiThreadedExecutor(2)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    limp = False
    try:
        node.wait_inputs()
        for k in range(a.countdown, 0, -1):
            print(f"HOLD THE ARM: the servos let go in {k} ...", flush=True)
            time.sleep(1)
        limp = True
        node.torque(False)
        time.sleep(0.5)
        i0, told = len(rows), False
        print("TORQUE OFF. Move the arm; hold it still for 2 s to finish.", flush=True)
        while True:
            time.sleep(0.1)
            d = np.array(rows[i0:])
            if len(d) < 10:
                continue
            first, done = finished(d[:, 0], d[:, 1:])
            if first is not None and not told:
                told = True
                print("recording ...", flush=True)
            if done:
                break
            if d[-1, 0] - d[0, 0] > a.max_s:
                print(f"stopped after {a.max_s:.0f} s")
                break
    finally:
        if limp:
            node.torque(True)      # holds the present pose
            print("TORQUE ON: you can let go", flush=True)
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    if finished(d[:, 0], d[:, 1:])[0] is None:
        raise SystemExit("the arm did not move: nothing saved")
    os.makedirs(DIR, exist_ok=True)
    P = clean(d[:, 0], d[:, 1:])
    np.savez_compressed(path_of(a.name), P=P, raw=d)
    print(f"saved {path_of(a.name)}: {len(P) * DT:.1f} s\ncheck it: so101_teach.py play {a.name}")


def path_of(name):
    return os.path.join(DIR, os.path.basename(name) + ".npz")


def play(a):
    from so101_manipulation.kinematics import ArmModel
    model, P = ArmModel(), np.load(path_of(a.name))["P"]
    need = time_scale(P)
    a.scale = max(a.slow, need)
    taught = len(P)
    if a.loops > 1:
        P = np.vstack([P, blend(P[-1], P[0], RETURN_RAD_S)])
    Q, G = P[:, :5], np.degrees(P[:, 5])
    print(f"{a.name}: taught {taught * DT:.1f} s, plays in {taught * DT * a.scale:.1f} s"
          + (f" ({need:.1f}x slower than taught: speed limits)" if need > 1 and a.scale == need else ""))
    check(model, Q, G, a.scale, a.clearance)
    if not a.go:
        print("check only; --go moves the arm")
        return
    way = blend(np.array(present_pose()), Q[0], RETURN_RAD_S)
    low = min(model.lowest(list(q), math.radians(G[0]))[1] for q in way)
    if low < a.clearance:
        raise SystemExit(f"the way from here to the start comes {low * 100:.1f} cm close to the table: raise the arm first (LOOK)")
    from so101_showcase import run
    a.no_lead, a.kind = False, "teach/runs"
    run(model, Q, G, [2, taught - 1], a)


def present_pose():
    import rclpy
    from rclpy.wait_for_message import wait_for_message
    from sensor_msgs.msg import JointState
    rclpy.init()
    n = rclpy.create_node("so101_teach_pose")
    ok, m = wait_for_message(JointState, n, "/joint_states", time_to_wait=5.0)
    n.destroy_node()
    rclpy.shutdown()
    if not ok:
        raise SystemExit("no /joint_states: is the control stack running?")
    return [m.position[m.name.index(j)] for j in ARM]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="TORQUE OFF: teach a motion by hand")
    r.add_argument("name")
    r.add_argument("--countdown", type=int, default=5, help="s before the servos let go")
    r.add_argument("--max-s", type=float, default=60.0)
    p = sub.add_parser("play", help="check a motion; with --go repeat it")
    p.add_argument("name")
    p.add_argument("--go", action="store_true", help="move the real arm")
    p.add_argument("--loops", type=int, default=1)
    p.add_argument("--slow", type=float, default=1.0, help="time scale, 2 = half speed (>= 1)")
    p.add_argument("--clearance", type=float, default=0.01, help="m above the table")
    sub.add_parser("list", help="the saved motions")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a)
    elif a.cmd == "play":
        a.slow = max(1.0, a.slow)
        play(a)
    else:
        for f in sorted(os.listdir(DIR)) if os.path.isdir(DIR) else []:
            if f.endswith(".npz"):
                print(f"{f[:-4]:20s} {len(np.load(os.path.join(DIR, f))['P']) * DT:5.1f} s")


if __name__ == "__main__":
    main()
