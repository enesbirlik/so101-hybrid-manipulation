#!/usr/bin/env python3
"""Servo gain bench: the same slow-motion and hold tests for fixed gains (baseline) and the fuzzy
gain scheduler, with one table per run so the two can be compared line by line.

MOVES THE REAL ARM through /arm_controller (and the gripper for the sync mark). Runs next to the
normal stack (demo.launch.py with camera:=true), never opens the servo bus itself.

    so101_gain_bench.py suite --tag baseline            # all tests (~4 min), table at the end
    so101_gain_bench.py suite --tag fuzzy --tests hold,sweep_lift
    so101_gain_bench.py hold --pose look --tag t1
    so101_gain_bench.py sweep --joint shoulder_pan --pose extended --tag t1
    so101_gain_bench.py table DIR [DIR ...]            # compare summaries (markdown)

Tests
  hold   <pose>: 2 s settle, then 10 s still. Per joint: static error (reference - measured),
         encoder p-p and tick changes per second (hunting), mean current; camera jitter.
  sweep  <joint> at <pose>: 0 -> -amp -> +amp -> 0 at 0.05 / 0.1 / 0.3 rad/s (day 7). On the
         constant-speed parts: lag (mean, p-p), ripple around a straight line (p-p, rms),
         dominant ripple frequency, stalls (encoder unchanged > 80 ms while commanded to move);
         camera jitter.
Camera jitter: ArUco markers (DICT_4X4_100, holds the paper and wooden cube ids) in
/wrist_camera/image_raw/compressed (640x360 at the default scale 0.5). Per marker id, the centre
track minus its 1 s centred moving average (hold: minus its median); rms and p-p of that residual
in pixels, median over markers. The camera sees play and flex the encoders miss (devlog day 9).

Before every move the joint-space path is checked against the joint limits and the table model
(arm >= 4 cm above the table). Raw samples: OUT/<tag>/<test>.jsonl; summary: OUT/<tag>/summary.jsonl
and summary.md. OUT defaults to ~/so101_data/gains/<date>.
"""
import argparse
import json
import math
import os
import threading
import time

import numpy as np

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
D = math.radians
# test poses [pan, lift, elbow, wrist_flex, roll] in rad
POSES = {
    "folded": [0.0, -1.45, 1.40, 0.75, 0.0],             # near the SRDF rest, gravity load small
    "look": [0.0, D(-74.3), D(41.4), D(90.0), D(-85.0)],  # pick node overview0
    "mid": [0.0, D(-20.0), D(10.0), D(60.0), 0.0],        # tip ~29 cm out, 13 cm up: lift / elbow sweeps
    "extended": [0.0, 0.0, 0.0, D(45.0), 0.0],            # tip ~34 cm out, 12 cm up: shoulder loaded most
}
SWEEPS = {  # test name -> (joint, pose, amplitude deg)
    "sweep_pan": ("shoulder_pan", "extended", 17.0),
    "sweep_lift": ("shoulder_lift", "mid", 12.0),     # +-12: at 0.3 rad/s the constant-speed part needs >= 0.5 s
    "sweep_elbow": ("elbow_flex", "mid", 12.0),
}
HOLDS = {"hold_folded": "folded", "hold_look": "look", "hold_extended": "extended"}
SUITE = ["hold_folded", "hold_look", "hold_extended", "sweep_pan", "sweep_lift", "sweep_elbow"]
SPEEDS = [0.05, 0.1, 0.3]
TRANSIT_SPEED = 0.5      # rad/s, largest joint change between test poses
MIN_CLEARANCE = 0.04     # m above the table along every move
TICK_DEG = 360.0 / 4096


# ---------------------------------------------------------------- analysis (no ROS)
def stall_lengths(t, x):
    """Durations of runs where x does not change, longer than 80 ms."""
    out, k, n = [], 1, len(x)
    while k < n:
        if x[k] == x[k - 1]:
            k0 = k
            while k < n and x[k] == x[k - 1]:
                k += 1
            d = t[min(k, n - 1)] - t[k0 - 1]
            if d > 0.08:
                out.append(d)
        k += 1
    return out


def analyse_sweep(t, ref, fb, speed, shaping=None):
    """Day-7 metrics on the constant-speed parts of one joint's sweep (rad in, deg out).
    shaping (dither / feedforward sweeps): the reference is smoothed over 0.25 s to find the
    constant-speed parts and the lag is taken against the nominal path (minus the offset)."""
    t = np.asarray(t) - t[0]
    ref, fb = np.asarray(ref), np.asarray(fb)
    sh = shaping or {}
    if sh.get("dither_deg", 0) > 0:
        k = max(1, int(round(0.25 / np.median(np.diff(t)))))
        ref = np.convolve(np.pad(ref, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    vref = np.gradient(ref, t)
    idx = np.flatnonzero(np.abs(np.abs(vref) - speed) < 0.15 * speed)
    if len(idx) == 0:
        return None
    err, rip, rip_lp, stalls, freqs, dur = [], [], [], [], [], 0.0
    by_dir = {}   # lag per direction of motion (gravity makes it differ on the lift / elbow)
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        g = g[(t[g] > t[g[0]] + 0.3) & (t[g] < t[g[-1]] - 0.3)]
        if len(g) < 50:
            continue
        tt, ff, rr = t[g], fb[g], ref[g]
        sgn = np.sign(np.mean(vref[g]))
        rr = rr - sgn * math.radians(sh.get("ff_deg", 0.0))            # the nominal path, not the shaped one
        err.append(np.degrees(rr - ff) * sgn)   # > 0 = behind the command
        by_dir.setdefault("lag_pos" if sgn > 0 else "lag_neg", []).append(err[-1])
        a, b = np.polyfit(tt, ff, 1)
        res = np.degrees(ff - (a * tt + b))
        rip.append(res)
        k = max(1, int(round(0.1 / np.median(np.diff(tt)))))
        lp = np.convolve(res, np.ones(k) / k, mode="valid")
        rip_lp.append(lp)
        stalls += stall_lengths(tt, ff)
        dt = np.median(np.diff(tt))
        sp = np.abs(np.fft.rfft(res - res.mean()))
        fq = np.fft.rfftfreq(len(res), dt)
        sel = fq > 0.5
        freqs.append(fq[sel][np.argmax(sp[sel])])
        dur += tt[-1] - tt[0]
    if not err:
        return None
    e, r = np.concatenate(err), np.concatenate(rip)
    return dict(lag_mean=float(e.mean()), lag_pp=float(np.ptp(e)),
                ripple_pp=float(np.mean([np.ptp(x) for x in rip])), ripple_rms=float(np.sqrt(np.mean(r ** 2))),
                ripple_lp_pp=float(np.mean([np.ptp(x) for x in rip_lp])),
                **{k: float(np.concatenate(v).mean()) for k, v in by_dir.items()},
                ripple_hz=float(np.median(freqs)), stalls=len(stalls),
                stall_max_ms=float(1000 * max(stalls)) if stalls else 0.0, const_s=float(dur))


def analyse_hold(t, ref, fb):
    """Static error and hunting of one joint held still (rad in, deg out)."""
    t, ref, fb = np.asarray(t), np.asarray(ref), np.asarray(fb)
    e = np.degrees(ref - fb)
    changes = int(np.count_nonzero(np.diff(fb)))
    span = max(t[-1] - t[0], 1e-6)
    return dict(err_mean=float(e.mean()), err_abs=float(np.abs(e).mean()), fb_pp=float(np.degrees(np.ptp(fb))),
                ticks_per_s=changes / span)


def marker_tracks(frames, gate_px=25.0):
    """frames: [(t, [(id, u, v), ...])] -> list of tracks [(t, u, v), ...]. One wooden cube carries the
    same id on all six faces, so an id alone does not name one marker: each detection joins the track
    of the same id whose last point is nearest and within gate_px, else starts a new track."""
    tracks = []      # dict(id, last, rows)
    for t, dets in frames:
        taken = set()
        for k, u, v in dets:
            best, bd = None, gate_px
            for n, tr in enumerate(tracks):
                if tr["id"] != k or n in taken:
                    continue
                d = math.hypot(u - tr["last"][0], v - tr["last"][1])
                if d < bd:
                    best, bd = n, d
            if best is None:
                tracks.append(dict(id=k, last=(u, v), rows=[]))
                best = len(tracks) - 1
            taken.add(best)
            tracks[best]["last"] = (u, v)
            tracks[best]["rows"].append((t, u, v))
    return [tr["rows"] for tr in tracks]


def camera_jitter(frames, mode, window_s=1.0, min_share=0.6):
    """frames: [(t, [(id, u, v), ...])]. Residual of each marker's centre track: minus its median ('hold')
    or minus a straight line fitted over a centred window_s ('move': removes the smooth motion, keeps
    the shake). -> dict or None (no track in >= min_share of the frames)."""
    if len(frames) < 10:
        return None
    rms, pp, used = [], [], []
    for rows in marker_tracks(frames):
        if len(rows) < min_share * len(frames):
            continue
        a = np.array(rows)
        t, uv = a[:, 0], a[:, 1:]
        if mode == "hold":
            res = uv - np.median(uv, axis=0)
        else:
            res = np.empty_like(uv)
            for i, ti in enumerate(t):
                m = np.abs(t - ti) <= window_s / 2
                if m.sum() < 4:
                    res[i] = 0.0
                    continue
                A = np.stack([t[m] - ti, np.ones(m.sum())], axis=1)
                coef, *_ = np.linalg.lstsq(A, uv[m], rcond=None)
                res[i] = uv[i] - coef[1]
        r = np.linalg.norm(res, axis=1)
        rms.append(float(np.sqrt(np.mean(r ** 2))))
        pp.append(float(max(np.ptp(res[:, 0]), np.ptp(res[:, 1]))))
        used.append(len(rows))
    if not used:
        return None
    return dict(jitter_px_rms=float(np.median(rms)), jitter_px_pp=float(np.median(pp)), markers=len(used),
                fps=float((len(frames) - 1) / max(frames[-1][0] - frames[0][0], 1e-6)))


# ---------------------------------------------------------------- tables
COLS = [("test", "test", "{}"), ("joint", "joint", "{}"), ("speed", "rad/s", "{:.2f}"),
        ("lag_mean", "lag °", "{:.2f}"), ("lag_pos", "lag + °", "{:.2f}"), ("lag_neg", "lag − °", "{:.2f}"), ("ripple_pp", "ripple p-p °", "{:.2f}"), ("ripple_lp_pp", "ripple 10Hz-lp °", "{:.2f}"), ("stalls", "stalls>80ms", "{}"),
        ("stall_max_ms", "max ms", "{:.0f}"), ("err_mean", "static err °", "{:+.2f}"),
        ("fb_pp", "enc p-p °", "{:.2f}"), ("ticks_per_s", "ticks/s", "{:.1f}"), ("current_ma", "mA", "{:.0f}"),
        ("jitter_px_rms", "cam jitter px rms", "{:.2f}"), ("jitter_px_pp", "cam p-p px", "{:.2f}"),
        ("markers", "markers", "{}")]


def fmt(row, key, f):
    v = row.get(key)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f.format(v)


def markdown(rows, with_tag=False):
    cols = ([("tag", "run", "{}")] if with_tag else []) + COLS
    out = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r, k, f) for k, _, f in cols) + " |")
    return "\n".join(out)


def load_summary(d):
    p = os.path.join(d, "summary.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def compare(dirs):
    rows = []
    for d in dirs:
        rows += load_summary(d)
    rows.sort(key=lambda r: (r["test"], r.get("joint", ""), r.get("speed", 0), r["tag"]))
    return markdown(rows, with_tag=True)


# ---------------------------------------------------------------- ROS side
def make_node():
    import cv2
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectoryPoint

    def dur(t):
        return Duration(sec=int(t), nanosec=int((t % 1) * 1e9))

    class Bench(Node):
        def __init__(self, camera=True):
            super().__init__("so101_gain_bench")
            self.lock = threading.Lock()
            self.state = None
            self.rec = None          # dict of lists while recording
            g_state, g_cam = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
            self.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state",
                                     self.on_state, 200, callback_group=g_state)
            self.create_subscription(DynamicJointState, "/dynamic_joint_states", self.on_dyn, 50, callback_group=g_state)
            # the fuzzy scheduler's per-cycle state (inputs, rule strengths, P / I), when it runs
            self.create_subscription(String, "/fuzzy_gains/state", self.on_sched, 50, callback_group=g_state)
            if camera:
                d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
                if hasattr(cv2.aruco, "ArucoDetector"):
                    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
                    self.detect = lambda g: det.detectMarkers(g)[:2]
                else:
                    p = cv2.aruco.DetectorParameters_create()
                    self.detect = lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)[:2]
                self.create_subscription(CompressedImage, "/wrist_camera/image_raw/compressed", self.on_image,
                                         qos_profile_sensor_data, callback_group=g_cam)
            self.arm = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
            self.grip = ActionClient(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")
            self.cv2 = cv2
            self.FJT, self.Point, self.dur = FollowJointTrajectory, JointTrajectoryPoint, dur

        @staticmethod
        def stamp(h):
            return h.stamp.sec + h.stamp.nanosec * 1e-9

        def on_state(self, m):
            with self.lock:
                self.state = m
                if self.rec is not None:
                    self.rec["state"].append((self.stamp(m.header), list(m.reference.positions),
                                              list(m.reference.velocities), list(m.feedback.positions)))

        def on_dyn(self, m):
            with self.lock:
                if self.rec is None:
                    return
                row = {}
                for n, iv in zip(m.joint_names, m.interface_values):
                    row[n] = dict(zip(iv.interface_names, iv.values))
                self.rec["dyn"].append((self.stamp(m.header), row))

        def on_sched(self, m):
            with self.lock:
                if self.rec is not None:
                    self.rec["sched"].append(m.data)

        def on_image(self, m):
            with self.lock:
                if self.rec is None:
                    return
            img = self.cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), self.cv2.IMREAD_GRAYSCALE)
            if img is None:
                return
            corners, ids = self.detect(img)
            d = []          # every detection: a wooden cube shows the same id on several faces
            if ids is not None:
                for c, i in zip(corners, ids.flatten()):
                    u, v = c.reshape(4, 2).mean(axis=0)
                    d.append((int(i), float(u), float(v)))
            with self.lock:
                if self.rec is not None:
                    self.rec["cam"].append((self.stamp(m.header), d))

        # -- helpers
        def wait_state(self, timeout=10.0):
            end = time.time() + timeout
            while time.time() < end:
                with self.lock:
                    if self.state is not None:
                        return self.state
                time.sleep(0.05)
            raise RuntimeError("no /arm_controller/controller_state (is the stack running?)")

        def current(self):
            s = self.wait_state()
            return list(s.joint_names), list(s.feedback.positions)

        def start_rec(self):
            with self.lock:
                self.rec = dict(state=[], dyn=[], cam=[], sched=[])

        def stop_rec(self):
            with self.lock:
                r, self.rec = self.rec, None
            return r

        def send(self, client, goal, timeout):
            if not client.wait_for_server(timeout_sec=5.0):
                raise RuntimeError("trajectory action server not available")
            f = client.send_goal_async(goal)
            end = time.time() + 10
            while not f.done():
                if time.time() > end:
                    raise RuntimeError("goal not answered")
                time.sleep(0.02)
            h = f.result()
            if not h.accepted:
                raise RuntimeError("goal rejected")
            r = h.get_result_async()
            end = time.time() + timeout
            while not r.done():
                if time.time() > end:
                    h.cancel_goal_async()
                    raise RuntimeError("goal timed out (cancelled)")
                time.sleep(0.02)
            return r.result().result.error_code

        def check_path(self, names, a, b):
            from so101_manipulation.kinematics import ArmModel, within_limits
            if not hasattr(self, "model"):
                self.model = ArmModel()
            qa = [a[names.index(j)] for j in ARM]
            qb = [b[names.index(j)] for j in ARM]
            bad = within_limits(qb)
            if bad:
                raise RuntimeError(f"target outside the limits: {bad}")
            c = self.model.path_clearance(qa, qb, 0.0)
            if c < MIN_CLEARANCE:
                raise RuntimeError(f"path comes {c * 100:.1f} cm above the table (< {MIN_CLEARANCE * 100:.0f} cm)")

        def move_to(self, target, speed=TRANSIT_SPEED):
            names, cur = self.current()
            tgt = [target[ARM.index(n)] for n in names]
            self.check_path(names, cur, tgt)
            T = max(2.0, max(abs(x - y) for x, y in zip(cur, tgt)) / speed)
            goal = self.FJT.Goal()
            goal.trajectory.joint_names = names
            p = self.Point(positions=tgt, velocities=[0.0] * len(names), time_from_start=self.dur(T))
            goal.trajectory.points.append(p)
            code = self.send(self.arm, goal, T + 10)
            if code != 0:
                raise RuntimeError(f"move failed, error code {code}")

        def sweep_goal(self, names, start, j, waypoints, speed, dither_deg=0.0, dither_hz=0.0, ff_deg=0.0):
            """Day-7 profile: straight segments at `speed`, 0.5 s hold at each turn.
            dither_deg / dither_hz: a sine added to the swept joint while it moves (stick-slip remedy:
            keep the joint out of static friction); ff_deg: an offset in the direction of motion
            (friction pre-compensation). Points every 10 ms when dithering, else 100 ms."""
            goal = self.FJT.Goal()
            goal.trajectory.joint_names = names
            t, prev = 0.0, start[j]
            A, w_d, ff = math.radians(dither_deg), 2 * math.pi * dither_hz, math.radians(ff_deg)
            step = 0.01 if A > 0 and dither_hz > 0 else 0.1
            for w in waypoints:
                seg = abs(w - prev) / speed
                n = max(2, int(seg / step))
                sgn = math.copysign(1.0, w - prev)
                for k in range(1, n + 1):
                    tk = t + seg * k / n
                    pos = list(start)
                    moving = k < n
                    # dither and offset fade in / out over 0.2 s at the segment ends
                    ramp = min(1.0, (seg * k / n) / 0.2, (seg - seg * k / n) / 0.2) if moving else 0.0
                    pos[j] = prev + (w - prev) * k / n + ramp * (sgn * ff + A * math.sin(w_d * tk))
                    v = [0.0] * len(names)
                    v[j] = 0.0 if not moving else sgn * speed + ramp * A * w_d * math.cos(w_d * tk)
                    goal.trajectory.points.append(self.Point(positions=pos, velocities=v,
                                                             time_from_start=self.dur(tk)))
                t += seg + 0.5
                goal.trajectory.points.append(self.Point(positions=list(goal.trajectory.points[-1].positions),
                                                         velocities=[0.0] * len(names), time_from_start=self.dur(t)))
                prev = w
            return goal, t

        def gripper_sync(self):
            """OPEN -> CLOSE once (empty jaws, closes to 0 deg, not into the stop): sync mark for the phone video."""
            for pos, T in [(0.6, 0.8), (0.0, 0.8)]:
                goal = self.FJT.Goal()
                goal.trajectory.joint_names = ["gripper"]
                goal.trajectory.points.append(self.Point(positions=[pos], velocities=[0.0], time_from_start=self.dur(T)))
                self.send(self.grip, goal, T + 5)
            return time.time()

    return Bench


def dyn_mean(dyn, joint, key):
    v = [row[joint][key] for _, row in dyn if joint in row and key in row[joint]]
    return float(np.mean(v)) if v else float("nan")


def gains_seen(dyn, joint):
    """p/i values over the run if the hardware exposes them (fuzzy branch), else None."""
    out = {}
    for key in ("p_coefficient", "i_coefficient"):
        v = [row[joint][key] for _, row in dyn if joint in row and key in row[joint]]
        if v:
            out[key] = [float(min(v)), float(max(v))]
    return out or None


def save_raw(path, rec, names, meta):
    with open(path, "w") as f:
        f.write(json.dumps(dict(meta=meta, names=names)) + "\n")
        for t, r, v, fb in rec["state"]:
            f.write(json.dumps(dict(k="s", t=t, ref=r, vref=v, fb=fb)) + "\n")
        for t, row in rec["dyn"]:
            f.write(json.dumps(dict(k="d", t=t, v=row)) + "\n")
        for t, d in rec["cam"]:
            f.write(json.dumps(dict(k="c", t=t, m=d)) + "\n")
        for d in rec.get("sched", []):
            f.write('{"k": "f", "v": ' + d + "}\n")


def run_hold(node, name, pose, out, tag, settle=2.0, duration=10.0):
    node.move_to(POSES[pose])
    time.sleep(settle)
    node.start_rec()
    time.sleep(duration)
    rec = node.stop_rec()
    names = list(node.wait_state().joint_names)
    save_raw(os.path.join(out, f"{name}.jsonl"), rec, names, dict(test=name, pose=pose))
    t = [s[0] for s in rec["state"]]
    cam = camera_jitter(rec["cam"], "hold") or {}
    rows = []
    for j in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]:
        i = names.index(j)
        r = analyse_hold(t, [s[1][i] for s in rec["state"]], [s[3][i] for s in rec["state"]])
        r.update(tag=tag, test=name, joint=j, pose=pose, current_ma=1000 * dyn_mean(rec["dyn"], j, "current"),
                 gains=gains_seen(rec["dyn"], j), **cam)
        rows.append(r)
    return rows


def run_sweep(node, name, joint, pose, amp_deg, out, tag, speeds=SPEEDS, shaping=None):
    node.move_to(POSES[pose])
    time.sleep(1.0)
    names, start = node.current()
    start = [POSES[pose][ARM.index(n)] for n in names]   # the commanded pose, not the sagging one
    j = names.index(joint)
    c, amp = start[j], math.radians(amp_deg)
    for w in (c - amp, c + amp):       # the extremes must be safe too
        q = list(start)
        q[j] = w
        node.check_path(names, start, q)
    rows = []
    for sp in speeds:
        goal, T = node.sweep_goal(names, start, j, [c - amp, c + amp, c], sp, **(shaping or {}))
        node.start_rec()
        code = node.send(node.arm, goal, T + 10)
        time.sleep(0.5)
        rec = node.stop_rec()
        save_raw(os.path.join(out, f"{name}_{sp}.jsonl"), rec, names,
                 dict(test=name, joint=joint, pose=pose, speed=sp, amp_deg=amp_deg, error_code=code, shaping=shaping))
        t = [s[0] for s in rec["state"]]
        r = analyse_sweep(t, [s[1][j] for s in rec["state"]], [s[3][j] for s in rec["state"]], sp, shaping) or {}
        cam = camera_jitter(rec["cam"], "move") or {}
        r.update(tag=tag, test=name, joint=joint, pose=pose, speed=sp, error_code=code, shaping=shaping,
                 current_ma=1000 * dyn_mean(rec["dyn"], joint, "current"), gains=gains_seen(rec["dyn"], joint), **cam)
        rows.append(r)
        print("  " + markdown([r]).splitlines()[-1], flush=True)
        time.sleep(1.0)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("suite", "hold", "sweep"):
        p = sub.add_parser(n)
        p.add_argument("--tag", required=True, help="run name, e.g. baseline or fuzzy_shoulder")
        p.add_argument("--out", default=os.path.expanduser("~/so101_data/gains/" + time.strftime("%Y%m%d")))
        p.add_argument("--no-camera", action="store_true")
        p.add_argument("--no-sync", action="store_true", help="skip the gripper OPEN->CLOSE sync mark")
        p.add_argument("--end-pose", default="look", choices=list(POSES) + ["none"])
        if n == "suite":
            p.add_argument("--tests", default=",".join(SUITE), help=",".join(SUITE))
        if n == "hold":
            p.add_argument("--pose", required=True, choices=list(POSES))
        if n == "sweep":
            p.add_argument("--joint", required=True, choices=ARM[:4])
            p.add_argument("--pose", default="mid", choices=list(POSES))
            p.add_argument("--amp-deg", type=float, default=8.0)
            p.add_argument("--speeds", default="0.05,0.1,0.3")
            p.add_argument("--dither-deg", type=float, default=0.0, help="sine added to the swept joint while it moves")
            p.add_argument("--dither-hz", type=float, default=0.0)
            p.add_argument("--ff-deg", type=float, default=0.0, help="offset in the direction of motion (friction pre-compensation)")
    p = sub.add_parser("table")
    p.add_argument("dirs", nargs="+")
    a = ap.parse_args()

    if a.cmd == "table":
        print(compare(a.dirs))
        return

    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    out = os.path.join(a.out, a.tag)
    os.makedirs(out, exist_ok=True)
    rclpy.init()
    node = make_node()(camera=not a.no_camera)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    rows = []
    try:
        node.wait_state()
        if not a.no_sync:
            ts = node.gripper_sync()
            print(f"sync mark (gripper closed) at wall clock {ts:.3f}", flush=True)
            with open(os.path.join(out, "sync.jsonl"), "a") as f:
                f.write(json.dumps(dict(wall=ts, cmd=a.cmd)) + "\n")
        if a.cmd == "suite":
            tests = [x.strip() for x in a.tests.split(",") if x.strip()]
        elif a.cmd == "hold":
            tests = [f"hold_{a.pose}"]
            HOLDS.setdefault(tests[0], a.pose)
        else:
            tests = [f"sweep_{a.joint}_{a.pose}"]
            SWEEPS[tests[0]] = (a.joint, a.pose, a.amp_deg)
        for name in tests:
            print(f"== {name}", flush=True)
            if name in HOLDS:
                r = run_hold(node, name, HOLDS[name], out, a.tag)
                print(markdown(r), flush=True)
            elif name in SWEEPS:
                joint, pose, amp = SWEEPS[name]
                speeds = [float(x) for x in a.speeds.split(",")] if a.cmd == "sweep" else SPEEDS
                shaping = (dict(dither_deg=a.dither_deg, dither_hz=a.dither_hz, ff_deg=a.ff_deg)
                           if a.cmd == "sweep" else None)
                r = run_sweep(node, name, joint, pose, amp, out, a.tag, speeds, shaping)
            else:
                raise SystemExit(f"unknown test {name}")
            rows += r
            with open(os.path.join(out, "summary.jsonl"), "a") as f:
                for x in r:
                    f.write(json.dumps(x) + "\n")
        if a.end_pose != "none":
            node.move_to(POSES[a.end_pose])
    finally:
        if rows:
            md = markdown(load_summary(out))
            with open(os.path.join(out, "summary.md"), "w") as f:
                f.write(f"# {a.tag} ({time.strftime('%Y-%m-%d %H:%M')})\n\n{md}\n")
            print("\n" + md + f"\n\nsaved in {out}", flush=True)
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
