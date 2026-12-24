#!/usr/bin/env python3
"""Record labelled closing curves: what do empty jaws, a cube and a sock feel like? (for feel.py)

    so101_feel_collect                                  # dry run: prints the plan, moves nothing
    so101_feel_collect --go                             # guided: asks what is between the jaws, closes 5 times, asks again
    so101_feel_collect --go --label sock --object grey_sock --closes 10

Bring the arm to a pose with the open jaws well clear of the table (LOOK is good) and stay in this terminal. For each
round: hold the object between the open jaws (a cube flat against the fixed jaw, a sock crumpled as on the table),
type what it is, press Enter, take the hand away once the jaws hold it. The jaws open again after ~1 s, so catch it;
Enter closes the next time (--stays: no question in between). A dropped object ends in a wrong label: say so when
asked ("d" throws the round away).

About 10 closes each on 2-3 cubes, 3 or more socks (thin and thick, folded and crumpled) and empty jaws are enough
for a first so101_feel_train. Empty closes are done in several rounds, or they cannot be cross-validated.

Every close is one ~/so101_data/feel/<session>/close_NNN.npz: `samples` (t, command, measured, load, current; as
GripFeel got them), every /gripper_controller/controller_state (ref_*) and every /dynamic_joint_states
message (dyn_*: position, velocity, load, current of all joints) with their own stamps, and `meta` (JSON).
MOVES THE GRIPPER with --go, at a low torque limit (feel_close.py). Ctrl-C opens nothing: the jaws stop pressing
and the torque limit is restored."""

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import asdict

import numpy as np

from .feel import LABELS, FeelParams
from .feel_close import CloseParams, FeelClose, FeelError, RosGripper
from .feel_train import FEEL_DIR, load_model

FIELDS = ("position", "velocity", "load", "current")


class Recorder:
    """Every message of both topics, while `on`."""

    def __init__(self):
        self.on, self.ref, self.dyn, self.joints = False, [], [], []

    def start(self):
        self.ref, self.dyn, self.on = [], [], True

    @staticmethod
    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def state(self, m):
        if self.on and m.reference.positions and m.feedback.positions:
            self.ref.append((self.stamp(m), m.reference.positions[0], m.feedback.positions[0]))

    def dynamic(self, m):
        if not self.on:
            return
        v = {n: dict(zip(iv.interface_names, iv.values)) for n, iv in zip(m.joint_names, m.interface_values)}
        if not self.joints:
            self.joints = sorted(n for n in v if "position" in v[n])
        self.dyn.append((self.stamp(m), [[v.get(j, {}).get(k, math.nan) for j in self.joints] for k in FIELDS]))

    def arrays(self):
        self.on = False
        ref, dyn = np.array(self.ref, float).reshape(-1, 3), list(self.dyn)
        t0 = min([r[0] for r in self.ref[:1]] + [d[0] for d in dyn[:1]], default=0.0)
        out = dict(ref_t=ref[:, 0] - t0, ref_rad=ref[:, 1], ref_measured_rad=ref[:, 2], dyn_t=np.array([d[0] - t0 for d in dyn]))
        vals = np.array([d[1] for d in dyn], float).reshape(len(dyn), len(FIELDS), -1)
        out.update({f"dyn_{k}": vals[:, i].astype(np.float32) for i, k in enumerate(FIELDS)})
        return out


def ask(text, default=""):
    try:
        return input(text).strip() or default
    except EOFError:
        return "q"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="really move the gripper")
    ap.add_argument("--label", choices=LABELS, help="record this one label, one round, then stop")
    ap.add_argument("--object", default="", help="which one: cube_54, grey_sock ... (cross-validation leaves out whole objects)")
    ap.add_argument("--note", default="", help="free text stored with the closes: crumpled, off-centre ...")
    ap.add_argument("--closes", type=int, default=5, help="closes per round")
    ap.add_argument("--open-deg", type=float, default=CloseParams.open_deg)
    ap.add_argument("--floor-deg", type=float, default=FeelParams.floor_deg)
    ap.add_argument("--speed-deg-s", type=float, default=CloseParams.speed_deg_s)
    ap.add_argument("--torque-limit", type=float, default=CloseParams.torque_limit, help="0.1 %% units, at most 300")
    ap.add_argument("--stays", action="store_true", help="the object stays put when the jaws open (a cube standing on the "
                    "table): do not ask before every close")
    ap.add_argument("--yes", action="store_true", help="ask nothing at all: mock hardware only")
    ap.add_argument("--out", default=FEEL_DIR)
    a = ap.parse_args()
    if not -9.0 <= a.floor_deg < a.open_deg <= 55.0 or not 1.0 <= a.speed_deg_s <= 12.0 or a.closes < 1:
        ap.error("need -9 <= --floor-deg < --open-deg <= 55, 1 <= --speed-deg-s <= 12, --closes >= 1")
    if a.yes and not a.label:
        ap.error("--yes needs --label")
    close_p = CloseParams(open_deg=a.open_deg, speed_deg_s=a.speed_deg_s, torque_limit=a.torque_limit)
    feel_p = FeelParams(floor_deg=a.floor_deg)
    print(f"each close: jaws {a.open_deg:g} -> {a.floor_deg:g} deg at {a.speed_deg_s:g} deg/s (at most "
          f"{(a.open_deg - a.floor_deg) / a.speed_deg_s:.0f} s), torque limit {a.torque_limit / 10:g} %, stops at a firm grip "
          f"(~{1.3 + 4.54 * (feel_p.firm_deg + feel_p.free_blocked_deg):.0f} % load)")
    if not a.go:
        print("dry run: nothing was moved. Add --go to record.")
        return 0

    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    from .motion import Motion
    # rclpy's own Ctrl-C handler shuts the context down first, and then nothing can be published any more: the jaws
    # would keep pressing and the torque limit stay low. Here Ctrl-C is a plain KeyboardInterrupt.
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    node, group, rec, info = rclpy.create_node("so101_feel_collect"), ReentrantCallbackGroup(), Recorder(), {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String, "/cube_pick_place/state", lambda m: info.update(json.loads(m.data)), latched)
    node.create_subscription(String, "/robot_description", lambda m: info.update(
        mock=any(k in m.data for k in ("mock_components", "SO101SimServo"))), latched)
    motion = Motion(node, group)
    grip = RosGripper(node, motion, group, rec)
    ex = MultiThreadedExecutor(3)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    session = os.path.join(os.path.expanduser(a.out), time.strftime("%Y%m%d_%H%M%S"))
    hand, k, rnd, code = FeelClose(grip, close_p, feel_p, load_model()), 0, 0, 0
    try:
        if not motion.ready():
            raise FeelError("no joint states or controllers (is the control stack running?)")
        end = time.monotonic() + 3.0
        while time.monotonic() < end and ("mock" not in info or grip.latest() is None or time.monotonic() < end - 1.5):
            time.sleep(0.05)
        if a.yes and not info.get("mock"):
            raise FeelError("--yes is for mock hardware only")
        if info.get("state", "idle") != "idle" or info.get("held"):
            raise FeelError("the pick node is busy or holds something")
        print("MOCK hardware" if info.get("mock") else "REAL gripper", "| data:", session)
        os.makedirs(session, exist_ok=True)
        last = dict(label=a.label or "empty", object=a.object, note=a.note)
        while True:
            if a.label:
                what = dict(last)
            else:
                ans = ask(f"\nwhat is between the jaws? empty / cube / sock [name], q = done [{last['label']} {last['object']}]: ",
                          f"{last['label']} {last['object']}").split(maxsplit=1)
                if ans[0] == "q":
                    break
                if ans[0] not in LABELS:
                    print("empty, cube, sock or q")
                    continue
                what = dict(last, label=ans[0], object=ans[1] if len(ans) > 1 else "")
            what["object"] = what["object"].strip() or ("nothing" if what["label"] == "empty" else what["label"])
            hand.open()
            if not a.yes and ask(f"{what['label']} ({what['object']}): in place between the open jaws, arm clear of the table? "
                                 f"Enter = {a.closes} closes, s = skip: ") in ("s", "q"):
                continue
            files = []
            for i in range(a.closes):
                if i and not (a.yes or a.stays or what["label"] == "empty") and \
                        ask("  back in place? Enter = close, s = end this round: ") in ("s", "q"):
                    break
                rec.start()
                r = hand.close()
                time.sleep(0.4)                       # the hold is recorded too
                held = grip.latest()
                arr = rec.arrays()
                f = r.feel
                meta = dict(what, round=rnd, close=i, mock=bool(info.get("mock")), wall=time.time(), stopped_by=r.stopped_by,
                            stop_deg=r.stop_deg, hold_command_deg=r.hold_deg, hold_measured_deg=held[2], seconds=round(r.seconds, 2),
                            said=f.label, confidence=round(f.confidence, 2), why=f.why, joints=rec.joints, close_params=asdict(close_p),
                            feel_params=asdict(feel_p), units="samples: s, deg, deg, %, A; ref_/dyn_position: rad; dyn_velocity: rad/s")
                files.append(os.path.join(session, f"close_{k:03d}.npz"))
                np.savez_compressed(files[-1], samples=np.array(r.samples, float), meta=json.dumps(meta), **arr)
                k += 1
                n, span = len(arr["dyn_t"]), np.ptp(arr["dyn_t"]) if len(arr["dyn_t"]) > 1 else math.nan
                print(f"  {i + 1}/{a.closes} {what['label']:5} -> {f.label} {f.confidence:.2f} | {f.why} | stopped by {r.stopped_by} at "
                      f"{r.stop_deg:.1f} deg, {r.seconds:.1f} s, {n} telemetry rows at {n / span:.0f} Hz", flush=True)
                hand.open()
                if r.stopped_by in ("telemetry", "torque_limit"):
                    raise FeelError(f"the close was stopped: {r.stopped_by}")
            if not hand.make_safe():
                raise FeelError("the torque limit was not restored")
            if not a.yes and ask("keep this round? Enter = yes, d = throw it away: ") == "d":
                for p in files:
                    os.remove(p)
            rnd += 1
            last = what
            if a.label:
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
        code = 130
    except Exception as e:  # noqa: BLE001 - FeelError, MotionError: say it and clean up
        print(f"stopped: {e}")
        code = 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second Ctrl-C must not cut the cleanup short
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if not hand.make_safe():
            code = code or 1
        print(f"torque limit now {motion.gripper_torque_limit()}; {k} closes in {session}")
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
