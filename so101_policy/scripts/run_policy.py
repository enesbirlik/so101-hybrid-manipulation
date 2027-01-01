#!/usr/bin/env python3
"""Run a trained LeRobot policy (SmolVLA, ACT, ...) on the SO-101 through ROS: cameras + joints in, joint
targets out to the trajectory controllers.

    source ~/so101_ws/install/setup.bash          # ROS on PYTHONPATH (rclpy works in the LeRobot venv)
    ROS_DOMAIN_ID=42 ~/.venvs/lerobot/bin/python so101_policy/scripts/run_policy.py \
        --policy ~/so101_data/train/<run>/checkpoints/last/pretrained_model \
        --task "pick up the cube and place it at the target" --seconds 20

First in the MuJoCo world (so101_sim). On the real arm only with the user's go-ahead for that run
(CLAUDE.md), and with --max-step-deg small.

Observation: observation.state = the 6 measured joints in degrees (scripts/to_lerobot.py stores the dataset in
degrees; --units rad for a dataset kept in radians), one image per camera named like the dataset
(observation.images.wrist / .top). --rename-map maps them to the names the policy was trained on: SmolVLA
fine-tuned from smolvla_base uses camera1 (top) and camera2 (wrist), the default here; a policy trained on the
dataset's own names (ACT) needs --rename-map '{}'.

Action: one action per tick at --hz from policy.select_action. Chunking policies keep their own queue there
(ACT: n_action_steps, SmolVLA: n_action_steps of a chunk) and run the network only when it is empty, so
those ticks are slow (SmolVLA ~1 s on a GTX 1650) and the arm holds the last target meanwhile. The 6 joint
targets are converted to rad and sent as one-point trajectories. Safety, applied to every action: targets are
clamped to the joint limits and to at most --max-step-deg from the measured joint per step. The script stops
after --seconds or on Ctrl-C and then holds the measured pose. --dry-run logs the actions without sending them.

The Runner class is reused by eval_policy_sim.py, which loads a policy once for many episodes.
"""

import argparse
import json
import math
import os
import threading
import time

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM, GRIP = JOINTS[:5], JOINTS[5:]
# rad, from so101_moveit_config joint_limits / so101_calibration ranges (conservative)
LIMITS = {"shoulder_pan": (-1.9, 1.9), "shoulder_lift": (-1.74, 1.74), "elbow_flex": (-1.69, 1.69),
          "wrist_flex": (-1.65, 1.65), "wrist_roll": (-1.57, 1.57), "gripper": (0.0, 0.6)}
CAMERAS = {"wrist": "/wrist_camera/image_raw", "top": "/top_camera/image_raw"}
SMOLVLA_RENAME = ('{"observation.images.top": "observation.images.camera1", '
                  '"observation.images.wrist": "observation.images.camera2"}')


def add_policy_args(ap):
    ap.add_argument("--policy", required=True, help="pretrained_model folder of a checkpoint")
    ap.add_argument("--task", default="pick up the cube and place it at the target")
    ap.add_argument("--cameras", default="wrist,top", help="comma list of names (or name=/topic)")
    ap.add_argument("--rename-map", default=SMOLVLA_RENAME, help="JSON; '{}' for a policy trained on the dataset's names")
    ap.add_argument("--hz", type=float, default=15.0, help="action rate (the demos' fps)")
    ap.add_argument("--max-step-deg", type=float, default=4.0, help="largest change per action and joint")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--units", choices=["deg", "rad"], default="deg", help="joint units of the training dataset")
    ap.add_argument("--grip-min-deg", type=float, default=None,
                    help="never command the gripper below this (real arm: object width floor, 30 mm cube ~11.5)")
    ap.add_argument("--max-age-s", type=float, default=0.5,
                    help="stop (hold) when joint states or an image are older than this")


def queue_len(policy):
    """Actions left in the policy's chunk queue (None if it keeps none we know of)."""
    q = getattr(policy, "_action_queue", None)                       # ACT
    if q is None:
        q = getattr(policy, "_queues", {}).get("action")              # SmolVLA, diffusion, ...
    return None if q is None else len(q)


class Runner:
    def __init__(self, node, a):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState
        from trajectory_msgs.msg import JointTrajectory

        self.a = a
        path = os.path.expanduser(a.policy)
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = a.device
        self.cfg = cfg
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": a.device},
                                    "rename_observations_processor": {"rename_map": json.loads(a.rename_map)}})
        self.device = torch.device(a.device)

        self.cams = {}
        for c in a.cameras.split(","):
            name, _, topic = c.partition("=")
            self.cams[name] = topic or CAMERAS[name]
        expected = {k for k in cfg.input_features if k.startswith("observation.images.")}
        given = {json.loads(a.rename_map).get(f"observation.images.{c}", f"observation.images.{c}") for c in self.cams}
        if not given & expected:
            raise SystemExit(f"cameras {sorted(given)} match none of the policy's {sorted(expected)}: check --rename-map")
        self.missing_cams = sorted(expected - given)

        self.lock = threading.Lock()
        self.latest = {"q": None, "img": {}, "t_q": 0.0, "t_img": {}}
        self.node = node
        node.create_subscription(JointState, "/joint_states", self.on_js, 20)
        for name, topic in self.cams.items():
            node.create_subscription(Image, topic, self.on_img(name), qos_profile_sensor_data)
        self.pub_arm = node.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.pub_grip = node.create_publisher(JointTrajectory, "/gripper_controller/joint_trajectory", 10)

    def on_js(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            with self.lock:
                self.latest["q"] = np.array([d[j] for j in JOINTS], np.float32)
                self.latest["t_q"] = time.monotonic()

    def on_img(self, name):
        def cb(m):
            if m.encoding not in ("bgr8", "rgb8"):
                return
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            with self.lock:
                self.latest["img"][name] = img[:, :, ::-1].copy() if m.encoding == "bgr8" else img.copy()   # RGB
                self.latest["t_img"][name] = time.monotonic()
        return cb

    def wait_ready(self, timeout=10.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.lock:
                if self.latest["q"] is not None and all(c in self.latest["img"] for c in self.cams):
                    return
            time.sleep(0.05)
        raise SystemExit(f"no joint states / images ({', '.join(self.cams.values())}) within {timeout:.0f} s")

    def joints(self):
        with self.lock:
            return self.latest["q"].copy()

    def send(self, target, dt):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        dur = Duration(sec=int(dt), nanosec=int((dt % 1) * 1e9))
        for pub, names in ((self.pub_arm, ARM), (self.pub_grip, GRIP)):
            idx = [JOINTS.index(j) for j in names]
            pub.publish(JointTrajectory(joint_names=names, points=[JointTrajectoryPoint(
                positions=[float(target[i]) for i in idx], time_from_start=dur)]))

    def episode(self, seconds, dry_run=False, log=None, on_tick=None, verbose=True):
        """Run the policy for `seconds` from a fresh queue. on_tick(t, q, target) is called every tick with the
        measured joints and the targets just sent [rad]; a true answer ends the episode there and leaves the last
        command standing (a takeover goes on from it, a held cube stays held).
        Returns counts and inference times (chunk = ticks that ran the network)."""
        from lerobot.common.control_utils import predict_action
        a = self.a
        period = 1.0 / a.hz
        step_max = math.radians(a.max_step_deg)
        lo = np.array([LIMITS[j][0] for j in JOINTS], np.float32)
        if a.grip_min_deg is not None:
            lo[5] = max(lo[5], math.radians(a.grip_min_deg))
        hi = np.array([LIMITS[j][1] for j in JOINTS], np.float32)
        logf = open(os.path.expanduser(log), "a") if log else None
        self.policy.reset()
        n_act, clipped, t_all, t_chunk, late = 0, 0, [], [], 0
        start, handed_over, stale = time.monotonic(), False, {}
        try:
            while time.monotonic() - start < seconds and not handed_over:
                tick = time.monotonic()
                with self.lock:
                    q = self.latest["q"].copy()
                    now = time.monotonic()
                    ages = {"joints": now - self.latest["t_q"],
                            **{c: now - self.latest["t_img"].get(c, 0.0) for c in self.cams}}
                    obs = {f"observation.images.{c}": self.latest["img"][c] for c in self.cams}
                obs["observation.state"] = np.degrees(q).astype(np.float32) if a.units == "deg" else q
                stale = {k: round(v, 2) for k, v in ages.items() if v > a.max_age_s}
                if stale:
                    print(f"STOP: stale inputs {stale} s", flush=True)
                    break
                refill = queue_len(self.policy) in (0, None)
                ti = time.monotonic()
                act = predict_action(obs, self.policy, self.device, self.pre, self.post, use_amp=False,
                                     task=a.task, robot_type="so101")
                dt_inf = time.monotonic() - ti
                t_all.append(dt_inf)
                if refill:
                    t_chunk.append(dt_inf)
                act = np.asarray(act.squeeze(0).cpu().numpy() if hasattr(act, "cpu") else act, np.float32)[:6]
                if a.units == "deg":
                    act = np.radians(act).astype(np.float32)
                target = np.clip(np.clip(act, q - step_max, q + step_max), lo, hi)
                clipped += int(np.any(np.abs(target - act) > 1e-6))
                if not dry_run:
                    self.send(target, max(period * 1.5, 0.1))
                if on_tick:
                    handed_over = bool(on_tick(tick - start, q, target))
                if logf:
                    logf.write(json.dumps({"t": round(tick - start, 3), "q": q.round(4).tolist(),
                                           "action": act.round(4).tolist(), "refill": refill,
                                           "inf_ms": round(1000 * dt_inf, 1),
                                           "sent": None if dry_run else target.round(4).tolist()}) + "\n")
                n_act += 1
                if verbose and n_act % int(a.hz) == 0:
                    print(f"{tick - start:5.1f} s | action {np.degrees(act).round(1).tolist()} | "
                          f"inference {1000 * np.median(t_all[-int(a.hz):]):.0f} ms", flush=True)
                spare = period - (time.monotonic() - tick)
                late += int(spare < 0)
                time.sleep(max(0.0, spare))
        except KeyboardInterrupt:
            pass
        finally:
            if not dry_run and not handed_over:
                self.send(self.joints(), 0.5)              # hold where it is
            if logf:
                logf.close()
        ms = lambda v, f: round(1000 * f(v), 1) if v else None   # noqa: E731
        return dict(run_s=round(time.monotonic() - start, 2), actions=n_act, clamped=clipped, late_ticks=late, chunks=len(t_chunk),
                    stale=stale or None,
                    chunk_ms_median=ms(t_chunk, np.median), chunk_ms_max=ms(t_chunk, np.max),
                    step_ms_median=ms([t for t in t_all if t not in t_chunk] or t_all, np.median))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_args(ap)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", default="", help="jsonl of observations' joints and actions")
    a = ap.parse_args()

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    rclpy.init()
    n = rclpy.create_node("so101_run_policy")
    r = Runner(n, a)
    ex = SingleThreadedExecutor()
    ex.add_node(n)
    if r.missing_cams:
        print(f"policy inputs without a camera (left empty, as in training if they were absent there): {r.missing_cams}")
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    r.wait_ready()
    try:
        s = r.episode(a.seconds, dry_run=a.dry_run, log=a.log or None)
        print(f"{s['actions']} actions, {s['clamped']} clamped by the safety limits, {s['chunks']} network runs "
              f"(median {s['chunk_ms_median']} ms, max {s['chunk_ms_max']} ms), queued steps median "
              f"{s['step_ms_median']} ms, {s['late_ticks']} late ticks", flush=True)
    finally:
        ex.shutdown()
        spin.join(timeout=2)
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
