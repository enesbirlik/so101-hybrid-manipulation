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
degrees; --units rad for a dataset kept in radians), one image
per camera named like the dataset (observation.images.wrist / .top). --rename-map maps them to the
names the policy was trained on (SmolVLA base: camera1, camera2), as in training.

Action: 6 joint targets in the dataset's units, converted to rad and sent at --hz as one-point trajectories. Safety, applied to every action:
targets are clamped to the joint limits and to at most --max-step-deg from the measured joint per step.
The script stops after --seconds or on Ctrl-C and then holds the measured pose. --dry-run logs the actions
without sending them.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="pretrained_model folder of a checkpoint")
    ap.add_argument("--task", default="pick up the cube and place it at the target")
    ap.add_argument("--cameras", default="wrist,top", help="comma list of names (or name=/topic)")
    ap.add_argument("--rename-map", default='{"observation.images.top": "observation.images.camera1", '
                    '"observation.images.wrist": "observation.images.camera2"}')
    ap.add_argument("--hz", type=float, default=15.0, help="action rate (the demos' fps)")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--max-step-deg", type=float, default=4.0, help="largest change per action and joint")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--units", choices=["deg", "rad"], default="deg", help="joint units of the training dataset")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", default="", help="jsonl of observations' joints and actions")
    a = ap.parse_args()

    import rclpy
    import torch
    from builtin_interfaces.msg import Duration
    from lerobot.common.control_utils import predict_action
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    path = os.path.expanduser(a.policy)
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = a.device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": a.device},
                                "rename_observations_processor": {"rename_map": json.loads(a.rename_map)}})
    device = torch.device(a.device)

    cams = {}
    for c in a.cameras.split(","):
        name, _, topic = c.partition("=")
        cams[name] = topic or CAMERAS[name]

    rclpy.init()
    n = rclpy.create_node("so101_run_policy")
    lock = threading.Lock()
    latest = {"q": None, "img": {}}

    def on_js(m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            with lock:
                latest["q"] = np.array([d[j] for j in JOINTS], np.float32)

    def on_img(name):
        def cb(m):
            if m.encoding not in ("bgr8", "rgb8"):
                return
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            with lock:
                latest["img"][name] = img[:, :, ::-1].copy() if m.encoding == "bgr8" else img.copy()   # RGB
        return cb

    n.create_subscription(JointState, "/joint_states", on_js, 20)
    for name, topic in cams.items():
        n.create_subscription(Image, topic, on_img(name), qos_profile_sensor_data)
    pub_arm = n.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
    pub_grip = n.create_publisher(JointTrajectory, "/gripper_controller/joint_trajectory", 10)
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()

    t0 = time.monotonic()
    while time.monotonic() - t0 < 10.0:
        with lock:
            ready = latest["q"] is not None and all(c in latest["img"] for c in cams)
        if ready:
            break
        time.sleep(0.05)
    else:
        raise SystemExit(f"no joint states / images ({', '.join(cams.values())}) within 10 s")

    def send(target, dt):
        dur = Duration(sec=int(dt), nanosec=int((dt % 1) * 1e9))
        for pub, names in ((pub_arm, ARM), (pub_grip, GRIP)):
            idx = [JOINTS.index(j) for j in names]
            msg = JointTrajectory(joint_names=names,
                                  points=[JointTrajectoryPoint(positions=[float(target[i]) for i in idx], time_from_start=dur)])
            pub.publish(msg)

    log = open(os.path.expanduser(a.log), "a") if a.log else None
    period = 1.0 / a.hz
    step_max = math.radians(a.max_step_deg)
    lo = np.array([LIMITS[j][0] for j in JOINTS], np.float32)
    hi = np.array([LIMITS[j][1] for j in JOINTS], np.float32)
    policy.reset()
    n_act, clipped, t_inf = 0, 0, []
    start = time.monotonic()
    try:
        while time.monotonic() - start < a.seconds:
            tick = time.monotonic()
            with lock:
                q = latest["q"].copy()
                obs = {f"observation.images.{c}": latest["img"][c] for c in cams}
            obs["observation.state"] = np.degrees(q).astype(np.float32) if a.units == "deg" else q
            ti = time.monotonic()
            act = predict_action(obs, policy, device, pre, post, use_amp=False, task=a.task, robot_type="so101")
            t_inf.append(time.monotonic() - ti)
            act = np.asarray(act.squeeze(0).cpu().numpy() if hasattr(act, "cpu") else act, np.float32)[:6]
            if a.units == "deg":
                act = np.radians(act).astype(np.float32)
            target = np.clip(np.clip(act, q - step_max, q + step_max), lo, hi)
            clipped += int(np.any(np.abs(target - act) > 1e-6))
            if not a.dry_run:
                send(target, max(period * 1.5, 0.1))
            if log:
                log.write(json.dumps({"t": round(tick - start, 3), "q": q.round(4).tolist(), "action": act.round(4).tolist(),
                                      "sent": None if a.dry_run else target.round(4).tolist()}) + "\n")
            n_act += 1
            if n_act % int(a.hz) == 0:
                print(f"{tick - start:5.1f} s | action {np.degrees(act).round(1).tolist()} | "
                      f"inference {1000 * np.median(t_inf[-int(a.hz):]):.0f} ms", flush=True)
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        with lock:
            q = latest["q"].copy()
        if not a.dry_run:
            send(q, 0.5)              # hold where it is
        print(f"{n_act} actions, {clipped} clamped by the safety limits, inference median "
              f"{1000 * np.median(t_inf) if t_inf else float('nan'):.0f} ms", flush=True)
        if log:
            log.close()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
