#!/usr/bin/env python3
"""Automatic pick-and-place demonstrations for a learned policy.

  so101_record_demos 54 --episodes 10                  move cube_54 to random free points, record each move
  so101_record_demos 54 --episodes 50 --scale 2.0      slower, smoother chains (default 1.5)

Each episode runs the fast chain (so101_fast_pick) to a random free target in the place band. Recording
starts when the chain has seen the cube from the LOOK pose and ends after the hand has risen off the placed
cube. Sampled at --fps:

  state   measured joints  (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper), rad
  action  controller reference of the same joints (what the trajectory controllers command), rad
  images  the newest frame of every camera in --cameras, JPEG
  load    servo load of the same joints, % (signed like the joint)      } contact signals from /dynamic_joint_states;
  current servo current, A (magnitude, 6.5 mA steps)                    } NaN where the hardware reports none

Raw episodes go to ~/so101_data/demos/raw/<session>/ep_NNNN/ (frames.npz, images/<camera>/NNNNN.jpg,
meta.json with the target, the outcome and where the cube was seen after the release). A demo is marked
successful when the chain reported OK and the placed cube was seen within --max-err-mm of the target.
scripts/to_lerobot.py (LeRobot venv) turns a session into a LeRobot dataset.

Stops after 3 failed episodes in a row.

In the MuJoCo world (so101_sim), with SO101_FAST_PICK_DIR=~/so101_data/fast_pick_sim so the arm's chain log
stays clean, and --fast-args=--no-bias (the saved bias is the real arm's): --cameras "wrist,top=/top_camera/image_raw" adds the overhead view, and
--before-episode /so101_sim_world/randomize changes light, table and camera placement before every episode
(its answer goes into meta.json as `scene`). --sim-world /so101_sim_world starts every episode from a fresh
random cube pose (yaw +-45 deg) and shows the green target disc, so the policy can see where to place.
"""

import argparse
import json
import math
import os
import subprocess
import threading
import time

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERA_TOPICS = {"wrist": "/wrist_camera/image_raw"}
RAW_ROOT = os.path.expanduser("~/so101_data/demos/raw")
FAST_LOG = os.path.join(os.path.expanduser(os.environ.get("SO101_FAST_PICK_DIR", "~/so101_data/fast_pick")), "log.jsonl")


def call_trigger(node, name, timeout=5.0):
    """Call a std_srvs/Trigger service (the executor spins in its own thread) -> its message, or None."""
    from std_srvs.srv import Trigger
    cli = node.create_client(Trigger, name)
    try:
        if not cli.wait_for_service(timeout_sec=timeout):
            return None
        fut = cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout:
            time.sleep(0.01)
        if not fut.done() or not fut.result().success:
            return None
        msg = fut.result().message
        try:
            return json.loads(msg)
        except ValueError:
            return msg
    finally:
        node.destroy_client(cli)


def set_params(node, target_node, values: dict, timeout=5.0) -> bool:
    """Set string parameters of another node -> True if all were accepted."""
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    cli = node.create_client(SetParameters, f"{target_node}/set_parameters")
    try:
        if not cli.wait_for_service(timeout_sec=timeout):
            return False
        req = SetParameters.Request(parameters=[
            Parameter(name=k, value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=v))
            for k, v in values.items()])
        fut = cli.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout:
            time.sleep(0.01)
        return fut.done() and all(r.successful for r in fut.result().results)
    finally:
        node.destroy_client(cli)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cube", help="cube number or cube_<k>")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--fps", type=int, default=15, help="sample rate (the wrist camera delivers 11-15 Hz)")
    ap.add_argument("--scale", type=float, default=1.5, help="time scale of the fast chain (1 = fastest)")
    ap.add_argument("--cameras", default="wrist", help="comma list of " + ", ".join(CAMERA_TOPICS) +
                    " or name=/topic entries")
    ap.add_argument("--max-err-mm", type=float, default=15.0, help="placed further off = failed demo")
    ap.add_argument("--task", default="pick up the cube and place it at the target",
                    help="language instruction stored with every episode")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--session", default=None, help="raw session folder name (default: timestamp)")
    ap.add_argument("--fast-args", default="", help="extra arguments for so101_fast_pick (sim: --no-bias)")
    ap.add_argument("--max-fails", type=int, default=3,
                    help="stop after this many failed episodes in a row (real arm: keep 3; sim: higher, "
                         "the world resets the cube anyway)")
    ap.add_argument("--on-lost", default="", help="std_srvs/Trigger service called when the cube is lost "
                    "(sim: /so101_sim_world/reset puts it back), instead of counting a failure")
    ap.add_argument("--sim-world", default="", help="MuJoCo world node (e.g. /so101_sim_world): before every episode "
                    "put the cube at a random pose of the place band (yaw +-45 deg) and show the green target "
                    "disc at the sampled target, so the demo sees where to place")
    ap.add_argument("--before-episode", default="", help="std_srvs/Trigger service called before every episode "
                    "(e.g. /so101_sim_world/randomize); its message is stored in meta.json")
    ap.add_argument("--fixed-target", default="", help="x,y cm: every recorded episode places the cube here (mark it on "
                    "the table, e.g. a paper disc); when the cube is near it, an unrecorded reset move first "
                    "carries it to a random free point at least 8 cm away")
    a = ap.parse_args()
    fixed = tuple(float(v) for v in a.fixed_target.split(",")) if a.fixed_target else None
    cube = a.cube if a.cube.startswith("cube_") else f"cube_{a.cube}"
    cams = {}
    for c in a.cameras.split(","):
        name, _, topic = c.partition("=")
        cams[name] = topic or CAMERA_TOPICS[name]

    import cv2
    import rclpy
    from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from vision_msgs.msg import Detection3DArray

    from so101_policy.sampling import sample_target

    rclpy.init()
    n = rclpy.create_node("so101_record_demos")
    lock = threading.Lock()
    latest = {"state": {}, "ref": {}, "img": {}, "cubes": {}, "load": {}, "current": {}}

    def on_js(m):
        with lock:
            latest["state"].update(zip(m.name, m.position))

    def on_ctl(m):
        with lock:
            latest["ref"].update(zip(m.joint_names, m.reference.positions))

    def on_dyn(m):
        with lock:
            for name, iv in zip(m.joint_names, m.interface_values):
                for k, v in zip(iv.interface_names, iv.values):
                    if k in ("load", "current"):
                        latest[k][name] = v

    def on_img(name):
        def cb(m):
            with lock:
                latest["img"][name] = (m, time.time())
        return cb

    def on_cubes(m):
        with lock:
            for d in m.detections:
                if d.results:
                    p = d.results[0].pose.pose.position
                    latest["cubes"][d.results[0].hypothesis.class_id] = (p.x * 100, p.y * 100, time.time())

    n.create_subscription(JointState, "/joint_states", on_js, 50)
    n.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state", on_ctl, 50)
    n.create_subscription(JointTrajectoryControllerState, "/gripper_controller/controller_state", on_ctl, 50)
    n.create_subscription(DynamicJointState, "/dynamic_joint_states", on_dyn, 50)
    for name, topic in cams.items():
        n.create_subscription(Image, topic, on_img(name), qos_profile_sensor_data)
    n.create_subscription(Detection3DArray, "/cubes/tracked", on_cubes, 10)
    truth = {}

    def on_truth(m):                     # sim ground truth, only with --sim-world
        with lock:
            for d in m.detections:
                p = d.bbox.center.position
                truth[d.id] = (p.x * 100, p.y * 100, p.z * 100,
                               d.results[0].hypothesis.score if d.results else None)

    if a.sim_world:
        n.create_subscription(Detection3DArray, "/sim/cubes", on_truth, 10)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    def to_bgr(m):
        a_ = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        return a_[:, :, ::-1] if m.encoding == "rgb8" else a_

    class Recorder:
        def __init__(self, ep_dir):
            self.ep_dir, self.on, self.rows = ep_dir, False, []
            for name in cams:
                os.makedirs(os.path.join(ep_dir, "images", name), exist_ok=True)
            self.th = None

        def start(self):
            self.on = True
            self.t0 = time.time()
            self.th = threading.Thread(target=self.loop, daemon=True)
            self.th.start()

        def stop(self):
            self.on = False
            if self.th:
                self.th.join()

        def loop(self):
            k, period = 0, 1.0 / a.fps
            nxt = time.time()
            while self.on:
                with lock:
                    st = [latest["state"].get(j, math.nan) for j in JOINTS]
                    rf = [latest["ref"].get(j, latest["state"].get(j, math.nan)) for j in JOINTS]
                    contact = [[latest[k].get(j, math.nan) for j in JOINTS] for k in ("load", "current")]
                    imgs = dict(latest["img"])
                now = time.time()
                ages = []
                for name in cams:
                    if name not in imgs:
                        ages.append(math.inf)
                        continue
                    m, t_rx = imgs[name]
                    cv2.imwrite(os.path.join(self.ep_dir, "images", name, f"{k:05d}.jpg"), to_bgr(m),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    ages.append(now - t_rx)
                self.rows.append((now - self.t0, st, rf, ages, *contact))
                k += 1
                nxt += period
                time.sleep(max(0.0, nxt - time.time()))

        def save(self):
            if not self.rows:
                return 0
            np.savez_compressed(os.path.join(self.ep_dir, "frames.npz"),
                                t=np.array([r[0] for r in self.rows]),
                                state=np.array([r[1] for r in self.rows], dtype=np.float32),
                                action=np.array([r[2] for r in self.rows], dtype=np.float32),
                                image_age=np.array([r[3] for r in self.rows], dtype=np.float32),
                                load=np.array([r[4] for r in self.rows], dtype=np.float32),
                                current=np.array([r[5] for r in self.rows], dtype=np.float32))
            return len(self.rows)

    session = a.session or time.strftime("%Y%m%d_%H%M%S")
    sess_dir = os.path.join(RAW_ROOT, session)
    os.makedirs(sess_dir, exist_ok=True)
    with open(os.path.join(sess_dir, "session.json"), "w") as f:
        json.dump(dict(cube=cube, fps=a.fps, joints=JOINTS, cameras=cams, scale=a.scale, task=a.task,
                       fixed_target_cm=list(fixed) if fixed else None, units="rad", state="measured /joint_states", action="controller reference",
                       load="servo load, %", current="servo current, A"), f, indent=1)
    rng = np.random.default_rng(a.seed)
    from ament_index_python.packages import get_package_prefix
    fast = os.path.join(get_package_prefix("so101_manipulation"), "lib", "so101_manipulation", "so101_fast_pick")
    t_end = time.time() + 3.0
    while time.time() < t_end and not (latest["state"] and all(c in latest["img"] for c in cams)):
        time.sleep(0.05)
    missing = [c for c in cams if c not in latest["img"]]
    if missing:
        raise SystemExit(f"no image from camera(s) {missing}")

    ep, fails, saved_ok = 0, 0, 0
    prev_place = None
    try:
        while ep < a.episodes and fails < a.max_fails:
            with lock:
                cubes = dict(latest["cubes"])
            if cube not in cubes:
                if a.on_lost and call_trigger(n, a.on_lost) is not None:
                    print(f"{cube} lost: {a.on_lost} called", flush=True)
                    prev_place = None
                    time.sleep(2.0)
                    continue
                print(f"{cube} not tracked: is it on the table?", flush=True)
                fails += 1
                time.sleep(1.0)
                continue
            # the tracker keeps a cube's last LOOK position, which is stale after a move: after a good
            # episode the cube stands where it was placed
            here = prev_place if prev_place is not None else cubes[cube][:2]
            others = [v[:2] for k, v in cubes.items() if k != cube]
            start_yaw = None
            if a.sim_world:
                here = sample_target(rng, here, others, min_move_cm=0.0)
                start_yaw = round(float(rng.uniform(-45, 45)), 1)
            if fixed is not None:
                if math.hypot(here[0] - fixed[0], here[1] - fixed[1]) < 8.0:
                    spot = sample_target(rng, here, others + [fixed], clear_cm=8.0)
                    if spot is None:
                        raise SystemExit("no free reset point in the place band")
                    r = subprocess.run([fast, cube, str(spot[0]), str(spot[1]), "--scale", str(a.scale)]
                                       + a.fast_args.split(), capture_output=True, text=True)
                    rlast = (r.stdout.strip().splitlines() or [""])[-1]
                    print(f"reset {here[0]:.1f},{here[1]:.1f} -> {spot[0]},{spot[1]}: {rlast[:60]}", flush=True)
                    if not rlast.startswith("OK"):
                        prev_place = None
                        fails += 1
                        time.sleep(1.0)
                        continue
                    here = spot
                    time.sleep(0.5)
                target = fixed
            else:
                target = sample_target(rng, here, others)
            if target is None:
                raise SystemExit("no free target in the place band")
            if a.sim_world:
                k = cube.split("_")[1]
                if not set_params(n, a.sim_world, {"cubes": f"{k}:{here[0]},{here[1]},{start_yaw}",
                                                   "target": f"{target[0]},{target[1]}"}):
                    raise SystemExit(f"{a.sim_world} refused the cube / target parameters")
                if call_trigger(n, f"{a.sim_world}/reset") is None:
                    raise SystemExit(f"{a.sim_world}/reset did not answer")
                time.sleep(0.3)
            scene_info = None
            if a.before_episode:
                scene_info = call_trigger(n, a.before_episode)
                if scene_info is None:
                    raise SystemExit(f"{a.before_episode} did not answer")
                time.sleep(0.3)      # a frame of the new scene reaches the camera topics
            ep_dir = os.path.join(sess_dir, f"ep_{ep:04d}")
            rec = Recorder(ep_dir)
            cmd = [fast, cube, str(target[0]), str(target[1]), "--scale", str(a.scale)] + a.fast_args.split()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            lines = []
            for line in p.stdout:
                lines.append(line.rstrip())
                if not rec.on and line.startswith(f"{cube} at ("):
                    rec.start()
            p.wait()
            time.sleep(0.3)
            rec.stop()
            last = lines[-1] if lines else ""
            if not rec.rows:
                print(f"ep {ep}: not started ({last[-120:]})", flush=True)
                if a.on_lost and "not seen" in last and call_trigger(n, a.on_lost) is not None:
                    print(f"{cube} lost: {a.on_lost} called", flush=True)
                    prev_place = None
                    time.sleep(2.0)
                else:
                    fails += 1
                if os.path.isdir(ep_dir):
                    import shutil
                    shutil.rmtree(ep_dir)
                continue
            nfr = rec.save()
            fl = {}
            try:
                with open(FAST_LOG) as f:
                    fl = json.loads(f.readlines()[-1])
            except (OSError, ValueError, IndexError):
                pass
            placed = fl.get("placed_seen_cm")
            err = None if placed is None else math.hypot(placed[0] - target[0], placed[1] - target[1]) * 10
            placed_truth = None
            if a.sim_world:                  # the world knows where the cube is: judge by that
                with lock:
                    tr = truth.get(cube)
                if tr is not None:
                    placed_truth = [round(tr[0], 1), round(tr[1], 1)]
                    err = math.hypot(tr[0] - target[0], tr[1] - target[1]) * 10
                    if tr[3] is not None and tr[3] < 0.95:          # toppled
                        err = math.inf
            ok = last.startswith("OK") and (err is None or err <= a.max_err_mm)
            meta = dict(episode=ep, cube=cube, start_cm=[round(here[0], 1), round(here[1], 1)], start_yaw_deg=start_yaw,
                        target_shown=bool(a.sim_world),
                        target_cm=list(target), fixed_target=fixed is not None, success=ok, chain=last, frames=nfr,
                        duration_s=round(rec.rows[-1][0], 2), placed_seen_cm=placed, placed_truth_cm=placed_truth,
                        err_mm=None if err is None or math.isinf(err) else round(err, 1), task=a.task,
                        max_image_age_s=round(float(np.max([r[3] for r in rec.rows])), 3))
            if scene_info is not None:
                meta["scene"] = scene_info
            with open(os.path.join(ep_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            prev_place = (tuple(placed) if placed else tuple(target)) if ok else None
            saved_ok += ok
            fails = 0 if ok else fails + 1
            print(f"ep {ep}: {'OK ' if ok else 'BAD'} {here[0]:.1f},{here[1]:.1f} -> {target[0]},{target[1]} | "
                  f"{nfr} frames {meta['duration_s']} s | err {meta['err_mm']} mm | {last[:60]}", flush=True)
            ep += 1
            time.sleep(0.5)
    finally:
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()
    print(f"session {sess_dir}: {ep} episodes, {saved_ok} successful", flush=True)


if __name__ == "__main__":
    main()
