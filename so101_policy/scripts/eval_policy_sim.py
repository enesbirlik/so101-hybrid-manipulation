#!/usr/bin/env python3
"""Sim evaluation of a LeRobot policy in the MuJoCo world (so101_sim, mock stack with sim_servo:=true, ROS_DOMAIN_ID=42).

Per episode: arm to the LOOK pose (first frame of every sim demo), cubes back to their start
(/so101_sim_world/reset), run_policy.py for --seconds, then score from the /sim/cubes ground truth:
picked = cube rose > 30 mm, placed = picked and it stands upright on the table > 20 mm from its start.
The demos carry no target in the observation, so "placed" says nothing about where.

  ROS_DOMAIN_ID=42 python3 so101_policy/scripts/eval_policy_sim.py --policy <pretrained_model> --episodes 5 --tag act
"""
import argparse, json, math, os, subprocess, threading, time

import rclpy
from builtin_interfaces.msg import Duration
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from vision_msgs.msg import Detection3DArray

LOOK = [0.0, -1.298, 0.727, 1.568, -1.48]          # first frame of every sim_v3 demo
RUN_POLICY = os.path.expanduser("~/so101_ws/src/so101-hybrid-manipulation/so101_policy/scripts/run_policy.py")
PY = os.path.expanduser("~/.venvs/lerobot/bin/python")

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--cube", default="cube_0")
ap.add_argument("--max-step-deg", type=float, default=15.0)
ap.add_argument("--cameras", default="wrist")
ap.add_argument("--rename-map", default="{}")
ap.add_argument("--out", default=os.path.expanduser("~/so101_data/eval"))
ap.add_argument("--tag", default="run")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

rclpy.init()
n = rclpy.create_node("so101_eval_policy")
lock = threading.Lock()
cube = {"p": None, "upright": None}
track = []


def on_cubes(m):
    for d in m.detections:
        if d.id == a.cube:
            p = d.bbox.center.position
            with lock:
                cube["p"] = (p.x, p.y, p.z)
                cube["upright"] = d.results[0].hypothesis.score if d.results else None
                track.append((time.monotonic(), p.x, p.y, p.z))


n.create_subscription(Detection3DArray, "/sim/cubes", on_cubes, 10)
pub_arm = n.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
pub_grip = n.create_publisher(JointTrajectory, "/gripper_controller/joint_trajectory", 10)
reset = n.create_client(Trigger, "/so101_sim_world/reset")
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()


def move(arm, grip, dt):
    d = Duration(sec=int(dt), nanosec=int((dt % 1) * 1e9))
    pub_arm.publish(JointTrajectory(joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                                    points=[JointTrajectoryPoint(positions=arm, time_from_start=d)]))
    pub_grip.publish(JointTrajectory(joint_names=["gripper"], points=[JointTrajectoryPoint(positions=[grip], time_from_start=d)]))


assert reset.wait_for_service(timeout_sec=10), "no /so101_sim_world/reset"
time.sleep(1.0)
results = []
for ep in range(a.episodes):
    move(LOOK, 0.0, 2.5)
    time.sleep(3.0)
    reset.call_async(Trigger.Request())
    time.sleep(1.5)
    with lock:
        p0 = cube["p"]
        track.clear()
    log = f"{a.out}/{a.tag}_ep{ep}.jsonl"
    if os.path.exists(log):
        os.remove(log)
    t0 = time.monotonic()
    r = subprocess.run([PY, RUN_POLICY, "--policy", a.policy, "--cameras", a.cameras, "--rename-map", a.rename_map,
                        "--seconds", str(a.seconds), "--max-step-deg", str(a.max_step_deg), "--log", log],
                       capture_output=True, text=True)
    time.sleep(1.5)
    with lock:
        p1, up = cube["p"], cube["upright"]
        tr = [t for t in track if t[0] >= t0]
    zmax = max(t[3] for t in tr) if tr else float("nan")
    lift_mm = (zmax - p0[2]) * 1000
    moved_mm = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 1000
    res = dict(ep=ep, lifted_mm=round(lift_mm, 1), moved_mm=round(moved_mm, 1),
               final_dz_mm=round((p1[2] - p0[2]) * 1000, 1), upright=round(up, 3) if up is not None else None,
               start_cm=[round(p0[0] * 100, 1), round(p0[1] * 100, 1)], end_cm=[round(p1[0] * 100, 1), round(p1[1] * 100, 1)],
               rc=r.returncode, tail=r.stdout.strip().splitlines()[-1:] or r.stderr.strip().splitlines()[-2:])
    res["picked"] = lift_mm > 30
    res["placed"] = res["picked"] and abs(res["final_dz_mm"]) < 5 and (up or 0) > 0.95 and moved_mm > 20
    print(json.dumps(res), flush=True)
    results.append(res)

move(LOOK, 0.0, 2.5)
time.sleep(3.0)
k = len(results)
print(f"SUMMARY {a.tag}: picked {sum(r['picked'] for r in results)}/{k}, placed {sum(r['placed'] for r in results)}/{k}")
json.dump(results, open(f"{a.out}/{a.tag}_summary.json", "w"), indent=1)
n.destroy_node()
rclpy.try_shutdown()
