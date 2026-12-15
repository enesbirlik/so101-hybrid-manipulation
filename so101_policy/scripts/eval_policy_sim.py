#!/usr/bin/env python3
"""Success rate of a LeRobot policy in the MuJoCo world, on a fixed list of cube poses.

Needs the mock stack with sim_servo:=true and so101_sim world_node.py with one cube (cube_0), on
ROS_DOMAIN_ID=42 (so101_sim/README.md "Run with the stack"). Runs in the LeRobot venv with ROS sourced:

  ROS_DOMAIN_ID=42 ~/.venvs/lerobot/bin/python so101_policy/scripts/eval_policy_sim.py \\
      --policy ~/so101_data/train/act_so101_sim_v3/checkpoints/060000/pretrained_model --rename-map '{}' --tag act60k
  ROS_DOMAIN_ID=42 ~/.venvs/lerobot/bin/python so101_policy/scripts/eval_policy_sim.py \\
      --policy ~/so101_data/train/smolvla_so101_sim_v3/checkpoints/005000/pretrained_model --tag smolvla5k
  python3 so101_policy/scripts/eval_policy_sim.py --report act60k smolvla5k      # side-by-side table

The policy is loaded once. Per trial: arm to the LOOK pose with the gripper open (the first frame of every
sim_v3 demo), cube_0 set to the trial pose (world `cubes` parameter + ~/reset), optionally ~/randomize,
then the policy runs for --seconds. Cube (/sim/cubes ground truth) and the fixed jaw tip (TF
base_link -> gripper_frame_link) are sampled every tick, and the trial is classified:

  success      lifted > 30 mm, then left on the table upright, > 20 mm from its start, inside the place band
  no_approach  never lifted, the jaw tip never came within --near-mm of the cube centre
  no_grasp     never lifted although the jaw tip got there
  dropped      lifted, came back to the table while the jaw tip was > --drop-mm away (fell out of the jaws)
  still_held   lifted and still in the air at the end
  misplaced    put down by the hand, but toppled, outside the band, or back where it started; with --target
               also when it is more than --place-mm from the target

--target shows the green target disc (world `target` parameter) at each pose's target, for policies trained
on demos that saw it (sim_v4 on); without it the place is judged only by the band, as the sim_v3 demos
carried no target.
Poses: POSES below, "in" = inside the demos' start range (x 19.3..28.8 cm, y -17.1..2.8 cm), "out" = a few cm
beyond it.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOOK_ARM = [0.0, -1.298, 0.727, 1.568, -1.48]        # first frame of every sim_v3 demo
LOOK_GRIP = 0.508                                    # 29 deg, open, as in the demos
BAND = ((18.0, 30.0), (-18.0, 4.0))                  # demo starts/targets, cm, with 1 cm slack
# (label, x cm, y cm, yaw deg, target x cm, target y cm); targets inside the place band, >= 6 cm from the cube
POSES = [("in", 22.0, -5.0, 10, 27.0, -12.0), ("in", 25.0, -10.0, 0, 21.0, -2.0), ("in", 27.5, 0.0, 30, 22.0, -10.0),
         ("in", 20.0, -14.0, -20, 26.0, -4.0), ("in", 24.0, 2.0, 45, 24.0, -9.0), ("in", 28.0, -6.0, -35, 20.5, -8.0),
         ("in", 21.0, -1.0, 15, 27.0, -15.0), ("in", 26.0, -15.0, 0, 23.0, 1.0), ("in", 23.0, -8.0, -45, 28.0, -1.0),
         ("in", 19.5, -9.0, 25, 25.5, -16.0),
         ("out", 17.0, -5.0, 0, 25.0, -8.0), ("out", 30.5, -6.0, 10, 22.0, -12.0), ("out", 24.0, -20.0, 0, 23.0, -6.0),
         ("out", 23.0, 5.5, -15, 26.0, -10.0), ("out", 17.5, -14.0, 20, 26.0, -3.0), ("out", 28.0, 5.0, -30, 21.0, -6.0)]
LABELS_TR = {"success": "başarılı", "no_approach": "yaklaşamıyor", "no_grasp": "kavrayamıyor",
             "dropped": "düşürüyor", "still_held": "bırakmıyor (süre bitti)", "misplaced": "yanlış/devrik koyuyor"}


def classify(trk, p0, upright_end, near_mm, drop_mm, target=None, place_mm=20.0):
    """trk: rows (t, cube x y z, tip x y z) in m. Returns (outcome, details)."""
    c = np.array([r[1:4] for r in trk])
    tip = np.array([r[4:7] for r in trk])
    z0 = p0[2]
    dist = np.linalg.norm(c - tip, axis=1) * 1000
    lift = (c[:, 2].max() - z0) * 1000
    end = [float(v) for v in c[-1]]
    moved = math.hypot(end[0] - p0[0], end[1] - p0[1]) * 1000
    d = dict(lifted_mm=round(lift, 1), min_tip_mm=round(float(dist.min()), 1), moved_mm=round(moved, 1),
             end_cm=[round(end[0] * 100, 1), round(end[1] * 100, 1)], end_dz_mm=round((end[2] - z0) * 1000, 1),
             upright=None if upright_end is None else round(upright_end, 3))
    if lift <= 30:
        d["pushed"] = moved > 20
        return ("no_approach" if dist.min() > near_mm else "no_grasp"), d
    i_up = int(np.argmax(c[:, 2] - z0 > 0.030))
    down = np.nonzero(c[i_up:, 2] - z0 < 0.008)[0]
    if len(down) == 0:
        return "still_held", d
    i_down = i_up + int(down[0])
    d["tip_at_touchdown_mm"] = round(float(dist[i_down]), 1)
    d["t_touchdown_s"] = round(trk[i_down][0], 2)
    if dist[i_down] > drop_mm:
        return "dropped", d
    in_band = BAND[0][0] <= end[0] * 100 <= BAND[0][1] and BAND[1][0] <= end[1] * 100 <= BAND[1][1]
    on_table = abs(end[2] - z0) < 0.005
    if target is not None:
        d["target_err_mm"] = round(math.hypot(end[0] - target[0], end[1] - target[1]) * 1000, 1)
    near_target = target is None or d["target_err_mm"] <= place_mm
    if on_table and (upright_end or 0) > 0.95 and moved > 20 and in_band and near_target:
        return "success", d
    if end[2] - z0 > 0.010:
        return "still_held", d                       # put down, then picked up again and still holding
    return "misplaced", d


def run(a):
    import rclpy
    import tf2_ros
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    from rclpy.executors import MultiThreadedExecutor
    from std_srvs.srv import Trigger
    from vision_msgs.msg import Detection3DArray

    sys.path.insert(0, HERE)
    from run_policy import Runner

    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    n = rclpy.create_node("so101_eval_policy")
    t_load = time.monotonic()
    runner = Runner(n, a)
    t_load = time.monotonic() - t_load
    lock = threading.Lock()
    cube = {"p": None, "up": None}

    def on_cubes(m):
        for det in m.detections:
            if det.id == "cube_0":
                p = det.bbox.center.position
                with lock:
                    cube["p"] = (p.x, p.y, p.z)
                    cube["up"] = det.results[0].hypothesis.score if det.results else None

    n.create_subscription(Detection3DArray, "/sim/cubes", on_cubes, 10)
    tfb = tf2_ros.Buffer()
    tf2_ros.TransformListener(tfb, n)
    set_par = n.create_client(SetParameters, "/so101_sim_world/set_parameters")
    reset = n.create_client(Trigger, "/so101_sim_world/reset")
    rand = n.create_client(Trigger, "/so101_sim_world/randomize")
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    def call(cli, req, what):
        if not cli.wait_for_service(timeout_sec=10):
            raise SystemExit(f"no {what}: is world_node.py running on this ROS_DOMAIN_ID?")
        f = cli.call_async(req)
        t = time.monotonic()
        while not f.done() and time.monotonic() - t < 5:
            time.sleep(0.02)
        if not f.done():
            raise SystemExit(f"{what} did not answer")
        return f.result()

    def tip():
        tr = tfb.lookup_transform("base_link", "gripper_frame_link", rclpy.time.Time()).transform.translation
        return (tr.x, tr.y, tr.z)

    def look(dt=2.0):
        runner.send(np.array(LOOK_ARM + [LOOK_GRIP], np.float32), dt)
        time.sleep(dt + 1.0)

    runner.wait_ready()
    t = time.monotonic()
    while time.monotonic() - t < 5:
        try:
            tip()
            break
        except Exception:
            time.sleep(0.1)
    poses = [p for p in POSES if a.subset in ("all", p[0])]
    trials = [(r, p) for r in range(a.repeats) for p in poses]
    print(f"{a.tag}: {len(trials)} trials, {a.seconds:.0f} s each, policy {runner.cfg.type} loaded in {t_load:.1f} s"
          + (f", empty camera inputs {runner.missing_cams}" if runner.missing_cams else ""), flush=True)
    path = f"{a.out}/{a.tag}.jsonl"
    open(path, "w").close()
    results = []
    for i, (rep, (label, x, y, yaw, tx, ty)) in enumerate(trials):
        look()
        sv = lambda v: ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=v)   # noqa: E731
        res = call(set_par, SetParameters.Request(parameters=[
            Parameter(name="cubes", value=sv(f"0:{x},{y},{yaw}")),
            Parameter(name="target", value=sv(f"{tx},{ty}" if a.target else ""))]), "set_parameters")
        if not all(r.successful for r in res.results):
            raise SystemExit(f"world refused the cube pose / target: {[r.reason for r in res.results]}")
        call(reset, Trigger.Request(), "~/reset")
        scene = json.loads(call(rand, Trigger.Request(), "~/randomize").message) if a.randomize else None
        time.sleep(1.0)
        with lock:
            p0 = cube["p"]
        trk = []

        def on_tick(tt, q):
            with lock:
                p = cube["p"]
            try:
                trk.append((tt, *p, *tip()))
            except Exception:
                pass

        logs = f"{a.out}/{a.tag}_trial{i:02d}.jsonl" if a.action_logs else None
        st = runner.episode(a.seconds, log=logs, on_tick=on_tick, verbose=False)
        time.sleep(1.0)
        with lock:
            pe, up = cube["p"], cube["up"]
        trk.append((a.seconds + 1.0, *pe, *tip()))
        outcome, d = classify(trk, p0, up, a.near_mm, a.drop_mm, (tx / 100, ty / 100) if a.target else None, a.place_mm)
        row = dict(trial=i, repeat=rep, set=label, pose=[x, y, yaw], target=[tx, ty] if a.target else None,
                   outcome=outcome, **d, **st)
        if scene:
            row["scene"] = scene
        results.append(row)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i + 1:2d}/{len(trials)}] {label:3s} ({x:5.1f},{y:5.1f},{yaw:4.0f}) {outcome:11s} lift {d['lifted_mm']:5.1f} mm, "
              f"tip {d['min_tip_mm']:5.1f} mm, end {d['end_cm']} | chunks {st['chunks']} "
              f"{st['chunk_ms_median']} ms med", flush=True)
    look()
    report([a.tag], a.out)
    ex.shutdown()
    n.destroy_node()
    rclpy.try_shutdown()


def report(tags, out):
    """Markdown table, one column per tag."""
    rows = {t: [json.loads(line) for line in open(f"{out}/{t}.jsonl")] for t in tags}

    def frac(rs, f):
        k = sum(1 for r in rs if f(r))
        return f"{k}/{len(rs)} ({100 * k / len(rs):.0f} %)" if rs else "-"

    lines = ["| | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for name, f, sub in [("success, all", lambda r: r["outcome"] == "success", None),
                         ("success, in range", lambda r: r["outcome"] == "success", "in"),
                         ("success, out of range", lambda r: r["outcome"] == "success", "out"),
                         ("picked (lift > 30 mm)", lambda r: r["lifted_mm"] > 30, None)]:
        lines.append(f"| {name} | " + " | ".join(frac([r for r in rows[t] if sub in (None, r["set"])], f) for t in tags) + " |")
    for o in ["no_approach", "no_grasp", "dropped", "still_held", "misplaced"]:
        lines.append(f"| {o} ({LABELS_TR[o]}) | " + " | ".join(
            str(sum(r["outcome"] == o for r in rows[t])) for t in tags) + " |")
    for name, key in [("network run, median ms", "chunk_ms_median"), ("network run, max ms", "chunk_ms_max")]:
        vals = []
        for t in tags:
            v = [r[key] for r in rows[t] if r.get(key) is not None]
            vals.append(f"{np.median(v):.0f}" if v and "median" in key else (f"{max(v):.0f}" if v else "-"))
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    te = []
    for t in tags:
        v = [r["target_err_mm"] for r in rows[t] if r.get("target_err_mm") is not None and r["lifted_mm"] > 30]
        te.append(f"{np.median(v):.0f}" if v else "-")
    lines.append("| put-down distance to target, median mm | " + " | ".join(te) + " |")
    lines.append("| late ticks / trial (> 1/hz) | " + " | ".join(
        f"{np.mean([r['late_ticks'] for r in rows[t]]):.1f}" for t in tags) + " |")
    print("\n".join(lines), flush=True)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", nargs="+", metavar="TAG", help="only print the table of earlier runs")
    ap.add_argument("--out", default=os.path.expanduser("~/so101_data/eval"))
    if "--report" in sys.argv:
        a = ap.parse_args()
        report(a.report, a.out)
        return
    sys.path.insert(0, HERE)
    from run_policy import add_policy_args
    add_policy_args(ap)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seconds", type=float, default=15.0, help="per trial (demos take ~6.6 s)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--subset", choices=["all", "in", "out"], default="all")
    ap.add_argument("--randomize", action="store_true", help="call ~/randomize before each trial")
    ap.add_argument("--target", action="store_true", help="show the green target disc; success needs the cube on it")
    ap.add_argument("--place-mm", type=float, default=20.0, help="with --target: largest distance to the target")
    ap.add_argument("--near-mm", type=float, default=40.0, help="jaw tip this close to the cube centre = reached it")
    ap.add_argument("--drop-mm", type=float, default=45.0, help="jaw tip further at touchdown = dropped")
    ap.add_argument("--action-logs", action="store_true", help="per-trial jsonl of joints and actions")
    ap.set_defaults(max_step_deg=15.0)               # the demos move up to 15 deg per frame; sim only
    run(ap.parse_args())


if __name__ == "__main__":
    main()
