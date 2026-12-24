#!/usr/bin/env python3
"""Success rate of a LeRobot policy in the MuJoCo world, on a fixed list of cube poses.

Needs the mock stack with sim_servo:=true and so101_sim world_node.py with one cube, on
ROS_DOMAIN_ID=42 (so101_sim/README.md "Run with the stack"). Runs in the LeRobot venv with ROS sourced:

  ROS_DOMAIN_ID=42 ~/.venvs/lerobot/bin/python so101_policy/scripts/eval_policy_sim.py \\
      --policy ~/so101_data/train/act_so101_sim_v3/checkpoints/060000/pretrained_model --rename-map '{}' --tag act60k
  ROS_DOMAIN_ID=42 ~/.venvs/lerobot/bin/python so101_policy/scripts/eval_policy_sim.py \\
      --policy ~/so101_data/train/smolvla_so101_sim_v3/checkpoints/005000/pretrained_model --tag smolvla5k
  python3 so101_policy/scripts/eval_policy_sim.py --report act60k smolvla5k      # side-by-side table

The policy is loaded once. Per trial: arm to the LOOK pose with the gripper open (the first frame of every
sim_v3 demo), the cube (--cube) set to the trial pose (world `cubes` parameter + ~/reset), optionally ~/randomize,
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
--takeover is the mode "policy + takeover" next to "policy alone": watch.py (no ground truth) stops the policy when
it hangs, closes on nothing or drops the cube, and takeover.py finishes the job from that state with the cube's TRUE
pose, so the numbers show the handover, not perception. The watch also stops the policy after a normal release; a
cube the policy put down off the target is not noticed and counts as a failure. `outcome` stays the class of the
first pick and put-down, as in earlier runs; "cube on the target at the end" (end_ok) judges the final state in both
modes the same way: picked at some point, let go, upright, within --place-mm of the target.
Without --takeover the watch only looks on (`event` in the rows).

Needs scipy next to LeRobot (the planner's IK): ~/.venvs/lerobot/bin/pip install scipy.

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
sys.path[:0] = [HERE, os.path.join(HERE, "..")]          # run_policy.py, and so101_policy from this checkout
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


def judge_end(trk, p0, upright, grip_deg, target, place_mm):
    """The state at the end, whoever moved the cube and whatever happened on the way: picked up at some point, now
    let go, upright on the table, moved, and on the target (without a target: inside the band)."""
    c = np.array([r[1:4] for r in trk])
    end = c[-1]
    ok = (c[:, 2].max() - p0[2] > 0.030 and abs(end[2] - p0[2]) < 0.005 and upright > 0.95 and grip_deg > 16.0
          and math.hypot(end[0] - p0[0], end[1] - p0[1]) > 0.020)
    if target is None:
        return bool(ok and BAND[0][0] <= end[0] * 100 <= BAND[0][1] and BAND[1][0] <= end[1] * 100 <= BAND[1][1])
    return bool(ok and math.hypot(end[0] - target[0], end[1] - target[1]) * 1000 <= place_mm)


def time_done(trk, still_mm=3.0):
    """When the cube came to rest where it ended [s] (the last moment it was further than still_mm from there)."""
    c = np.array([r[1:4] for r in trk])
    away = np.nonzero(np.linalg.norm(c - c[-1], axis=1) * 1000 > still_mm)[0]
    return round(float(trk[min(len(trk) - 1, away[-1] + 1)][0]), 2) if len(away) else 0.0


class Bench:
    """Everything one trial needs, shared with collect_recovery.py: policy, world, watch, planner, the track."""

    def __init__(self, a, node_name="so101_eval_policy"):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor

        from run_policy import Runner
        from so101_manipulation.grasp import GraspPlanner
        from so101_manipulation.kinematics import ArmModel
        from so101_policy.expert import Expert
        from so101_policy.sim_world import SimWorld
        from so101_policy.takeover import ArmIO, Takeover
        from so101_policy.watch import PolicyWatch

        rclpy.init()
        self.a, self.node = a, rclpy.create_node(node_name)
        t = time.monotonic()
        self.runner = Runner(self.node, a)
        self.load_s = time.monotonic() - t
        self.world = SimWorld(self.node, a.cube)
        self.io = ArmIO(self.node)
        self.m = ArmModel()
        self.takeover = Takeover(self.io, Expert(GraspPlanner(self.m)))
        self.watch = PolicyWatch()
        self.ex = MultiThreadedExecutor(num_threads=4)
        self.ex.add_node(self.node)
        self.spin = threading.Thread(target=self.ex.spin, daemon=True)
        self.spin.start()
        self.runner.wait_ready()
        self.trk, self.tracking = [], False

    def look(self, dt=2.0):
        self.runner.send(np.array(LOOK_ARM + [LOOK_GRIP], np.float32), dt)
        time.sleep(dt + 1.0)

    def tips(self, q):
        """(fixed jaw tip, middle of the gap at the fixed tip's height), from the measured joints."""
        _, fixed, moving = self.m.tips(q[:5], q[5])
        mid = (fixed + moving) / 2
        return fixed, np.array([mid[0], mid[1], fixed[2] - self.m.table_z])

    def start_track(self):
        """Truth and fixed jaw tip at 20 Hz from now on: rows (t, cube x y z, tip x y z)."""
        self.trk, self.tracking, self.t0 = [], True, time.monotonic()

        def loop():
            while self.tracking:
                self.trk.append((round(time.monotonic() - self.t0, 3), *self.world.cube()[:3],
                                 *self.tips(self.runner.joints())[0]))
                time.sleep(0.05)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()

    def stop_track(self):
        self.tracking = False
        self.th.join()
        return self.trk

    def drive(self, seconds, stop_on_event, log=None, stop_at=None):
        """The policy drives; the watch looks at every tick. -> (counts, event or None)."""
        self.watch.reset()
        seen = []

        def on_tick(t, q, target):
            ev = self.watch.update(t, math.degrees(q[5]), math.degrees(target[5]), self.tips(q)[1])
            if ev is not None:
                seen.append(ev)
            return (ev is not None and stop_on_event) or (stop_at is not None and t >= stop_at)
        st = self.runner.episode(seconds, log=log, on_tick=on_tick, verbose=False)
        return st, (seen[0] if seen else None)

    def close(self):
        import rclpy
        self.ex.shutdown()
        self.spin.join(timeout=3)
        self.node.destroy_node()
        rclpy.try_shutdown()


def run(a):
    os.makedirs(a.out, exist_ok=True)
    b = Bench(a)
    poses = [p for p in POSES if a.subset in ("all", p[0])]
    trials = [(r, p) for r in range(a.repeats) for p in poses]
    print(f"{a.tag}: {len(trials)} trials, {a.seconds:.0f} s each{' + takeover' if a.takeover else ''}, policy "
          f"{b.runner.cfg.type} loaded in {b.load_s:.1f} s"
          + (f", empty camera inputs {b.runner.missing_cams}" if b.runner.missing_cams else ""), flush=True)
    path = f"{a.out}/{a.tag}.jsonl"
    open(path, "w").close()
    todo, stalls = list(enumerate(trials)), 0
    while todo:
        i, (rep, (label, x, y, yaw, tx, ty)) = todo.pop(0)
        b.look()
        scene = b.world.place(x, y, yaw, (tx, ty) if a.target else None, a.randomize)
        time.sleep(1.0)
        p0 = b.world.cube()
        target = (tx / 100, ty / 100) if a.target else None
        b.start_track()
        st, ev = b.drive(a.seconds, a.takeover, f"{a.out}/{a.tag}_trial{i:02d}.jsonl" if a.action_logs else None)
        if st["stale"]:                                   # the machine hiccuped, not the policy: same trial again
            b.stop_track()
            stalls += 1
            print(f"[{i + 1:2d}/{len(trials)}] camera / joint states stalled {st['stale']}: trial repeated", flush=True)
            if stalls > 10:
                raise SystemExit("too many stalls: the machine is too busy for a fair test")
            todo.insert(0, (i, (rep, (label, x, y, yaw, tx, ty))))
            continue
        extra = {}
        if ev is not None:
            extra["event"] = dict(kind=ev.kind, t=round(ev.t, 2), holding=ev.holding, **ev.detail)
        if a.takeover and (ev is None or ev.fault):
            holding = ev.holding if ev is not None else b.watch.phase == "holding"
            t_take = time.monotonic() - b.t0
            r = b.takeover.run(b.world.cube, target if target is not None else (tx / 100, ty / 100), holding)
            extra["takeover"] = dict(t=round(t_take, 2), why=ev.kind if ev else "time", holding=holding, ok=r.ok,
                                     failed=r.why, attempts=r.attempts, entry=r.entry, plan_s=round(r.plan_s, 2),
                                     took_s=round(time.monotonic() - b.t0 - t_take, 2))
        time.sleep(1.0)
        trk = b.stop_track()
        if a.action_logs:
            np.save(f"{a.out}/{a.tag}_trial{i:02d}_track.npy", np.array(trk, np.float32))
        up, grip = b.world.cube()[4], math.degrees(b.runner.joints()[5])
        outcome, d = classify(trk, p0, up, a.near_mm, a.drop_mm, target, a.place_mm)
        ok = judge_end(trk, p0, up, grip, target, a.place_mm)
        if ev is not None and not a.takeover:             # what stopping at the event would have given
            k = max(1, sum(r[0] <= ev.t + 1.0 for r in trk))
            c = trk[k - 1]
            extra["err_at_event_mm"] = (round(math.hypot(c[1] - tx / 100, c[2] - ty / 100) * 1000, 1)
                                        if ev.kind == "released" else None)
        row = dict(trial=i, repeat=rep, set=label, pose=[x, y, yaw], target=[tx, ty] if a.target else None,
                   outcome=outcome, end_ok=ok, t_done_s=time_done(trk), **d, **st, **extra)
        if scene:
            row["scene"] = scene
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        tk = extra.get("takeover")
        print(f"[{i + 1:2d}/{len(trials)}] {label:3s} ({x:5.1f},{y:5.1f},{yaw:4.0f}) {'OK ' if ok else 'BAD'} {outcome:11s} "
              f"err {d.get('target_err_mm', '-')} mm, done {row['t_done_s']} s | event "
              f"{ev.kind + ' %.1f s' % ev.t if ev else 'none'}"
              + (f" | takeover {'ok' if tk['ok'] else 'FAILED: ' + tk['failed']} {tk['took_s']} s, {tk['attempts']} picks" if tk else ""),
              flush=True)
    b.look()
    report([a.tag], a.out)
    b.close()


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
    if any("end_ok" in r for t in tags for r in rows[t]):          # runs since the takeover mode exists
        for name, sub in [("cube on the target at the end, all", None), ("... in range", "in"), ("... out of range", "out")]:
            lines.append(f"| {name} | " + " | ".join(
                frac([r for r in rows[t] if sub in (None, r["set"]) and "end_ok" in r], lambda r: r["end_ok"]) for t in tags) + " |")
        cells = []
        for t in tags:
            v = [r["t_done_s"] for r in rows[t] if r.get("end_ok")]
            cells.append(f"{np.median(v):.1f} (max {max(v):.1f})" if v else "-")
        lines.append("| time until the cube stands there, median s | " + " | ".join(cells) + " |")
        lines.append("| takeovers (finished / started) | " + " | ".join(
            f"{sum(r['takeover']['ok'] for r in rows[t] if 'takeover' in r)}/{sum('takeover' in r for r in rows[t])}"
            for t in tags) + " |")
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
    from run_policy import add_policy_args
    add_policy_args(ap)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seconds", type=float, default=15.0, help="per trial (demos take ~6.6 s)")
    ap.add_argument("--cube", type=int, default=0, help="number of the world's one cube (tag cubes: 50-64)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--subset", choices=["all", "in", "out"], default="all")
    ap.add_argument("--randomize", action="store_true", help="call ~/randomize before each trial")
    ap.add_argument("--target", action="store_true", help="show the green target disc; success needs the cube on it")
    ap.add_argument("--takeover", action="store_true",
                    help="stop the policy at the first event of so101_policy.watch (or after --seconds) and let the "
                         "classical planner finish from there, with the cube's true pose")
    ap.add_argument("--place-mm", type=float, default=20.0, help="with --target: largest distance to the target")
    ap.add_argument("--near-mm", type=float, default=40.0, help="jaw tip this close to the cube centre = reached it")
    ap.add_argument("--drop-mm", type=float, default=45.0, help="jaw tip further at touchdown = dropped")
    ap.add_argument("--action-logs", action="store_true", help="per-trial jsonl of joints and actions, and the cube / jaw tip track")
    ap.set_defaults(max_step_deg=15.0)               # the demos move up to 15 deg per frame; sim only
    run(ap.parse_args())


if __name__ == "__main__":
    main()
