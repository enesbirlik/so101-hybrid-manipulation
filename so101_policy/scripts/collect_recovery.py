#!/usr/bin/env python3
"""Recovery demonstrations in the MuJoCo world (DAgger-style): the policy drives, and from the state where it gets stuck
the classical planner finishes the job. The planner's part becomes training data for exactly the states the policy
fails in, which its original demos never show.

Same stack as eval_policy_sim.py (its docstring), one ROS_DOMAIN_ID, LeRobot venv:

  ~/.venvs/lerobot/bin/python so101_policy/scripts/collect_recovery.py --policy <pretrained_model> --rename-map '{}' \\
      --cube 50 --episodes 400 --session recovery_v6
  env -u PYTHONPATH ~/.venvs/lerobot/bin/python so101_policy/scripts/to_lerobot.py ~/so101_data/demos/raw/recovery_v6 \\
      --out ~/so101_data/demos/lerobot/<name>

Per episode: a random cube pose, yaw +-45 deg and target from the demos' band (--wide: some starts from a few cm around
it), new looks (~/randomize), the arm at LOOK. The policy runs until one of

  - watch.py notices something (hover, no progress, empty or skewed grip, drop, stalled carry),
  - with probability --random a random moment, so that states before a failure are covered as well,
  - it let go of the cube more than --redo-mm off the target (judged by the truth: only for data),

then takeover.py finishes with the cube's true pose. Cube starts within 1 cm of an evaluation pose (POSES) are not
used, so the evaluation stays a test on poses that were not trained on.

Raw episodes as so101_record_demos writes them, whole run included, with in meta.json:

  takeover_frame   frames before it are the policy's; the planner's first trajectory is sent at this frame
  takeover         why, when, was the cube in the jaws, picks, ...
  success          clean: placed upright within --max-err-mm, and grasped at the first try

An episode in which the policy needs no help is counted and thrown away. The session continues where it stopped when it
is started again (another --seed then, or the same poses come again).
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]

RAW_ROOT = os.path.expanduser("~/so101_data/demos/raw")


def sample_start(rng, wide):
    """(x cm, y cm, yaw deg) of the cube, never within 1 cm of an evaluation pose."""
    from eval_policy_sim import POSES
    from so101_policy.sampling import sample_target
    while True:
        if wide:                                         # up to 2 cm outside the demos' band
            x, y = round(float(rng.uniform(17.0, 31.0)), 1), round(float(rng.uniform(-19.5, 5.5)), 1)
            if math.hypot(x, y) > 31.0:
                continue
        else:
            x, y = sample_target(rng, (0.0, 0.0), [], min_move_cm=0.0)
        if all(math.hypot(x - p[1], y - p[2]) > 1.0 for p in POSES):
            return x, y, round(float(rng.uniform(-45, 45)), 1)


def main():
    from run_policy import add_policy_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_args(ap)
    ap.add_argument("--cube", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=100, help="clean recoveries to collect")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--session", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=15.0, help="the policy's time at most")
    ap.add_argument("--random", type=float, default=0.3, help="share of episodes with a takeover at a random moment")
    ap.add_argument("--wide", type=float, default=0.25, help="share of cube starts from the wider band")
    ap.add_argument("--redo-mm", type=float, default=20.0)
    ap.add_argument("--max-err-mm", type=float, default=15.0)
    ap.add_argument("--fps", type=int, default=15)
    ap.set_defaults(max_step_deg=15.0, task="pick up the cube and place it on the green target")
    a = ap.parse_args()

    from eval_policy_sim import Bench
    from so101_policy.recording import JOINTS, FrameRecorder
    from so101_policy.sampling import sample_target

    b = Bench(a, "so101_collect_recovery")
    sess = os.path.join(RAW_ROOT, a.session)
    os.makedirs(sess, exist_ok=True)
    with open(os.path.join(sess, "session.json"), "w") as f:
        json.dump(dict(cube=f"cube_{a.cube}", fps=a.fps, joints=JOINTS, cameras=b.runner.cams, task=a.task, units="rad",
                       policy=a.policy, state="measured /joint_states", action="controller reference",
                       kind="recovery: frames from meta.json takeover_frame on are the planner's"), f, indent=1)

    def sample():
        with b.runner.lock:
            imgs = {c: (b.runner.latest["img"][c][:, :, ::-1], time.time() - time.monotonic() + b.runner.latest["t_img"][c])
                    for c in b.runner.cams}
        return dict(b.io.state), dict(b.io.refs), imgs

    rng = np.random.default_rng(a.seed)
    n = len([d for d in os.listdir(sess) if d.startswith("ep_")])
    clean, tried, unaided, stalls, t_start = 0, 0, 0, 0, time.time()
    why_count = {}
    while clean < a.episodes and time.time() - t_start < a.max_hours * 3600:
        x, y, yaw = sample_start(rng, rng.random() < a.wide)
        target = sample_target(rng, (x, y), [])
        stop_at = float(rng.uniform(1.0, 6.0)) if rng.random() < a.random else None
        b.look(1.5)
        scene = b.world.place(x, y, yaw, target, randomize=True)
        time.sleep(0.8)
        p0 = b.world.cube()
        ep = os.path.join(sess, f"ep_{n:04d}")
        rec = FrameRecorder(ep, b.runner.cams, a.fps, sample)
        b.start_track()
        rec.start()
        st, ev = b.drive(a.seconds, True, stop_at=stop_at)
        txy = (target[0] / 100, target[1] / 100)
        reason, holding = None, False
        if ev is not None:
            c = b.world.cube()
            if ev.fault:
                reason, holding = ev.kind, ev.holding
            elif math.hypot(c[0] - txy[0], c[1] - txy[1]) * 1000 > a.redo_mm:
                reason = "misplaced"
        elif not st["stale"]:
            holding = b.watch.phase == "holding"
            reason = "random" if stop_at is not None else "time"
        if reason is None:                               # the policy did it alone (or the machine stalled)
            rec.stop()
            b.stop_track()
            shutil.rmtree(ep)
            stalls += bool(st["stale"])
            unaided += not st["stale"]
            tried += not st["stale"]
            continue
        tried += 1
        r = b.takeover.run(b.world.cube, txy, holding, on_start=lambda: rec.mark("takeover"))
        time.sleep(0.3)
        rec.stop()
        b.stop_track()
        c = b.world.cube()
        err = math.hypot(c[0] - txy[0], c[1] - txy[1]) * 1000
        age = max((max(row[3]) for row in rec.rows[rec.marks.get("takeover", 0):]), default=math.inf)
        picks = r.attempts + (holding and ev is None)    # a held cube that was lost and picked again is not clean
        ok = bool(r.ok and picks <= 1 and err <= a.max_err_mm and c[4] > 0.95 and abs(c[2] - p0[2]) < 0.005
                  and age < 0.4)
        nfr = rec.save()
        why_count.setdefault(reason, [0, 0])
        why_count[reason][0] += ok
        why_count[reason][1] += 1
        meta = dict(episode=n, cube=f"cube_{a.cube}", start_cm=[x, y], start_yaw_deg=yaw, target_cm=list(target),
                    target_shown=True, success=ok, frames=nfr, takeover_frame=rec.marks.get("takeover"),
                    takeover=dict(reason=reason, t=round(ev.t, 2) if ev else st["run_s"], holding=holding, finished=r.ok,
                                  failed=r.why, picks=r.attempts, entry=r.entry, steps=r.steps),
                    err_mm=round(err, 1), upright=round(c[4], 3), max_image_age_s=round(float(age), 3), task=a.task,
                    seed=a.seed, scene=scene)
        with open(os.path.join(ep, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        n += 1
        clean += ok
        print(f"ep {n - 1}: {'OK ' if ok else 'BAD'} ({x},{y},{yaw}) -> {target} | {reason} at {meta['takeover']['t']} s"
              f"{' (holding)' if holding else ''} | {nfr - (meta['takeover_frame'] or 0)} of {nfr} frames | err {err:.1f} mm "
              f"{r.why} | clean {clean}, tried {tried}, {(time.time() - t_start) / 60:.0f} min", flush=True)
    b.look()
    print(f"{sess}: {clean} clean recoveries from {tried} runs ({unaided} the policy finished alone, {stalls} thrown away "
          f"because the machine stalled); clean/started per reason: {why_count}", flush=True)
    b.close()


if __name__ == "__main__":
    main()
