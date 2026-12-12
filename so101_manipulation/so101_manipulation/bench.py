#!/usr/bin/env python3
"""Pick-and-place benchmark: one cube moved around a fixed loop of table points, N times.

  so101_bench normal 54 --cycles 12            pick node (PickCube + PlaceCube actions)
  so101_bench fast 54 --cycles 12              one-shot fast chain (so101_fast_pick)
  so101_bench summary                          table of every saved run

Each cycle picks the cube wherever it stands and places it at the next point of the loop. Logged per
cycle: success, failed phase, wall time of pick and place, and where the camera sees the placed cube from
above right after the release (median of the per-frame detections). That position goes through the
camera->jaw chain, which disagreed with the arm's FK by ~1 cm on 2026-12-12: read the placement error as
"camera vs target", not as ground truth.

Results: ~/so101_data/bench/<mode>_<YYYYmmdd_HHMMSS>.jsonl, one line per cycle. Stops after 3 failures in
a row (the cube is probably somewhere the loop cannot handle).
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np

LOOP_CM = [(21.0, -12.0), (25.0, -16.0), (28.0, -8.0), (22.0, -4.0)]
OUT_DIR = os.path.expanduser("~/so101_data/bench")


def summarize(paths):
    rows = []
    for p in sorted(paths):
        cyc = [json.loads(line) for line in open(p) if line.strip()]
        if not cyc:
            continue
        ok = [c for c in cyc if c["ok"]]
        t = [c["pick_s"] + c["place_s"] for c in ok]
        err = [c["err_mm"] for c in ok if c.get("err_mm") is not None]
        rows.append((os.path.basename(p), len(cyc), len(ok),
                     np.median(t) if t else float("nan"), np.max(t) if t else float("nan"),
                     np.median(err) if err else float("nan"), np.max(err) if err else float("nan")))
    print(f"{'run':<32}{'cycles':>7}{'ok':>5}{'rate':>7}{'t med':>8}{'t max':>8}{'err med':>9}{'err max':>9}")
    for r in rows:
        print(f"{r[0]:<32}{r[1]:>7}{r[2]:>5}{100 * r[2] / r[1]:>6.0f}%{r[3]:>7.1f}s{r[4]:>7.1f}s"
              f"{r[5]:>7.1f}mm{r[6]:>7.1f}mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["normal", "fast", "summary"])
    ap.add_argument("cube", nargs="?", help="cube number or cube_<k>")
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--start", type=int, default=0, help="index of the first target in the loop")
    ap.add_argument("--fast-args", default="", help="extra arguments for so101_fast_pick")
    ap.add_argument("--out-dir", default=OUT_DIR, help="where the runs go (e.g. ~/so101_data/bench_sim for the MuJoCo world)")
    a = ap.parse_args()
    if a.mode == "summary":
        summarize(glob.glob(os.path.join(os.path.expanduser(a.out_dir), "*.jsonl")))
        return
    if not a.cube:
        ap.error("cube is needed")
    cube = a.cube if a.cube.startswith("cube_") else f"cube_{a.cube}"

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from vision_msgs.msg import Detection3DArray

    from so101_manipulation_interfaces.action import PickCube, PlaceCube

    rclpy.init()
    n = rclpy.create_node("so101_bench")
    frames = []

    def on_det(m):
        for d in m.detections:
            if d.results and d.results[0].hypothesis.class_id == cube:
                p = d.results[0].pose.pose.position
                frames.append((time.time(), np.array([p.x, p.y])))
                del frames[:-60]

    n.create_subscription(Detection3DArray, "/cubes/detections", on_det, 10)
    pick_c = ActionClient(n, PickCube, "/pick_cube")
    place_c = ActionClient(n, PlaceCube, "/place_cube")
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    def wait(fut, timeout):
        end = time.time() + timeout
        while not fut.done() and time.time() < end:
            time.sleep(0.01)
        return fut.result() if fut.done() else None

    def run_action(client, goal, timeout=120.0):
        gh = wait(client.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            return None
        r = wait(gh.get_result_async(), timeout)
        return None if r is None else r.result

    def seen_after(t0, tmax=1.5, agree_mm=3.0):
        """median of the per-frame detections after t0 once 3 agree; None if not seen"""
        end = t0 + tmax
        while time.time() < end:
            xs = np.array([xy for t, xy in list(frames) if t >= t0])
            if len(xs) >= 3:
                med = np.median(xs, axis=0)
                if np.max(np.linalg.norm(xs - med, axis=1)) * 1000 <= agree_mm:
                    return med
            time.sleep(0.02)
        return None

    if a.mode == "normal" and not (pick_c.wait_for_server(5.0) and place_c.wait_for_server(5.0)):
        sys.exit("pick/place action servers not available (ros2 launch so101_manipulation pick_place.launch.py)")
    out_dir = os.path.expanduser(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    fails = 0
    try:
        for k in range(a.cycles):
            tx, ty = LOOP_CM[(a.start + k) % len(LOOP_CM)]
            rec = dict(cycle=k, cube=cube, target_cm=[tx, ty], ok=False, wall=time.time())
            if a.mode == "normal":
                t0 = time.time()
                g = PickCube.Goal()
                g.cube_id = cube
                r = run_action(pick_c, g)
                rec["pick_s"] = round(time.time() - t0, 2)
                if r is None or not r.success:
                    rec.update(failed="pick:" + ("timeout" if r is None else r.failed_phase),
                               why="" if r is None else r.message)
                else:
                    rec["refine_shift_mm"] = round(float(r.refine_shift_mm), 1)
                    t1 = time.time()
                    g = PlaceCube.Goal()
                    g.x, g.y, g.on_cube_id, g.yaw_deg = tx / 100, ty / 100, "", float("nan")
                    r = run_action(place_c, g)
                    rec["place_s"] = round(time.time() - t1, 2)
                    if r is None or not r.success:
                        rec.update(failed="place:" + ("timeout" if r is None else r.failed_phase),
                                   why="" if r is None else r.message)
                    else:
                        rec["ok"] = True
            else:
                t0 = time.time()
                exe = os.path.join(os.path.dirname(sys.argv[0]), "so101_fast_pick")
                cmd = [exe if os.path.exists(exe) else "so101_fast_pick", cube, str(tx), str(ty)] + a.fast_args.split()
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                last = (p.stdout.strip().splitlines() or [""])[-1]
                rec["pick_s"], rec["place_s"] = round(time.time() - t0, 2), 0.0
                rec["ok"] = last.startswith("OK")
                if not rec["ok"]:
                    rec.update(failed="fast", why=last[-160:])
                try:
                    with open(os.path.expanduser("~/so101_data/fast_pick/log.jsonl")) as f:
                        fl = json.loads(f.readlines()[-1])
                    rec["chain_s"] = fl.get("total_s")
                except (OSError, ValueError, IndexError):
                    pass
            if rec["ok"]:
                seen = seen_after(time.time() + 0.2)
                if seen is not None:
                    rec["seen_cm"] = [round(float(v) * 100, 1) for v in seen]
                    rec["err_mm"] = round(float(np.hypot(seen[0] * 100 - tx, seen[1] * 100 - ty)) * 10, 1)
                fails = 0
            else:
                fails += 1
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{k + 1}/{a.cycles}] -> ({tx:.0f}, {ty:.0f}) "
                  + ("OK" if rec["ok"] else f"FAIL {rec.get('failed')}: {rec.get('why', '')[:80]}")
                  + f" | {rec['pick_s'] + rec.get('place_s', 0):.1f} s"
                  + (f" | seen {rec['seen_cm']} ({rec['err_mm']:.0f} mm)" if "seen_cm" in rec else ""), flush=True)
            if fails >= 3:
                print("3 failures in a row: stopped", flush=True)
                break
            time.sleep(0.5)
    finally:
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()
    summarize([path])


if __name__ == "__main__":
    main()
