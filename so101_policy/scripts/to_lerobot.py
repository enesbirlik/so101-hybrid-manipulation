#!/usr/bin/env python3
"""Turn a raw demo session (so101_record_demos) into a LeRobot dataset. Run with the LeRobot venv:

  env -u PYTHONPATH ~/.venvs/lerobot/bin/python to_lerobot.py ~/so101_data/demos/raw/<session> \
      --out ~/so101_data/demos/lerobot/so101_cube_pilot

Only successful episodes are written (--all keeps failed ones too). Joint values are stored in degrees,
in the order of session.json "joints". Cameras come from session.json, so a session recorded with a top
camera gets an observation.images.top feature with no change here.

Recovery sessions (collect_recovery.py) can stand next to normal ones on the command line. Of their episodes only the
part from the takeover on is written: before it the policy drove, into the trouble. meta/recovery.json lists for every
such episode of the dataset where it came from, at which raw frame the takeover began and why.
"""

import argparse
import glob
import json
import os
import shutil

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="+", help="raw session folder(s), same cameras and fps")
    ap.add_argument("--out", required=True, help="dataset root folder (replaced if it exists and --force)")
    ap.add_argument("--repo-id", default="local/so101_cube")
    ap.add_argument("--all", action="store_true", help="also write failed episodes")
    ap.add_argument("--min-frames", type=int, default=30, help="shorter recoveries are left out (ACT chunk: 30)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    sessions = [os.path.expanduser(s) for s in a.session]
    cfg = json.load(open(os.path.join(sessions[0], "session.json")))
    joints, cams, fps = cfg["joints"], list(cfg["cameras"]), int(cfg["fps"])
    shape = {}   # per camera: the wrist (640x360) and top (640x480) views differ
    for c in cams:
        first = sorted(glob.glob(os.path.join(sessions[0], "ep_*", "images", c, "*.jpg")))[0]
        shape[c] = np.asarray(Image.open(first)).shape[:2]
    names = [f"{j}.pos" for j in joints]
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(joints),), "names": names},
        "action": {"dtype": "float32", "shape": (len(joints),), "names": names},
    }
    for c in cams:
        features[f"observation.images.{c}"] = {"dtype": "video", "shape": (*shape[c], 3),
                                               "names": ["height", "width", "channels"]}
    out = os.path.expanduser(a.out)
    if os.path.exists(out):
        if not a.force:
            raise SystemExit(f"{out} exists (use --force to replace it)")
        shutil.rmtree(out)
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=fps, features=features, root=out, robot_type="so101",
                               use_videos=True)
    kept = skipped = 0
    recovery = []
    for s in sessions:
        for ep in sorted(glob.glob(os.path.join(s, "ep_*"))):
            meta_p = os.path.join(ep, "meta.json")
            if not os.path.exists(meta_p) or not os.path.exists(os.path.join(ep, "frames.npz")):
                continue
            meta = json.load(open(meta_p))
            if not meta["success"] and not a.all:
                skipped += 1
                continue
            fr = np.load(os.path.join(ep, "frames.npz"))
            state, action = np.degrees(fr["state"]), np.degrees(fr["action"])
            if not (np.isfinite(state).all() and np.isfinite(action).all()):
                print(f"{ep}: NaN joint values, skipped"
          + (f", {len(recovery)} of them recoveries" if recovery else ""))
                skipped += 1
                continue
            first = 0
            if "takeover" in meta:
                first = meta.get("takeover_frame")
                if first is None or len(state) - first < a.min_frames:
                    skipped += 1
                    continue
                recovery.append(dict(episode_index=kept, raw=os.path.relpath(ep, os.path.dirname(s)),
                                     takeover_frame=first, **{k: meta["takeover"][k] for k in ("reason", "t", "holding")}))
            for k in range(first, len(state)):
                frame = {"observation.state": state[k].astype(np.float32),
                         "action": action[k].astype(np.float32),
                         "task": meta.get("task", cfg["task"])}
                for c in cams:
                    frame[f"observation.images.{c}"] = np.asarray(
                        Image.open(os.path.join(ep, "images", c, f"{k:05d}.jpg")).convert("RGB"))
                ds.add_frame(frame)
            ds.save_episode()
            kept += 1
            print(f"{os.path.basename(ep)}: {len(state) - first} frames")
    if hasattr(ds, "finalize"):
        ds.finalize()
    if recovery:
        with open(os.path.join(out, "meta", "recovery.json"), "w") as f:
            json.dump(recovery, f, indent=1)
    print(f"dataset {out}: {kept} episodes written, {skipped} skipped"
          + (f", {len(recovery)} of them recoveries" if recovery else ""))


if __name__ == "__main__":
    main()
