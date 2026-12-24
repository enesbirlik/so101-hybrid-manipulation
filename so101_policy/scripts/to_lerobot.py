#!/usr/bin/env python3
"""Turn a raw demo session (so101_record_demos) into a LeRobot dataset. Run with the LeRobot venv:

  env -u PYTHONPATH ~/.venvs/lerobot/bin/python to_lerobot.py ~/so101_data/demos/raw/<session> \
      --out ~/so101_data/demos/lerobot/so101_cube_pilot

Only successful episodes are written (--all keeps failed ones too). Joint values are stored in degrees,
in the order of session.json "joints". Cameras come from session.json, so a session recorded with a top
camera gets an observation.images.top feature with no change here.

--contact adds the servos' load [%] and current [mA] of every joint as one more feature (12 numbers), for
sessions recorded since 2026-12-24. Its default name, observation.contact, is stored but NOT read by ACT, which only
takes observation.state and observation.environment_state: use --contact-key observation.environment_state to
train ACT on it. The robot side must then feed the same numbers.
"""

import argparse
import glob
import json
import os
import shutil

import numpy as np
from PIL import Image


def contact_array(fr, joints, path=""):
    """[load % per joint, current mA per joint] per frame, float32. A NaN (no message yet, a dropped one) takes the last
    value before it, at the start the first one after. None: a channel was never reported."""
    if "load" not in fr or "current" not in fr:
        raise SystemExit(f"{path}: no load / current (recorded before 2026-12-24): convert without --contact")
    x = np.concatenate([np.asarray(fr["load"], float), 1000.0 * np.asarray(fr["current"], float)], axis=1)
    if x.shape[1] != 2 * len(joints):
        raise SystemExit(f"{path}: {x.shape[1]} contact values for {len(joints)} joints")
    good = np.isfinite(x)
    if not good.any(axis=0).all():
        return None
    k = np.where(good, np.arange(len(x))[:, None], -1)
    k = np.maximum.accumulate(k, axis=0)
    k = np.where(k < 0, good.argmax(axis=0), k)
    return np.take_along_axis(x, k, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="+", help="raw session folder(s), same cameras and fps")
    ap.add_argument("--out", required=True, help="dataset root folder (replaced if it exists and --force)")
    ap.add_argument("--repo-id", default="local/so101_cube")
    ap.add_argument("--all", action="store_true", help="also write failed episodes")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--contact", action="store_true", help="add load and current of every joint as a feature")
    ap.add_argument("--contact-key", default="observation.contact", help="its name (see above)")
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
    if a.contact:
        if a.contact_key in features or not a.contact_key.startswith("observation."):
            raise SystemExit("--contact-key must be a new observation.* name")
        features[a.contact_key] = {"dtype": "float32", "shape": (2 * len(joints),),
                                   "names": [f"{j}.load" for j in joints] + [f"{j}.current" for j in joints]}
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
                print(f"{ep}: NaN joint values, skipped")
                skipped += 1
                continue
            contact = contact_array(fr, joints, ep) if a.contact else None
            if a.contact and contact is None:
                print(f"{ep}: a joint without load or current, skipped")
                skipped += 1
                continue
            for k in range(len(state)):
                frame = {"observation.state": state[k].astype(np.float32),
                         "action": action[k].astype(np.float32),
                         "task": meta.get("task", cfg["task"])}
                if contact is not None:
                    frame[a.contact_key] = contact[k]
                for c in cams:
                    frame[f"observation.images.{c}"] = np.asarray(
                        Image.open(os.path.join(ep, "images", c, f"{k:05d}.jpg")).convert("RGB"))
                ds.add_frame(frame)
            ds.save_episode()
            kept += 1
            print(f"{os.path.basename(ep)}: {len(state)} frames")
    if hasattr(ds, "finalize"):
        ds.finalize()
    print(f"dataset {out}: {kept} episodes written, {skipped} skipped")


if __name__ == "__main__":
    main()
