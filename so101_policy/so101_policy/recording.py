"""Raw demonstration episodes on disk: frames.npz + images/<camera>/NNNNN.jpg (record_demos.py describes the format)."""

import math
import os
import threading
import time

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class FrameRecorder:
    """Samples at `fps` in its own thread. `sample()` -> (state dict, reference dict, {camera: (BGR image, time)}):
    measured joints, controller reference (a joint missing there falls back to its measured value), newest images.

    mark() notes a moment, e.g. where the classical planner took over from a policy: frames from `marks[name]` on are
    the ones recorded after it."""

    def __init__(self, ep_dir, cameras, fps, sample):
        self.ep_dir, self.cameras, self.fps, self.sample = ep_dir, list(cameras), fps, sample
        self.on, self.rows, self.th, self.t0, self.marks = False, [], None, None, {}
        for name in self.cameras:
            os.makedirs(os.path.join(ep_dir, "images", name), exist_ok=True)

    def start(self):
        self.on, self.t0 = True, time.time()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def stop(self):
        self.on = False
        if self.th:
            self.th.join()

    def mark(self, name):
        self.marks[name] = len(self.rows)

    def _loop(self):
        import cv2
        k, period = 0, 1.0 / self.fps
        nxt = time.time()
        while self.on:
            state, ref, imgs = self.sample()
            st = [state.get(j, math.nan) for j in JOINTS]
            rf = [ref.get(j, state.get(j, math.nan)) for j in JOINTS]
            now = time.time()
            ages = []
            for name in self.cameras:
                if name not in imgs:
                    ages.append(math.inf)
                    continue
                img, t_rx = imgs[name]
                cv2.imwrite(os.path.join(self.ep_dir, "images", name, f"{k:05d}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                ages.append(now - t_rx)
            self.rows.append((now - self.t0, st, rf, ages))
            k += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.time()))

    def save(self):
        """-> number of frames written."""
        if not self.rows:
            return 0
        np.savez_compressed(os.path.join(self.ep_dir, "frames.npz"),
                            t=np.array([r[0] for r in self.rows]),
                            state=np.array([r[1] for r in self.rows], dtype=np.float32),
                            action=np.array([r[2] for r in self.rows], dtype=np.float32),
                            image_age=np.array([r[3] for r in self.rows], dtype=np.float32))
        return len(self.rows)
