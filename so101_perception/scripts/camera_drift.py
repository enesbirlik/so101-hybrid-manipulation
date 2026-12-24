"""Has the fixed camera turned since its calibration? From the still background of two images (no ROS).

A small turn of the camera moves every point of the image, near or far, by the same rule; the carpet, the
table's edge and the robot's base show it. The shift of single things (socks, the arm) is outvoted.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class Drift:
    rotvec: np.ndarray       # rad: ray in the calibration image's camera = Rodrigues(rotvec) @ ray now
    points: int              # matched points that agree
    residual_px: float       # their median error
    shift_px: np.ndarray     # median shift in the image

    @property
    def degrees(self):
        return float(np.degrees(np.linalg.norm(self.rotvec)))

    @property
    def reliable(self):
        return self.points >= 60 and self.residual_px < 1.5


def camera_drift(calibration_image, image, K):
    """Turn of the camera between two grey images of the same size (K at that size), or None."""
    sift = cv2.SIFT_create(6000)
    (ka, da), (kb, db) = (sift.detectAndCompute(i, None) for i in (image, calibration_image))
    if da is None or db is None or len(kb) < 2:
        return None
    m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    if len(m) < 20:
        return None
    pa = np.float64([ka[x.queryIdx].pt for x in m])
    pb = np.float64([kb[x.trainIdx].pt for x in m])
    rays = np.column_stack([pa, np.ones(len(pa))]) @ np.linalg.inv(K).T

    def res(r):
        q = rays @ cv2.Rodrigues(r)[0].T @ K.T
        return q[:, :2] / q[:, 2:] - pb

    r = least_squares(lambda r: res(r).ravel(), np.zeros(3), loss="soft_l1", f_scale=1.0).x
    ok = np.linalg.norm(res(r), axis=1) < 3.0
    if ok.sum() < 10:
        return None
    r = least_squares(lambda r: res(r)[ok].ravel(), r).x
    return Drift(r, int(ok.sum()), float(np.median(np.linalg.norm(res(r), axis=1)[ok])), np.median((pa - pb)[ok], axis=0))


def corrected_rotation(R, drift):
    """Camera -> base rotation now, from the calibrated one."""
    return R @ cv2.Rodrigues(drift.rotvec)[0]
