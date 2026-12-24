"""Is somebody reaching into the arm's work area? A fast look at half-size images of the fixed camera (no ROS).

NOT a safety device: one webcam, a few looks per second, colour and shape. It is there so that the arm stops
early in the ordinary case; the person at the table keeps the emergency stop at hand.

True when, inside or next to the region of interest,
  skin      there is skin colour on the table,
  edge      something comes in over the table's edge, or is cut by the image border where it does not end,
  large     something is larger or longer than two socks,
  moving    something moved that the robot did not touch (a sock pulled away, a cube taken, a sleeve),
Fabric that hangs from the robot's hand is let through by edge / large / moving while it is no larger than a
sock and has no skin on it. Shadows do not count: they darken by less than `moved_factor`.
The answer is held for hold_s after the last sighting.

Not seen: a person beside the table, or behind or above the robot's arm where the camera sees no table.
"""

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

import table_objects as to


@dataclass
class WatchParams:
    near_m: float = 0.06            # this far around the region counts as next to it
    reach_cm2: float = 12.0         # this much of a blob must be there
    skin_cm2: float = 5.0           # a fingertip is ~10; orange light from the arm on grey cloth can make ~4
    held_cm2: float = 260.0         # fabric in the robot's hand may be this large (a sock, seen nearer to the camera)
    moved_cm2: float = 12.0         # a cube is ~18
    moved_factor: float = 1.6       # change of brightness; shadows here stay below ~1.45
    compare_s: float = 0.4          # movement is looked for against the image this long ago
    hold_s: float = 1.5


class IntruderWatch:
    WIDTH = 640

    def __init__(self, calibration, params=None, table=None, table_z=0.0, reference=None):
        self.w = params or WatchParams()
        table = replace(table or to.Params(), skin_cm2=self.w.skin_cm2)
        self.det = to.TableObjectDetector(calibration, None, table, table_z, mm=2.0)
        self.set_reference(reference)
        self.past, self.last_true, self.reason, self.why = deque(), None, "", ""

    def set_reference(self, bgr):
        self.det.set_reference(None if bgr is None else self.fit(bgr))

    def fit(self, bgr):
        """The image at the size looked at; det.camera is ready for silhouettes of that size."""
        if bgr.shape[1] != self.WIDTH:
            bgr = cv2.resize(bgr, (self.WIDTH, round(bgr.shape[0] * self.WIDTH / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        self.det.prepare(bgr.shape)
        return bgr

    # -- one image -----------------------------------------------------------------------
    def update(self, bgr, t, arm=None, hand=None):
        """bgr: any size, looked at WIDTH wide; arm, hand: silhouettes at that size (None: colour only).
        -> bool; self.reason says why ("" when nobody is there)."""
        bgr = self.fit(bgr)
        self.reason = self._look(bgr, t, arm, hand)
        if self.reason:
            self.last_true, self.why = t, self.reason
        return self.active(t)

    def active(self, t):
        return self.last_true is not None and t - self.last_true < self.w.hold_s

    def _look(self, bgr, t, arm, hand):
        det, w = self.det, self.w
        g, p = det.grid, det.p
        cell = (g.step * 100) ** 2
        robot = to.orange_mask(bgr, 3)
        if arm is not None:
            robot |= arm
        b = det.blobs(bgr, robot, np.zeros(det.size, np.uint8))        # cubes are left in: a hand may take one
        table = (g.r <= p.roi_r_max + w.near_m) & (det.edge > 0.02)
        near = (table & (g.X >= p.roi_x_min)).astype(np.uint8)         # beside the base: keyboard, cables
        reach = cv2.dilate(b.arm if hand is None else (g.warp(hand, det.camera, 0.0) > 127).astype(np.uint8),
                           to._disc(0.03 / g.step))
        moved = self._moved(b, t, near)             # always: it also remembers this image
        why = ""
        for blob in b.items:
            if blob.person in ("", "rectangle"):
                continue
            skin = blob.person == "skin"
            inside, beside = (np.count_nonzero(blob.mask & a) * cell for a in (near, table))
            if inside < (w.skin_cm2 if skin else w.reach_cm2) and not (skin and beside >= w.reach_cm2):
                continue
            held = blob.area_cm2 <= w.held_cm2 and np.any(blob.mask & reach)
            if skin or not held:
                why = why or {"border": "edge"}.get(blob.person, blob.person)
        return why or moved

    def _moved(self, b, t, near):
        det, w = self.det, self.w
        g = det.grid
        cell = (g.step * 100) ** 2
        ratio = g.warp(det.ratio.astype(np.float32), det.camera, det.table_z)
        arm = cv2.dilate(b.arm, to._disc(0.02 / g.step))
        now = (t, b.m, arm, ratio)
        while self.past and (t - self.past[0][0] > 2.0 or t < self.past[0][0]):
            self.past.popleft()
        old = [q for q in self.past if t - q[0] >= 0.6 * w.compare_s]
        self.past.append(now)
        if not old:
            return ""
        _, m0, arm0, ratio0 = min(old, key=lambda q: abs(t - q[0] - w.compare_s))
        clear = (arm == 0) & (arm0 == 0) & (det.border > 0.004)
        change = np.abs(np.log((ratio + 0.05) / (ratio0 + 0.05))) > np.log(w.moved_factor)
        moved = (change & clear & ((b.m > 0) | (m0 > 0)) & (near > 0)).astype(np.uint8)
        moved = cv2.morphologyEx(moved, cv2.MORPH_OPEN, to._disc(0.008 / g.step))
        if moved.sum() * cell < w.moved_cm2:
            return ""
        # what the robot touches, or touched then, moves because of the robot
        robot = np.zeros_like(moved)
        for m, a in ((b.m, arm), (m0, arm0)):
            lab = cv2.connectedComponents(m)[1]
            touched = np.unique(lab[(cv2.dilate(a, to._disc(0.02 / g.step)) > 0) & (m > 0)])
            robot |= np.isin(lab, touched[touched > 0]).astype(np.uint8)
        moved &= 1 - robot
        n, _, st, _ = cv2.connectedComponentsWithStats(moved)
        return "moving" if n > 1 and st[1:, cv2.CC_STAT_AREA].max() * cell >= w.moved_cm2 else ""
