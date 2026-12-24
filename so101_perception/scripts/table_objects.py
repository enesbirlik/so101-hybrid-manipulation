"""Crumpled socks and tag cubes on a white table, from one image of the fixed top camera (no ROS).

Cubes come from cube_detection.py (ArUco, table prior). Socks are what is left of "not table":

1. Shadows are the hard part: a grey sock is as dark as the table in the arm's shadow, and the shadow
   moves with the arm. A shadow only scales the table's brightness, by not less than about 0.7 here, and
   is smooth apart from its outline. So a pixel counts as fabric when it is
     - much darker than any shadow (brightness relative to the lit table < dark_ratio), or
     - textured: the MEDIAN of the fine detail in a small window. A shadow's outline is a line, covers
       less than half of the window and does not move the median; knitting does, or
     - coloured unlike the table.
   Strict thresholds find the socks, looser ones grow them (hysteresis).
2. The lit table's brightness is a smooth surface fitted to the image itself, so a new lamp position or
   exposure needs nothing. The optional reference image of the empty table is used only for what is
   ALWAYS there (a cable, a stain): it is not subtracted, because its shadows are not today's shadows.
3. The arm (silhouette from the joint angles when given, and its orange) and the cubes are cut out. Fabric
   on both sides of the arm is joined behind it.
4. The mask goes to a top-down 1 mm grid of base_link at half the fabric's height, where sizes are real.
   A blob much larger than one sock is split at a clear neck, else reported as one with a lower score.
5. Grasps: at every point and jaw direction, the width of the fabric between the jaws. Good is a part that
   fits the open jaws, centred, continuing along the jaws' breadth, free where the fingers land, inside the
   reachable ring. When nothing fits, the thickest middle is offered for a pinch from above, scored low.

6. A person is not a sock. The user's black sleeve looks like a black sock, so shape and place decide, and in
   doubt the blob is refused (Blob.person says why): it comes in over the table's edge, or is cut by the image
   (or region) border and its sides do not close in there as the end of a sock does; it is larger or longer than two
   socks; skin colour is attached to it; it is a clean rectangle (a phone). intruder.py adds what moves.

Heights are NOT measured (one camera): grasp z is a parameter.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import cube_detection as cd
import cube_tracking as ct


def quat_to_R(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fold_pi(a):
    """Jaws are symmetric: fold an angle into [-pi/2, pi/2)."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


class Camera:
    """Pinhole camera with a pose in base_link (R, t: camera -> base), K at the size of the image."""

    def __init__(self, K, R, t):
        self.K, self.R, self.t = np.asarray(K, float), np.asarray(R, float), np.asarray(t, float)

    @classmethod
    def from_calibration(cls, c, image_width):
        """c: the parsed top_camera.yaml."""
        K = cd.scaled_camera(np.array(c["camera_matrix"]["data"], float).reshape(3, 3), image_width, c["image_width"])
        return cls(K, quat_to_R(*(c["rotation"][k] for k in "xyzw")), [c["translation"][k] for k in "xyz"])

    def project(self, P):
        """N x 3 points in base_link -> N x 2 px, depth."""
        q = (np.atleast_2d(P) - self.t) @ self.R
        p = q @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return p[:, :2] / p[:, 2:], q[:, 2]

    def plane_homography(self, z):
        """(x, y, 1) on the plane at height z -> image pixel (homogeneous)."""
        M = np.column_stack([self.R.T[:, 0], self.R.T[:, 1], self.R.T @ (np.array([0, 0, z]) - self.t)])
        return self.K @ M


@dataclass
class Params:
    # region of interest: a ring around the base, base_link
    roi_r_min: float = 0.10
    roi_r_max: float = 0.36
    roi_x_min: float = 0.06         # beside and behind the base: keyboard, cables
    inside_roi: float = 0.4         # this much of a sock must lie in the ring
    margin: float = 0.12            # fabric is followed this far out of the ring, so its shape is not cut
    grasp_r_min: float = 0.18       # straight-down picks work here; grasp points stay inside
    grasp_r_max: float = 0.29
    # fabric or table (image)
    dark_ratio: float = 0.50        # brightness / lit table below this: fabric (shadows stay above ~0.68)
    dark_ratio_low: float = 0.62    # the looser threshold, next to sure fabric
    texture_high: float = 1.1       # median |detail| in grey levels
    texture_low: float = 0.55
    rough_share: float = 0.2        # of a patch of light cloth, this much has strong texture
    light_patch_px: float = 1400.0  # and is this large (px at 1280 wide, ~5 cm2), or most of it has
    chroma: float = 22.0            # Lab colour distance from the table: a coloured sock
    texture_window: int = 11        # px at 1280 wide
    # socks (top-down grid)
    sock_mid_z: float = 0.012       # half the height of lying fabric, m (guess, to be measured)
    grasp_z: float = 0.012          # reported height of the grasp point, m (guess, to be measured)
    sock_height: float = 0.025      # reported extent in z, m (guess, to be measured)
    min_area_cm2: float = 25.0      # a cube's silhouette is ~18 cm2
    min_width: float = 0.014        # thinner things (cables, outlines) are dropped
    single_area_cm2: float = 230.0  # larger than one stretched sock (~190 cm2): probably two
    marker_upscale: float = 2.0     # markers are also searched in the enlarged region (0: not)
    neck_ratio: float = 0.55        # split where the neck is this much narrower than the lobes
    # not a sock (refused, and an intruder when near the region)
    table_x_min: float = -0.02      # edges of the table seen by the camera, base_link m (from the 12-24 frames)
    table_y_max: float = 0.405
    edge_band: float = 0.012        # this close to an edge counts as coming in over it
    border_contact: float = 0.015   # m of a blob on the image border: it is cut there and may go on outside
    border_closing: float = 0.40    # then its two sides must approach each other this fast on their way out, m/m:
                                    # real socks 0.53 .. 1.53, an arm goes on with parallel sides (about -0.1 .. 0)
    max_area_cm2: float = 450.0     # two socks in one heap are ~360
    max_length: float = 0.42        # m; a stretched sock is ~0.28, two in a heap ~0.33
    max_fill: float = 0.95          # of its bounding rectangle: real socks 0.6 .. 0.8, a straight one 0.94, a phone 0.97
    skin_cm2: float = 1.5           # skin colour touching a blob
    # jaws
    jaw_open: float = 0.075         # widest fabric taken between the jaws, m: 55 deg open is a gap of ~87 mm
                                    # (pick_place.yaml: 13 mm + 1.35 mm/deg), less 6 mm a side (to be measured)
    jaw_breadth: float = 0.018      # breadth of a finger, m
    finger: float = 0.018           # free space next to the fabric for a finger and its clearance, m
    alt_distance: float = 0.03      # the second grasp is at least this far away ...
    alt_angle_deg: float = 40.0     # ... or turned this much


@dataclass
class Grasp:
    xy: np.ndarray
    yaw: float                      # closing direction of the jaws, rad in [-pi/2, pi/2)
    width: float                    # fabric between the jaws, m
    score: float
    pinch: bool = False             # wider than the jaws open: pinch from above


@dataclass
class Sock:
    centroid: np.ndarray
    area_cm2: float
    grasps: list                    # best first, 1 or 2
    size: tuple                     # extent along the best grasp's closing direction and across it, m
    score: float
    maybe_two: bool = False
    occluded: bool = False          # partly behind the arm
    at_hand: bool = False           # touches the hand's outline: may be held
    contour: np.ndarray = None      # N x 2, base_link m


@dataclass
class Blob:
    """A connected patch of not-table on the grid."""
    mask: np.ndarray                # grid, uint8
    area_cm2: float                 # its visible part
    near: bool                      # enough of it lies in the region of interest
    person: str = ""                # why it cannot be a sock: edge, border, large, skin, rectangle


@dataclass
class Blobs:
    items: list
    m: np.ndarray                   # grid masks: all fabric, behind the arm, arm, cubes, skin
    behind: np.ndarray
    arm: np.ndarray
    cubes: np.ndarray
    skin: np.ndarray
    fabric: np.ndarray              # image masks
    blocked: np.ndarray


@dataclass
class Result:
    cubes: list
    socks: list
    refused: list = field(default_factory=list)     # Blobs that look like a person or are no sock
    fabric: np.ndarray = None       # image mask
    blocked: np.ndarray = None      # image mask of the arm
    markers: list = field(default_factory=list)


class Grid:
    """Top-down picture of base_link, `mm` per cell: row = x, column = y."""

    def __init__(self, x0, x1, y0, y1, mm=1.0):
        self.x0, self.y0, self.step = x0, y0, mm / 1000
        self.shape = (int(round((x1 - x0) / self.step)), int(round((y1 - y0) / self.step)))
        X = x0 + (np.arange(self.shape[0]) + 0.5) * self.step
        Y = y0 + (np.arange(self.shape[1]) + 0.5) * self.step
        self.X, self.Y = np.meshgrid(X, Y, indexing="ij")
        self.r = np.hypot(self.X, self.Y)

    def to_cell(self, xy):
        """base_link xy -> (col, row), floats."""
        xy = np.asarray(xy, float)
        return np.stack([(xy[..., 1] - self.y0) / self.step - 0.5, (xy[..., 0] - self.x0) / self.step - 0.5], -1)

    def to_xy(self, cell):
        """(col, row) -> base_link xy."""
        c = np.asarray(cell, float)
        return np.stack([self.x0 + (c[..., 1] + 0.5) * self.step, self.y0 + (c[..., 0] + 0.5) * self.step], -1)

    def warp(self, img, camera, z, flags=cv2.INTER_LINEAR):
        """Image -> this grid on the plane at height z."""
        A = np.array([[0, self.step, self.x0 + self.step / 2], [self.step, 0, self.y0 + self.step / 2], [0, 0, 1.0]])
        return cv2.warpPerspective(img, camera.plane_homography(z) @ A, self.shape[::-1],
                                   flags=flags | cv2.WARP_INVERSE_MAP)


def _disc(d):
    d = max(1, int(round(d)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def lit_table(L, table, step=8):
    """Brightness of the table without shadows, as a quadratic surface over the image.

    Fitted to the pixels in `table`; pixels below the surface (shadows, socks) lose their weight round by
    round, so the brightest part of the table carries the fit."""
    h, w = L.shape
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    v, ok = L[::step, ::step].astype(float), table[::step, ::step] > 0
    if ok.sum() < 50:
        return np.full_like(L, max(float(np.percentile(L, 90)), 1.0))

    def basis(x, y):
        x, y = x / w - 0.5, y / h - 0.5
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)

    A, b = basis(xx[ok].astype(float), yy[ok].astype(float)), v[ok]
    W = (b > np.percentile(b, 50)).astype(float)
    top = np.percentile(b, 99)
    for _ in range(12):
        s = np.sqrt(W + 1e-6)[:, None]
        # a weak pull to a flat surface keeps the corners sane when only a part of the table is lit
        reg = np.diag([0, 1, 1, 3, 3, 3.0]) * np.sqrt(0.002 * len(b))
        p = np.linalg.lstsq(np.vstack([A * s, reg]), np.r_[b * s[:, 0], np.zeros(6)], rcond=None)[0]
        e = (b - A @ p) / max(top, 1.0)
        W = np.where(e > 0, 1.0, np.exp(-(e / 0.05) ** 2))
    # smooth: worked out on a coarse grid (pixel centres of the enlargement) and enlarged
    yy, xx = np.mgrid[0:(h + 15) // 16, 0:(w + 15) // 16] * 16.0 + 7.5
    out = np.clip(basis(xx, yy) @ p, 0.4 * top, 1.2 * top).astype(np.float32)
    return cv2.resize(out, (out.shape[1] * 16, out.shape[0] * 16), interpolation=cv2.INTER_LINEAR)[:h, :w]


def orange_mask(bgr, margin_px=5):
    """The printed parts of the arm by colour, with their dark gaps (servos between them) closed.
    margin_px: at 1280 wide."""
    s = bgr.shape[1] / 1280.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (2, 120, 60), (22, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disc(5 * s))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 400 * s * s:
            m[lab == i] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disc(25 * s))
    return cv2.dilate(m, _disc(2 * margin_px * s + 1))


def _hysteresis(strong, weak):
    n, lab = cv2.connectedComponents(((strong > 0) | (weak > 0)).astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong > 0])] = True
    keep[0] = False
    return keep[lab].astype(np.uint8) * 255


def _runs(m):
    """Per cell, the distances to the ends of the run of ones in its row, to the left and right (cells)."""
    h, w = m.shape
    idx = np.arange(w)[None, :]
    left = np.maximum.accumulate(np.where(m, -1, idx), axis=1)
    right = np.minimum.accumulate(np.where(m, w, idx)[:, ::-1], axis=1)[:, ::-1]
    return idx - left, right - idx


class TableObjectDetector:
    def __init__(self, calibration, geometry=None, params=None, table_z=0.0, reference=None, width=1280, mm=2.0):
        """width: the image is looked at this wide (the texture of grey socks and the difference to shadows need 1280),
        but for the markers of the cubes, which always get all of it."""
        self.width = width
        self.calibration, self.p, self.table_z = calibration, params or Params(), table_z
        self.geometry = geometry
        self.markers = cd.MarkerDetector()
        r = self.p.roi_r_max + self.p.margin
        self.grid = Grid(self.p.roi_x_min - self.p.margin, r, -r, r, mm)
        self.camera, self.size, self.static, self.reference = None, None, None, None
        self.set_reference(reference)

    # -- set-up --------------------------------------------------------------------------
    def set_reference(self, bgr):
        """Image of the empty table, or None. What stands out in it is always there and is not a sock."""
        self.reference, self.static = bgr, None

    def fit(self, bgr):
        """The image at the size looked at; self.camera is ready for silhouettes of that size."""
        if bgr.shape[1] != self.width:
            bgr = cv2.resize(bgr, (self.width, round(bgr.shape[0] * self.width / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        self.prepare(bgr.shape)
        return bgr

    def prepare(self, shape):
        if self.size == shape[:2]:
            return
        self.size, self.static = shape[:2], None
        h, w = self.size
        self.camera = Camera.from_calibration(self.calibration, w)
        # the image region of the grid's ring, padded
        g, p = self.grid, self.p
        a = np.linspace(-np.pi, np.pi, 181)
        r = p.roi_r_max + p.margin
        ring = np.column_stack([np.maximum(r * np.cos(a), p.roi_x_min - p.margin), r * np.sin(a), np.full(181, self.table_z)])
        px, _ = self.camera.project(ring)
        self.region = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(self.region, cv2.convexHull(np.round(px).astype(np.int32)), 255)
        # at the robot's foot: its base, cables and the shadows' ends
        px, _ = self.camera.project(np.column_stack([p.roi_r_min * np.cos(a), p.roi_r_min * np.sin(a), ring[:, 2]]))
        cv2.fillConvexPoly(self.region, cv2.convexHull(np.round(px).astype(np.int32)), 0)
        self.roi_grid = ((g.r >= p.roi_r_min) & (g.r <= p.roi_r_max) & (g.X >= p.roi_x_min)).astype(np.uint8)
        # what is looked at of the grid: distance of every cell to the border of that, m (image, region, foot)
        inside = self.region.copy()
        inside[[0, -1]], inside[:, [0, -1]] = 0, 0
        seen = (g.warp(inside, self.camera, self.table_z + p.sock_mid_z) > 127).astype(np.uint8)
        self.border = cv2.distanceTransform(np.pad(seen, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * g.step
        # distance to the table's edges, m (negative: off the table)
        self.edge = np.minimum(g.X - p.table_x_min, p.table_y_max - g.Y)
        self.reach_grid = (g.r >= p.grasp_r_min) & (g.r <= p.grasp_r_max) & (g.X >= p.roi_x_min)

    def _markers(self, gray):
        """Markers of the image, and those only read in the enlarged region (small, or partly behind the arm)."""
        dets, k = self.markers.detect(gray), self.p.marker_upscale
        if k > 1:
            x, y, w, h = (round(v * gray.shape[1] / self.size[1]) for v in cv2.boundingRect(self.region))
            big = cv2.resize(gray[y:y + h, x:x + w], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            for mid, c in self.markers.detect(big):
                c = (np.asarray(c, float) + 0.5) / k - 0.5 + [x, y]
                if all(np.linalg.norm(c.mean(0) - d.mean(0)) > 5 for _, d in dets):
                    dets.append((mid, c))
        return dets

    # -- fabric or table -----------------------------------------------------------------
    def evidence(self, bgr, blocked):
        """-> dark (or coloured), loosely dark, textured, loosely textured (uint8), brightness / lit table."""
        p, s = self.p, bgr.shape[1] / 1280.0
        L = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        smooth = cv2.GaussianBlur(L, (0, 0), 1.5)
        tex = cv2.medianBlur(cv2.convertScaleAbs(cv2.absdiff(L, smooth), alpha=40),
                             max(3, int(round(p.texture_window * s)) | 1))            # 40 per grey level
        seen = (self.region > 0) & (blocked == 0)
        plain = (seen & (tex < 40 * p.texture_low)).astype(np.uint8)
        lit = lit_table(L, plain)
        ratio = smooth / lit
        level = 40 * float(np.median(lit[::4, ::4][self.region[::4, ::4] > 0])) / 170.0   # thresholds: a table of grey 170
        # colour is smoothed anyway: half the size is enough
        half = (bgr.shape[1] // 2, bgr.shape[0] // 2)
        small = cv2.GaussianBlur(cv2.resize(bgr, half, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        a, b = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2LAB))[1:]
        r = cv2.resize(ratio, half, interpolation=cv2.INTER_AREA)
        table = (cv2.resize(plain, half, interpolation=cv2.INTER_NEAREST) > 0) & (r > 0.68)
        a0, b0 = (float(np.median(c[table])) if table.sum() > 25 else 128.0 for c in (a, b))
        da, db = a.astype(np.float32) - a0, b.astype(np.float32) - b0
        chroma = cv2.resize(cv2.magnitude(da, db), L.shape[::-1], interpolation=cv2.INTER_LINEAR)
        dark = ((ratio < p.dark_ratio) | (chroma > p.chroma)).astype(np.uint8)
        dark_low = ((ratio < p.dark_ratio_low) | (chroma > 0.7 * p.chroma)).astype(np.uint8)
        # the median window sees the fabric from half a window away: take that margin off again
        shrink = _disc(0.75 * p.texture_window * s)
        rough = cv2.erode((tex > p.texture_high * level).astype(np.uint8), shrink)
        rough_low = cv2.erode((tex > p.texture_low * level).astype(np.uint8), shrink)
        # skin of any tone is warmer than the white table: more red AND more yellow, and darker than the table
        # (the arm's orange reflected on the shadowed table is warm too, but faint and bright)
        skin = (da > 5) & (db > 6) & (da + db > np.where(r < 0.62, 13, 18)) & (r > 0.12) & (r < 1.0)
        self.skin = cv2.resize(skin.astype(np.uint8), L.shape[::-1], interpolation=cv2.INTER_NEAREST)
        self.skin[blocked > 0] = 0
        return dark, dark_low, rough, rough_low, ratio

    def stands_out(self, bgr, blocked, off):
        """-> mask of what is not plain table or shadow, brightness ratio. off: pixels that do not count."""
        s = bgr.shape[1] / 1280.0
        *masks, ratio = self.evidence(bgr, blocked)
        for m in masks:
            m[off(ratio)] = 0
        dark, dark_low, rough, rough_low = masks
        dark = _hysteresis(cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disc(5 * s)), dark_low)
        # close first: light stripes on dark cloth
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, _disc(25 * s))
        # The edge of a dark sock is detail too, and several shadow outlines side by side look like faint
        # texture. So light cloth must show texture away from dark cloth, and enough of it strong.
        clear = cv2.dilate(dark, _disc(15 * s)) == 0
        light = cv2.morphologyEx(rough_low * clear, cv2.MORPH_CLOSE, _disc(17 * s))
        light = cv2.morphologyEx(light, cv2.MORPH_OPEN, _disc(11 * s))
        n, lab, st, _ = cv2.connectedComponentsWithStats(light)
        sure = np.bincount(lab[(rough > 0) & clear], minlength=n)
        area = st[:, cv2.CC_STAT_AREA]
        keep = ((sure > self.p.rough_share * area) & (area > self.p.light_patch_px * s * s)) | (sure > 0.6 * area)
        keep[0] = False
        return dark | keep[lab].astype(np.uint8) * 255, ratio

    def _static(self):
        """What stands out in the reference image: (mask, ratio), the arm and the cubes of that image left out."""
        if self.static is None and self.reference is not None:
            ref = self.reference
            if ref.shape[:2] != self.size:
                ref = cv2.resize(ref, self.size[::-1], interpolation=cv2.INTER_AREA)
            block = orange_mask(ref)
            f = self.reference.shape[1] / ref.shape[1]
            for _, c in self.markers.detect(cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)):
                c = (np.asarray(c) + 0.5) / f - 0.5
                cv2.fillConvexPoly(block, np.round(c.mean(0) + 2.2 * (c - c.mean(0))).astype(np.int32), 255)
            m, ratio = self.stands_out(ref, block, lambda _: block > 0)
            self.static = (cv2.dilate(m, _disc(9)), ratio)
        return self.static

    def fabric_mask(self, bgr, blocked, cube_mask):
        s = bgr.shape[1] / 1280.0
        static = self._static()

        def off(ratio):
            m = (blocked > 0) | (cube_mask > 0) | (self.region == 0)
            return m if static is None else m | ((static[0] > 0) & (np.abs(ratio - static[1]) < 0.25))

        m, ratio = self.stands_out(bgr, blocked | cube_mask, off)
        self.ratio = ratio
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disc(21 * s))
        # smooth fabric enclosed by textured fabric; a large bright hole is table
        holes, st = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=4)[1:3]
        for i in range(1, len(st)):
            x, y, w, h, area = st[i]
            if area > 20000 * s * s or x == 0 or y == 0 or x + w == m.shape[1] or y + h == m.shape[0]:
                continue
            box = np.s_[y:y + h, x:x + w]
            inside = holes[box] == i
            if area < 600 * s * s or np.median(ratio[box][inside]) < 0.68:
                m[box][inside] = 255
        m[(blocked > 0) | (cube_mask > 0)] = 0
        return m

    # -- one image -----------------------------------------------------------------------
    def detect(self, bgr, arm=None, hand=None, known_cubes=()):
        """arm: silhouette mask of the arm at the size of fit(bgr) (arm_mask.py) or None (its colour only).
        hand: silhouette of the hand alone: fabric touching it may be held. known_cubes: [(centre, yaw, edge)]
        of cubes seen a moment ago, cut out even when their markers are not read in this image."""
        full, bgr = bgr, self.fit(bgr)
        g, p = self.grid, self.p
        cam = Camera.from_calibration(self.calibration, full.shape[1])
        dets = self._markers(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY))
        poses = cd.marker_poses(dets, cam.K, np.zeros((5, 1)), self.geometry, "pinhole")
        cubes = cd.cube_estimates(poses, cam.R, cam.t, table_z=self.table_z)
        cam, cube_mask, f = self.camera, np.zeros(self.size, np.uint8), full.shape[1] / self.size[1]
        for c, yaw, edge in [(e.centre, e.yaw, cd.geometry_of(self.geometry, e.cube).edge) for e in cubes] + list(known_cubes):
            px, depth = cam.project(cube_corners(c, yaw, edge + 0.004))
            if np.all(depth > 0.05):
                cv2.fillConvexPoly(cube_mask, cv2.convexHull(np.round(px).astype(np.int32)), 255)
        for mid, c in dets:              # markers that gave no pose still belong to a cube
            if cd.cube_of(mid) is not None:
                c = (np.asarray(c) + 0.5) / f - 0.5
                cv2.fillConvexPoly(cube_mask, np.round(c.mean(0) + 1.6 * (c - c.mean(0))).astype(np.int32), 255)
        blocked = orange_mask(bgr)
        if arm is not None:
            blocked |= arm
        b = self.blobs(bgr, blocked, cube_mask)
        m, socks = b.m, []
        for blob in b.items:
            if blob.person or not blob.near or blob.area_cm2 < p.min_area_cm2:
                continue
            for part, one in self._split(blob.mask):
                s_ = self._sock(part, part & b.behind, (m & (1 - part)) | b.cubes, b.arm, one)
                if s_ is not None:
                    socks.append(s_)
        if hand is not None and np.any(hand):
            near = cv2.dilate(g.warp(hand, cam, self.table_z + p.sock_mid_z), _disc(9 / (1000 * g.step))) > 127
            for s_ in socks:
                c = np.round(g.to_cell(s_.contour)).astype(int)
                if near[np.clip(c[:, 1], 0, g.shape[0] - 1), np.clip(c[:, 0], 0, g.shape[1] - 1)].any():
                    s_.at_hand, s_.score = True, 0.5 * s_.score
        socks.sort(key=lambda s_: -s_.score)
        cubes = [e for e in cubes if p.roi_r_min <= np.hypot(*e.centre[:2]) <= p.roi_r_max and e.centre[0] >= p.roi_x_min]
        return Result(cubes, socks, [q for q in b.items if q.person], b.fabric, blocked, dets)

    def blobs(self, bgr, blocked, cube_mask):
        """Everything on the table that is not table, shadow, robot or cube, judged: could it be a sock?"""
        bgr = self.fit(bgr)
        g, p, cam = self.grid, self.p, self.camera
        fabric = self.fabric_mask(bgr, blocked, cube_mask)
        z, mm, cell = self.table_z + p.sock_mid_z, 1 / (1000 * g.step), (g.step * 100) ** 2
        m, arm_g, cube_g = ((g.warp(i, cam, z) > 127).astype(np.uint8) for i in (fabric, blocked, cube_mask))
        skin = self.skin.copy()          # of this image: fabric_mask has just worked it out
        skin[cv2.dilate(cube_mask, _disc(9 * bgr.shape[1] / 1280.0)) > 0] = 0
        skin = cv2.morphologyEx(skin * 255, cv2.MORPH_OPEN, _disc(11 * bgr.shape[1] / 1280.0))
        skin = ((g.warp(skin, cam, z) > 127) & (self.edge > 0.02)).astype(np.uint8)       # the carpet is warm too
        # fabric on both sides of a finger of the arm is one piece
        behind = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disc(45 * mm)) & arm_g
        m = cv2.morphologyEx(m | behind | skin, cv2.MORPH_OPEN, _disc(p.min_width * 1000 * mm))
        visible = m & (1 - behind)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        items = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] * cell < 5.0:
                continue
            blob = (lab == i).astype(np.uint8)
            area = float((blob & visible).sum()) * cell
            near = bool((blob & self.roi_grid).sum() >= p.inside_roi * blob.sum())
            items.append(Blob(blob, area, near, self._person(blob, skin)))
        return Blobs(items, m, behind, arm_g, cube_g, skin, fabric, blocked)

    def _person(self, blob, skin):
        """Why this blob cannot be taken for a sock, or ""."""
        g, p = self.grid, self.p
        on = blob > 0
        cell = (g.step * 100) ** 2
        around = cv2.dilate(blob, _disc(0.02 / g.step))
        if (around & skin).sum() * cell > p.skin_cm2:
            return "skin"
        if np.any(on & (self.edge < p.edge_band)):
            return "edge"
        if any(length > p.border_contact and closing < p.border_closing for length, closing in self._cuts(blob)):
            return "border"
        ys, xs = np.nonzero(on)
        (_, (a, b), _) = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        area = len(xs) * cell
        if area > p.max_area_cm2 or max(a, b) * g.step > p.max_length:
            return "large"
        if area > p.min_area_cm2 and max(a, b) < 3 * min(a, b) and area > p.max_fill * (a + 1) * (b + 1) * cell:
            return "rectangle"
        return ""

    def _cuts(self, blob, lo=0.008, hi=0.045):
        """Where the view, or the masked foot of the robot, cuts a blob -> [(length of the cut in m, how fast the
        blob's two sides approach each other towards it)], measured lo .. hi m along the sides. The angle it is
        cut at does not matter."""
        step, cuts = self.grid.step, []
        for c in cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            c = c[:, 0]
            cut = self.border[c[:, 1], c[:, 0]] <= step
            if cut.all() or not cut.any():
                continue
            k = int(np.argmin(cut))                                  # start the walk off the border
            cut, c = np.roll(cut, -k), np.roll(c, -k, axis=0).astype(float)
            i = np.flatnonzero(cut)
            for run in np.split(i, np.flatnonzero(np.diff(i) > 0.02 / step) + 1):
                a, b = c[run[0]], c[run[-1]]
                out = []
                for end, way in ((run[0], -1), (run[-1], 1)):
                    P = c[(end + way * np.arange(int(lo / step), int(hi / step))) % len(c)]
                    v = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
                    out.append(v * np.sign(v @ (P[0] - P[-1])))
                mean = out[0] + out[1]
                n = np.array([-mean[1], mean[0]]) / max(float(np.linalg.norm(mean)), 1e-6)
                cuts.append((float(np.linalg.norm(b - a)) * step, float((out[0] - out[1]) @ n * np.sign((b - a) @ n))))
        return cuts

    def hidden_by(self, blocked):
        """-> function: is this table point (x, y) behind the masked arm, or outside the image?"""
        def hidden(xy):
            (px,), (depth,) = self.camera.project([[xy[0], xy[1], self.table_z + self.p.sock_mid_z]])
            x, y = int(round(px[0])), int(round(px[1]))
            if depth <= 0 or not (0 <= x < blocked.shape[1] and 0 <= y < blocked.shape[0]):
                return True
            return bool(blocked[y, x])
        return hidden

    # -- socks ---------------------------------------------------------------------------
    def _split(self, blob):
        """-> [(mask, how sure it is one sock)]. Two touching socks are cut apart only at a clear neck."""
        g, p = self.grid, self.p
        cell = (g.step * 100) ** 2
        if float(blob.sum()) * cell <= p.single_area_cm2:
            return [(blob, 1.0)]
        d = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        for level in np.arange(4, d.max() * 0.95, 2.0):
            n, lab = cv2.connectedComponents((d > level).astype(np.uint8))
            lobes = [(i, float(d[lab == i].max())) for i in range(1, n)]
            lobes = [(i, r) for i, r in lobes if level < p.neck_ratio * r]
            if len(lobes) != 2:
                continue
            # every cell goes to the lobe it is nearer to
            da, db = (cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 5) for i, _ in lobes)
            a, b = blob & (da <= db), blob & (da > db)
            if min(a.sum(), b.sum()) * cell > 1.5 * p.min_area_cm2:
                return [(a.astype(np.uint8), 0.8), (b.astype(np.uint8), 0.8)]
        return [(blob, 0.6)]

    def _sock(self, m, hidden, obstacles, arm, one):
        g, p = self.grid, self.p
        grasps = find_grasps(m, g, self.reach_grid & (hidden == 0), obstacles, p, arm)
        if not grasps:
            return None
        ys, xs = np.nonzero(m)
        P = g.to_xy(np.column_stack([xs, ys]))
        u = np.array([np.cos(grasps[0].yaw), np.sin(grasps[0].yaw)])
        along, across = P @ u, P @ np.array([-u[1], u[0]])
        area = len(P) * (g.step * 100) ** 2
        contour = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        occluded = bool(hidden.any())
        # sure when it is as large as a heap; less sure when it may be two or a part is hidden
        score = 0.95 * min(1.0, 0.5 + 0.5 * area / (2 * p.min_area_cm2))
        score *= one * (0.85 if occluded else 1.0) * (0.7 + 0.3 * grasps[0].score)
        return Sock(P.mean(0), float(area), grasps, (float(np.ptp(along)), float(np.ptp(across))), float(score),
                    one < 0.7, occluded, contour=g.to_xy(contour.reshape(-1, 2)))


def cube_corners(centre, yaw, edge):
    U = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * edge
    c, s = np.cos(yaw), np.sin(yaw)
    return U @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + centre


def find_grasps(m, grid, reachable, obstacles, p, unknown=None, step_deg=15):
    """Best grasp of the fabric mask m and a clearly different second one -> [Grasp], best first.
    unknown: hidden behind the arm; an edge there is the arm's, not the fabric's, so it counts half."""
    k = max(1, round(0.003 / grid.step))    # search on a coarser grid
    ys, xs = np.nonzero(m)
    pad = int((p.jaw_open + p.finger) / grid.step)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, m.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, m.shape[1])
    unknown = np.zeros_like(m) if unknown is None else unknown
    M, O, U, reach = (np.ascontiguousarray(a[y0:y1:k, x0:x1:k]).astype(np.uint8)
                      for a in (m, obstacles, unknown, reachable))
    cell = grid.step * k
    h, w = M.shape
    side = int(np.ceil(np.hypot(h, w))) + 2
    c = side / 2
    breadth = max(1, int(round(p.jaw_breadth / cell)) | 1)
    fing = max(1, int(round(p.finger / cell)))
    half = int(p.jaw_open / 2 / cell)
    column = np.ones((breadth, 1), np.uint8)
    centroid = np.array([xs.mean() - x0, ys.mean() - y0]) / k
    extent = np.sqrt(M.sum() / np.pi)
    depth = cv2.distanceTransform(np.pad(M, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    jj, ii = np.meshgrid(np.arange(side), np.arange(side))
    found = []
    for a in np.arange(0, 180, step_deg):
        # turned picture whose columns run along the closing direction u (yaw a in base_link)
        t = np.radians(a)
        u = np.array([np.sin(t), np.cos(t)])          # in (col, row): col = y, row = x
        v = np.array([u[1], -u[0]])
        A = np.column_stack([u, v, [(w - 1) / 2 - c * (u[0] + v[0]), (h - 1) / 2 - c * (u[1] + v[1])]])

        def turned(img, how=cv2.INTER_NEAREST):
            return cv2.warpAffine(img, A, (side, side), flags=how | cv2.WARP_INVERSE_MAP)

        Mr = turned(M)
        if not Mr.any():
            continue
        inside = Mr > 0
        lo, hi = (d.astype(np.float32) * inside for d in _runs(inside))
        # over the breadth of a finger: the farthest edges, and fabric all along
        lo, hi = cv2.dilate(lo, column), cv2.dilate(hi, column)
        solid = cv2.erode(Mr, column) > 0
        width = (lo + hi - 1) * cell
        centred = 1 - np.abs(lo - hi) / np.maximum(lo + hi, 1)
        fits = width <= p.jaw_open
        far = np.hypot(A[0, 0] * jj + A[0, 1] * ii + A[0, 2] - centroid[0],
                       A[1, 0] * jj + A[1, 1] * ii + A[1, 2] - centroid[1])
        far = np.clip(far / (1.8 * extent), 0, 1)
        # not at the very tip: fabric should go on for a few cm along the jaws' breadth
        goes_on = cv2.blur(Mr.astype(np.float32), (1, max(1, int(round(0.05 / cell)) | 1)))
        # narrow enough to leave the fingers room, wide enough to hold
        good = (0.8 + 0.2 * np.clip((p.jaw_open - width) / 0.015, 0, 1)) * np.clip(width / 0.020, 0, 1)
        s_fit = good * (0.4 + 0.6 * centred) * (1 - 0.6 * far) * goes_on ** 2
        s_pinch = (0.35 * np.clip(turned(depth, cv2.INTER_LINEAR) / max(float(depth.max()), 1e-6), 0, 1)
                   * (0.7 + 0.3 * centred) * np.clip(1.2 - 0.2 * width / p.jaw_open, 0.6, 1))
        s = np.where(fits, s_fit, s_pinch)
        s[~solid | (turned(reach) == 0)] = 0
        # where the fingers land: next to the fabric, or for a pinch at the open jaws' ends
        ci, cj = np.nonzero(s > 0.02)
        left = np.where(fits, lo, half)[ci, cj].astype(int)
        right = np.where(fits, hi, half)[ci, cj].astype(int)

        def landing_on(img):
            T = turned(img)
            C = np.pad(np.cumsum(cv2.dilate(T, column).astype(np.int32), axis=1), ((0, 0), (1, 0)))

            def count(i, j):
                return C[ci, np.clip(j, 0, side)] - C[ci, np.clip(i, 0, side)]

            return count(cj - left - fing, cj - left + 1) + count(cj + right, cj + right + fing) > 0

        s[ci, cj] *= np.where(landing_on(O), 0.0, np.where(landing_on(U), 0.5, 1.0))
        for _ in range(3):
            i, j = np.unravel_index(np.argmax(s), s.shape)
            if s[i, j] <= 0.02:
                break
            q = A[:, :2] @ [j, i] + A[:, 2]
            found.append(Grasp(grid.to_xy(q * k + [x0, y0]), float(fold_pi(t)), float(width[i, j]), float(s[i, j]),
                               not bool(fits[i, j])))
            R = int(p.alt_distance / cell)
            s[max(0, i - R):i + R + 1, max(0, j - R):j + R + 1] = 0
    found.sort(key=lambda q: -q.score)
    out = found[:1]
    for q in found[1:]:
        if (np.linalg.norm(q.xy - out[0].xy) >= p.alt_distance
                or abs(fold_pi(q.yaw - out[0].yaw)) >= np.radians(p.alt_angle_deg)):
            out.append(q)
            break
    return out


# -- over time -------------------------------------------------------------------------------
@dataclass
class TrackParams:
    match_m: float = 0.07           # a sock this close to where it was is the same sock
    confirm: int = 2                # images before a new sock is published
    lost_s: float = 1.0             # in plain view but not detected for this long: gone
    merged_area: float = 1.4        # this much larger than it was: it has grown together with something
    merged_s: float = 3.0           # such a heap, still there after this long with nobody around, is taken as it is
    hold_s: float = 30.0            # hidden by the arm: kept this long ...
    half_life_s: float = 8.0        # ... with its score halving this fast
    switch_frames: int = 4          # a different best grasp must win this often before it is taken over
    smooth: float = 0.3             # weight of a new view in the smoothed grasp point
    still_mm: float = 15.0
    still_deg: float = 25.0


class SockTrack:
    """last_seen is the time of the image in which the reported grasps were found, or found free and in place again:
    a view that only makes it likely that the sock is still there does not change it."""

    def __init__(self, k, sock, t):
        self.k, self.sock, self.grasps = k, sock, list(sock.grasps)
        self.last_seen, self.missed_since, self.views, self.pending = t, None, 1, 0
        self.noticed, self.merged_since = t, None             # last image with fabric there; since when it is a heap

    def age(self, t):
        return max(0.0, t - self.last_seen)

    def update(self, sock, t, p, intruder=False):
        self.noticed, self.missed_since = t, None
        self.views += 1
        grown = sock.area_cm2 / self.sock.area_cm2
        if sock.occluded and _inside(self.sock.contour, sock.centroid):
            return                                            # the arm covers a part of it
        if intruder and not (np.linalg.norm(sock.centroid - self.sock.centroid) < 0.02 and 0.7 < grown < p.merged_area):
            return
        if not self.sock.occluded and (grown > p.merged_area or (sock.maybe_two and not self.sock.maybe_two)):
            self.merged_since = t if self.merged_since is None else self.merged_since
            if intruder or t - self.merged_since < p.merged_s:
                return
            self.pending = p.switch_frames                    # a heap now: its own grasps
        self.merged_since = None
        old, new = self.grasps[0], sock.grasps[0]
        moved = np.linalg.norm(sock.centroid - self.sock.centroid) > 0.03 or not _inside(sock.contour, old.xy)
        same = next((q for q in sock.grasps if np.linalg.norm(q.xy - old.xy) * 1000 < p.still_mm
                     and abs(np.degrees(fold_pi(q.yaw - old.yaw))) < p.still_deg), None)
        self.pending = 0 if same is not None and same.score > 0.9 * new.score else self.pending + 1
        if moved or self.pending >= p.switch_frames:
            self.grasps, self.pending = list(sock.grasps), 0
        elif same is not None:
            a = p.smooth
            g = Grasp(old.xy + a * (same.xy - old.xy), float(fold_pi(old.yaw + a * fold_pi(same.yaw - old.yaw))),
                      (1 - a) * old.width + a * same.width, same.score, same.pinch)
            self.grasps = [g] + [o for o in sock.grasps if o is not same][:1]
        self.sock, self.last_seen = sock, t


class SockTracker:
    """Stable ids for socks, the last pose of one the arm hides, and a grasp point that does not jump about."""

    def __init__(self, params=None):
        self.p, self.tracks, self.next = params or TrackParams(), {}, 1

    def update(self, socks, t, hidden=lambda xy: False, intruder=False):
        """hidden(xy): is this table point behind the arm now?
        intruder: somebody is at the table. No new sock then, and a known one is only confirmed in its place."""
        p, used = self.p, set()
        if intruder:
            self.tracks = {k: tr for k, tr in self.tracks.items() if tr.views >= p.confirm}
        ids = list(self.tracks)
        if ids and socks:
            D = np.array([[np.linalg.norm(self.tracks[k].sock.centroid - s.centroid) for s in socks] for k in ids])
            # the arm hides a part of a sock and moves its centroid: inside the old outline counts as near
            for i, k in enumerate(ids):
                for j, s in enumerate(socks):
                    if D[i, j] > p.match_m and _inside(self.tracks[k].sock.contour, s.centroid):
                        D[i, j] = p.match_m
            for i, j in zip(*linear_sum_assignment(np.minimum(D, 10 * p.match_m))):
                if D[i, j] <= p.match_m:
                    self.tracks[ids[i]].update(socks[j], t, p, intruder)
                    used.add(j)
        for j, s in enumerate(socks):
            if j not in used and not intruder:
                self.tracks[self.next] = SockTrack(self.next, s, t)
                self.next += 1
        for k in ids:
            tr = self.tracks[k]
            if tr.age(t) > p.hold_s:
                del self.tracks[k]
                continue
            if tr.noticed == t:
                continue
            if hidden(tr.sock.centroid) or hidden(tr.grasps[0].xy):
                tr.missed_since = None
            elif tr.missed_since is None:
                tr.missed_since = t
            gone = tr.missed_since is not None and t - tr.missed_since >= p.lost_s
            if gone or tr.views < p.confirm:
                del self.tracks[k]
        return self.confirmed()

    def confirmed(self):
        return [tr for tr in self.tracks.values() if tr.views >= self.p.confirm]

    def score(self, tr, t):
        return tr.sock.score * 0.5 ** (max(0.0, tr.age(t) - 0.5) / self.p.half_life_s)


class CubeMemory:
    """Cubes over time: cube_tracking's filter, plus the rule of the socks for one that is no longer seen
    (behind the arm: kept with a falling score; in plain view: gone)."""

    def __init__(self, params=None):
        self.p, self.tracker, self.missed = params or TrackParams(), ct.CubeTracker(), {}

    def update(self, estimates, t, hidden=lambda xy: False):
        for e in estimates:
            self.tracker.update(e.cube, ct.Observation(t, e.centre, e.yaw, e.confidence, e.face_spread, e.face_spread_yaw))
        for k, tr in list(self.tracker.tracks.items()):
            if tr.centre is None:
                continue
            if tr.last_stamp == t or hidden(tr.centre[:2]):
                self.missed.pop(k, None)
            elif t - self.missed.setdefault(k, t) >= self.p.lost_s:
                del self.tracker.tracks[k]
                del self.missed[k]
        for k in self.tracker.forget(self.p.hold_s, t):
            self.missed.pop(k, None)

    def items(self, t):
        """-> [(cube id, track, score)]"""
        return [(k, tr, tr.confidence * 0.5 ** (max(0.0, tr.age(t) - 0.5) / self.p.half_life_s))
                for k, tr in sorted(self.tracker.tracks.items()) if tr.centre is not None]


def _inside(contour, xy):
    return contour is not None and cv2.pointPolygonTest((contour * 1000).astype(np.float32).reshape(-1, 1, 2),
                                                        tuple(float(v) * 1000 for v in xy), False) >= 0


# -- picture ---------------------------------------------------------------------------------
def draw(bgr, det, result, socks=None):
    """Annotated copy: region (white), fabric outlines, best grasp (green bar = jaws), second (yellow), cubes.
    socks: [(name, Sock, grasps, score)] to draw instead of the result's own (the tracked ones)."""
    img, cam, p = bgr.copy(), Camera.from_calibration(det.calibration, bgr.shape[1]), det.p
    z = det.table_z + p.sock_mid_z

    def line(P, colour, width=2, closed=False):
        P = np.asarray(P, float)
        px, _ = cam.project(np.column_stack([P, np.full(len(P), z)]) if P.shape[1] == 2 else P)
        cv2.polylines(img, [np.round(px).astype(np.int32)], closed, colour, width, cv2.LINE_AA)

    def text(at, s, colour):
        at = (int(np.clip(at[0], 2, img.shape[1] - 380)), int(np.clip(at[1], 16, img.shape[0] - 6)))
        cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)

    if result.blocked is not None:
        arm = cv2.resize(result.blocked, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img[arm] = (img[arm] * 0.6 + np.array([0, 0, 70])).astype(np.uint8)
    for r, colour in ((p.roi_r_max, (255, 255, 255)), (p.roi_r_min, (255, 255, 255)),
                      (p.grasp_r_min, (200, 160, 60)), (p.grasp_r_max, (200, 160, 60))):
        a = np.arccos(np.clip(p.roi_x_min / r, -1, 1))
        a = np.linspace(-a, a, 90)
        line(np.column_stack([r * np.cos(a), r * np.sin(a)]), colour, 1)
    for blob in result.refused:
        for c in cv2.findContours(blob.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            line(det.grid.to_xy(c.reshape(-1, 2)), (0, 0, 255), 2, True)
        ys, xs = np.nonzero(blob.mask)
        at, _ = cam.project([[*det.grid.to_xy([xs.mean(), ys.mean()]), z]])
        text(at[0], f"not a sock: {blob.person}", (80, 80, 255))
    if socks is None:
        socks = [(f"sock {i + 1}", s, s.grasps, s.score) for i, s in enumerate(result.socks)]
    for i, (name, s, grasps, score) in enumerate(socks):
        colour = [(255, 80, 255), (255, 200, 0), (80, 160, 255), (120, 255, 120)][i % 4]
        line(s.contour, colour, 2, True)
        for q, c in list(zip(grasps, ((0, 255, 0), (0, 230, 255))))[::-1]:
            u = np.array([np.cos(q.yaw), np.sin(q.yaw)])
            n = np.array([-u[1], u[0]]) * p.jaw_breadth / 2
            half = (min(q.width, p.jaw_open) / 2 + 0.004) * u
            line([q.xy - half, q.xy + half], c, 2)
            for e in (q.xy - half, q.xy + half):
                line([e - n, e + n], c, 3)
        q = grasps[0]
        at, _ = cam.project([[*q.xy, z]])
        text(at[0] + [12, -12], f"{name} {score:.2f}{' two?' if s.maybe_two else ''} x {q.xy[0] * 100:.1f} "
             f"y {q.xy[1] * 100:.1f} {np.degrees(q.yaw):+.0f}deg w {q.width * 1000:.0f}{' pinch' if q.pinch else ''}", colour)
    for e in result.cubes:
        C = cube_corners(e.centre, e.yaw, cd.geometry_of(det.geometry, e.cube).edge)
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    line(C[[i, j]], (0, 255, 255), 1)
        at, _ = cam.project([e.centre + [0, 0, 0.03]])
        text(at[0] + [-60, -14], f"cube {e.cube} x {e.centre[0] * 100:.1f} y {e.centre[1] * 100:.1f} "
             f"{e.confidence:.2f}", (0, 255, 255))
    return img
