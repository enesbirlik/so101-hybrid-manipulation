"""Synthetic top camera frames: a white table with soft shadows, knitted socks, tag cubes and an orange arm.

Socks and shadows are painted on a top-down picture of the table (0.5 mm per cell) that the real calibration
projects into the image; cubes are drawn face by face. Plain by intention: it checks the geometry and the
rules (shadow is not fabric, arm is not a sock), not how a real sock looks."""

import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import cube_detection as cd  # noqa: E402
import table_objects as to  # noqa: E402

CONFIG = os.path.join(HERE, "..", "config")
SOCK_Z = to.Params().sock_mid_z
W, H = 1280, 720


def calibration():
    with open(os.path.join(CONFIG, "top_camera.yaml")) as f:
        return yaml.safe_load(f)


def geometry():
    return cd.load_cube_geometry(os.path.join(CONFIG, "cubes_wood_tags.yaml"))


def capsule(grid, a, b, r):
    """Mask of a rounded bar from a to b (base_link m) of radius r."""
    m = np.zeros(grid.shape, np.uint8)
    pa, pb = (tuple(int(round(v)) for v in grid.to_cell(np.array(q))) for q in (a, b))
    cv2.line(m, pa, pb, 255, max(1, int(round(2 * r / grid.step))), cv2.LINE_AA)
    return m


class Scene:
    def __init__(self, seed=0, light=175.0):
        self.rng = np.random.default_rng(seed)
        self.cam = to.Camera.from_calibration(calibration(), W)
        self.grid = to.Grid(-0.35, 0.75, -0.65, 0.65, mm=0.5)
        g = self.grid
        # white, a little bluish, brighter to one side
        shade = light * (1 + 0.10 * g.Y / 0.5 - 0.08 * g.X / 0.5)
        self.table = np.dstack([shade * 1.03, shade * 0.98, shade * 0.86]).astype(np.float32)
        self.cubes, self.arm = [], None
        self.lamp = np.ones(g.shape, np.float32)
        self.light = light
        self.cloth, self.high = [], []

    def room(self):
        """A dark patterned carpet beyond the two edges of the table that the camera sees."""
        g, p = self.grid, to.Params()
        off = (g.X < p.table_x_min) | (g.Y > p.table_y_max)
        n = cv2.GaussianBlur(self.rng.normal(0, 1, g.shape).astype(np.float32), (0, 0), 5)
        n = 70 + 45 * n / n.std()
        self.table[off] = np.dstack([0.8 * n, 0.95 * n, 1.1 * n])[off]
        return self

    def person(self, start, hand, sleeve=14.0, bare=0.10, z=0.05, skin=(105.0, 125.0, 185.0)):
        """A forearm from start (outside the picture) to the fingertips at `hand`, z above the table.
        sleeve: its grey, None: a bare arm; bare: length without a sleeve, m (0: sleeve only)."""
        g = self.grid
        a, tip = np.array(start, float), np.array(hand, float)
        u = (tip - a) / np.linalg.norm(tip - a)
        n = np.array([-u[1], u[0]])
        limb = np.zeros(g.shape, np.uint8)
        end = tip - (0.14 if bare > 0 else 0.033) * u
        for f in np.linspace(0, 1, 40):                                  # 11 cm wide, 6.5 cm at the wrist
            limb |= capsule(g, *(2 * [a + f * (end - a)]), 0.055 - 0.022 * f)
        if bare > 0:
            limb |= capsule(g, tip - 0.14 * u, tip - 0.09 * u, 0.038)
            for k in range(4):
                o = (k - 1.5) * 0.019 * n
                limb |= capsule(g, tip - 0.09 * u + o, tip - (0.012 if k in (1, 2) else 0.024) * u + o, 0.008)
        self.shadow(np.roll(limb, (int(0.02 / g.step), int(0.015 / g.step)), (0, 1)), 0.75, 6.0)
        along = (g.X - tip[0]) * u[0] + (g.Y - tip[1]) * u[1]
        noise = cv2.GaussianBlur(self.rng.normal(0, 1, g.shape).astype(np.float32), (0, 0), 1.6)
        noise = 1 + 0.08 * noise / noise.std()
        colour = np.ones(g.shape + (3,), np.float32) * np.float32(skin) * self.light / 175 * (1 + 0.25 * (noise[..., None] - 1))
        if sleeve is not None:
            covered = along < -bare
            colour[covered] = (sleeve * noise)[covered][:, None]
        self.high.append(((limb / 255.0)[..., None].astype(np.float32), colour, z))
        return self

    def shadow(self, mask, depth=0.75, blur_mm=3.0):
        s = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), blur_mm / 1000 / self.grid.step)
        self.lamp = np.minimum(self.lamp, 1 - (1 - depth) * s)       # one lamp: shadows do not add up
        return self

    def sock(self, mask, grey=70.0, stripes=None, shadow=True):
        """Knitted cloth of brightness `grey`; stripes: (x0, x1, period, grey) light bands across x."""
        if shadow:
            self.shadow(np.roll(mask, (int(0.012 / self.grid.step), int(0.008 / self.grid.step)), (0, 1)), 0.75, 2.0)
        noise = self.rng.normal(0, 1, self.grid.shape).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), 1.6)
        noise /= noise.std()
        folds = cv2.GaussianBlur(self.rng.normal(0, 1, self.grid.shape).astype(np.float32), (0, 0), 16)
        base = np.full(self.grid.shape, grey, np.float32)
        if stripes:
            x0, x1, period, light = stripes
            base[(self.grid.X > x0) & (self.grid.X < x1) & ((self.grid.X - x0) % period < period / 2)] = light
        cloth = base * (1 + 0.10 * noise + 0.15 * folds / folds.std())
        self.cloth.append(((mask / 255.0)[..., None].astype(np.float32), np.dstack([cloth * 1.05, cloth, cloth * 0.95])))
        return self

    def cube(self, k, x, y, yaw=0.0):
        self.cubes.append((k, np.array([x, y, 0.015]), yaw))
        return self

    def orange_arm(self, points_px, width=70):
        self.arm = (points_px, width)
        return self

    def render(self, noise=1.0):
        g, cam = self.grid, self.cam
        A = np.array([[0, g.step, g.x0 + g.step / 2], [g.step, 0, g.y0 + g.step / 2], [0, 0, 1.0]])
        top = self.table * self.lamp[..., None]
        for a, cloth in self.cloth:
            top = top * (1 - a) + cloth * a
        img = cv2.warpPerspective(top, cam.plane_homography(SOCK_Z) @ A, (W, H), flags=cv2.INTER_AREA,
                                  borderValue=(40, 60, 70))
        for k, c, yaw in sorted(self.cubes, key=lambda q: -np.linalg.norm(q[1] - cam.t)):
            self._draw_cube(img, k, c, yaw)
        for a, colour, z in self.high:
            H_ = cam.plane_homography(z) @ A
            alpha = cv2.warpPerspective(a, H_, (W, H), flags=cv2.INTER_AREA)[..., None]
            img = img * (1 - alpha) + cv2.warpPerspective(colour, H_, (W, H), flags=cv2.INTER_AREA) * alpha
        if self.arm is not None:
            pts, width = self.arm
            cv2.polylines(img, [np.int32(pts)], False, (45, 110, 225), width, cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in pts[1]), width // 4, (15, 15, 15), -1)      # a servo
        img = cv2.GaussianBlur(img, (0, 0), 0.7) + self.rng.normal(0, noise, img.shape)
        jpg = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        return cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    def _draw_cube(self, img, k, c, yaw):
        n, cam = 120, self.cam
        tag = cv2.aruco.drawMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100), k, 80) \
            if hasattr(cv2.aruco, "drawMarker") else \
            cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100), k, 80)
        face = np.full((n, n), 200, np.uint8)
        face[20:100, 20:100] = np.where(tag > 0, 200, 25)
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        for normal, right in (((0, 0, 1), (1, 0, 0)), ((1, 0, 0), (0, 1, 0)), ((-1, 0, 0), (0, -1, 0)),
                              ((0, 1, 0), (-1, 0, 0)), ((0, -1, 0), (1, 0, 0))):
            nrm, r = Rz @ np.array(normal, float), Rz @ np.array(right, float)
            centre = c + 0.015 * nrm
            if (cam.t - centre) @ nrm <= 0:
                continue
            up = np.cross(nrm, r)
            P = np.array([centre + 0.015 * (-r + up), centre + 0.015 * (r + up), centre + 0.015 * (r - up),
                          centre + 0.015 * (-r - up)])
            px, _ = cam.project(P)
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), px.astype(np.float32))
            warped = cv2.warpPerspective(face, M, (W, H), flags=cv2.INTER_AREA)
            mask = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(mask, np.round(px).astype(np.int32), 255)
            shade = 1.0 if normal[2] else 0.8
            img[mask > 0] = warped[mask > 0][:, None] * shade
