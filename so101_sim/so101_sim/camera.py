"""The wrist camera's image from a MuJoCo render: pinhole render -> the calibrated fisheye image.

The real camera is an equidistant fisheye (wrist_camera_fisheye.yaml), published upright at 640x360
(scale 0.5). MuJoCo renders a pinhole image; a remap built once from the calibration bends it into the
fisheye image, so the cube detector, its undistortion and its pose fit run unchanged on sim frames.
"""

from __future__ import annotations

import math

import cv2
import mujoco
import numpy as np
import yaml


def load_fisheye(path: str, scale: float = 0.5):
    """-> (K scaled to the published image, D, (width, height))."""
    with open(path) as f:
        c = yaml.safe_load(f)
    K = np.array(c["camera_matrix"]["data"], float).reshape(3, 3)
    D = np.array(c["distortion_coefficients"]["data"], float).reshape(4, 1)
    K[:2] *= scale
    return K, D, (round(c["image_width"] * scale), round(c["image_height"] * scale))


class FisheyeCamera:
    """Renders camera `name` of a model and distorts it like the calibrated wrist camera."""

    def __init__(self, model: mujoco.MjModel, K, D, size, name: str = "wrist", oversample: float = 2.0):
        self.K, self.D, (self.w, self.h) = K, D, size
        cam = model.camera(name)
        self.cam = name
        fovy = math.radians(model.cam_fovy[cam.id])
        # render size: enough pixels per ray in the image centre
        self.rh = int(round(self.h * oversample))
        self.rw = int(round(self.w * oversample))
        self.f = (self.rh / 2) / math.tan(fovy / 2)          # MuJoCo pinhole: square pixels, centred
        self.renderer = mujoco.Renderer(model, self.rh, self.rw)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0          # scene.COLLISION_GROUP: drawn by the visual meshes
        self.option.geomgroup[5] = 0          # scene.HIDDEN_FROM_CAMERA: the camera housing
        # output pixel -> normalised undistorted ray -> render pixel
        u, v = np.meshgrid(np.arange(self.w, dtype=np.float64), np.arange(self.h, dtype=np.float64))
        pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
        n = cv2.fisheye.undistortPoints(pts, K, D).reshape(-1, 2)
        self.map_x = (self.f * n[:, 0] + self.rw / 2 - 0.5).reshape(self.h, self.w).astype(np.float32)
        self.map_y = (self.f * n[:, 1] + self.rh / 2 - 0.5).reshape(self.h, self.w).astype(np.float32)
        inside = (self.map_x >= 0) & (self.map_x < self.rw) & (self.map_y >= 0) & (self.map_y < self.rh)
        self.coverage = float(inside.mean())     # < 1: widen camera_fovy_deg in scene.build

    def render(self, data: mujoco.MjData) -> np.ndarray:
        """BGR fisheye image, upright, as the real node publishes it."""
        self.renderer.update_scene(data, camera=self.cam, scene_option=self.option)
        rgb = self.renderer.render()
        img = cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def close(self):
        self.renderer.close()
