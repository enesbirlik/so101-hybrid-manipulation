"""The scene camera finds its own pose from the tags on the table: rendered images, known answer."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import table_tags as tt  # noqa: E402

Z = -0.0024
K = np.array([[1760.0, 0, 640], [0, 1760.0, 360], [0, 0, 1]])
# inside the view of a camera ~0.9 m away (the C270 sees about 60 x 35 cm there)
TRUE = {90: (0.15, -0.14, 0.1), 91: (0.34, -0.12, -0.7), 92: (0.37, 0.13, 1.4), 93: (0.17, 0.16, 3.0)}


def look_at(eye, at=(0.26, 0.0, 0.0)):
    z = np.subtract(at, eye) / np.linalg.norm(np.subtract(at, eye))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.vstack([x, np.cross(z, x), z])
    return R, -R @ np.asarray(eye, float)


def render(R, t, tags, seed=0):
    img = np.full((720, 1280), 205, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    draw = getattr(cv2.aruco, "drawMarker", None) or cv2.aruco.generateImageMarker
    n, q = 300, 50                                          # marker px, white margin px
    for i, e in tags.items():
        m = cv2.copyMakeBorder(draw(d, i, n), q, q, q, q, cv2.BORDER_CONSTANT, value=255)
        s = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32) + q - 0.5
        p = cv2.projectPoints(tt.tag_corners(e, Z), cv2.Rodrigues(R)[0], t, K, None)[0].reshape(4, 2).astype(np.float32)
        H = cv2.getPerspectiveTransform(s, p)
        w = cv2.warpPerspective(m, H, (1280, 720), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(m, 255), H, (1280, 720))
        img[mask > 127] = w[mask > 127]
    img = cv2.GaussianBlur(img, (3, 3), 0).astype(float) + np.random.default_rng(seed).normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def table_error_mm(s, R, t):
    """How far off a table point lands when its pixel is read with the found pose."""
    out = []
    for x, y in ((0.18, -0.12), (0.18, 0.12), (0.26, 0.0), (0.33, -0.1), (0.33, 0.1)):
        px = K @ (R @ [x, y, Z] + t)
        ray = s["R"].T @ np.linalg.inv(K) @ (px / px[2])
        P = s["eye"] + ray * (Z - s["eye"][2]) / ray[2]
        out.append(np.hypot(P[0] - x, P[1] - y) * 1000)
    return max(out)


def make_map():
    R, t = look_at((0.57, -0.61, 0.63))
    m = tt.build_map(tt.detect(render(R, t, TRUE)), K, R, t, Z)
    return m


def test_map_from_a_known_camera():
    m = make_map()
    assert set(m) == set(TRUE)
    for i, (x, y, yaw) in TRUE.items():
        assert np.hypot(m[i][0] - x, m[i][1] - y) < 0.001
        assert abs((m[i][2] - yaw + np.pi) % (2 * np.pi) - np.pi) < 0.02


@pytest.mark.parametrize("eye", [(0.57, -0.61, 0.63), (0.8, 0.5, 0.75), (0.95, 0.0, 0.6), (0.1, -0.75, 0.8)])
def test_camera_found_wherever_it_stands(eye):
    R, t = look_at(eye)
    s = tt.locate(tt.detect(render(R, t, TRUE, 1)), make_map(), K, Z)
    assert s is not None and len(s["tags"]) >= 3
    assert table_error_mm(s, R, t) < 2.0


def test_a_moved_tag_is_left_out():
    R, t = look_at((0.75, -0.4, 0.7))
    moved = {**TRUE, 91: (0.30, -0.06, -0.3)}
    s = tt.locate(tt.detect(render(R, t, moved, 2)), make_map(), K, Z)
    assert s is not None and 91 not in s["tags"]
    assert table_error_mm(s, R, t) < 3.0


def test_one_tag_is_not_enough():
    R, t = look_at((0.57, -0.61, 0.63))
    assert tt.locate(tt.detect(render(R, t, {90: TRUE[90]})), make_map(), K, Z) is None
