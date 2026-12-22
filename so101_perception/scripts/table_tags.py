"""Where the scene camera stands, from ArUco tags taped to the table (no ROS here).

The table and the robot do not move, the camera may. Four tags (DICT_4X4_100, ids 90..93, 50 mm) are
taped flat anywhere on the table. Their places are measured ONCE, by a camera whose pose is known
(top_camera_held_calib.py): build_map(). From then on one image with two or more of them gives the
camera's pose wherever it is put: locate().
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

IDS = (90, 91, 92, 93)
SIZE = 0.050                     # m, the black square
_SQ = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float) / 2


def detect(gray, ids=IDS):
    """{id: 4x2 corners} of the table tags in a grey image."""
    A = cv2.aruco
    p = A.DetectorParameters_create() if hasattr(A, "DetectorParameters_create") else A.DetectorParameters()
    p.cornerRefinementMethod, p.cornerRefinementWinSize = A.CORNER_REFINE_SUBPIX, 4
    d = A.getPredefinedDictionary(A.DICT_4X4_100)
    c, i = (A.ArucoDetector(d, p).detectMarkers(gray) if hasattr(A, "ArucoDetector")
            else A.detectMarkers(gray, d, parameters=p))[:2]
    return {} if i is None else {int(k): x.reshape(4, 2).astype(float) for k, x in zip(i.ravel(), c) if int(k) in ids}


def tag_corners(entry, z, size=SIZE):
    """x, y, yaw of a flat tag -> its 4 corners in base_link."""
    x, y, yaw = entry
    c, s = np.cos(yaw), np.sin(yaw)
    xy = _SQ * size @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.column_stack([xy, np.full(4, z)])


def build_map(tags, K, R_cb, t_cb, z, size=SIZE):
    """tags {id: corners} in an image of a camera with known pose (base_link -> camera) -> {id: (x, y, yaw)}."""
    out, Ki = {}, np.linalg.inv(K)
    eye = -R_cb.T @ np.ravel(t_cb)
    for i, c in tags.items():
        d = (R_cb.T @ (Ki @ np.column_stack([c, np.ones(4)]).T)).T
        P = eye + d * ((z - eye[2]) / d[:, 2])[:, None]
        e = P[1, :2] + P[2, :2] - P[0, :2] - P[3, :2]
        x0 = np.r_[P[:, :2].mean(0), np.arctan2(e[1], e[0])]
        rv = cv2.Rodrigues(R_cb)[0]
        r = least_squares(lambda v: (cv2.projectPoints(tag_corners(v, z, size), rv, np.ravel(t_cb), K, None)[0].reshape(4, 2) - c).ravel(), x0)
        out[i] = tuple(float(v) for v in r.x)
    return out


def locate(tags, tag_map, K, z, size=SIZE, min_tags=2):
    """Camera pose from the mapped tags in view: dict(R, t (base_link -> camera), eye, px, tags) or None.

    A flat target seen from one side has a mirrored second solution: the camera must be above the table,
    and of what is left the one that fits better is taken. Tags that were moved since the map was made do
    not fit the others: with 3 or more in view the worst one is left out while it is far off."""
    ids = [i for i in tags if i in tag_map]
    while len(ids) >= min_tags:
        P = np.vstack([tag_corners(tag_map[i], z, size) for i in ids])
        p = np.vstack([tags[i] for i in ids])
        n, rs, ts, _ = cv2.solvePnPGeneric(P - [0, 0, z], p.reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE)
        best = None
        for r, t in zip(rs, ts):
            t = t - cv2.Rodrigues(r)[0] @ np.array([[0], [0], [z]])
            r, t = cv2.solvePnPRefineLM(P, p.reshape(-1, 1, 2), K, None, r.copy(), t.copy())
            R = cv2.Rodrigues(r)[0]
            eye = -R.T @ t.ravel()
            e = np.linalg.norm(cv2.projectPoints(P, r, t, K, None)[0].reshape(-1, 2) - p, axis=1).reshape(-1, 4).mean(1)
            if eye[2] > z and (best is None or np.median(e) < np.median(best["each"])):
                best = dict(R=R, t=t.ravel(), eye=eye, px=float(e.mean()), each=e, tags=list(ids))
        if best is None:
            return None
        if best["each"].max() < 3.0 or len(ids) < 3:
            return best if best["px"] < 3.0 else None
        # leave out the tag whose removal helps most
        def without(k):
            s = locate({i: tags[i] for i in ids if i != k}, tag_map, K, z, size, min_tags)
            return (1e9, None) if s is None else (s["px"], s)
        return min((without(k) for k in ids), key=lambda s: s[0])[1]
    return None
