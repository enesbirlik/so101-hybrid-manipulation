"""Where the arm is in a fixed camera's image, from its URDF and joint angles (no ROS).

Every visual mesh is reduced to its convex hull once; per frame the hulls are placed with the forward
kinematics and their projections filled. Hulls are a little larger than the parts, which is what a mask
wants. Cables are not in the model, so the caller grows the mask by a margin.
"""

import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial import ConvexHull

HAND_LINKS = ("gripper_link", "moving_jaw_so101_v1_link")
TIP_LINK = "gripper_frame_link"


def _origin(el):
    """<origin xyz rpy> of an element -> 4x4."""
    o = el.find("origin") if el is not None else None
    T = np.eye(4)
    if o is not None:
        r, p, y = (float(v) for v in o.get("rpy", "0 0 0").split())
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]]
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def _stl_points(path):
    """Vertices of a binary STL (N x 3)."""
    with open(path, "rb") as f:
        raw = f.read()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    if len(raw) < 84 + 50 * n:
        raise ValueError(f"{path}: not a binary STL")
    rec = np.frombuffer(raw, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), n, 84)
    return rec["v"].reshape(-1, 3).astype(float)


def _resolve_package(uri):
    if not uri.startswith("package://"):
        return uri.removeprefix("file://")
    from ament_index_python.packages import get_package_share_directory
    pkg, rel = uri[len("package://"):].split("/", 1)
    return os.path.join(get_package_share_directory(pkg), rel)


class ArmModel:
    def __init__(self, urdf_xml, resolve=_resolve_package, base="base_link", skip=("table",)):
        root = ET.fromstring(urdf_xml)
        self.base, self.joints, self.hulls = base, [], {}
        for j in root.findall("joint"):
            if j.find("parent") is None:
                continue
            ax = j.find("axis")
            self.joints.append((j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                                _origin(j), np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None
                                else np.array([1.0, 0, 0])))
        for link in root.findall("link"):
            if link.get("name") in skip:
                continue
            for v in link.findall("visual"):
                mesh = v.find("geometry/mesh")
                if mesh is None:
                    continue
                P = _stl_points(resolve(mesh.get("filename"))) * [float(s) for s in mesh.get("scale", "1 1 1").split()]
                P = np.unique(np.round(P, 4), axis=0)
                P = P[ConvexHull(P).vertices]
                T = _origin(v)
                self.hulls.setdefault(link.get("name"), []).append(P @ T[:3, :3].T + T[:3, 3])
        if not self.hulls:
            raise ValueError("no mesh in the URDF")

    def link_poses(self, q):
        """{joint: rad} (a missing joint counts as 0) -> {link: 4x4 in the base frame}."""
        T, todo = {self.base: np.eye(4)}, list(self.joints)
        while todo:
            rest = []
            for jt in todo:
                name, kind, parent, child, T0, axis = jt
                if parent not in T:
                    rest.append(jt)
                    continue
                M = np.eye(4)
                if kind in ("revolute", "continuous"):
                    M[:3, :3] = cv2.Rodrigues(axis * float(q.get(name, 0.0)))[0]
                T[child] = T[parent] @ T0 @ M
            if len(rest) == len(todo):
                break
            todo = rest
        return T

    def mask(self, q, camera, shape, margin_px=0, links=None):
        """Filled silhouette (uint8 0/255) of the arm at joint angles q, `camera.project(points) -> px, depth`."""
        out = np.zeros(shape[:2], np.uint8)
        T = self.link_poses(q)
        for link, hulls in self.hulls.items():
            if link not in T or (links is not None and link not in links):
                continue
            for P in hulls:
                px, depth = camera.project(P @ T[link][:3, :3].T + T[link][:3, 3])
                if np.any(depth < 0.05):
                    continue
                cv2.fillConvexPoly(out, cv2.convexHull(np.round(px).astype(np.int32)), 255)
        if margin_px > 0:
            k = 2 * int(margin_px) + 1
            out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return out
