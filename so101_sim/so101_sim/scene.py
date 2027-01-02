"""MuJoCo scene of the SO-101 on its table: the arm from the running URDF, ArUco cubes, the wrist camera.

The arm is built from the same URDF the ROS stack uses (so101.urdf.xacro with the fitted kinematics),
so a joint configuration puts the hand in MuJoCo exactly where the planner and the camera model expect
it. On top of the URDF:

- Collision: the jaw meshes are convex-decomposed (make_collision.py; one convex hull per jaw fills the
  gap between them and pushes a cube out). The robot does not collide with itself (contype 2,
  conaffinity 1): only cubes (contype 1, conaffinity 3) collide with the robot, the table and each other.
- Actuators: a stiff position actuator per joint that tracks a target. The servo dynamics (stick-slip,
  sag, delay) are NOT here: in the ROS bridge they come with /joint_states from the SO101SimServo
  plugin, offline from so101_hardware/scripts/servo_model.py. The gripper actuator is force-limited, so
  the jaws stall on a cube instead of crushing it.
- Cubes: free bodies with a DICT_4X4_50 marker on every face, cube k carries ids 6k..6k+5 on its printed
  colour (as the paper cubes, so101_perception/config/cubes.yaml).
- Wrist camera: a pinhole camera at the hand-eye pose (wrist_camera_hand_eye.yaml); camera.py turns its
  render into the fisheye image the real camera delivers.
"""

from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM + ["gripper"]
FINGERS = ("pg_finger_left_link", "pg_finger_right_link")
FINGER_JOINTS = ("pg_finger_left_joint", "pg_finger_right_joint")   # slide with the gripper joint (URDF mimic)
FINGER_M_PER_RAD = 0.0135
CACHE = Path(os.environ.get("SO101_SIM_CACHE", Path.home() / "so101_data" / "sim"))

# printed colour of paper cube k (cube_detector_node.CUBE_COLOURS)
CUBE_COLOURS = [(0.96, 0.55, 0.55), (0.45, 0.70, 0.95), (0.50, 0.85, 0.50),
                (0.98, 0.75, 0.40), (0.70, 0.55, 0.95), (0.95, 0.50, 0.80)]
FACES_PER_CUBE = 6
CAMERA_BODIES = ("wrist_camera_link", "wrist_camera_mount_link")
HIDDEN_FROM_CAMERA = 5   # geom group the wrist camera does not render
# fixed overhead camera (eye, look-at point in base_link, m): a stand-in for the planned top camera,
# in front of the arm, looking back and down at the workspace (base at the top of the image)
TOP_CAMERA = ((0.58, -0.04, 0.42), (0.20, -0.04, 0.0))
TARGET_RADIUS = 0.022          # m, the place target disc (a 30 mm cube covers most of it)
TARGET_HIDDEN_Z = -0.5
# the URDF's "3d_printed" yellow; the real arm is printed in orange: RGB ratios from the C270 view of it
# (2026-12-15, median of the orange pixels 0.42/0.22/0.12) at a brightness that renders alike
URDF_PRINTED_RGB = (1.0, 0.82, 0.12)
ARM_RGB = (0.92, 0.49, 0.25)
# Jaw/cube friction (numbers: the old jaws, until 2026-12-31). It sets where the squeezed cube settles and with it the stall angle: 1.0 -> 12.3 deg,
# 0.7 -> 13.3, 0.5 -> 13.8, against 11.6-12.9 measured on the arm (and gripper_offset_deg is fitted at 1.0).
# 0.5 also moved sim placements +7 mm (bench 9 mm median vs 2.9 at 1.0, arm 4.4-5.4). At 1.0 the opening
# jaw sometimes drags a released cube ~3 cm (3 of 32 demos); the recorder's error check drops those.
JAW_FRICTION = 1.0
# Contact that hardly gives: with MuJoCo's default the fingers kept following the command into the cube (67.4 deg at a
# 66.9 deg command); with this they stall at 69.8, where the design's gap model has a 30 mm cube (70).
STIFF_CONTACT = [0.99, 0.999, 0.0005, 0.5, 2.0]
COLLISION_GROUP = 3      # robot collision meshes: not rendered (the URDF visual meshes are)
MARKER_DICT = cv2.aruco.DICT_4X4_50
# wooden cubes (so101_perception config/cubes_wood_tags.yaml, tools/make_cube_stickers.py): one sticker id per
# cube on all six faces, the cube number IS the id (50..64); 20 mm marker in a 26 mm white sticker
TAG_DICT = cv2.aruco.DICT_4X4_100
TAG_STICKER = 0.026
WOOD_RGB = (0.80, 0.66, 0.48)
WOOD_MASS = 0.014            # kg, a 30 mm pine cube


@dataclass
class Cube:
    k: int                    # cube number: paper marker ids 6k .. 6k+5; tag: the sticker id (50..64)
    x: float                  # centre in base_link [m]
    y: float
    yaw: float = 0.0          # rad
    edge: float = 0.030       # m
    marker: float = 0.022     # side of the black square, m
    mass: float = 0.008       # kg (folded paper)
    z: float | None = None    # centre height; None = resting on the table
    style: str = "paper"      # "paper" (coloured, 6 ids) or "tag" (wood, one sticker id on every face)

    @property
    def name(self):
        return f"cube_{self.k}"


@dataclass
class Actuation:
    arm_kp: float = 300.0       # Nm/rad: tracking is the servo model's job, MuJoCo only follows
    arm_force: float = 20.0     # Nm
    grip_kp: float = 20.0
    grip_force: float = 0.6     # Nm: stalls on a cube instead of crushing it
    armature: float = 0.01      # kg m^2, keeps the light links stable at the 2 ms step
    damping: float = 0.1        # Nm s/rad


def resolve_packages(urdf: str, share_of=None) -> str:
    """package://pkg/... -> absolute paths (ament index, or $SO101_DESCRIPTION_DIR for so101_description)."""
    def share(pkg):
        if share_of is not None:
            return share_of(pkg)
        if pkg == "so101_description" and os.environ.get("SO101_DESCRIPTION_DIR"):
            return os.environ["SO101_DESCRIPTION_DIR"]
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory(pkg)
    return re.sub(r"package://([^/]+)", lambda m: share(m.group(1)), urdf)


def _with_compiler(urdf: str) -> str:
    """Keep fixed links as bodies (the camera sits on gripper_link, the tip frame is needed)."""
    tag = '<mujoco><compiler fusestatic="false" discardvisual="false" balanceinertia="true"/></mujoco>'
    return re.sub(r"(<robot[^>]*>)", r"\1" + tag, urdf, count=1)


def tag_face_texture(k: int, size: int = 256, edge: float = 0.030, marker: float = 0.020,
                     sticker: float = TAG_STICKER, wood=WOOD_RGB) -> np.ndarray:
    """Cube-texture grid of a wooden cube: sticker id k on all six faces, each turned by its own
    quarter turn as the stickers on the real cubes are."""
    dictionary = cv2.aruco.getPredefinedDictionary(TAG_DICT)
    grid = np.zeros((3 * size, 4 * size, 3), np.uint8)
    cells = [(0, 1), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1)]
    side, st = int(round(size * marker / edge)), int(round(size * sticker / edge))
    rng = np.random.default_rng(k)
    for r, c in cells:
        face = np.empty((size, size, 3), np.uint8)
        face[:] = np.clip(np.array(wood) * 255 + rng.normal(0, 6, (size, size, 1)), 0, 255)   # a little grain
        o = (size - st) // 2
        face[o:o + st, o:o + st] = 245
        m = np.rot90(cv2.aruco.generateImageMarker(dictionary, k, side, borderBits=1), int(rng.integers(4)))
        o = (size - side) // 2
        face[o:o + side, o:o + side] = m[:, :, None]
        grid[r * size:(r + 1) * size, c * size:(c + 1) * size] = face
    return grid


def face_texture(k: int, size: int = 256, edge: float = 0.030, marker: float = 0.022) -> np.ndarray:
    """One RGB image holding the 6 faces of cube k in MuJoCo's cube-texture grid (3 rows x 4 columns,
    layout ".U..LFRB.D..")."""
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
    bg = np.array(CUBE_COLOURS[k % len(CUBE_COLOURS)]) * 255
    grid = np.zeros((3 * size, 4 * size, 3), np.uint8)
    cells = [(0, 1), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1)]        # U L F R B D
    side = int(round(size * marker / edge))
    off = (size - side) // 2
    for j, (r, c) in enumerate(cells):
        face = np.empty((size, size, 3), np.uint8)
        face[:] = bg
        m = cv2.aruco.generateImageMarker(dictionary, FACES_PER_CUBE * k + j, side, borderBits=1)
        face[off:off + side, off:off + side] = m[:, :, None]
        grid[r * size:(r + 1) * size, c * size:(c + 1) * size] = face
    return grid


def collision_parts(stem: str, cache: Path = CACHE) -> list[str]:
    return sorted(glob.glob(str(cache / "collision" / f"{stem}_*.stl")))


def _split_jaws(spec: mujoco.MjSpec, cache: Path) -> list[str]:
    """Replace the collision geom of every mesh that has convex parts in the cache by those parts."""
    split = []
    for g in list(spec.geoms):
        if g.type != mujoco.mjtGeom.mjGEOM_MESH or not g.contype:
            continue
        mesh = spec.mesh(g.meshname)
        stem = Path(mesh.file).stem
        parts = collision_parts(stem, cache)
        if not parts:
            continue
        g.contype = g.conaffinity = 0
        g.group = COLLISION_GROUP
        for p in parts:
            ms = spec.add_mesh()
            ms.name = Path(p).stem
            ms.file = p
            ms.scale = mesh.scale
            g.parent.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=ms.name, pos=g.pos, quat=g.quat,
                              group=COLLISION_GROUP)
        split.append(stem)
    return split


def _quat_of(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def look_at_quat(eye, at, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion of a MuJoCo camera at `eye` looking at `at` (camera -z forward, +y up)."""
    f = np.asarray(at, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:          # looking straight down: image x along world -y
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return _quat_of(np.column_stack([x, y, -f]))


def build(urdf: str, cubes: list[Cube], hand_eye: dict, table_z: float = 0.0, act: Actuation = Actuation(),
          camera_fovy_deg: float = 90.0, cache: Path = CACHE, timestep: float = 0.002,
          top_camera=TOP_CAMERA, top_fovy_deg: float = 60.0):
    """-> (MjModel, info). `urdf`: robot description with absolute mesh paths (resolve_packages).
    `hand_eye`: wrist_camera_hand_eye.yaml (gripper_link -> OpenCV optical frame)."""
    spec = mujoco.MjSpec.from_string(_with_compiler(urdf))
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    split = _split_jaws(spec, cache)

    for g in spec.geoms:
        if g.contype:
            g.contype, g.conaffinity = 2, 1          # robot + table: hit cubes, not themselves
            g.friction = [JAW_FRICTION, 0.005, 0.0001]
            g.solimp = STIFF_CONTACT
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.group = COLLISION_GROUP            # the visual mesh draws it
        if g.parent.name in CAMERA_BODIES:
            g.group = HIDDEN_FROM_CAMERA             # the real lens does not see its own housing

    for n in JOINTS:
        j = spec.joint(n)
        j.armature = act.armature
        j.damping = [act.damping, 0, 0]
        a = spec.add_actuator()
        a.name, a.target, a.trntype = n, n, mujoco.mjtTrn.mjTRN_JOINT
        kp, f = (act.grip_kp, act.grip_force) if n == "gripper" else (act.arm_kp, act.arm_force)
        a.gainprm[0] = kp
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.biasprm[1], a.biasprm[2] = -kp, -2.0 * math.sqrt(kp * act.armature)   # critically damped
        a.forcelimited = True
        a.forcerange = [-f, f]

    # the racks on the pinion: MuJoCo reads the URDF's mimic (13.5 mm of finger per rad of the gripper joint) as a
    # soft constraint: on a cube the fingers stopped while the pinion turned on by ~1 mm. Teeth do not give.
    racks = [e for e in spec.equalities if e.name1 in FINGER_JOINTS]
    assert len(racks) == len(FINGER_JOINTS), "the URDF's finger mimic joints did not reach MuJoCo"
    for e in racks:
        e.solref = [0.004, 1.0]
        e.solimp = [0.99, 0.999, 0.0001, 0.5, 2.0]

    # light, and a floor below the table so no view ends in black
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.75],
                            rgba=[0.35, 0.35, 0.38, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0.2, 0.0, 1.2], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    spec.worldbody.add_light(pos=[-0.3, 0.4, 0.8], dir=[0.5, -0.5, -1], diffuse=[0.3, 0.3, 0.3])

    os.makedirs(cache / "textures", exist_ok=True)
    for c in cubes:
        png = cache / "textures" / (f"cube_{c.k}.png" if c.style == "paper" else f"tag_{c.k}.png")
        if not png.exists():
            tex = (face_texture(c.k, edge=c.edge, marker=c.marker) if c.style == "paper"
                   else tag_face_texture(c.k, edge=c.edge))
            cv2.imwrite(str(png), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
        tex = spec.add_texture(name=f"tex_{c.name}", type=mujoco.mjtTexture.mjTEXTURE_CUBE, file=str(png),
                               gridsize=[3, 4], gridlayout=".U..LFRB.D..")
        mat = spec.add_material(name=f"mat_{c.name}")
        texs = list(mat.textures)
        texs[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        mat.textures = texs
        z = table_z + c.edge / 2 if c.z is None else c.z
        b = spec.worldbody.add_body(name=c.name, pos=[c.x, c.y, z], quat=[math.cos(c.yaw / 2), 0, 0, math.sin(c.yaw / 2)])
        b.add_freejoint(name=c.name)
        g = b.add_geom(name=c.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[c.edge / 2] * 3,
                       mass=c.mass if c.style == "paper" else WOOD_MASS, material=mat.name)
        g.contype, g.conaffinity, g.condim = 1, 3, 4
        g.friction = [JAW_FRICTION, 0.005, 0.0001]
        g.solref = [0.004, 1.0]      # stiff (2 timesteps): the default lets the squeezing jaws sink ~2 mm in
        g.solimp = STIFF_CONTACT

    # place target: a flat green disc the cameras see and nothing touches (a paper disc on the real table);
    # a mocap body, moved by Sim.set_target, parked under the table while unused
    tb = spec.worldbody.add_body(name="target", mocap=True, pos=[0, 0, TARGET_HIDDEN_Z])
    tb.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TARGET_RADIUS, 0.0005, 0],
                rgba=[0.1, 0.75, 0.2, 1], contype=0, conaffinity=0)
    tb.add_geom(name="target_ring", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TARGET_RADIUS + 0.004, 0.0004, 0],
                pos=[0, 0, -0.0002], rgba=[0.05, 0.05, 0.05, 1], contype=0, conaffinity=0)

    # wrist camera: OpenCV optical frame (x right, y down, z forward) -> MuJoCo camera (x right, y up, looks -z)
    t, r = hand_eye["translation"], hand_eye["rotation"]
    R_opt = np.zeros(9)
    mujoco.mju_quat2Mat(R_opt, np.array([r["w"], r["x"], r["y"], r["z"]]))
    R_cam = R_opt.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    hand = spec.body(hand_eye.get("parent_frame", "gripper_link"))
    hand.add_camera(name="wrist", pos=[t["x"], t["y"], t["z"]], quat=_quat_of(R_cam), fovy=camera_fovy_deg)

    if top_camera is not None:
        eye, at = np.asarray(top_camera[0], float), np.asarray(top_camera[1], float)
        spec.worldbody.add_camera(name="top", pos=eye, quat=look_at_quat(eye, at), fovy=top_fovy_deg)

    model = spec.compile()
    info = {"split_collision": split, "cubes": [c.name for c in cubes], "table_z": table_z}
    return model, info


def printed_geoms(model: mujoco.MjModel) -> np.ndarray:
    """Ids of the geoms in the URDF's 3D-printed colour (the arm's plastic parts)."""
    return np.nonzero(np.all(np.abs(model.geom_rgba[:, :3] - URDF_PRINTED_RGB) < 0.02, axis=1))[0]


def paint_arm(model: mujoco.MjModel, rgb, ids=None):
    """Recolour the 3D-printed parts (ids from printed_geoms, taken before the first paint)."""
    ids = printed_geoms(model) if ids is None else ids
    model.geom_rgba[ids, :3] = rgb
    return ids


class Sim:
    """Model + data + helpers: set joint targets, step, read cube poses."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = {n: model.joint(n).qposadr[0] for n in JOINTS}
        self.act = {n: model.actuator(n).id for n in JOINTS}

    def set_joints(self, q: dict, targets_too: bool = True):
        """Teleport the arm (reset) and optionally aim the actuators there."""
        for n, v in q.items():
            if n in self.qadr:
                self.d.qpos[self.qadr[n]] = v
                if targets_too:
                    self.d.ctrl[self.act[n]] = v
        for n in FINGER_JOINTS:
            self.d.qpos[self.m.joint(n).qposadr[0]] = FINGER_M_PER_RAD * self.d.qpos[self.qadr["gripper"]]
        mujoco.mj_forward(self.m, self.d)

    def command(self, q: dict):
        for n, v in q.items():
            if n in self.act:
                self.d.ctrl[self.act[n]] = v

    def joints(self) -> dict:
        return {n: float(self.d.qpos[a]) for n, a in self.qadr.items()}

    def step(self, seconds: float):
        for _ in range(max(1, int(round(seconds / self.m.opt.timestep)))):
            mujoco.mj_step(self.m, self.d)

    def follow(self, q: dict, seconds: float):
        """Step while the targets move evenly from where they are to `q`. A target that jumps (the world node waits
        ~60 ms for each camera image) kicks the arm so hard that a held cube slides in the fingers."""
        n = max(1, int(round(seconds / self.m.opt.timestep)))
        ids = [self.act[k] for k in q if k in self.act]
        a, b = self.d.ctrl[ids].copy(), np.array([q[k] for k in q if k in self.act])
        for i in range(1, n + 1):
            self.d.ctrl[ids] = a + (b - a) * i / n
            mujoco.mj_step(self.m, self.d)

    def set_target(self, xy=None, table_z: float = 0.0):
        """Show the place target disc at xy (m, base_link), or hide it with None."""
        mid = self.m.body_mocapid[self.m.body("target").id]
        self.d.mocap_pos[mid] = [0, 0, TARGET_HIDDEN_Z] if xy is None else [xy[0], xy[1], table_z + 0.0006]
        mujoco.mj_forward(self.m, self.d)

    def cube_pose(self, name: str):
        """(xyz, yaw about z, tilt from upright [rad]) of a cube in base_link (= the MuJoCo world)."""
        b = self.d.body(name)
        R = b.xmat.reshape(3, 3)
        # an upright cube: one of its axes is vertical; yaw of the other, folded to [-45, 45) deg
        up = int(np.argmax(np.abs(R[2])))
        tilt = math.acos(min(1.0, abs(R[2, up])))
        side = R[:, (up + 1) % 3]
        yaw = (math.atan2(side[1], side[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4
        return b.xpos.copy(), yaw, tilt

    def contacts_with(self, body: str) -> list[str]:
        out = []
        bid = self.m.body(body).id
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if bid in (b1, b2):
                out.append(self.m.body(b2 if b1 == bid else b1).name)
        return out


def urdf_from_xacro(xacro_file: str | None = None, **args) -> str:
    """The robot description as the bringup builds it (needs a sourced ROS environment for xacro)."""
    import subprocess
    if xacro_file is None:
        from ament_index_python.packages import get_package_share_directory
        xacro_file = os.path.join(get_package_share_directory("so101_description"), "urdf", "so101.urdf.xacro")
    cmd = ["xacro", xacro_file] + [f"{k}:={v}" for k, v in args.items()]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def optical_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str = "wrist"):
    """(R_wc, t_wc) of the OpenCV optical frame of camera `name` in the world (= base_link)."""
    cam = data.camera(name)
    return cam.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), cam.xpos.copy()
