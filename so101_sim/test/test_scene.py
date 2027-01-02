"""Offline checks of the MuJoCo scene (no ROS graph; needs the sourced workspace for xacro and the
ament index, and the MuJoCo venv):

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl ~/.venvs/mujoco/bin/python -m pytest so101_sim/test -q
"""

import math
import os
import sys

import pytest

mujoco = pytest.importorskip("mujoco")
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "so101_manipulation"))
from so101_sim import camera, scene  # noqa: E402

ament = pytest.importorskip("ament_index_python.packages")
PERCEPTION = ament.get_package_share_directory("so101_perception")
CFG = os.path.join(PERCEPTION, "config")
sys.path.insert(0, os.path.join(PERCEPTION, "..", "..", "lib", "so101_perception"))
LOOK_DEG = [0.0, -74.3, 41.4, 90.0, -85.0]


@pytest.fixture(scope="module")
def urdf():
    return scene.resolve_packages(scene.urdf_from_xacro())


@pytest.fixture(scope="module")
def hand_eye():
    with open(os.path.join(CFG, "wrist_camera_hand_eye.yaml")) as f:
        return yaml.safe_load(f)


def test_fk_matches_planner(urdf, hand_eye):
    """The MuJoCo arm puts the tool point and the fingers where the planner's kinematics does."""
    from so101_manipulation.kinematics import ArmModel
    am = ArmModel()
    model, _ = scene.build(urdf, [], hand_eye)
    sim = scene.Sim(model)
    q = np.radians([10.0, -40.0, 30.0, 60.0, -20.0])
    at = {}
    for grip in (0.0, math.radians(100)):
        sim.set_joints(dict(zip(scene.ARM, q)) | {"gripper": grip})
        T, right, left = am.tips(q, grip)
        assert np.linalg.norm(sim.d.body("gripper_frame_link").xpos - (right + left) / 2) < 1e-4
        at[grip] = [sim.d.body(f"pg_finger_{s}_link").xpos.copy() for s in ("right", "left")], right, left
    (b0, r0, l0), (b1, r1, l1) = at.values()
    assert np.linalg.norm((b1[0] - b0[0]) - (r1 - r0)) < 1e-4 and np.linalg.norm((b1[1] - b0[1]) - (l1 - l0)) < 1e-4


def test_cube_rests_on_table(urdf, hand_eye):
    model, _ = scene.build(urdf, [scene.Cube(0, 0.22, -0.05, 0.3)], hand_eye)
    sim = scene.Sim(model)
    sim.set_joints(dict(zip(scene.ARM, np.radians(LOOK_DEG))) | {"gripper": 0.0})
    sim.step(1.0)
    p, yaw, tilt = sim.cube_pose("cube_0")
    assert abs(p[2] - 0.015) < 5e-4 and abs(p[0] - 0.22) < 1e-3 and tilt < 0.01


@pytest.mark.skipif(not scene.collision_parts("pg_finger_scoop_left"), reason="run scripts/make_collision.py first")
def test_planned_grasp_lifts_the_cube(urdf, hand_eye):
    from so101_manipulation.grasp import GraspPlanner
    from so101_manipulation.kinematics import ArmModel
    plan = GraspPlanner(ArmModel()).plan_cube((0.22, -0.05), 0.0, math.radians(119))
    plan = plan[0] if isinstance(plan, tuple) else plan
    model, info = scene.build(urdf, [scene.Cube(0, 0.22, -0.05)], hand_eye)
    assert len(info["split_collision"]) == 3
    sim = scene.Sim(model)
    sim.set_joints(dict(zip(scene.ARM, plan.descent[-1].q)) | {"gripper": math.radians(119)})
    sim.step(0.3)
    for f in scene.FINGERS:
        assert not sim.contacts_with(f), "open jaws already touch the cube"
    sim.command({"gripper": math.radians(66.9)})            # the pick's floor for a 30 mm cube
    sim.step(1.5)
    for f in scene.FINGERS:
        assert "cube_0" in sim.contacts_with(f)
    stall = math.degrees(sim.d.joint("gripper").qpos[0])
    assert abs(stall - 70.0) < 1.0, f"fingers stall at {stall:.1f} deg on a 30 mm cube"       # gap -3 + 0.4712 x deg
    assert np.linalg.norm(sim.cube_pose("cube_0")[0][:2] - (0.22, -0.05)) < 0.004, "the cube was pushed aside"
    for p in list(reversed(plan.descent)) + [plan.hover]:
        sim.command(dict(zip(scene.ARM, p.q)))
        sim.step(0.2)
    sim.step(0.5)
    assert sim.cube_pose("cube_0")[0][2] > 0.04, "cube not lifted"


def test_held_cube_does_not_slide_in_a_fast_carry(urdf, hand_eye):
    """Targets that arrive every 70 ms (camera images in between) used to jump: the cube slid 12 mm in the fingers."""
    from so101_manipulation.grasp import GraspPlanner
    from so101_manipulation.kinematics import ArmModel
    plan, why = GraspPlanner(ArmModel()).plan_cube(np.array([0.22, -0.05]), 0.0, math.radians(119), grasp_h=0.006)
    assert plan is not None, why
    sim = scene.Sim(scene.build(urdf, [scene.Cube(0, 0.22, -0.05)], hand_eye)[0])
    sim.set_joints(dict(zip(scene.ARM, plan.descent[-1].q)) | {"gripper": math.radians(119)})
    sim.follow({"gripper": math.radians(66.9)}, 1.0)
    sim.step(0.3)

    def held():
        b = sim.d.body("gripper_frame_link")
        return b.xmat.reshape(3, 3).T @ (sim.cube_pose("cube_0")[0] - b.xpos)
    before = held()
    q = np.array(plan.hover.q)
    sim.follow(dict(zip(scene.ARM, q)), 0.3)
    for u in np.linspace(0, 1, 11)[1:]:                     # 43 deg of pan in 0.7 s
        sim.follow(dict(zip(scene.ARM, q + np.array([-0.75 * (3 * u * u - 2 * u ** 3), 0, 0, 0, 0]))), 0.07)
    sim.step(0.3)
    assert np.linalg.norm(held() - before) < 0.002


def test_detector_finds_rendered_cubes(urdf, hand_eye):
    """The real cube detector on the fisheye render: cubes within 2 mm / 1 deg of the truth."""
    import cv2
    cd = pytest.importorskip("cube_detection")
    cubes = [scene.Cube(0, 0.22, -0.05, math.radians(10)), scene.Cube(1, 0.26, 0.04, math.radians(-25))]
    model, _ = scene.build(urdf, cubes, hand_eye)
    sim = scene.Sim(model)
    sim.set_joints(dict(zip(scene.ARM, np.radians(LOOK_DEG))) | {"gripper": 0.0})
    sim.step(0.3)
    K, D, size = camera.load_fisheye(os.path.join(CFG, "wrist_camera_fisheye.yaml"))
    cam = camera.FisheyeCamera(model, K, D, size)
    try:
        assert cam.coverage > 0.99
        img = cam.render(sim.d)
    finally:
        cam.close()
    det = cd.MarkerDetector().detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    R_wc, t_wc = scene.optical_pose(model, sim.d)
    est = {e.cube: e for e in cd.cube_estimates(cd.marker_poses(det, K, D), R_wc, t_wc, table_z=0.0)}
    assert set(est) == {0, 1}
    for c in cubes:
        p, yaw, _ = sim.cube_pose(c.name)
        assert np.linalg.norm(est[c.k].centre[:2] - p[:2]) < 0.002
        assert abs((est[c.k].yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4) < math.radians(1.0)


@pytest.mark.parametrize("k", [50, 57, 64])
def test_tag_face_texture_holds_its_marker(k):
    """Wooden tag cube faces: the ArUco id is readable on all six faces of the texture grid."""
    import cv2
    img = scene.tag_face_texture(k)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    dictionary = cv2.aruco.getPredefinedDictionary(scene.TAG_DICT)
    if hasattr(cv2.aruco, "ArucoDetector"):
        _, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
    else:
        _, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    assert ids is not None and ids.ravel().tolist() == [k] * 6   # one sticker per face
