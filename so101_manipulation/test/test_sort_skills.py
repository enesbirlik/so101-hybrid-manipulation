"""Grasp and drop plans of the sorting task on the real arm model; MoveIt results are chosen without a move_group."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("moveit_msgs")

from so101_manipulation import sort_book as sb                                      # noqa: E402
from so101_manipulation import sort_skills as sk                                    # noqa: E402
from so101_manipulation.kinematics import ArmModel, within_limits                   # noqa: E402
from so101_manipulation.moveit_client import JointPath, path_length, shortest       # noqa: E402
from so101_manipulation.sort_node import PARAMS                                     # noqa: E402

MODEL = ArmModel()


def skills(**kw):
    p = SimpleNamespace(**{**{k: v[0] for k, v in PARAMS.items()}, "dry": False, **kw})
    motion = SimpleNamespace(roll_limit=math.pi / 2, check_cancel=lambda: None, q_arm=lambda: np.radians([0, -74.3, 41.4, 90.0, -85.0]), grip=lambda: 0.5)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sk, "RosGripper", lambda *_: None)
        return sk.Skills(None, p, MODEL, motion, None)


@pytest.fixture(scope="module")
def arm():
    return skills()


def obj(kind, x, y, yaw=0.0):
    size = [0.03, 0.03, 0.03] if kind == "cube" else [0.106, 0.178, 0.025]
    return sb.Seen(f"{kind}_1", kind, np.array([x / 100, y / 100, size[2] / 2]), math.radians(yaw), np.array(size), 0.9, 0.0)


def lowest(plan, arm, deg):
    return min(MODEL.lowest(q, math.radians(deg))[1] for q in plan.poses()) * 1000


@pytest.mark.parametrize("x, y, yaw", [(20, 12, 60), (26, -5, 100), (19.5, 0, 0), (12, 19, 30)])
def test_sock_descent_presses_at_most_as_asked(arm, x, y, yaw):
    plan, name = arm.plan_pick(obj("sock", x, y, yaw), "sock", [], {})
    assert name == "best"
    assert -arm.p.sock_press_mm - 1.5 <= lowest(plan, arm, plan.open_deg) < 0        # it does reach for the table
    assert all(within_limits(q) is None for q in plan.poses())


def test_cube_grasp_stays_above_the_table_and_retry_differs(arm):
    a, first = arm.plan_pick(obj("cube", 22, 2, 45), "cube", [], {})
    b, second = arm.plan_pick(obj("cube", 22, 2, 45), "cube", [first], {})
    assert lowest(a, arm, a.open_deg) >= 3.0 - 1e-6 and second != first


def test_second_best_grasp_is_the_first_retry(arm):
    o = obj("sock", 19.1, -8.0, 75)
    o.second = (np.array([0.174, -0.064]), math.radians(30))
    plan, name = arm.plan_pick(o, "sock", ["best"], {})
    assert name == "second" and np.linalg.norm(plan.centre_xy - o.second[0]) < 0.005


def test_real_layout_leaves_room_for_the_jaws(arm):
    """2026-12-24: cube_52 between two socks whose extents overlap it."""
    o = {"cube_52": obj("cube", 18.5, 0.6, 3), "cube_53": obj("cube", 27.0, 1.1), "sock_1": obj("sock", 19.1, -8.0, 75),
         "sock_2": obj("sock", 17.2, 9.8, -60)}
    for k, v in o.items():
        others = {n: (w.xyz, w.size, w.yaw, w.kind) for n, w in o.items() if n != k}
        _, name = arm.plan_pick(v, v.kind, [], others)
        assert name == "best", k


def test_dry_keeps_the_hand_high():
    arm = skills(dry=True)
    for kind in ("cube", "sock"):
        plan, _ = arm.plan_pick(obj(kind, 21, 3, 20), kind, [], {})
        assert lowest(plan, arm, plan.open_deg) >= 1000 * arm.p.dry_height - 2
    held = {"kind": "sock", "command_deg": 55.0, "open_deg": 55.0, "size": np.array([0.09, 0.06, 0.035]), "grasp_h": 0.005}
    plan, _, _ = arm.plan_place(held, [(np.array([0.09, 0.215]), True)], {}, lambda xy: 0.0)
    assert lowest(plan, arm, 55.0) >= 1000 * arm.p.dry_height - 2


def test_out_of_reach_is_said_so(arm):
    with pytest.raises(sk.SortFail) as e:
        arm.plan_pick(obj("cube", 55, 0), "cube", [], {})
    assert e.value.outcome == "unreachable"


@pytest.mark.parametrize("kind, xy", [("cube", (17, -14)), ("sock", (9, 21.5))])
def test_zone_centres_can_be_reached(arm, kind, xy):
    held = {"kind": kind, "command_deg": 8.0, "open_deg": 30.0, "size": np.array([0.03, 0.03, 0.03]), "grasp_h": 0.011}
    plan, _, free = arm.plan_place(held, [(np.array(xy) / 100, True)], {}, lambda xy: 0.0)
    assert free and plan.grasp.tilt_deg < 5


def test_rise_goes_straight_up(arm):
    plan, _ = arm.plan_pick(obj("sock", 20, 5), "sock", [], {})
    q0 = plan.grasp.q
    arm.motion.q_arm = lambda: q0
    up = arm.rise_poses(0.04)
    assert len(up) == 8
    d = MODEL.tip(up[-1]) - MODEL.tip(q0)
    assert d[2] == pytest.approx(0.04, abs=0.003) and np.linalg.norm(d[:2]) < 0.003


def test_shortest_plan_within_the_wrist_limit():
    def path(*pts):
        return JointPath([list(p) for p in pts], [], [], "", path_length(pts))
    a, b = np.zeros(5), np.array([0.5, 0, 0, 0, 0])
    straight, detour = path(a, b), path(a, [0, 1, 0, 0, 0], b)
    twisted = path(a, [0.2, 0, 0, 0, 1.7], b)                 # wrist_roll past the camera cable's 90 deg
    assert shortest([detour, straight, twisted], math.pi / 2) is straight
    assert shortest([twisted], math.pi / 2) is None


@pytest.mark.parametrize("command, measured, current, held", [
    (-9.0, -8.26, 13.0, False),          # empty jaws at the floor draw as much as a held cube's threshold
    (-9.0, -8.17, 14.0, False),
    (-9.0, -7.91, 18.0, True),           # two layers of a sock
    (-9.0, -6.7, 50.0, True),
    (10.1, 12.4, 60.0, True),            # wooden cube
    (10.1, 10.7, 6.0, False),
])
def test_standing_grip_on_the_measured_angles(arm, command, measured, current, held):
    """Angles and currents of the real gripper, 2026-12-24 (2026-11-22 for empty jaws above the floor)."""
    row = SimpleNamespace(fb={"gripper": math.radians(measured)}, ref={"gripper": math.radians(command)})
    arm.motion.samples_since = lambda *_: [row] * 15
    arm.motion.gripper_current_ma = lambda *_: current
    h = {"command_deg": command, "measured_deg": 12.4 if command > 0 else -7.91}
    assert arm.still_held(h)[0] is held and arm.lost(h) is not held
