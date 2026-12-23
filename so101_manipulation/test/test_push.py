"""so101_push: geometry of the push, detours, and reachable poses (no ROS, no arm)."""
import math

import numpy as np
import pytest

from so101_manipulation import push as P


def test_line_starts_clear_of_the_cube_and_ends_with_it_on_the_goal():
    p = P.push_line((0.20, 0.0), 0.0, (0.20, 0.10), 0.008)
    assert np.allclose(p.d, [0, 1])
    assert np.allclose(p.start, [0.20, -(0.015 + 0.008 + P.APPROACH)])
    assert np.allclose(p.end + p.d * (0.008 + 0.015), [0.20, 0.10])


def test_a_turned_cube_gets_more_room():
    d = np.array([1.0, 0.0])
    assert P.half_extent(0.0, d) == pytest.approx(0.015)
    assert P.half_extent(math.pi / 4, d) == pytest.approx(0.015 * math.sqrt(2))
    assert P.half_extent(math.pi / 2, d) == pytest.approx(0.015)


def test_route_direct_when_free_and_around_a_cube_in_the_way():
    a, g = np.array([0.22, -0.10]), np.array([0.22, 0.10])
    assert len(P.route(a, 0.0, g, {})) == 1
    others = {"cube_1": np.array([0.22, 0.0])}
    r = P.route(a, 0.0, g, others)
    assert len(r) == 2 and np.allclose(r[-1], g)
    for s, e in ((a, r[0]), (r[0], r[1])):
        assert P.segment_distance(others["cube_1"], s, e) >= P.CORRIDOR


def test_no_route_onto_another_cube_or_through_the_base():
    with pytest.raises(P.PushError, match="cube_1"):
        P.route((0.2, -0.1), 0.0, np.array([0.2, 0.1]), {"cube_1": np.array([0.2, 0.11])})
    assert "base" in P.leg_problem((0.05, -0.2), 0.0, (0.05, 0.2), {})


@pytest.fixture(scope="module")
def planner():
    return P.PushPlanner()


@pytest.mark.parametrize("a, g", [((0.18, 0.0), (0.28, 0.0)), ((0.27, 0.0), (0.18, 0.0)), ((0.22, -0.1), (0.22, 0.1)),
                                  ((0.22, 0.1), (0.2, -0.1)), ((0.18, -0.12), (0.25, 0.05))])
def test_plans_every_direction_above_the_table_and_smooth(planner, a, g):
    p = planner.plan(np.array(a), 0.2, np.array(g))
    line = [p["down"]] + p["line"]
    assert min(planner.m.lowest(q, P.GRIP)[1] for q in line) > 0.005
    d = p["push"].d
    for q in line:                         # upright, the jaws side by side across the push
        assert planner.ik.tilt_deg(q) < 15
        assert abs(planner.ik.close_dir(q)[:2] @ d) < 0.15
    last = line[-1]
    centre = (planner.m.tip(last) + planner.m.gap_offset(last, P.GRIP))[:2]
    front = centre + d * planner.reach(last, P.GRIP, d, centre)
    assert np.linalg.norm(front + d * P.EDGE / 2 - np.array(g)) < 0.004       # the cube's near face, on the goal


def test_jaw_gap_is_narrower_than_the_cube(planner):
    fixed_inner, tip = 0.009, np.linalg.norm(planner.m.jaw_point({"gripper": P.GRIP}) - planner.m.T_hand_tip[:3, 3])
    assert tip - fixed_inner < P.EDGE * 0.7


def test_no_joint_races_when_the_arm_is_almost_straight(planner):
    p = planner.plan(np.array([0.27, 0.08]), -0.4, np.array([0.18, 0.05]))
    q = [p["down"]] + p["line"]
    step = np.linalg.norm(p["push"].end - p["push"].start) / len(p["line"])
    t = np.array([0.0] + P.push_times(q, 0.06, step))
    assert np.max(np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]) <= P.JOINT_SPEED + 1e-6
    assert t[-1] >= step * len(p["line"]) / 0.06 - 1e-6


def test_detour_only_through_points_the_arm_reaches(planner):
    others = {"cube_53": np.array([0.085, 0.113])}           # 2026-12-22: the detour (20, 8) had no hand pose
    a, yaw, g = np.array([0.163, 0.074]), 0.0, np.array([0.23, 0.06])
    r = P.route(a, yaw, g, others, planner.can)
    for to in r:
        planner.plan(a, yaw, to)
        a, yaw = to, math.atan2(*(to - a)[::-1])


def test_slip_is_sideways_only():
    s, d = np.array([0.25, -0.1]), np.array([0.0, 1.0])
    assert not P.slipped((0.25, 0.08), s, d) and not P.slipped((0.26, 0.0), s, d)
    assert P.slipped((0.23, 0.0), s, d) and P.slipped((0.27, 0.0), s, d)
