"""Frozen shoulder_lift on the way up (freeze_lift_tilt_deg): same line, lift still; the descent unchanged."""
import math

import numpy as np
import pytest

from so101_manipulation.grasp import GraspPlanner
from so101_manipulation.kinematics import ArmModel


@pytest.fixture(scope="module")
def model():
    return ArmModel()


@pytest.mark.parametrize("xy", [(0.18, 0.05), (0.22, 0.05), (0.26, -0.05)])
def test_frozen_lift_ascent(model, xy):
    grip = 0.3
    normal, _ = GraspPlanner(model).plan_cube(np.array(xy), 0.0, grip)
    frozen, _ = GraspPlanner(model, freeze_lift_tilt_deg=6.0).plan_cube(np.array(xy), 0.0, grip)
    assert normal is not None and frozen is not None
    # the descent (contact watch on the moving shoulder) is the normal one
    assert np.allclose(np.array(frozen.poses()), np.array(normal.poses()), atol=1e-6)
    assert len(frozen.ascent) == len(frozen.descent)
    up = np.array(frozen.retreat_poses())
    assert np.allclose(up[-1], normal.hover.q)                  # ends at the hover pose
    assert np.ptp(up[:-1, 1]) < 1e-5                            # shoulder still until the hover height
    assert np.ptp(np.array(normal.retreat_poses())[:, 1]) > math.radians(1.0)
    # same straight line: tips of the way up match the descent's, the hover height last
    tips_up = np.array([model.tip(q) for q in up[:-1]])
    tips_down = np.array([model.tip(q) for q in [r.q for r in frozen.descent[:-1][::-1]] + [frozen.hover.q]])
    assert np.max(np.linalg.norm(tips_up - tips_down, axis=1)) < 0.002
    assert max(r.tilt_deg for r in frozen.ascent + [frozen.ascent_hover]) <= 6.0 + 1e-6
    # from a stop part-way down (place on contact)
    i = len(frozen.descent) // 2
    part = np.array(frozen.retreat_poses(i))
    assert len(part) == i + 2 and np.ptp(part[:-1, 1]) < 1e-5


def test_off_by_default(model):
    plan, _ = GraspPlanner(model).plan_cube(np.array((0.22, 0.05)), 0.0, 0.3)
    assert not plan.ascent and plan.ascent_hover is None


@pytest.mark.parametrize("xy", [(0.20, -0.04), (0.22, 0.05)])
def test_backed_retreat_draws_the_fixed_jaw_off_the_cube(model, xy):
    planner = GraspPlanner(model, freeze_lift_tilt_deg=6.0)
    grip = math.radians(30.0)
    plan, _ = planner.plan_cube(np.array(xy), 0.0, grip)
    up = planner.backed_retreat(plan, grip, 0.004, 0.035)
    _, fixed, moving = model.tips(plan.grasp.q, grip)
    u = (fixed - moving)[:2] / np.linalg.norm((fixed - moving)[:2])
    gap0 = model.tips(plan.grasp.q, grip)
    centre0 = (gap0[1] + gap0[2]) / 2
    _, f1, m1 = model.tips(up[0], grip)
    centre1 = (f1 + m1) / 2
    # first pose: same height, 4 mm toward the fixed jaw
    assert abs(centre1[2] - centre0[2]) < 0.001
    assert abs(float((centre1 - centre0)[:2] @ u) - 0.004) < 0.001
    # ends at the hover, and the plain retreat when back-off is 0
    assert np.allclose(up[-1], plan.hover.q)
    assert all(np.allclose(a, b) for a, b in zip(planner.backed_retreat(plan, grip, 0.0, 0.035), plan.retreat_poses()))
