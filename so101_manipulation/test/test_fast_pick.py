"""Pure helpers of the one-shot fast pick (the chain itself needs the real arm)."""
import numpy as np

from so101_manipulation.fast_pick import finite_difference_velocities, grip_held


def test_velocities_pass_through_and_stop():
    pts = [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 4.0]]
    v = finite_difference_velocities(pts, [0.0, 1.0, 2.0, 3.0])
    assert len(v) == 3
    assert np.allclose(v[0], [1.0, 2.0])          # central difference, no stop at the inner point
    assert np.allclose(v[1], [1.0, 1.0])
    assert np.allclose(v[2], [0.0, 0.0])          # at rest at the end


def test_grip_held():
    assert grip_held(12.0, 8.5)                   # a 30 mm cube between the jaws
    assert not grip_held(9.6, 8.5)                # empty jaws stop ~1 deg above the command


def test_grip_state():
    from so101_manipulation.fast_pick import grip_state
    assert grip_state(9.6, 8.5) == "empty"
    assert grip_state(11.9, 8.5) == "held"
    assert grip_state(14.8, 8.5) == "skewed"      # caught across an edge: fell out in the carry
