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
    assert grip_held(70.0, 62.0)                  # a 30 mm cube between the jaws
    assert not grip_held(63.1, 62.0)               # empty jaws stop ~1 deg above the command


def test_grip_state():
    from so101_manipulation.fast_pick import grip_state
    assert grip_state(63.1, 62.0) == "empty"
    assert grip_state(70.0, 62.0) == "held"
    assert grip_state(75.5, 62.0) == "skewed"      # caught across an edge: fell out in the carry


def test_bias_at():
    import numpy as np
    from so101_manipulation.fast_pick import bias_at
    pts = [{"xy": [0.2, 0.0], "err": [0, 0.01, 0.02, 0, 0]}, {"xy": [0.3, 0.0], "err": [0, 0.03, 0.0, 0, 0]}]
    assert np.allclose(bias_at([], (0.2, 0.0)), 0)
    assert np.allclose(bias_at(pts, (0.2, 0.001)), pts[0]["err"])          # on a point: that point
    mid = bias_at(pts, (0.25, 0.0))
    assert np.allclose(mid[1:3], [0.02, 0.01])                             # half way: the mean
