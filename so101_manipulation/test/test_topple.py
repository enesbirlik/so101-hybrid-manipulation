"""Geometry of the stack sweep (the motion itself needs the real arm)."""
import numpy as np
import pytest

from so101_manipulation.topple import EDGE, JAW_HALF, push_direction, push_line


@pytest.mark.parametrize("xy", [(0.20, -0.18), (0.20, 0.18), (0.25, 0.0)])
def test_push_direction(xy):
    xy = np.array(xy)
    radial = xy / np.linalg.norm(xy)
    for mode in ("mid", "in", "out", "left", "right"):
        d = push_direction(xy, mode)
        assert abs(np.linalg.norm(d) - 1.0) < 1e-9
    assert push_direction(xy, "out") @ radial > 0.99
    assert push_direction(xy, "in") @ radial < -0.99
    assert abs(push_direction(xy, "mid") @ radial) < 1e-9          # sideways
    if xy[1] != 0:
        assert np.sign(push_direction(xy, "mid")[1]) == -np.sign(xy[1])   # toward y = 0


def test_push_line_starts_clear_and_goes_through():
    xy, d = np.array([0.2, -0.18]), np.array([0.0, 1.0])
    start, end, pts, h = push_line(xy, 0.075, d, through=0.075)
    assert np.allclose(start, xy - d * (EDGE / 2 + JAW_HALF + 0.015))   # jaws clear of the near face
    assert (end - xy) @ d > EDGE / 2 + JAW_HALF                          # and past the far face
    assert np.allclose(pts[0], start) and np.allclose(pts[-1], end) and h == 0.075
