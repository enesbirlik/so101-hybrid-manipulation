import math

import numpy as np

from so101_policy.sampling import in_band, sample_target


def test_targets_are_in_band_and_clear():
    rng = np.random.default_rng(0)
    others = [(25.0, -10.0), (21.0, 0.0)]
    for _ in range(200):
        t = sample_target(rng, (22.0, -12.0), others)
        assert t is not None
        assert in_band(t)
        assert math.dist(t, (22.0, -12.0)) >= 6.0
        assert all(math.dist(t, o) >= 7.0 for o in others)


def test_no_target_when_table_is_full():
    rng = np.random.default_rng(1)
    grid = [(x, y) for x in range(15, 33, 3) for y in range(-20, 6, 3)]
    assert sample_target(rng, (22.0, -12.0), grid, tries=200) is None


def test_band_edges():
    assert in_band((25.0, -5.0))
    assert not in_band((17.0, -5.0))      # hidden behind the jaws at LOOK
    assert not in_band((29.0, -10.0))     # beyond reach (30.7 cm)
