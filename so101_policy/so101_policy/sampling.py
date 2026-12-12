"""Where the next demonstration puts the cube: a random free table point the fast chain can handle."""

import math

import numpy as np

# Place band measured on the real arm (2026-12-12 benchmark and earlier): straight-down placing works
# about 18-29 cm out; x < 19 cm near y = -5 is hidden behind the jaws at the LOOK pose.
X_RANGE_CM = (19.0, 29.0)
Y_RANGE_CM = (-17.0, 3.0)
MAX_REACH_CM = 29.5


def in_band(xy_cm):
    x, y = xy_cm
    return (X_RANGE_CM[0] <= x <= X_RANGE_CM[1] and Y_RANGE_CM[0] <= y <= Y_RANGE_CM[1]
            and math.hypot(x, y) <= MAX_REACH_CM)


def sample_target(rng, cube_cm, others_cm, min_move_cm=6.0, clear_cm=7.0, tries=500):
    """A target (cm) in the place band, at least `min_move_cm` from the cube's current position and
    `clear_cm` from every other cube. None when no such point was found."""
    cube = np.asarray(cube_cm, float)
    others = [np.asarray(o, float) for o in others_cm]
    for _ in range(tries):
        p = np.round(np.array([rng.uniform(*X_RANGE_CM), rng.uniform(*Y_RANGE_CM)]), 1)
        if not in_band(p):
            continue
        if np.linalg.norm(p - cube) < min_move_cm:
            continue
        if any(np.linalg.norm(p - o) < clear_cm for o in others):
            continue
        return (round(float(p[0]), 1), round(float(p[1]), 1))
    return None
