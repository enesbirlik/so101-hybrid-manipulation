"""Contact from the tracking lag (no ROS, no hardware)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_manipulation.touch import ContactRise, onset  # noqa: E402


def run(contact_t=None, seed=0, end=2.9, creep=0.0):
    """Lags like the real arm's (2026-12-22): noise around a constant, shoulder_lift creeping by `creep`
    deg/s from 0.7 to 1.6 s (it sticks and turns round), then both joints climb from contact_t on."""
    rng, w, x = np.random.default_rng(seed), ContactRise(), []
    for t in np.arange(0, end, 0.01):
        lift, elbow = np.array([-0.8, 0.15]) + rng.normal(0, 0.06, 2)
        lift += creep * np.clip(t - 0.7, 0, 0.9)
        if contact_t is not None and t > contact_t:
            lift += 1.9 * (t - contact_t)
            elbow += 0.6 * (t - contact_t)
        x.append(lift + elbow)
        if w.update(t, lift, elbow):
            return t, np.array(x)
    return None, np.array(x)


def test_no_false_contact_in_free_air():
    assert all(run(seed=k)[0] is None for k in range(20))
    assert all(run(seed=k, creep=0.8)[0] is None for k in range(20))     # friction, far out


def test_contact_found_soon_and_traced_back_to_its_onset():
    for creep in (0.0, 0.8):
        err = []
        for k in range(20):
            t, x = run(contact_t=2.1, seed=k, creep=creep)
            assert t is not None and t < 2.65
            err.append(onset(np.arange(len(x)) * 0.01, x) * 0.01 - 2.1)
        assert abs(np.median(err)) < 0.05 and np.max(np.abs(err)) < 0.2      # 0.2 s = 4 mm
