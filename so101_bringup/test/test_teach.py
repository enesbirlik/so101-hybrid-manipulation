"""so101_teach: finding, cleaning and timing a hand-taught motion (no ROS, no hardware)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import so101_teach as T  # noqa: E402


def taught(still_end=2.5, move_s=3.0, amp=0.8, seed=0):
    """1 s still, a wave on the pan, still again; 100 Hz with 0.001 rad of noise."""
    t = np.arange(0, 1 + move_s + still_end, 0.01)
    s = np.clip((t - 1) / move_s, 0, 1)
    Q = np.zeros((len(t), 6))
    Q[:, 0] = amp * np.sin(np.pi * s) ** 2 + 0.3 * T.mj(s)
    Q[:, 5] = 0.2
    return t, Q + np.random.default_rng(seed).normal(0, 0.001, Q.shape)


def test_ends_only_after_the_arm_moved_and_stood_still():
    t, Q = taught()
    k = t < 0.9
    assert T.finished(t[k], Q[k]) == (None, False)                     # not moved yet
    k = t < 3.0
    assert T.finished(t[k], Q[k])[1] is False                          # moving
    k = t < 4.0 + 1.0
    assert T.finished(t[k], Q[k])[1] is False                          # still, but not long enough
    assert T.finished(t, Q)[1] is True


def test_clean_keeps_the_motion_and_drops_the_still_ends():
    t, Q = taught()
    P = T.clean(t, Q)
    assert 2.8 < len(P) * T.DT < 4.4
    assert abs(P[:, 0].max() - Q[:, 0].max()) < 0.02
    assert abs(P[-1, 0] - 0.3) < 0.01 and abs(P[0, 0]) < 0.01
    v = np.gradient(P, T.DT, axis=0)
    assert np.abs(v[0]).max() < 0.05 and np.abs(v[-1]).max() < 0.05    # at rest at both ends


def test_a_motion_taught_too_fast_is_slowed_down():
    t, Q = taught(move_s=0.6, amp=1.0)
    P = T.clean(t, Q)
    k = T.time_scale(P)
    assert k > 1.2
    v = np.abs(np.gradient(P, T.DT * k, axis=0)).max()
    a = np.abs(np.gradient(np.gradient(P, T.DT * k, axis=0), T.DT * k, axis=0)).max()
    assert v <= T.VMAX and a <= T.AMAX
    assert T.time_scale(T.clean(*taught(move_s=5.0, amp=0.3))) == 1.0
