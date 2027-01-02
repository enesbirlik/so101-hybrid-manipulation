"""PolicyWatch on made-up runs with the timing of real ones (15 Hz, 30 mm cube held at ~70.0 deg)."""
import math

import pytest

from so101_policy.watch import PolicyWatch, WatchParams

HZ = 15.0


class Run:
    def __init__(self, params=None):
        self.w, self.t, self.p, self.events = PolicyWatch(params), 0.0, [0.20, 0.0, 0.12], []

    def go(self, seconds, to=None, grip=119.0, cmd=119.0, wobble=None, **kw):
        """Move the hand in a straight line to `to`; grip may be (from, to)."""
        n = max(1, int(round(seconds * HZ)))
        a = list(self.p)
        g0, g1 = grip if isinstance(grip, tuple) else (grip, grip)
        for k in range(1, n + 1):
            s = k / n
            self.p = [a[i] + s * ((to or a)[i] - a[i]) for i in range(3)]
            q = list(self.p)
            if wobble:
                q[2] += wobble * math.sin(2 * math.pi * 1.0 * self.t)
            ev = self.w.update(self.t, g0 + s * (g1 - g0), cmd, q, **kw)
            if ev:
                self.events.append(ev)
            self.t += 1 / HZ
        return self

    def grasp(self):
        self.go(1.2, (0.25, -0.05, 0.06)).go(0.9).go(0.5, (0.25, -0.05, 0.006))
        return self.go(0.4, grip=(119.0, 70.0), cmd=62.0).go(0.4, grip=70.0, cmd=62.0)

    @property
    def kinds(self):
        return [e.kind for e in self.events]


def test_a_good_demo_raises_nothing_but_released():
    r = Run().grasp().go(1.2, (0.22, -0.12, 0.07), grip=70.0, cmd=62.0).go(0.5, (0.22, -0.12, 0.015), grip=70.0, cmd=62.0)
    assert r.kinds == []
    r.go(0.3, grip=(70.0, 119.0), cmd=119.0).go(1.0, (0.22, -0.12, 0.08), grip=119.0, cmd=119.0)
    assert r.kinds == ["released"]
    assert not r.events[0].fault


def test_opening_command_passing_the_held_angle_is_not_a_drop():
    """The policy opens step by step: for a moment its command is within the margin of the measured angle
    (baseline runs 2026-12-24, trials 8 and 14 of act_v5_60k)."""
    r = Run().grasp().go(1.2, (0.22, -0.12, 0.015), grip=70.0, cmd=62.0)
    r.go(0.5, grip=70.1, cmd=69.5)
    assert r.kinds == []


def test_hover():
    r = Run().go(1.2, (0.25, -0.05, 0.06)).go(3.0)
    assert r.kinds == ["hover"] and not r.events[0].holding
    assert r.events[0].t == pytest.approx(1.2 + 2.0, abs=0.35)


def test_bobbing_is_no_progress():
    p = WatchParams()
    r = Run().go(1.2, (0.25, -0.05, 0.06)).go(p.approach_s, wobble=0.02)
    assert r.kinds == ["no_progress"]
    assert r.events[0].t == pytest.approx(p.approach_s, abs=0.2)


def test_bobbing_is_seen_earlier_with_a_cube_position():
    r = Run().go(1.2, (0.25, -0.05, 0.06), cube_xy=(0.25, -0.05)).go(6.0, wobble=0.02, cube_xy=(0.25, -0.05))
    assert r.kinds == ["no_progress"]
    assert r.events[0].t < 6.0
    assert "distance_m" in r.events[0].detail


def test_closing_on_nothing():
    r = Run().go(1.2, (0.25, -0.05, 0.06)).go(0.4, grip=(119.0, 62.7), cmd=62.0).go(0.5, grip=62.7, cmd=62.0)
    assert r.kinds == ["empty_grip"]


def test_skewed():
    r = Run().go(1.2, (0.25, -0.05, 0.006)).go(0.4, grip=(119.0, 76.0), cmd=62.0).go(0.5, grip=76.0, cmd=62.0)
    assert r.kinds == ["skewed"] and r.events[0].holding


def test_cube_slips_out():
    r = Run().grasp().go(0.6, (0.24, -0.08, 0.07), grip=70.0, cmd=62.0).go(0.6, grip=(70.0, 62.8), cmd=62.0).go(0.5, grip=62.8, cmd=62.0)
    assert r.kinds == ["dropped"]


def test_let_go_in_the_air():
    r = Run().grasp().go(0.6, (0.24, -0.08, 0.07), grip=70.0, cmd=62.0).go(0.4, grip=(70.0, 119.0), cmd=119.0)
    assert r.kinds == ["dropped"]


def test_carry_stall_keeps_the_cube():
    r = Run().grasp().go(0.6, (0.24, -0.08, 0.07), grip=70.0, cmd=62.0).go(3.0, grip=70.0, cmd=62.0)
    assert r.kinds == ["carry_stall"] and r.events[0].holding


def test_grip_answer_from_outside_replaces_the_angle():
    """With the command floored at 67.0 deg a held cube is only ~1 deg above it: the closing curve decides."""
    r = Run().go(1.2, (0.25, -0.05, 0.006), held=False).go(0.8, grip=70.0, cmd=67.0, held=True)
    assert r.kinds == [] and r.w.phase == "holding"
    r = Run().go(1.2, (0.25, -0.05, 0.006), held=False).go(0.8, grip=70.0, cmd=67.0, held=False)
    assert r.kinds == ["empty_grip"]


def test_missing_measurements_are_skipped_and_reset_starts_over():
    r = Run()
    assert r.w.update(0.0, math.nan, 119.0, (0.2, 0, 0.1)) is None
    r.go(1.2, (0.25, -0.05, 0.06)).go(3.0)
    assert r.w.event is not None
    r.w.reset()
    assert r.w.event is None and r.w.phase == "approach"
