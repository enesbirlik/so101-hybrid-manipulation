"""Fuzzy gain scheduler: membership functions, rule coverage, bounds, smoothing (no ROS)."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from so101_manipulation.fuzzy_gains import JointScheduler, RuleBase, Smoother, memberships, parse_mf, trapezoid

CFG = Path(__file__).resolve().parents[1] / "config" / "fuzzy_gains.yaml"


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(CFG))


def scheduler(cfg, joint):
    c = cfg["joints"][joint]
    rb = RuleBase.from_dict(dict(inputs=cfg["inputs"], rules=c["rules"]))
    bounds = {k: tuple(map(float, v)) for k, v in c["bounds"].items()}
    return rb, JointScheduler(joint, rb, bounds, c["deadband"], c["rate"])


GRID = dict(error=np.linspace(0, 4, 41), speed=np.linspace(0, 30, 31), reach=np.linspace(-5, 25, 31))


def test_trapezoid():
    assert trapezoid(0.5, [0, 1, 2, 3]) == 0.5
    assert trapezoid(1.5, [0, 1, 2, 3]) == 1.0
    assert trapezoid(2.75, [0, 1, 2, 3]) == 0.25
    assert trapezoid(-9, [-math.inf, -math.inf, 0, 1]) == 1.0
    assert trapezoid(99, [0, 1, math.inf, math.inf]) == 1.0
    assert trapezoid(4, [0, 1, 2, 3]) == 0.0


def test_memberships_add_up_to_one(cfg):
    for name, sets in cfg["inputs"].items():
        sets = parse_mf(sets)
        assert len(sets) == 3
        for x in GRID[name]:
            assert sum(memberships(x, sets).values()) == pytest.approx(1.0), (name, x)


@pytest.mark.parametrize("joint", ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"])
def test_every_input_fires_a_rule_and_stays_in_bounds(cfg, joint):
    rb, _ = scheduler(cfg, joint)
    assert 3 <= len(rb.rules) <= 15
    bounds = cfg["joints"][joint]["bounds"]
    for e, v, r in itertools.product(GRID["error"], GRID["speed"], GRID["reach"]):
        out, _, w = rb.evaluate(dict(error=e, speed=v, reach=r))
        assert sum(w) > 0, (joint, e, v, r)
        for o, (lo, hi) in bounds.items():
            assert lo - 1e-9 <= out[o] <= hi + 1e-9


def test_user_limits(cfg):
    """P within 16..32, I 0 until the upper bound is agreed."""
    for j, c in cfg["joints"].items():
        assert 16 <= c["bounds"]["P"][0] <= c["bounds"]["P"][1] <= 32, j
        assert c["bounds"]["I"] == [0, 0], j


def test_shoulder_rules_at_the_baseline_poses(cfg):
    rb, _ = scheduler(cfg, "shoulder_lift")
    p = lambda e, v, r: rb.evaluate(dict(error=e, speed=v, reach=r))[0]["P"]
    assert p(0.1, 0.0, 1.2) == pytest.approx(20)     # LOOK, still: lower than today's 24 (day-8 hunting)
    assert p(0.3, 0.0, 3.0) == pytest.approx(20)     # folded, still
    assert p(0.1, 0.0, 17.0) == pytest.approx(26)    # stretched, on target
    assert p(1.5, 0.0, 17.0) == pytest.approx(32)    # stretched and sagging
    assert p(0.2, 17.0, 12.3) == pytest.approx(32)   # fast move, mid reach
    assert 26 <= p(0.75, 2.9, 12.3) <= 32            # 0.05 rad/s sweep at mid reach, baseline lag 0.75 deg
    assert p(0.75, 2.9, 12.3) < p(1.5, 2.9, 12.3)    # more lag -> more P


def test_output_is_smooth_in_the_inputs(cfg):
    """No jumps: P changes by less than 2 per 0.05 deg of error along a sweep of the error."""
    rb, _ = scheduler(cfg, "shoulder_lift")
    es = np.linspace(0, 3, 301)
    ps = [rb.evaluate(dict(error=e, speed=0.0, reach=17.0))[0]["P"] for e in es]
    assert np.max(np.abs(np.diff(ps))) < 2 * (es[1] - es[0]) / 0.05


def test_smoother_deadband_and_rate():
    s = Smoother(deadband=2.0, rate=8.0)
    assert s.step(24.0, 0.05) == 24.0
    assert s.step(25.0, 0.05) == 24.0            # inside the deadband: hold
    assert s.step(32.0, 0.05) == pytest.approx(24.4)   # 8/s
    for _ in range(40):
        v = s.step(32.0, 0.05)
    assert v == pytest.approx(32.0)
    assert s.step(None, 0.05) is None            # no rule / stale: parameter gain
    assert s.step(20.0, 0.05) == 20.0            # starts where the rules are


def test_scheduler_filters_the_error_ripple(cfg):
    """A 4.5 Hz +-0.6 deg ripple around 0.2 deg must not make P follow the ripple."""
    _, sch = scheduler(cfg, "shoulder_lift")
    ps = []
    for k in range(200):
        t = k * 0.05
        e = 0.2 + 0.6 * math.sin(2 * math.pi * 4.5 * t)
        ps.append(sch.step(e, 0.0, 17.0, 0.05)["out"]["P"])
    late = np.array(ps[100:])
    assert np.ptp(late) <= 2.0 + 1e-9


def test_bad_rule_rejected(cfg):
    with pytest.raises(ValueError):
        RuleBase.from_dict(dict(inputs=cfg["inputs"], rules=[{"if": {"speed": "crawl"}, "then": {"P": 20}}]))
