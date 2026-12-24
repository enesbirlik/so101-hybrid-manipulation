"""Expert plans and the takeover chain on a fake arm that follows its trajectories and holds a cube."""
import math

import numpy as np
import pytest

pytest.importorskip("scipy")
from so101_manipulation.grasp import GraspPlanner  # noqa: E402
from so101_manipulation.kinematics import ArmModel  # noqa: E402

from so101_policy.expert import Expert, gap_point  # noqa: E402
from so101_policy.takeover import Takeover  # noqa: E402

LOOK = np.radians([0.0, -74.3, 41.4, 90.0, -85.0])
CUBE = (0.22, -0.05, 0.015, math.radians(10))
TARGET = (0.26, -0.12)
OPEN = math.radians(30.0)


@pytest.fixture(scope="module")
def ex():
    return Expert(GraspPlanner(ArmModel()))


def over_cube(ex, dx=0.0, dy=0.0, h=0.06, yaw=CUBE[3]):
    plan, why = ex.pl.plan_cube((CUBE[0] + dx, CUBE[1] + dy), yaw, OPEN, hover_h=h, hover_min_h=h, grasp_h=0.011)
    assert plan is not None, why
    return plan


def tips_clear_of_cube(ex, start, paths, grip=OPEN):
    """Every free path keeps the jaw tips off the cube (the descend path is the grasp itself)."""
    q = start
    for p in paths:
        for goal in p.points:
            if p.name != "descend":
                for s in np.linspace(0.15 if p.name == "rise" else 0, 1, 15):
                    x = q + s * (goal - q)
                    assert ex.cube_gap(x, grip, np.array(CUBE[:2])) > 0.0, p.name
                    assert ex.m.lowest(x, grip)[1] > 0.0
            q = goal


def test_from_the_look_pose(ex):
    pp, why = ex.pick(LOOK, 29.0, CUBE[:2], CUBE[3])
    assert pp is not None, why
    assert [p.name for p in pp.paths] == ["approach", "descend"] and pp.entry == 0


def test_hanging_right_over_the_cube_goes_straight_down(ex):
    plan = over_cube(ex)
    k = 2
    pp, _ = ex.pick(plan.descent[k].q, 29.0, CUBE[:2], CUBE[3])
    assert pp.entry > 0
    z = [gap_point(ex.m, q, OPEN)[2] for p in pp.paths for q in p.points]
    assert max(z) < plan.heights[k] and z == sorted(z, reverse=True)
    assert z[-1] == pytest.approx(0.011, abs=0.002)


def test_a_hand_low_beside_the_cube_rises_first(ex):
    q = over_cube(ex, dy=0.045).grasp.q              # a jaw tip stands next to the cube
    pp, why = ex.pick(q, 29.0, CUBE[:2], CUBE[3])
    assert pp is not None, why
    assert pp.paths[0].name == "rise"
    tips_clear_of_cube(ex, q, pp.paths)


def test_place_goes_up_before_it_moves_sideways(ex):
    q = over_cube(ex).grasp.q
    pp, why = ex.place(q, TARGET)
    assert pp is not None, why
    assert [p.name for p in pp.paths] == ["rise", "carry", "descend"]
    end = gap_point(ex.m, pp.paths[-1].end, math.radians(8.5))
    assert np.allclose(end[:2], TARGET, atol=0.003)


def test_lift_and_rise_at_the_edge_of_the_reach(ex):
    """30.5 cm out: a vertical rise does not exist there (smoke run 2026-12-24)."""
    plan, _ = ex.pl.plan_cube((0.313, -0.054), 0.15, OPEN, hover_h=0.06, hover_min_h=0.05, grasp_h=0.011)
    assert ex.place(plan.grasp.q, TARGET, plan)[0] is not None
    up = ex.rise(plan.grasp.q, math.radians(12.0))
    assert up and gap_point(ex.m, up[-1], math.radians(12.0))[2] > 0.05


class FakeArm:
    """Follows every trajectory exactly on a fake clock; the jaws stall at 12.4 deg when the cube is between them.
    Closing draws the cube ~1.5 cm toward the fixed jaw, as the real jaws do."""

    def __init__(self, ex, q, grip=29.0, cube=CUBE[:2], slips=0):
        self.ex, self.t, self.cube, self.slips = ex, 0.0, np.array(cube), slips
        self._q, self.traj = np.array(q, float), None
        self.g, self.cmd, self.held, self.missed = grip, grip, False, False
        self.torques, self.min_cmd_without_limit, self.stale = [], 99.0, False

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += dt
        self.g += float(np.clip(self.cmd - self.g, -200 * dt, 200 * dt))
        q = self.q()
        fixed, mid = self.ex.m.tips(q, math.radians(self.g))[1], gap_point(self.ex.m, q, math.radians(self.g))
        if not self.held and self.g < 13 and np.linalg.norm(mid[:2] - self.cube) < 0.022 and fixed[2] < 0.03:
            if self.slips and not self.missed:           # this closing misses; the next one starts at 20 deg
                self.slips, self.missed = self.slips - 1, True
            self.held = not self.missed
        self.missed = self.missed and self.g < 20
        if self.held:
            self.g = max(self.g, 12.4)
            if self.g > 15:
                self.held = False
            else:
                self.cube = mid[:2]

    def age(self):
        return 9.0 if self.stale else 0.0

    def q(self):
        if self.traj is None:
            return self._q.copy()
        pts, ts = self.traj
        return np.array([np.interp(self.t, ts, [p[j] for p in pts]) for j in range(5)])

    def grip_deg(self):
        return self.g

    def arm(self, points, times):
        q = self.q()
        self.traj = ([q] + [np.asarray(p, float) for p in points], [self.t] + [self.t + x for x in times])

    def gripper(self, deg, t):
        self.cmd = deg
        if not self.torques or self.torques[-1] > 500:
            self.min_cmd_without_limit = min(self.min_cmd_without_limit, deg)

    def torque(self, v):
        self.torques.append(v)

    def hold(self):
        self._q, self.traj, self.stopped = self.q(), None, True


def takeover(ex, arm):
    return Takeover(arm, ex, clock=arm.clock, sleep=arm.sleep)


def pose(arm):
    return lambda: (*arm.cube, 0.015, CUBE[3])


@pytest.mark.parametrize("start", ["look", "over", "beside"])
def test_whole_takeover(ex, start):
    q = {"look": LOOK, "over": over_cube(ex).descent[1].q, "beside": over_cube(ex, dy=0.045).grasp.q}[start]
    arm = FakeArm(ex, q)
    began = []
    r = takeover(ex, arm).run(pose(arm), TARGET, on_start=lambda: began.append(arm.t))
    assert r.ok, r
    assert r.attempts == 1 and len(began) == 1
    assert np.linalg.norm(arm.cube - TARGET) < 0.006
    assert arm.min_cmd_without_limit > 12.0            # never squeezed without the torque limit
    assert arm.torques[-1] == 1000.0


def test_takeover_with_the_cube_in_the_jaws_never_opens_them_before_the_target(ex):
    plan = over_cube(ex)
    arm = FakeArm(ex, plan.descent[2].q, grip=12.4)
    arm.held, arm.cmd = True, 8.5
    r = takeover(ex, arm).run(pose(arm), TARGET, holding=True)
    assert r.ok and r.attempts == 0
    assert np.linalg.norm(arm.cube - TARGET) < 0.006


def test_nothing_is_planned_while_the_arm_works(ex, monkeypatch):
    """Everything planned before the first motion: no standing still with the cube in the jaws."""
    arm = FakeArm(ex, LOOK)
    calls, began = [], []
    for name in ("pick", "place"):
        f = getattr(ex, name)
        monkeypatch.setattr(ex, name, lambda *a, f=f, name=name: calls.append((name, bool(began))) or f(*a))
    assert takeover(ex, arm).run(pose(arm), TARGET, on_start=lambda: began.append(1)).ok
    assert calls == [("pick", False), ("place", False)]


def test_a_miss_is_tried_again_and_then_given_up(ex):
    arm = FakeArm(ex, LOOK, slips=1)
    assert takeover(ex, arm).run(pose(arm), TARGET).attempts == 2
    arm = FakeArm(ex, LOOK, slips=5)
    r = takeover(ex, arm).run(pose(arm), TARGET)
    assert not r.ok and r.attempts == 2 and "empty" in r.why


@pytest.mark.parametrize("how", ["abort", "stale"])
def test_it_can_be_stopped_anywhere(ex, how):
    for at in (0.3, 1.0, 1.8, 3.0):
        arm = FakeArm(ex, LOOK)

        def abort():
            if how == "stale" and arm.t >= at:
                arm.stale = True
            return how == "abort" and arm.t >= at
        r = takeover(ex, arm).run(pose(arm), TARGET, abort=abort)
        assert not r.ok and arm.stopped
        assert arm.t < at + 0.1


def test_unknown_cube(ex):
    arm = FakeArm(ex, LOOK)
    r = takeover(ex, arm).run(lambda: None, TARGET)
    assert not r.ok and r.attempts == 0 and arm.traj is None
