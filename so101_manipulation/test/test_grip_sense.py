"""grip_sense.py against the real recordings' figures and against synthetic objects (no ROS)."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from so101_manipulation import grip_sense as gs

REPO = Path(__file__).resolve().parents[2]
NODE = yaml.safe_load((REPO / "so101_manipulation/config/pick_place.yaml").read_text())["cube_pick_place"]["ros__parameters"]


def test_matches_the_recorded_empty_sweep():
    assert gs.free_load_pct(13.2) == pytest.approx(6.2, abs=0.3)
    assert gs.MM_PER_DEG == pytest.approx(0.4712, abs=1e-4)
    assert gs.LOAD_PER_DEG_P1 * 32 * 360 / 4096 == pytest.approx(0.78, abs=0.02)      # % per tick at P 32


@pytest.mark.parametrize("k,kind", [(1.0, "soft"), (12.0, "medium"), (1000.0, "hard")])
def test_width_and_stiffness_of_synthetic_objects(k, kind):
    rng, width = np.random.default_rng(1), 30.0
    F = np.linspace(1.5, 10, 8)
    gap = width - F / k - F / gs.GRIPPER_N_PER_MM
    ang = (gap + gs.RIBS_MM) / gs.MM_PER_DEG
    ang = np.round(ang * 4096 / 360) * 360 / 4096                                   # encoder ticks
    load = F / gs.N_PER_PCT + gs.FRICTION_PCT + rng.normal(0, 0.15, len(F))
    felt = gs.analyse(ang, load)
    assert felt.kind == kind
    assert felt.width_mm == pytest.approx(width, abs=0.3)
    if k < 100:
        assert felt.stiffness_n_mm == pytest.approx(k, rel=0.35)


def test_empty_fingers_are_no_object():
    F = np.linspace(1, 10, 8)
    ang = 0.5 - F / gs.GRIPPER_N_PER_MM / gs.MM_PER_DEG
    load = F / gs.N_PER_PCT + gs.FRICTION_PCT
    assert gs.analyse(ang, load).kind == "empty"
    assert gs.gripper_stiffness(ang, load) == pytest.approx(gs.GRIPPER_N_PER_MM, rel=0.02)


def test_pick_node_speeds_and_forces_fit_the_servo():
    """Every speed is reachable under the torque limit it runs at, paper is held gently, nothing near the parts' 30 N."""
    paper, wood = NODE["gripper_torque_limit"] / 10, NODE["wood_gripper_torque_limit"] / 10
    top = gs.top_speed_deg_s(paper)
    for k in ("close_speed_deg_s", "close_fast_speed_deg_s", "open_speed_deg_s"):
        assert NODE[k] < top, (k, top)
    assert NODE["wood_close_speed_deg_s"] < gs.top_speed_deg_s(wood)
    assert 2.0 < gs.hold_force_n(NODE["squeeze_deg"], paper) < 7.0
    assert gs.hold_force_n(NODE["wood_squeeze_deg"], wood) < 15.0
    assert gs.force_n(max(paper, wood)) < 20.0
    # the contact is felt well above the noise of free closing (0.5 % load) but before it presses hard
    touch = NODE["contact_lag_deg"] * gs.LOAD_PER_DEG_P1 * 16
    assert 0.5 * 5 < touch < 5.0 and math.isfinite(touch)
