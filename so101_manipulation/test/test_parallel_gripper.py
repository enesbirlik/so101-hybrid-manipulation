"""The parallel gripper's own numbers: gap model, hard floor, contact detection, and the limits that keep the racks
on the pinion and the printed parts below their load, consistent over all packages (no ROS)."""

import ast
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from so101_manipulation import soft_grasp as sg
from so101_manipulation.grasp import GripperModel
from so101_manipulation.kinematics import JOINT_LIMITS, ArmModel
from so101_manipulation.push import GRIP as PUSH_GRIP

REPO = Path(__file__).resolve().parents[2]
NODE = yaml.safe_load((REPO / "so101_manipulation/config/pick_place.yaml").read_text())["cube_pick_place"]["ros__parameters"]
RUNOFF_DEG = 148.5           # the racks leave the pinion here (70 mm)
PAPER = sg.GripProfile("paper", NODE["gripper_torque_limit"], NODE["squeeze_deg"], NODE["squeeze_mm"],
                       NODE["close_speed_deg_s"], NODE["size_uncertainty_mm"])
WOOD = sg.GripProfile("wood", NODE["wood_gripper_torque_limit"], NODE["wood_squeeze_deg"], NODE["wood_squeeze_mm"],
                      NODE["wood_close_speed_deg_s"], NODE["wood_size_uncertainty_mm"])
BASE = sg.SoftGraspParams(lag_deg=NODE["contact_lag_deg"], samples=NODE["contact_samples"],
                          window_deg=NODE["contact_window_deg"], gap_zero_mm=NODE["gap_zero_mm"],
                          gap_per_deg_mm=NODE["gap_per_deg_mm"])


def test_one_gap_model_everywhere():
    g, d = GripperModel(), sg.SoftGraspParams()
    assert (g.gap_zero_mm, g.gap_per_deg_mm) == (d.gap_zero_mm, d.gap_per_deg_mm) == (BASE.gap_zero_mm, BASE.gap_per_deg_mm)
    # the slope is the model's: both fingers, pinion radius 13.5 mm
    right, left = ArmModel().finger_points(math.radians(100.0))
    assert np.linalg.norm(left - right) * 1000 == pytest.approx(100.0 * g.gap_per_deg_mm, abs=0.05)
    assert sg.expected_contact_deg(30.0) == pytest.approx(70.0, abs=0.1)


def test_no_opening_runs_the_racks_off():
    cal = yaml.safe_load((REPO / "so101_bringup/config/so101_calibration.yaml").read_text())["joints"]["gripper"]
    top = (cal["range_max"] - cal["zero"]) * 360 / 4096          # the hardware clamps every command to it
    assert top < RUNOFF_DEG - 10
    limits = yaml.safe_load((REPO / "so101_moveit_config/config/joint_limits.yaml").read_text())["joint_limits"]["gripper"]
    assert (limits["min_position"], limits["max_position"]) == JOINT_LIMITS["gripper"]
    assert math.degrees(JOINT_LIMITS["gripper"][1]) == pytest.approx(top, abs=0.1)
    assert (cal["range_min"] - cal["zero"]) * 360 / 4096 <= math.degrees(JOINT_LIMITS["gripper"][0]) < 0
    for k in ("open_deg", "retreat_wide_open_deg", "gripper_max_open_deg", "search_gripper_deg"):
        assert NODE[k] <= top, k
    assert -2048 < cal["homing_offset"] < 2048 and 0 <= cal["range_min"] < cal["range_max"] < 4096


def test_torque_stays_below_the_printed_parts_limit():
    xacro = (REPO / "so101_description/urdf/so101.ros2_control.xacro").read_text()
    ceiling = int(re.search(r'joint_torque_limits" value="\$\{dict\(gripper=(\d+)\)', xacro)[1])
    assert ceiling <= 270
    assert NODE["gripper_torque_restore"] == ceiling            # else the restore never reads back as done
    assert max(PAPER.torque_limit, WOOD.torque_limit) <= ceiling
    src = (REPO / "tools/so101_calibrate.py").read_text()
    assert int(re.search(r"^GRIPPER_TORQUE = (\d+)", src, re.M)[1]) == ceiling
    fast = (REPO / "so101_manipulation/so101_manipulation/fast_pick.py").read_text()
    assert max(ast.literal_eval(v) for v in re.findall(r'"--torque", type=float, default=([\d.]+)', fast)) <= ceiling


@pytest.mark.parametrize("width", [20.0, 25.0, 30.0, 35.0])
@pytest.mark.parametrize("prof", [PAPER, WOOD], ids=["paper", "wood"])
def test_close_never_commands_below_the_floor(width, prof):
    P = sg.params_for_width(BASE, width, prof)
    floor, expected = sg.floor_deg(P), sg.expected_contact_deg(width)
    assert sg.gap_mm(floor, P) >= width - sg.MAX_SQUEEZE_MM - 1e-9 and floor < expected
    ramp, _ = sg.close_ramp(NODE["open_deg"], expected, P, NODE["close_fast_speed_deg_s"], NODE["close_slow_lead_deg"])
    assert all(a >= floor - 1e-9 for a, _, _ in sg.ramp_trajectory(NODE["open_deg"], ramp, P))
    assert sg.hold_target_deg(expected, P) >= floor


@pytest.mark.parametrize("prof", [PAPER, WOOD], ids=["paper", "wood"])
@pytest.mark.parametrize("block", [None, 69.0, 70.0, 73.0])
def test_contact_seen_on_the_cube_and_not_without_it(prof, block):
    """The node's ramp; the jaws trail it by 0.15 s x speed (2.6 deg seen at 13 deg/s on 2027-01-01)."""
    P = sg.params_for_width(BASE, 30.0, prof)
    expected = sg.expected_contact_deg(30.0)
    ramp, slow_from = sg.close_ramp(NODE["open_deg"], expected, P, NODE["close_fast_speed_deg_s"], NODE["close_slow_lead_deg"])
    det = sg.ContactDetector(P, ignore_above_deg=expected + P.window_deg, baseline_below_deg=slow_from + 1e-6)
    ts, angles = [0.0] + [t for _, t in ramp], [NODE["open_deg"]] + [a for a, _ in ramp]
    rng, meas, ev, t = np.random.default_rng(3), NODE["open_deg"], None, 0.0
    while t < ts[-1] + 0.5 and ev is None:
        cmd = float(np.interp(t, ts, angles))
        meas += (cmd - meas) * 0.01 / 0.15
        if block is not None:
            meas = max(meas, block)
        ev = det.update(t, cmd, meas + rng.normal(0, 0.05))
        t += 0.01
    if block is None:
        assert ev is None
        assert sg.grip_state(meas + P.empty_deadband_deg, sg.floor_deg(P), P, 6.0)[0] == sg.EMPTY
        return
    hold = sg.floor_deg(P) if ev is None else sg.hold_target_deg(ev.angle_deg, P)
    if ev is not None:
        assert ev.angle_deg == pytest.approx(block, abs=0.5) and sg.in_window(ev.angle_deg, expected, P)
    assert hold >= sg.floor_deg(P)
    assert sg.grip_state(block, hold, P, 6.0)[0] == sg.HELD        # by the angle alone


def test_push_gap_is_too_narrow_for_a_cube():
    assert math.degrees(PUSH_GRIP) * BASE.gap_per_deg_mm < 21.0
