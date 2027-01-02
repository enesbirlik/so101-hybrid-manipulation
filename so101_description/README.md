# so101_description

URDF/xacro description of the SO-101 follower arm with an optional wrist camera, plus an RViz display launch.

The model is derived from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`Simulation/SO101/so101_new_calib.urdf`, Apache-2.0). See [ATTRIBUTION.md](ATTRIBUTION.md) for the exact source commit and the list of modifications.

Live view of the real arm (calibrated, see [`tools/`](../tools/README.md)):

```bash
ros2 launch so101_description display.launch.py gui:=false
python3 tools/so101_joint_states.py      # publishes /joint_states from the servos
```

## Usage

```bash
cd ~/so101_ws && colcon build --packages-select so101_description && source install/setup.bash

# RViz + joint sliders
ros2 launch so101_description display.launch.py
ros2 launch so101_description display.launch.py use_wrist_camera:=false

# Validate the generated URDF
xacro $(ros2 pkg prefix so101_description)/share/so101_description/urdf/so101.urdf.xacro > /tmp/so101.urdf
check_urdf /tmp/so101.urdf
```

| Launch argument | Default | Description |
|---|---|---|
| `use_wrist_camera` | `true` | Adds the wrist camera mount and `wrist_camera_link` to the gripper |
| `gui` | `true` | Starts `joint_state_publisher_gui` (sliders) |

The xacro also takes:

| Xacro argument | Default | Description |
|---|---|---|
| `table` | `true` | A `table` link fixed to `base_link`, top at `table_z` from the kinematics file, as a collision object for planning |
| `ros2_control` | `false` | Adds the `<ros2_control>` block (`urdf/so101.ros2_control.xacro`); `so101_bringup` sets it |
| `use_mock_hardware` | `true` | With `ros2_control`: `mock_components/GenericSystem` instead of `so101_hardware/SO101Hardware` |
| `kinematics` | `config/so101_kinematics.yaml` | The joint origin calibration to load |

## Files

| Path | Content |
|---|---|
| `urdf/so101_new_calib.urdf` | Vendored upstream URDF (mesh paths changed to `package://`, three joint origins from the kinematics file) |
| `urdf/so101.urdf.xacro` | Entry point: loads the kinematics file, includes the arm, optionally the camera, the table and `ros2_control` |
| `urdf/so101.ros2_control.xacro` | `ros2_control` interfaces of the six joints: position command, position and velocity state |
| `config/so101_kinematics.yaml` | Calibrated `shoulder_lift`, `elbow_flex`, `wrist_flex` origins (upstream values as `cad`), see [tools](../tools/README.md#kinematic-calibration) |
| `urdf/wrist_camera.xacro` | Wrist camera mount + camera links (from upstream `so101_new_calib_camera.urdf`) |
| `meshes/` | STL meshes referenced by the URDF |
| `launch/display.launch.py` | `robot_state_publisher` + `joint_state_publisher_gui` + RViz |
| `rviz/display.rviz` | RViz configuration |

## Joints

Five revolute arm joints and one revolute gripper joint, the pinion of a parallel rack-and-pinion gripper (own design, 2027-01-01). Joint names follow the LeRobot convention. The arm's limits below are copied from the upstream URDF.

| # | Joint | Parent → child link | Lower [rad] | Upper [rad] | Lower [°] | Upper [°] |
|---|---|---|---|---|---|---|
| 1 | `shoulder_pan` | `base_link` → `shoulder_link` | −1.91986 | 1.91986 | −110.0 | 110.0 |
| 2 | `shoulder_lift` | `shoulder_link` → `upper_arm_link` | −1.74533 | 1.74533 | −100.0 | 100.0 |
| 3 | `elbow_flex` | `upper_arm_link` → `lower_arm_link` | −1.69 | 1.69 | −96.8 | 96.8 |
| 4 | `wrist_flex` | `lower_arm_link` → `wrist_link` | −1.65806 | 1.65806 | −95.0 | 95.0 |
| 5 | `wrist_roll` | `wrist_link` → `gripper_link` | −2.74385 | 2.84121 | −157.2 | 162.8 |
| 6 | `gripper` | `gripper_link` → `pg_pinion_link` | −0.0429 | 2.362 | −2.5 | 135.3 |

`pg_finger_right_joint` and `pg_finger_left_joint` are prismatic and mimic `gripper` with 0.0135 m/rad (the pinion's radius): 0° = closed, 135.3° = 64 mm between the finger tips.

All joints use `effort="10"` and `velocity="10"` in the upstream file. These are **placeholder values**, not measured ST3215 limits.

Fixed frames: `gripper_frame_link` (tool point: the middle between the finger tips), plus `wrist_camera_mount_link` → `wrist_camera_link` when the camera is enabled.

**Zero convention ("new calibration"):** each joint's zero is the **middle of its range**, matching current LeRobot calibration. (The older "old calibration" convention put zero at the fully extended horizontal pose.)

## Matched to the real arm

Checked in phase 3 (devlog days 1–4):

- [x] **Direction, zero, ticks ↔ radians:** per-joint direction, zero tick and 4096 ticks = 2π in `so101_bringup/config/so101_calibration.yaml` (`tools/so101_calibrate.py`).
- [x] **Limits:** the calibrated ranges are measured on the stops. MoveIt cuts its limits to them (`so101_moveit_config/config/joint_limits.yaml`); the URDF keeps the upstream values.
- [x] **Gripper:** a joint in radians like the others, from the same calibration. LeRobot's 0–100 range is not used.
- [x] **Joint origins:** `shoulder_lift`, `elbow_flex`, `wrist_flex` fitted to hand-eye data (`config/so101_kinematics.yaml`). The table height `table_z` is the bottom of the base meshes (−2.4 mm), fitted from ruler gaps on 2026-11-14 together with a `shoulder_lift` zero correction. The origins were fitted with the old zero and are due for a refit.
- [x] **Camera:** the solved hand-eye transform `gripper_link` → `wrist_camera_optical_frame` is published by `so101_perception`. The mount and `wrist_camera_link` in the URDF stay CAD-only, for display and collision.
- [ ] **Effort/velocity:** still the upstream placeholders. Planning speed comes from MoveIt's `joint_limits.yaml` (3 rad/s, 8 rad/s²).
