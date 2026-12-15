# so101_sim: MuJoCo world for the SO-101 stack

A MuJoCo world next to the unchanged ROS stack, so the pick pipeline (camera → cube detector → planner →
servos → grasp check) can run without the arm, and behaves like the arm rather than like an ideal robot.

Real2sim: what the simulation takes from the real arm.

| Part | From |
|---|---|
| Kinematics | the URDF with the fitted joint origins (`so101_kinematics.yaml`); MuJoCo's jaw tips match the planner's FK to < 0.1 mm |
| Servo motion | `SO101SimServo` (`sim_servo:=true`): stick-slip, gravity sag and read delay fitted per joint on recorded sweeps (`so101_hardware/scripts/fit_servo_model.py`) |
| Camera | the hand-eye pose and the fisheye calibration; the real detector runs on the rendered frames (< 0.1 mm, 0.3° on a static scene) |
| Gripper | force-limited jaws that stall on the cube; `gripper_offset_deg` (3.5) maps the MuJoCo stall angle on a 30 mm cube onto the measured 11.6–12.9° |

It is not a separate package: it needs MuJoCo ≥ 4.1 in a venv, and uses ROS from the sourced workspace.

```bash
python3 -m venv ~/.venvs/mujoco && ~/.venvs/mujoco/bin/pip install -r so101_sim/requirements.txt
source ~/so101_ws/install/setup.bash
~/.venvs/mujoco/bin/python so101_sim/scripts/make_collision.py      # jaw convex parts, once (~2 min)
```

## Run with the stack

Isolated from the real arm on another domain:

```bash
export ROS_DOMAIN_ID=42
ros2 launch so101_moveit_config demo.launch.py use_mock_hardware:=true sim_servo:=true rviz:=false
MUJOCO_GL=egl ~/.venvs/mujoco/bin/python so101_sim/so101_sim/world_node.py --ros-args -p cubes:="0:22,-5,10;1:26,4,-25"
ros2 launch so101_perception wrist_camera.launch.py camera:=false cubes:=true
so101_fast_pick 0 26 -12                         # or the pick node / dashboard / so101_bench
so101_bench fast 0 --out-dir ~/so101_data/bench_sim
```

`cubes`: `k:x_cm,y_cm[,yaw_deg]`, separated by `;`. The world publishes:

- `wrist_camera/image_raw[/compressed]` and `camera_info`, the same as the camera node.
- `top_camera/image_raw[/compressed]`, a fixed overhead view (`scene.TOP_CAMERA`); a stand-in for the
  planned top camera.
- `sim/cubes`, the ground truth.
- `sim/blocked`, the gripper stalled on a cube; the sim servo plugin stops there.

It also offers two services:

- `~/reset` puts the cubes back. The `cubes` parameter can be changed at run time to new poses of the same
  cubes (`ros2 param set /so101_sim_world cubes "0:25,-10,30"`); the next `~/reset` uses them.
- `~/randomize` changes the table colour, the light and the top camera pose.

## Demos for a policy

```bash
so101_record_demos 0 --episodes 150 --cameras "wrist,top=/top_camera/image_raw" \
    --before-episode /so101_sim_world/randomize --session sim_v1
env -u PYTHONPATH ~/.venvs/lerobot/bin/python so101_policy/scripts/to_lerobot.py ~/so101_data/demos/raw/sim_v1 \
    --out ~/so101_data/demos/lerobot/so101_sim_v1 --repo-id local/so101_sim_v1
```

Training runs in the cloud: `so101_policy/notebooks/smolvla_finetune_colab.ipynb`.

## Offline

`so101_sim.scene` builds the model and steps it without ROS. This is for scripted grasps, data
generation and tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl ~/.venvs/mujoco/bin/python -m pytest so101_sim/test -q
MUJOCO_GL=egl ~/.venvs/mujoco/bin/python so101_sim/scripts/check_camera.py --save look.jpg
```

## Not modelled yet

- The arm's own contacts (the hand on the table) are not fed back to the servo model; only the gripper's are.
- Gripper force does not follow the torque limit.
- Lighting, camera noise, motion blur and JPEG artefacts of the real camera are not modelled.
- The paper cubes are rigid boxes.
