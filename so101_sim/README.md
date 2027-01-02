# so101_sim: MuJoCo world for the SO-101 stack

A MuJoCo world next to the unchanged ROS stack, so the pick pipeline (camera → cube detector → planner →
servos → grasp check) can run without the arm, and behaves like the arm rather than like an ideal robot.

Real2sim: what the simulation takes from the real arm.

| Part | From |
|---|---|
| Kinematics | the URDF with the fitted joint origins (`so101_kinematics.yaml`); MuJoCo's jaw tips match the planner's FK to < 0.1 mm |
| Servo motion | `SO101SimServo` (`sim_servo:=true`): stick-slip, gravity sag and read delay fitted per joint on recorded sweeps (`so101_hardware/scripts/fit_servo_model.py`) |
| Camera | the hand-eye pose and the fisheye calibration; the real detector runs on the rendered frames (< 0.1 mm, 0.3° on a static scene) |
| Gripper | force-limited jaws that stall on the cube; `gripper_offset_deg` maps the MuJoCo stall angle on a cube onto the measured one (0 until the parallel gripper is measured) |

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
- `~/randomize` changes the table colour (wood, grey or white), the light, the arm's orange and the top
  camera pose.

Parameters besides `cubes`:

- `target`: `x_cm,y_cm` of a green place-target disc that the cameras see and nothing touches (a paper
  disc on the real table); `''` hides it. Settable at run time; also published in `sim/cubes` as `target`.
- `top_camera` (`eye_x,eye_y,eye_z,at_x,at_y,at_z` in m), `top_fovy_deg`, `top_size` (`640x480`): where the
  scene camera sits, to match a real camera; `top_roll_deg` turns it about its axis.
- `top_camera_file`: a calibration yaml such as `so101_perception/config/top_camera.yaml` (written by
  `top_camera_calib.py`); its `sim` section sets the four values above to the real C270.
- `cube_style`: `paper` (default, printed DICT_4X4_50 cubes) or `tag` (wooden cubes with one white-edged
  DICT_4X4_100 sticker per face, ids 50-64, like the real tag cubes).
- `~/randomize` also changes the arm orange, the table (wood / grey / white), the floor colour and jitters
  the top camera by about 2 cm and 1.5 deg.
- `arm_color`: RGB of the printed parts. Default orange like the real arm (the URDF's yellow is replaced).

## Demos for a policy

```bash
SO101_FAST_PICK_DIR=~/so101_data/fast_pick_sim so101_record_demos 0 --episodes 200 \
    --cameras "wrist,top=/top_camera/image_raw" --fast-args=--no-bias --sim-world /so101_sim_world \
    --before-episode /so101_sim_world/randomize --on-lost /so101_sim_world/reset \
    --task "pick up the cube and place it on the green target" --session sim_v4
env -u PYTHONPATH ~/.venvs/lerobot/bin/python so101_policy/scripts/to_lerobot.py ~/so101_data/demos/raw/sim_v1 \
    --out ~/so101_data/demos/lerobot/so101_sim_v1 --repo-id local/so101_sim_v1
```

`--sim-world` starts every episode from a random cube pose (yaw ±45°), shows the target disc at the
sampled target and judges the placement by the ground truth. About 1 in 6 sim placements slides 3 cm
away from the target in +x after the release (not seen on the real arm); those demos are marked failed
and left out of the dataset.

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
