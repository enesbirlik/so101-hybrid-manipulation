# so101_manipulation

Cube pick and place for the SO-101: an action server that finds an ArUco cube with the wrist camera, grasps it from above without crushing it, and puts it down on the table or on another cube.

It grew out of the scratch scripts that grasped a toy 3/3 times on 2026-11-21 (`autograb.py`, `grasp_ik.py`, `vgrasp.py`) and the gripper measurements with a 30 mm paper cube on 2026-11-22.

## Run

```bash
cd ~/so101_ws && colcon build --packages-select so101_manipulation_interfaces so101_manipulation && source install/setup.bash

# with the control stack and the cube detector running (real arm: ask first, see CLAUDE.md)
ros2 launch so101_manipulation pick_place.launch.py
# or without ros2 launch / ros2 run:
install/so101_manipulation/lib/so101_manipulation/pick_place --ros-args --params-file install/so101_manipulation/share/so101_manipulation/config/pick_place.yaml

# the CLI (Ctrl-C cancels: the arm stops where it is, the gripper is left as it is)
install/so101_manipulation/lib/so101_manipulation/so101_cube pick 2 --hover-only   # dry run: stop at the hover
install/so101_manipulation/lib/so101_manipulation/so101_cube pick 2
install/so101_manipulation/lib/so101_manipulation/so101_cube place 25 -5           # cm, base_link
install/so101_manipulation/lib/so101_manipulation/so101_cube place --on 3          # stack on cube_3
install/so101_manipulation/lib/so101_manipulation/so101_cube open                  # open slowly where the arm is
```

Mock hardware (no camera, a FAKE cube, a simulated cube between the jaws):

```bash
export ROS_DOMAIN_ID=42
ros2 launch so101_moveit_config demo.launch.py rviz:=false &
ros2 launch so101_manipulation pick_place.launch.py fake_cube:=true fake_x:=0.22 fake_y:=0.03 fake_yaw_deg:=20 sim_contact_deg:=12.5
```

`sim_contact_deg` is refused unless `/robot_description` uses `mock_components/GenericSystem`.

## Interfaces

| Name | Type | |
|---|---|---|
| `/pick_cube` | `so101_manipulation_interfaces/action/PickCube` | goal `cube_id` ("2", "cube_2", "K2"), `hover_only`; result `success`, `message`, `failed_phase`, contact / hold / held angles, cube pose, wrist roll, jaw tilt, close-up shift; feedback `phase`, `detail`, `gripper_deg` |
| `/place_cube` | `so101_manipulation_interfaces/action/PlaceCube` | goal `x`, `y` [m] or `on_cube_id`, `yaw_deg` (NaN: any); result `success`, `message`, `failed_phase`, `placed_position` |
| `/cube_pick_place/open_gripper` | `std_srvs/Trigger` | open slowly where the arm is (the only "let go" besides PlaceCube) |
| `/cube_pick_place/overview` | `std_srvs/Trigger` | move to the overview pose, look at the table, answer with the cubes seen (JSON, below) |
| `/cube_pick_place/state` | `std_msgs/String`, transient local (latched), reliable, depth 1 | node state as JSON (below), on every change and at 1 Hz |
| `/cube_pick_place/reach` | `std_msgs/Float32MultiArray`, transient local (latched), depth 1 | reach table for the dashboard, one row per pan: `[pan_deg, near_m, far_m, near_all_m, far_all_m, place_near_m, place_far_m]` (below) |

**`/cube_pick_place/reach`**: published once at start-up from `config/reach.yaml` (`reach_file`), which `python3 -m so101_manipulation.reach_map --out DIR --yaml config/reach.yaml` computes offline with this planner (radius from base_link's origin, pans and cube yaws in base_link). `layout.dim[0]` = rows (label `pan`), `layout.dim[1]` = 7 columns (label lists them). `near_m` / `far_m`: the closest / farthest radius at which SOME tested cube yaw can be grasped (the band between them is contiguous at the 1 cm scan step); `near_all_m` / `far_all_m`: where EVERY tested yaw (0, 15, 30, 45 deg) can. `place_near_m` / `place_far_m`: the some-yaw band with **vertical jaws** (`--max-tilt 0`), where a held cube can be put down: a vertical hold goes down vertically, a tilted hold reaches no further (18-30 cm, see below). At pan 0 that is 12-32 cm against 11-43 cm for a pick; on 2026-11-24 four places clicked at 34 cm inside the pick band were refused with "no place pose". `reach_map` with `--yaml` computes both bands; `--place-from DIR/reach_v2_0_summary.json` merges a vertical run into an existing yaml. NaN = nothing at that pan (place columns: an older table; the node warns and the dashboard falls back to the pick band). The node warns when the table was computed with another `max_tilt_deg`, `max_close_elev_deg` or `roll_limit_deg`. Between the pans, interpolate; outside ±60 deg nothing was computed.

**`/cube_pick_place/overview`** (`std_srvs/Trigger`, empty request). Rejected at once (`success: false`, `{"error": "busy with a pick/place goal", "cubes": []}`) while a goal or service runs. Otherwise: jaws to `search_gripper_deg` (unless a cube is held: the grip stays and the cube counts in the clearance), a clearance-checked transit to each pose of `overview_poses_deg` (via a raised pose if needed), then a wait until `overview_min_frames` frames were processed after the arm stopped (+`obs_settle_s`) and every cube seen is stable, at most `overview_wait_s`. `success` = moved and saw frames from the detector. `message` is JSON:

```json
{"cubes": [{"id": "cube_2", "x_cm": 27.0, "y_cm": -10.0, "z_cm": 1.5, "yaw_deg": 9.8, "stable": true, "age_s": 0.06}],
 "frames": 8, "views": ["overview0"], "holding": null, "duration_s": 4.4}
```

`cubes`: every cube observed from the overview (base_link, cm; yaw folded to [−45°, 45°); `stable` as in `/cubes/tracked`), sorted by id; `holding`: the cube in the jaws or null; on failure an extra `"error": "..."` (and `success: false`). The arm stays at the overview pose afterwards, so a following pick of a cube seen there skips the search.

**`/cube_pick_place/state`** (`std_msgs/String`, transient local): JSON, sorted keys:

```json
{"state": "idle", "action": "", "cube": "", "phase": "", "held": "cube_2", "holding": "cube_2",
 "last": {"action": "pick", "cube": "cube_2", "success": true, "failed_phase": "",
          "timing_s": {"setup": 0.0, "search": 0.0, "approach": 2.8, "refine": 0.9, "descend": 3.1,
                       "grasp": 2.9, "verify": 0.0, "lift": 2.1, "total": 11.8}}}
```

- `dropped`: null, or `{"cube": "cube_2", "phase": "carry"}` after the held cube fell out (`"idle"`: while the arm stood still); cleared by the next pick.
- `state`: `"idle"` or `"busy"`; `action`: `"pick"`, `"place"`, `"overview"`, `"open_gripper"` or `""`; `cube`: the goal's cube; `phase`: the current phase.
- `held` (= `holding`): the cube the node believes is between the jaws (`"cube_<k>"`, or `"cube (held at start)"` for a place after a restart that found the jaws closed on something), or `null`. Set by a successful pick; cleared by a place, `open_gripper`, a cube lost in the lift, or a pick that finds the jaws empty. A restarted node starts with `null` (a PlaceCube then checks the grip itself).
- `last`: the last pick/place with its per-phase timing (below), or null.
| `/cubes/tracked`, `/cubes/detections` | `vision_msgs/Detection3DArray` | in: cube poses from `so101_perception` (see `cube_source`) |
| `/arm_controller/…`, `/gripper_controller/…` | `FollowJointTrajectory`, `JointTrajectoryControllerState` | out / in: motion and lag |
| `/dynamic_joint_states` | `control_msgs/DynamicJointState` | in: gripper load, current, `torque_limit` |
| `/gripper_torque_controller/commands` | `std_msgs/Float64MultiArray` | out: gripper torque limit during the grasp |

Custom actions because no standard type fits a "pick cube k" goal with these phases and results; they live in the small `so101_manipulation_interfaces` package (rosidl needs ament_cmake) so that clients (CLI, a future Behavior Tree in `so101_bt`) depend only on it.

## Phases

**PickCube**

1. **search** (details below): none at all when the cube is fresh and stable; else a short look where the arm is, then the views in order: aimed at where the cube was last seen, the overview, autograb's views.
2. **approach**: plan the grasp (below) clear of the other cubes (see [Other cubes](#other-cubes-clutter)), transit to the hover pose, opening the jaws to the plan's opening (`open_deg`, smaller among neighbours) on the way (`open_during_approach`: the path is checked for the closed, half-open and open jaws; the jaws are opened only where the open jaws clear the table by 2 cm).
3. **refine** (below): at the hover, wait for `refine_min_obs` fresh per-frame observations that agree (they only count from `obs_settle_s` after the arm stopped), re-target when they moved the cube > `refine_min_shift_mm`, at most `refine_max_iter` times; abort beyond `refine_max_shift_mm`. Any face of the cube counts (the 2026-11-21 script skipped the refinement when the close-up saw a different part of the object); the yaw is compared modulo 90°.
4. **descend**: torque limit lowered (and confirmed) at the hover; the hover trim takes the servos' static error out and is reused below (short passes: measure after `trim_settle_s`, apply the whole error in one `trim_move_s` move, a second pass only if still beyond `trim_tol_deg`); then one continuous move down to the grasp height through the `descend_step` points; contact stop when the `contact_joint` lag (reference − feedback) rises more than `descend_contact_lag_deg` over the hover baseline: back up to the hover and abort.
5. **grasp**: the soft grasp (below).
6. **verify**: held / empty / uncertain from the jaw angle and current. Not held: open slowly, rise to the hover, abort.
7. **lift**: back to the hover in one continuous move through the descent points (with the hover trim's bias, no stop at each point); for a tilted grasp that is back out ALONG THE JAW AXIS first, then straight up to the exit pose (`GraspPlan.retreat_poses`); judge the grip again (lost: abort, gripper left as it is). A miss at the bottom (back off) and a contact stop on the way down retreat along the same line.

**PlaceCube**: **carry** (transit to the hover over the target, the carried cube counted in the clearance; the place is refused before moving if the cube or the jaws would meet another cube), **refine** (stacking only: close-up of the lower cube, same rule as the pick's), **descend** (contact stop = the cube is down), **release** (open slowly to the plan's release opening, then restore the torque limit), **retreat** (back up to the hover, one continuous move with the trim bias). Stacking aligns the closing direction with the lower cube's faces and puts the release at its top.

### Close-up refinement

On 2026-11-22 the real arm often logged "no stable close-up estimate: keeping the far one", and when it did, the cube sat ~1 cm off-centre along the jaw pads and stacked cubes landed 6-12 mm off. Cause, from the code and an offline replay of the real frames (`test/test_refine_replay.py`):

- The refine read `/cubes/tracked`. The detector's filter keeps the last 20 observations of a cube **from every view**, so at the hover its window still held the overview's far observations. A close-up 4-10 mm away (less than the filter's 10 mm jump) joins them: for ~10 frames the filter's median stays at the far position, its spread is > 2 mm until ~18 of the 20 are close-ups (filter not stable), and an observation right at ~10 mm alternates between "held back" and "added" (never a restart, never stable).
- The adapter's fallback ("fresh observations agree") looked at the filter's own **output** per image stamp. Right after the move those outputs all sit at the far position and agree, so the refine accepted the far position as the close-up (shift ~0 mm, logged as a successful close-up). Replayed with the real per-frame estimates of K2 and K4 from `~/so101_data/cubes/20261122/rest_*.jpg`, the close-up moved by 5, 7 or 9 mm: the old refine returned the far position every time. Otherwise it waited out `refine_timeout_s` and kept the far one.
- Not the cause in the model: at the hover (camera ~16 cm above the table, 13 cm above the cube's top) the fisheye model puts the top marker 8° off the optical axis, ~50 px wide at 640 px, ≥ 30 px clear of the jaw silhouettes, also with the cube 2 cm off-centre either way. The real views of 2026-11-22 (`~/so101_data/stack_20261122`, joint angles not saved) show the cube lower in the image than the model predicts, so this is checked on the arm (below).

Now (`close_up`): only **per-frame** observations (`/cubes/detections`, by image time) taken from `obs_settle_s` after the arm stopped count, never what a filter remembers; `refine_min_obs` (4) of them within `refine_agree_mm` (3 mm) and `obs_max_yaw_spread_deg` of their median give the close-up (~0.35 s at 12 fps). It waits `refine_timeout_s`, and up to `refine_extra_s` longer while the cube is seen but its observations do not agree yet. When nothing usable came, the log says why: no frame processed at all (detector not running, or its motion gate: frames are ignored while any joint reports > 0.1 rad/s, e.g. a servo hunting at the hover), the cube in none of N frames, or N observations with their spread. If the cube is in none of the frames from the hover, the hand rises `refine_look_rise_m` (4 cm) and looks again, then comes back down to the re-planned hover. The same rule refines the lower cube of a stack. `/cubes/tracked`'s fallback (`TrackedCubeTracker`) now also uses the per-frame detections.

### Other cubes (clutter)

A pick of K2 failed on 2026-11-22 with K4 4.7 cm away (centre to centre): the open jaws (53 mm gap) put a jaw 27-34 mm from the cube's centre, where the neighbour's face was (47 − 15 = 32 mm). The planner now treats every other cube the node knows as an obstacle (`clutter.py`):

- **Obstacles**: the node's memory of where each cube was last seen (`clutter_max_age_s`), except the target, the held cube, the cube to stack on and the cubes under the target (its support, like the table); only those within 16 cm of the target. Each is an upright box: its square (edge, yaw) from the table up to its top (a 2-stack is 6 cm tall).
- **Hand footprint**: the mesh points of `gripper_link` (the gripper body), the two fingers (at the gripper angle) and the wrist camera, thinned to a 2 mm grid. At each arm pose, the points below an obstacle's top + `clutter_margin_mm` are projected onto the table, one convex hull per link (the two jaws separately, so the gap between them stays free); the clearance is the 2-D distance from those hulls to the obstacle's square (negative = overlap). Only the part of the hand low enough to touch the box counts: jaws passing over a lower cube are fine, a 3-stack next to the target also meets the camera.
- **Checked poses**: the hover, every descent point down to the grasp (the lift and the back-off reuse them), the exit of a tilted lift. ~10 ms per plan.
- **Choice**: the planner drops every closing option (of the 4, within the roll limit) whose hand comes closer than `clutter_margin_mm` (5 mm) to a neighbour, and picks the best of the rest as before (smallest |roll|). If the vertical grasps all meet a neighbour, the tilt sweep may lean up to 15° to get round it. If none clears, smaller openings are tried: the middle, then a jaw gap of cube + 2 × `clutter_min_side_mm` (104° for 30 mm / 8 mm; never below the contact window, far above the floor), skipping an opening when the rejected poses show it cannot clear. Else the pick fails in `approach`, before any move, naming the neighbour: `no clear grasp of cube_2: cube_4 at (26.7, 0.0) cm, 4.7 cm away is in the way: the hand comes within +2 mm of it (margin 5 mm) for every closing direction, also with the jaws opened only to 104.0 deg`. The chosen opening is used for the approach, the descent and a back-off; the node logs `clutter: 1 cube(s) near cube_2 (closest cube_4 ..., 4.7 cm away): closing along +110 deg, jaws 119.0 deg, hand 25 mm from cube_4; 1 option(s) dropped`.
- **Place**: the same check for the jaws at the hold angle along the descent, the placed cube's own square (≥ margin from every neighbour), and the release: the largest of the openings above whose jaws clear (the release and the retreat then use it). A free-yaw place whose roll-free plan meets a neighbour tries closing directions every 15°. `place --on k`: cube *k* (and what is under it) is the target, the others are obstacles. Refused in `carry` with the neighbour's name.
- **Timing**: no neighbour within 16 cm: no change. A neighbour: the closing options are already solved; the check adds ~10 ms each. A smaller opening is a new plan (~0.5-2 s); a refusal at a cube in vertical reach takes 1-4 s (offline, this machine).
- Not covered: the transit (the path between poses is checked against the table, with 45 mm clearance, not against cubes: a 2-stack is 60 mm tall), the wide-open exit after a 3-level stack (`retreat_wide_open_deg`), cubes the node has not seen (run an overview first), and a cube moved by hand after it was last seen.

### Search

The node keeps, for the whole session, where every cube was last seen (newest `/cubes/tracked` or `/cubes/detections` observation; a picked cube is "in the jaws", a placed one is where it was put). A search:

1. **Skip**: a stable estimate with `obs_min_fresh` observations from the last `search_fresh_s` (e.g. right after an overview, or when the cube is in view) is used at once: no wait, no move. (Before, the search always waited for observations newer than the goal, ~0.3–1 s.)
2. **Look where the arm is** for up to `search_initial_wait_s`.
3. **Views**, in order; at each, observations count from `obs_settle_s` after the arm stopped, for up to `search_view_wait_s`, but the view is left as soon as `search_empty_frames` processed frames (the detector publishes `/cubes/detections` for every frame taken while the arm stands still, also an empty one) came without the cube:
   - **aimed**: the camera looking down at the cube's last known position (`grasp.aim_view_pose`, from the first of `search_aim_heights` whose image shows the top face past the jaws in the fisheye model);
   - the **overview** pose(s);
   - autograb's views (*near* camera ~20 cm above the table, *close* 17 cm out, *far* 33 cm out, each at `search_pans_deg`), sorted by how close their optical axis points to the last known position.

The jaws go to `search_gripper_deg` (never below the floor) while searching.

### Overview pose

`overview_poses_deg` = **[0.0, −74.3, 41.4, 90.0, −85.0]°** (pan, lift, elbow, wrist_flex, roll), from `grasp.overview_pose(..., pan_deg=0)`. The arm faces straight ahead: the free-pan optimum (pan 22.8°, roll −72.4°, used until 2026-11-24) looked like the arm was looking off to one side, and with the pan held at 0 the coverage is better on every area wider than the work area (table). The search: start with the camera ~28 cm above the table looking straight down at 22 cm out (least squares like `view_pose`, pan and roll free: the camera sits beside the jaws, so looking straight down takes a large wrist_roll), then a seeded random local search on the coverage itself, keeping |roll| ≤ 85°, wrist_flex 5° inside its limit, the camera ≥ 24 cm up, the arm ≥ 6 cm above the table. Coverage (`grasp.view_coverage`) = the share of cube positions on a 1 cm grid whose top face is in the 1280×720 fisheye image (equidistant model of `wrist_camera_fisheye.yaml`, 10 px margin, < 85° off axis), not behind the jaws (projected hulls of `gripper_link` and the moving jaw at `search_gripper_deg`), the 22 mm top marker ≥ 30 px (15 px at the detector's 640 px; the smallest is 42 px) and seen at a view cosine ≥ 0.3.

| | camera above the table | 15–30 cm × ±15 cm | 15–30 × ±20 cm | 12–34 × ±22 cm |
|---|---|---|---|---|
| overview (pan 0) | 24.3 cm, axis 7.6° off vertical | **97 %** (misses points at 15–16 cm, y −8…+2 cm: behind the jaws) | 98 % | 82 % |
| free pan (until 2026-11-24) | 24.8 cm, axis 15° off vertical | 99 % | 88 % | 72 % |
| autograb's *near* view (pan 0) | 19.9 cm | 48 % | | |

One pose is enough, so there is one. Recompute after a new hand-eye or kinematic calibration (~40 s):

```bash
python3 -c "import math, numpy as np; from so101_manipulation import grasp as g; from so101_manipulation.kinematics import ArmModel, perception_config_dir as d; m = ArmModel(); q, f = g.overview_pose(m, g.load_hand_eye(d() / 'wrist_camera_hand_eye.yaml'), g.load_fisheye(d() / 'wrist_camera_fisheye.yaml'), pan_deg=0); print(np.degrees(q).round(1).tolist(), f)"
```

The node logs the coverage of the configured pose(s) at startup.

### Timing

Every pick and place times its phases (`timing.PhaseTimer`; a retried phase adds up). The result `message` ends with `| timing [s]: setup 0.0, search 0.0, approach 2.8, refine 0.9, descend 3.1, grasp 2.9, verify 0.0, lift 2.1, total 11.8` (also on failure and cancel), the node logs the same line, and `~/state` carries it as `last.timing_s`. `descend` includes the torque-limit check and the hover trim; `grasp` the close and the grip settle. Place: `setup, carry, refine (stacking), descend, release, retreat, total`.

## Grasp geometry (`grasp.py`)

- `gripper_frame_link` is the middle of the gap at the height of the finger tips. Both fingers move by the same amount, so it stays there at every opening: the IK puts it over the cube centre, and closing or releasing does not push the cube sideways. (The single rotating jaw used until 2026-12-31 tipped the cube on release; the sideways back-off that made up for it is gone, the hand now leaves straight up.)
- The jaws close along a face normal: 4 options (`yaw + k·90°`). Options whose wrist roll would be beyond `roll_limit_deg` are dropped (the camera cable tore at −124°); the rest are solved (hover, every descent step, grasp, with the same closing direction) and the one with a good IK, clear of the other cubes (`accept`, see [Other cubes](#other-cubes-clutter)), and the smallest |roll| wins.
- Vertical jaws reach ~14-30 cm out. Elsewhere (`allow_tilt`) the **tilt sweep** (below), else a clear "reach" message. The hover is lowered from `hover_height` towards `hover_min_height` when needed. A cube on another cube is grasped relative to its own bottom.
- **Tilt sweep** (`plan_tilted`, replaces the weighted "tilted" pass that preferred missing the cube by 2-4 cm over leaning more than ~3.5°). The 5-DOF arm keeps the jaw axis in its own vertical plane, so the jaws can only LEAN in that plane: tips away from the base for far cubes (the approach comes from the robot's side), towards the base for near ones. Leans `±tilt_step_deg, ±2·step, …` up to `max_tilt_deg`, smallest first; for each lean and closing option one exact solve of 5 equations in 5 joints: grasp point (3, hard, `ik_tolerance_mm`), lean (1, hard), closing direction along the face normal (1, soft within `close_tol` 3°, because |wrist_roll| ≤ 90° can leave it 1-2° short). The first lean with a full plan wins; among its options the smallest |roll| and the most horizontal closing direction. `max_close_elev_deg` bounds how far the closing direction may tip out of the horizontal (a jaw closing along the leaning plane meets the cube's vertical faces at that angle).
- Grasp point of a tilted grasp: the gap point lies on the jaw axis through the cube centre at **mid-height**, `d` beyond it, with `d` such that vertical jaws would put it where the vertical planner does: the pads stay centred on the cube's mid-height as the jaws lean. If the lowest point of the hand (table model, fingers included) is below `min_final_clearance_mm`, the grasp point rises in 2 mm steps (≤ 6 mm).
- Approach of a tilted grasp: the hover is `hover_height − grasp_tip_height` back **along the jaw axis** from the grasp point, and the descent follows that line (the jaws slide onto the cube); if that line runs out of the workspace (near the base wrist_flex is at its limit) the descent goes straight down with the jaws leaning. Lift: back along the line to the hover, then up to an exit pose (the height the leaning line gave away + 2 cm, if reachable).
- Contact on the way down: `contact_watch` takes the joint a push against the descent line deflects most (`J_k · line` at the grasp pose; the lag of joint k is proportional to it). That is shoulder_lift with a positive lag for every grasp checked, vertical or leaning to 45°, so the existing threshold applies; `tilt_contact_joint` overrides it for tilted grasps.
- A **tilted hold is placed with the same lean and wrist_roll** (`plan_place_held`: the only hand orientations that keep the cube flat are the grasp's turned about the vertical), straight down onto the target or, far out, along the jaw axis. The arm reaches that orientation only in a band of radii, so if the cube cannot go down flat the lean moves towards vertical in 5° steps, at most `PLACE_MAX_TILT_DEG` (10°): the cube then lands on one bottom edge (released with that edge `release_gap` above the surface) and settles flat when let go; the plan summary says so. Measured offline: a cube picked at 40 cm (30° lean) can be put down at 18-30 cm (flat at 22 and 30 cm, 5° elsewhere); one picked at 12 cm (10° inward lean) only at ~20-25 cm. Yaw and stacking alignment are not chosen for a tilted hold (they follow from the pan). Outside the band the place fails in `carry` with the reason.

**Feeling for a surface** (`so101_touch X Y [X Y ...] [--surface-mm 30] [--repeat N]`, **moves the arm**): the closed jaws go straight down at 20 mm/s until shoulder_lift and elbow_flex fall behind their commands faster than in free air, and the height is read where that rise began. Real arm, 2026-12-22: table at -2.6 .. +2.0 mm at six points (one of the two touches at the farthest one +5.7), the top of a 30 mm cube at 30.1 mm. It stops 3-4 mm further down than it touched, commands at most 12 mm below the expected surface, and travels 7 cm up between points. For finding a surface, not for calibrating `table_z`.

**Pushing instead of gripping** (`so101_push CUBE X Y [X Y ...]`, **moves the arm**): non-prehensile manipulation. The jaws, closed to an 18 mm gap that a 30 mm cube cannot enter, stand upright behind the cube and push it at two points, so it turns flat against them and follows; toward the base it is the same push from the far side. After each push the detector is asked where the cube is and a shorter push takes out the rest. Other cubes are avoided (one detour point), a cube that leaves the push line by 15 mm stops the push, and so does a joint 6° further behind than at the start. Real arm, 2026-12-22 (top camera): eight of nine targets reached within 6 mm (1.8-5.1 mm for the first five) in 1-2 pushes, among them 16 cm sideways in one push; the ninth lay on a paper card, where the cube slid off the jaws. STOP (Ctrl-C) in the middle of a push halts the arm at once; the next run lifts the hand first. Flat things are not seen: keep them off the way. The final yaw follows the last push. `--dry-run` looks and plans only; logs in `~/so101_data/push/`.

**Without a wrist camera** `so101_fast_pick` and `so101_topple` use the top camera's detector (fast pick: no close-up then; 2 of 2 on the real arm, 4-5 mm off the target).

**Reach** (`config/reach.yaml`, 2027-01-01, parallel gripper: 30 mm cube, 119° open, max lean 45°, step 5°, closing ≤ 20° off horizontal, |roll| ≤ 90°; cube yaws 0/15/30/45° in base_link; radius from base_link's origin, 1 cm steps). Before the tilt sweep: 14-30 cm at pan 0, 12-30 cm at ±60°.

| pan | near (some yaw) | far (some yaw) | near (all yaws) | far (all yaws) |
|---|---|---|---|---|
| −60 | 9 | 41 | 10 | 36 |
| −45 | 11 | 42 | 11 | 36 |
| −30 | 11 | 40 | 12 | 36 |
| −15 | 12 | 38 | 12 | 37 |
| 0 | 12 | 43 | 12 | 37 |
| +15 | 12 | 43 | 12 | 37 |
| +30 | 11 | 43 | 12 | 36 |
| +45 | 11 | 42 | 11 | 34 |
| +60 | 9 | 36 | 10 | 33 |

At the far end the jaws lean the full 45°. What stops it: for a cube whose face normal is within ~20° of the radial direction, the arm's length (at 44 cm the IK misses by 3-5 mm; a 60° lean would add ~1 cm, to 44 cm, nothing reaches 46+); for other yaws, the closing direction: the jaws can only lean in the arm's plane, so a cube turned 25-45° to the radial direction is gripped with the closing direction tipped out of the horizontal by asin(sin(yaw)·sin(lean)) > 20°, and the two other closing options need wrist_roll ±135° (camera cable). At pan 0: any yaw up to 37-38 cm, at 40 cm yaws within ±25° of radial, at 42 cm within ±20°. At the near end shoulder_lift is at its limit (−97°) and wrist_flex at 95°, with an inward lean of 10-20°.

- The vertical residual leaves ~2° of tilt: the wrist_roll joint axis is ~2.8° off the jaw direction in the URDF, and a 5-DOF arm cannot cancel that while also fixing the closing direction.

## Soft grasp (`soft_grasp.py`)

A 30 mm paper cube was crushed by a position-controlled close far below its width. The rules now:

1. **Hard command floor.** No gripper command ever goes below the angle of a jaw gap of `cube_edge_mm − squeeze_mm` (gap ≈ `gap_zero_mm` + `gap_per_deg_mm` × angle; 30 mm, 1.5 mm → **66.9°**). The closing ramp ends there, hold targets are clamped to it, and `motion.py` clamps every gripper goal the node sends. The servo is position-controlled, so this alone bounds the force. The gap model is the parallel gripper's design (pinion radius 13.5 mm, 1.5 mm of ribs per finger), **not measured on a cube yet**: a 30 mm cube should stop the fingers at 70°.
2. **Torque limit** `gripper_torque_limit` (120 = 12 %, at most ~12 N per finger; the printed racks and fingers are never given more than 25 %) during the grasp: published repeatedly until the `torque_limit` readback in `/dynamic_joint_states` matches (a single publish was lost on the real arm), abort if not within `torque_limit_timeout_s`; restored to `gripper_torque_restore` only after the gripper has opened. Skipped on mock hardware; on the real arm a missing interface aborts unless `torque_limit_required` is false.
3. **Two-speed close**, with contact detection on the way: fast (`close_fast_speed_deg_s`) from `open_deg` down to `expected + contact_window_deg + close_slow_lead_deg` (92° for 30 mm), where no contact can count anyway, then slow (`close_speed_deg_s`) through the whole window down to the floor (`soft_grasp.close_ramp`). The slow part is sent in 1° pieces with explicit velocities (`ramp_trajectory`) so the controller's cubic segments are straight lines there and the last piece ends at rest exactly at the floor without overshoot (positions-only inner points made the mock controller dip below the floor). Only samples of the slow part train the contact baseline (`ContactDetector.baseline_below_deg`): the larger tracking lag of the fast part would make a contact show late. Sign: the controller lag (commanded − measured) goes *negative* when the jaws are blocked (free closing on the parallel gripper: −2.6° at 13°/s). The detector uses `measured − commanded` above its running free-closing baseline > `contact_lag_deg` for `contact_samples` samples (optionally load). A contact above `expected + contact_window_deg` (expected 70° for 30 mm) means something wider is between the jaws: freeze, open, back off, retry (`grasp_retries`) or abort. A contact inside the window moves the command to max(floor, contact − `squeeze_deg`). Note: with the floor this close to the cube the lag barely moves, so the held decision does not rely on it.
4. **Held or not**, standing at the final command `c` after `grip_settle_s`: **held** if the jaws stopped above `c + empty_deadband_deg + held_angle_margin_deg` (a little above the floor) or the current averaged over `current_window_s` is ≥ `held_current_ma`; **empty** if at or below `c + empty_deadband_deg + empty_angle_tol_deg` with current < `empty_current_ma`; anything else is **uncertain** and treated as not held. The same check runs again after the lift. While the cube is held, until the release, a second check runs at 20 Hz, idle or moving (`soft_grasp.lost`): jaws that closed more than half of the way from the held angle to where empty jaws stop, with the current below `held_current_ma`, for `drop_confirm_s` without a break, mean the cube fell out (seen with the old jaws: 110 mA held, 6 mA after). The arm stops, PlaceCube fails in the running phase with `dropped cube_<k>: ...`, `held` goes back to null and `~/state` carries `dropped` until the next pick.

**What the gripper can feel** (`grip_sense.py`, a pure model; the pick node does not act on it yet). The pinion (r = 13.5 mm) turns torque into force directly, so the servo's own readings say something about the object:

| quantity | how | from |
|---|---|---|
| width | 0.4712 mm per degree − 3 mm of ribs, extrapolated to zero force | design; encoder step 0.04 mm |
| force per finger | at most 1.09 N per 1 % load, after subtracting the free-running load (2 % friction + 1 % per 3 deg/s) | servo data sheet and design, **ideal: friction in the racks is not in it, never measured** |
| free-running load | 4.0 % at 5 deg/s, 6.2 ± 0.5 % at 13 deg/s, the same over the whole travel; top speed 32 deg/s at a 12 % torque limit, 70 at 25 % | measured on the empty gripper, 2027-01-02 |
| gripper's own stiffness | ~53 N/mm of gap, finger on finger | measured standing still, three runs alike; rough (4 encoder ticks), force scale as above |
| stiffness of the object | slope of gap against force over small squeeze steps, minus the gripper's own give | limits: classes soft < 4, hard > 40 N/mm are first guesses |

Objects much stiffer than the gripper (wood, metal) cannot be told apart: both read "hard". At 12 % the cube is held with at most ~12 N, and the 1.5° of squeeze gives ~6 N on a rigid object. The model recovers width within 0.3 mm and the right class from synthetic objects (`test_grip_sense.py`); no real object has been measured with it.

Mock hardware has no contact and no deadband: without `sim_contact_deg` a pick ends cleanly "not held" (jaws at the floor = empty); with it, the measured angle is replaced by max(actual, `sim_contact_deg`).

## Motion and safety

- **Direct joint trajectories, not MoveIt, for every move.** MoveIt knows neither the table height nor the cubes, Pilz cannot plan the gripper, and the grasp needs constraints pick_ik does not express (gap midpoint, closing direction, roll limit). Straight joint-space moves timed from the largest joint change were reliable on this arm (2026-11-21), and direct goals make the contact stops (cancel → the controller holds) and the gripper preemption simple.
- **Clearance**: every transit segment is sampled against the table model (convex hulls of every link mesh and the wrist camera, `table_z` from `so101_kinematics.yaml`) plus a carried cube; the lowest point must stay ≥ `transit_clearance_mm` (cubes are 30 mm tall). Leaving or reaching a low pose only requires not going lower. Candidates: direct, via a pose `via_height` above the target, via a raised current pose; none clear → abort without moving.
- **Limits**: every arm goal is checked against the planning limits and |wrist_roll| ≤ `roll_limit_deg` before it is sent; IK bounds keep the roll inside as well.
- **Speeds** are parameters (`transit_speed`, `approach_speed`, `descend_speed`, `lift_speed`, gripper `close_speed_deg_s` / `open_speed_deg_s`).
- **Cancel** (Ctrl-C in the CLI, or cancel the goal): active controller goals are canceled, so the joints hold where they are; the gripper is never opened by a cancel. One goal at a time; others are rejected while busy.
- The gripper opens only in: approach (during the move to the hover, from a pose where the open jaws clear the table by 2 cm, along a path checked for every jaw angle), a miss at the bottom (after "not held"), release, and the `open_gripper` service.

## Perception adapter (`cube_tracker.py`)

`CubeTracker.get(cube_id, since)` → `CubeEstimate(centre, yaw, stable, spread_mm, yaw_spread_deg, age_s, count)` is the only place the node reads perception. `cube_source`:

- `tracked`: `/cubes/tracked`, the detector's temporal filter (score ≥ 0.5 = stable, spread from the covariance, stamp = last image the cube was seen in). Stable for the node also needs `obs_min_fresh` new stamps after `since`; if the filter still lags (old far-view observations in its window), `obs_min_count` fresh **per-frame** observations (`/cubes/detections`) that agree count as stable with their own median. (Until 2026-11-22 this fallback used the filter's own outputs, which agree on the old view right after a move.)
- `detections`: `/cubes/detections`, the node's own median window (`obs_*`), by image time.
- `auto` (default): tracked for a cube the filter reported in the last 2 s, else detections.

`CubeTracker.fresh(cube_id, since, min_count, max_spread_mm)`: per-frame observations taken after `since` only (None if there are none); the close-up refinement uses it.

## Tests

```bash
cd so101_manipulation && python3 -m pytest -q test          # no ROS graph needed: geometry, soft grasp, close ramp, search views, overview coverage, adapter, timing, torque hook, params, clutter, refine replay
export ROS_DOMAIN_ID=42                                       # mock integration test, see its docstring
ros2 launch so101_moveit_config demo.launch.py rviz:=false &
python3 test/smoke_mock.py                                    # miss, pick_place, search, reach, cancel, overview, memory, far, far40, near, near11, refine, clutter, clutter_refuse
```

- `test/test_refine_replay.py`: the real detector on the real rest-pose frames (`~/so101_data/cubes/20261122`, skipped without them), the far view, then a close-up moved by 0-15 mm, through the detector's filter and the adapter: the close-up follows the close view within 1 mm in < 0.5 s; the old adapter's fallback kept the far position for 5-9 mm.
- `test/test_clutter.py`: the jaw meshes against a neighbour 4.7 cm away on each side, the closing direction that turns away from it, the smaller opening, the refusal message, the real K2/K4 positions from those frames (4.9 cm apart), the place check (placed cube, release opening).

`test/smoke_mock.py` starts its own FAKE cube publisher(s) (one per cube; `fake_cube_publisher`: `/cubes/detections` and `/cubes/tracked`, frames ignored (not published) while the arm moves, optional field-of-view cone, `fov_check` through the fisheye model, far-view bias) and node per scenario, and refuses to run on domain 0 or on real hardware.

## Files

| File | Content |
|---|---|
| `so101_manipulation/pick_place_node.py` | action server, phases, parameters (`PARAMS`) |
| `so101_manipulation/grasp.py` | grasp IK, closing options, reach, view poses, fisheye visibility / coverage, overview and aimed views, search order |
| `so101_manipulation/clutter.py` | other cubes as obstacles: hand footprint from the jaw / camera meshes, clearance, accept check for the planner, smaller openings, refusal message |
| `so101_manipulation/soft_grasp.py` | floor, contact detector, two-speed close ramp, hold target, held / empty |
| `so101_manipulation/timing.py` | per-phase timer |
| `so101_manipulation/push.py` | `so101_push`: slide a cube to a point without gripping it |
| `so101_manipulation/grip_sense.py` | width, force and stiffness of the held object from the gripper angle and load (model and numbers; below) |
| `so101_manipulation/touch.py` | `so101_touch`: feel for a surface without a camera (below) |
| `so101_manipulation/reach_map.py` | offline reach map with the planner (`python3 -m so101_manipulation.reach_map`), the `~/reach` publisher |
| `config/reach.yaml` | the reach table `~/reach` publishes |
| `so101_manipulation/kinematics.py` | FK from the URDF + `so101_kinematics.yaml`, mesh hulls, table clearance (no ROS) |
| `so101_manipulation/motion.py` | trajectories to the controllers, limit and floor checks, lag / current / torque-limit state |
| `so101_manipulation/cube_tracker.py` | perception adapter |
| `so101_manipulation/hooks.py` | gripper torque limit (publish until the readback matches) |
| `so101_manipulation/cli.py`, `fake_cube_publisher.py` | `so101_cube` CLI, mock cube |
| `config/pick_place.yaml` | every parameter with its default (kept equal to `PARAMS` by `test/test_params.py`) |

## Open points (real arm)

- **Tilted grasps (2026-11-22) have run on mock only.** Unknown on the real arm: the servo sag with the arm stretched to 40+ cm (the hover trim corrects it at the hover, the descent reuses the bias), whether the shoulder_lift lag still shows a jaw landing on a paper cube when the descent is mostly horizontal, how a paper cube behaves when the jaw pads meet it at up to `max_close_elev_deg` (20°) out of the horizontal, the camera's close-up view from a leaning hover, and placing a tilted hold. Start with `hover_only` picks at 34-38 cm.

- **The parallel gripper has run empty on the real arm (2027-01-02), no grasp yet.** Not measured: the contact angle on a cube, the force at a torque limit, and the contact thresholds on an object (scaled from the old jaws). The tool is ~9 mm longer and heavier (the elbow rests ~1° below its command), so `table_z` and the fast-pick bias need a new check before the first descent. The wrist camera is off the arm: it needs a new hand-eye calibration, and because the hand is bolted on turned by 180°, the views that look with it (`wrist_roll` −85°) must be turned too. Results dated before 2027 in this file are the old jaws'.
- `grasp_tip_height` 6 mm with `table_z` known to ~2.4 mm rms: both finger tips are the lowest points of the hand.
- The descent contact thresholds come from the toy grasp; a paper cube may give a weaker shoulder_lift lag when a jaw lands on it.
- Close-up visibility of the cube at the hover with the jaws open, and the far/close accuracy, are from one session.
- **Close-up refinement (2026-11-22 fix) has run on mock and offline replays only.** Check on the arm with `pick k --hover-only` after an overview: the refine line should read `close-up 1: ... from 4 frames (spread x mm), shift y mm` with y the real far/near difference (it was silently ~0 before); "keeping the far one" should now carry its reason. If it says "no frame processed", the detector's motion gate (0.1 rad/s on any joint, incl. the gripper) is tripping at the hover (servo hunting); if "in none of N frames", save a wrist frame at the hover together with `/joint_states` to compare the cube's place in the image with the fisheye model (the 2026-11-22 views suggest it sits lower than the model says).
- **Clutter (2026-11-22) has run on mock and offline only.** The jaw footprint is the convex hull of the mesh points per link below a neighbour's top; the real jaws and the cubes' positions (2-3 mm) decide whether 5 mm of margin is enough. Check: two cubes 4.5-5 cm apart, `pick --hover-only` (log `clutter: ... closing along ...`), look at the jaws over the neighbour from the side, then a real pick; and a place 3 cm next to a cube is refused. Run an overview first so the node knows every cube.
- Stacking (`place --on`) has not run on mock with two cubes or on the real arm.
- Overview pose, aimed views, early view exit, two-speed close, short hover trim and continuous lift/retreat (2026-11-22) have run on mock only. The coverage is a model: the jaw silhouette is the convex hull of the meshes, the marker size and view-angle limits are estimates, and the detector's real range at the image border is untested. The overview needs wrist_roll −85° (roll limit 90°) and wrist_flex 90°.
- `search_empty_frames` 6 (~0.4 s at 15 fps) may leave a view where a small, far cube is only found in some frames; raise it if searches miss cubes that are in view.
- Hover trim with one 0.4 s move and 0.25 s settles: the measurement after 0.25 s may still be settling (stick-slip at P 16); `trim_max_iter` 2 allows one more pass.

## Parameters

All in `config/pick_place.yaml`. Lengths in m unless `_mm`, angles in degrees, speeds in rad/s on the joint that moves furthest unless `_deg_s`.

**Perception**

| Parameter | Default | Meaning |
|---|---|---|
| `cube_source` | `auto` | cube adapter: 'tracked' (/cubes/tracked, the detector's filter), 'detections' (/cubes/detections + own median window), 'auto' (tracked when it reports the cube) |
| `tracked_topic` | `/cubes/tracked` | filtered cubes (vision_msgs/Detection3DArray, score >= 0.5 = stable) |
| `detections_topic` | `/cubes/detections` | per-frame cubes (vision_msgs/Detection3DArray) |
| `obs_min_fresh` | `3` | tracked: new image stamps after the arm stopped needed for a fresh stable estimate |
| `cube_edge_mm` | `30.0` | cube edge |
| `obs_window_s` | `1.5` | observations older than this (s) are not used for an estimate |
| `obs_min_count` | `5` | observations needed for a stable estimate |
| `obs_max_spread_mm` | `3.0` | stable: every observation within this of the median centre |
| `obs_max_yaw_spread_deg` | `4.0` | stable: every yaw (mod 90) within this of the median |
| `obs_settle_s` | `0.4` | after the arm stops, wait this long before observations count |

**Search**

| Parameter | Default | Meaning |
|---|---|---|
| `search_pans_deg` | `[0.0, -25.0, 25.0, -45.0, 45.0]` | pan angles of the search views |
| `search_initial_wait_s` | `1.0` | first look for the cube where the arm is, this long |
| `search_view_wait_s` | `2.0` | wait for a stable cube at each view pose |
| `search_gripper_deg` | `68.0` | jaws nearly shut while searching (they hide less of the image); clamped to the floor |
| `search_fresh_s` | `1.0` | a stable estimate with obs_min_fresh observations from the last this many s skips the search |
| `search_empty_frames` | `6` | leave a view early once this many processed frames (/cubes/detections) after the settle did not show the cube; 0 = always wait search_view_wait_s |
| `search_aim_heights` | `[0.22, 0.26, 0.18]` | camera heights [m] tried for the first view, aimed at where the cube was last seen (the first that sees it wins) |

**Overview**

| Parameter | Default | Meaning |
|---|---|---|
| `overview_poses_deg` | `[0.0, -74.3, 41.4, 90.0, -85.0]` | overview pose(s), 5 joints each (pan, lift, elbow, wrist_flex, roll) [deg], flat list; grasp.overview_pose() |
| `overview_wait_s` | `3.0` | overview: wait at most this long per pose for fresh frames and stable tracks |
| `overview_min_frames` | `8` | overview: processed frames to see after the arm stopped |

**Grasp geometry**

| Parameter | Default | Meaning |
|---|---|---|
| `open_deg` | `119.0` | gripper opening for the approach (~53 mm gap) |
| `grasp_tip_height` | `0.006` | finger tips above the cube's bottom at the grasp; the ribs start 13.5 mm above the tips: at 11 mm they held only the top 5 mm of a 30 mm cube, at 6 mm 10 mm of it, with the table clearance of the old jaws (~5 mm) |
| `hover_height` | `0.065` | finger tips above the cube's bottom at the hover (+ the cube's height over cube_edge_mm for taller cubes) |
| `retreat_clear_m` | `0.02` | after a release the jaw tips rise this far over the released cube's top |
| `retreat_wide_open_deg` | `130.0` | ...else the jaws open this wide and lean a little to rise off the cube |
| `stack_snap_m` | `0.012` | stacking: the lower cube's top snaps to a whole cube level when this close |
| `stack_min_rise_m` | `0.01` | stacking: the lowest hover above the release height (vertical reach ends ~9 cm up) |
| `hover_min_height` | `0.05` | lowest hover tried when the hover is out of reach |
| `descend_step` | `0.01` | height step of the descent |
| `allow_tilt` | `true` | allow a tilted approach (<= max_tilt_deg) where vertical jaws do not reach |
| `max_tilt_deg` | `45.0` | largest jaw lean of the tilt sweep (far cubes lean out, near cubes lean in) |
| `tilt_step_deg` | `5.0` | lean step of the tilt sweep; the smallest lean that works is used |
| `max_close_elev_deg` | `20.0` | tilt sweep: closing direction at most this far off horizontal (jaw pads vs the cube's vertical faces) |
| `tilt_contact_joint` | `auto` | contact joint for TILTED grasps: 'auto' = the joint a push against the jaw axis deflects most (Jacobian), or a joint name; vertical grasps use contact_joint |
| `reach_file` | `""` | reach table published on ~/reach (python3 -m so101_manipulation.reach_map); '' = config/reach.yaml of this package |
| `vertical_tol_deg` | `3.0` | jaws count as vertical within this |
| `ik_tolerance_mm` | `2.0` | largest IK position error accepted |
| `roll_limit_deg` | `90.0` | /wrist_roll/ never beyond this (camera cable) |
| `min_final_clearance_mm` | `3.0` | lowest point of the hand above the table at the grasp pose |

**Close-up refinement**

| Parameter | Default | Meaning |
|---|---|---|
| `refine_max_iter` | `1` | close-up refinements at the hover (1: re-target once, no second look; second looks only confirmed, 0.1-0.2 mm) (2026-12-11) |
| `trim_tol_deg` | `0.5` | hover trim: stop when every measured arm joint is within this of the plan (0.5 deg ~ 1.2 mm at the tip; with the friction offset the trims are <= 0.6 deg) (2026-12-11) |
| `trim_max_iter` | `1` | hover trim: correction moves at most (each applies the whole measured error; one pass placed cubes within 1-5 mm) (2026-12-11) |
| `trim_max_bias_deg` | `5.0` | hover trim: largest correction added to a joint command |
| `trim_move_s` | `0.4` | hover trim: duration of one correction move |
| `trim_settle_s` | `0.25` | hover trim: wait before each measurement |
| `refine_min_shift_mm` | `2.0` | re-target when the close-up estimate moved more than this |
| `refine_max_shift_mm` | `40.0` | abort when the close-up estimate moved more than this |
| `refine_timeout_s` | `3.0` | wait this long for refine_min_obs agreeing close-up observations |
| `refine_extra_s` | `2.0` | ...and up to this much longer while the cube is seen but not yet agreed on |
| `refine_min_obs` | `4` | close-up: per-frame observations after the settle that must agree (the detector's filter still holds the far view and is not used here) |
| `refine_agree_mm` | `3.0` | close-up: every observation within this of their median (and obs_max_yaw_spread_deg) |
| `refine_look_rise_m` | `0.04` | close-up: cube in none of the frames at the hover: look again from this much higher (0 = off) |
| `refine_required` | `false` | abort when the close-up sees no stable cube (else keep the far estimate) |

**Other cubes (clutter)**

| Parameter | Default | Meaning |
|---|---|---|
| `clutter_check` | `true` | treat the other cubes the node knows (memory) as obstacles for the jaws |
| `clutter_margin_mm` | `5.0` | smallest distance between the hand (jaw / camera meshes below a cube's top + this) and another cube along the hover-descent-grasp move |
| `clutter_min_side_mm` | `8.0` | smallest opening tried when the full one hits a neighbour: jaw gap = cube + 2 x this |
| `clutter_max_age_s` | `600.0` | cubes last seen longer ago than this are not obstacles |

**Contact on the way down (arm)**

| Parameter | Default | Meaning |
|---|---|---|
| `contact_joint` | `shoulder_lift` | joint whose lag (reference - feedback) shows a contact |
| `descend_contact_lag_deg` | `1.5` | contact zone: lag rise over the moving baseline = contact |
| `free_descent_lag_deg` | `4.5` | descent above the contact zone: lag over the hover baseline that stops it (safety net) |
| `contact_warmup_s` | `0.4` | contact zone: the first part of the move learns the moving lag baseline |
| `contact_zone_speed_factor` | `0.5` | contact zone: descent speed x this (less tracking lag, more time to react) |
| `final_trim_tol_m` | `0.003` | after the descent: trim again when the tip ended higher than its goal by more than this |
| `contact_zone_m` | `0.035` | the last part of the descent (tip within this of its goal) runs with the tight contact threshold |
| `descend_lag_samples` | `15` | controller states averaged after each step |

**Soft grasp (gripper)**

| Parameter | Default | Meaning |
|---|---|---|
| `close_speed_deg_s` | `15.0` | closing ramp speed inside the contact window (and close_slow_lead_deg above it) |
| `close_fast_speed_deg_s` | `25.0` | closing speed above the contact window + close_slow_lead_deg (no contact can count there); <= close_speed_deg_s: one slow ramp from open |
| `close_slow_lead_deg` | `8.0` | the slow part starts this far above the window (the contact baseline warms up) |
| `open_during_approach` | `true` | open the jaws during the move to the hover (the path is checked for closed, half-open and open jaws) instead of before it |
| `open_speed_deg_s` | `25.0` | opening speed (release, abort); the lowered torque limit allows only ~36 deg/s (estimate) |
| `contact_lag_deg` | `1.0` | contact when measured - commanded (= -(controller lag), positive when blocked) is this far above its free-closing baseline |
| `contact_samples` | `3` | consecutive samples over the threshold |
| `contact_load_pct` | `0.0` | /load - baseline/ that also counts as contact; 0 = off |
| `squeeze_deg` | `1.5` | hold target = contact angle - this, never below the floor |
| `squeeze_mm` | `1.5` | HARD FLOOR: no gripper command below the angle of a gap of (the cube's width between the jaws) - this (30 mm -> ~66.9 deg); the closing ramp ends there |
| `contact_window_deg` | `14.0` | contact must lie within expected +- this, else abort |
| `gap_zero_mm` | `-3.0` | jaw gap at 0 deg between the finger ribs (1.5 mm each, from 13.5 mm above the tips); the flat tips are 3 mm wider |
| `gap_per_deg_mm` | `0.4712` | jaw gap per degree (both fingers, pinion radius 13.5 mm), linear; by design, not measured yet |
| `empty_deadband_deg` | `0.56` | empty jaws stop this far above the command (servo deadband; old jaws: command 11.48 -> 12.04 deg) |
| `held_angle_margin_deg` | `0.25` | held: measured > command + empty_deadband_deg + this |
| `empty_angle_tol_deg` | `0.15` | empty: measured <= command + empty_deadband_deg + this (and low current) |
| `held_current_ma` | `22.0` | held: or the gripper current at/above this (real arm: 7-12 mA empty; finger on finger 20 mA at 7 % load, 30 at 9 %) |
| `empty_current_ma` | `16.0` | empty: current below this |
| `current_window_s` | `0.3` | the current is averaged over this |
| `drop_confirm_s` | `0.25` | a held cube counts as dropped after the jaws read lost for this long |
| `grip_settle_s` | `0.4` | wait after the close before judging the grip |
| `hold_ramp_s` | `0.15` | time to move the command to the hold target |
| `grasp_retries` | `1` | retries after a contact outside the window |
| `sim_contact_deg` | `NaN` | MOCK ONLY: pretend a cube blocks the jaws at this angle (NaN = off); refused unless robot_description uses mock_components |
| `gripper_torque_limit` | `120.0` | gripper torque limit during the grasp, 0.1 % units (120 = 12 %: at most ~12 N per finger, `grip_sense.py`); <= 0 = do not touch it |
| `gripper_torque_restore` | `250.0` | torque limit restored after the gripper opened; must equal the gripper's ceiling in so101.ros2_control.xacro (the readback is compared) |
| `torque_limit_topic` | `/gripper_torque_controller/commands` | std_msgs/Float64MultiArray command topic |
| `torque_limit_timeout_s` | `3.0` | abort when the torque_limit readback does not match within this |
| `torque_limit_required` | `true` | abort when the torque limit interface is missing (skipped on mock hardware) |

**Place**

| Parameter | Default | Meaning |
|---|---|---|
| `release_gap` | `0.002` | release this much above the surface (contact stops earlier) |
| `stack_max_age_s` | `60.0` | the cube to stack on must have been seen this recently |

**Motion / safety**

| Parameter | Default | Meaning |
|---|---|---|
| `transit_speed` | `0.9` | rad/s, transit |
| `approach_speed` | `0.45` | rad/s, re-targeting at the hover |
| `descend_speed` | `0.4` | rad/s, descent above the contact zone (inside it: x contact_zone_speed_factor) |
| `lift_speed` | `0.45` | rad/s, lift / retreat |
| `min_move_s` | `0.8` | shortest move |
| `settle_s` | `0.3` | pause after each move |
| `transit_clearance_mm` | `45.0` | lowest point (arm, camera, carried cube) above the table on transits; cubes are 30 mm tall |
| `via_height` | `0.12` | tip height of the via pose above a target |
| `table_z` | `NaN` | table surface in base_link; NaN = so101_kinematics.yaml |

## Picking with the top camera alone

`ros2 launch so101_perception top_camera.launch.py cubes:=tags` and `ros2 launch so101_manipulation pick_place.launch.py camera:=top` (`config/pick_place_top.yaml`): no wrist camera, no close-up at the hover. Real arm, 2026-12-22: 3 of 3 picks, cubes landed 5-9 mm from the target as the same camera sees it.
