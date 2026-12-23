# so101_dashboard

A local robot monitor for the SO-101: one window for watching autonomous runs and starting tasks. It is a C++ ROS 2 node drawn with [raylib](https://www.raylib.com/) and [Dear ImGui](https://github.com/ocornut/imgui), with no Qt and no browser.

![Dragging a cube while the real arm picks another one](../docs/media/2026-12-23-dashboard.png)

```bash
ros2 launch so101_moveit_config demo.launch.py use_mock_hardware:=false camera:=true rviz:=false dashboard:=true
ros2 launch so101_dashboard dashboard.launch.py    # next to a stack that is already running
```

## Panels

Every panel can be hidden and shown again: the **View** menu, the panel names in the menu bar, **F1–F6**, or the panel's close button. Panels dock anywhere by dragging their tab. *View → Reset layout* brings the default arrangement back.

| Key | Panel | Shows | From |
|---|---|---|---|
| F1 | **3D VIEW** | The URDF posed from the joint states, the table (solid, with a 5/10 cm grid, distance rings and the base footprint), soft shadows under the cubes and the gripper, joint labels, the camera field of view (thin), the cubes by state (see [Cubes in the 3D view](#cubes-in-the-3d-view)). While a task runs: the plan's goal pose as a ghost and the tool path. Cube pick and place: click a cube to select it, the reach band on the table, the place target as a ghost cube, and a popup with the PICK / PLACE / STACK buttons (see below) | `/robot_description`, `/joint_states`, TF, `/wrist_camera/fov`, `/cubes/markers`, `/cubes/tracked`, `/display_planned_path`, `/cube_pick_place/reach` |
| F2 | **CAMERA** | Any `sensor_msgs/CompressedImage` topic, chosen from a list. Hidden, it unsubscribes and decodes nothing | the wrist camera; `/wrist_camera/cubes/compressed` for the cube detector's view |
| F3 | **TASKS** | Task buttons, status (with the pick/place phase and its detail), STOP, LOOK and the arm poses; the *CUBES* section: pick node, camera, the held cube, PICK / PUSH / FAST / KNOCK OVER or PLACE / STACK; planner, speed and CALIBRATE FAST under *settings* | `move_group` (`MoveGroup` action), the trajectory controllers, `/pick_cube`, `/place_cube`, `/cube_pick_place/overview`, `/cube_pick_place/state` |
| F4 | **TASK LOG** | Results of past tasks, newest first. Hover a result for the whole message and, for a pick or place, every phase with its start time | |
| F5 | **JOINTS** | Per joint: position, velocity, load, current, temperature, voltage. Right-click a column header to hide or show columns (a *TREND* sparkline column is hidden by default) | `/joint_states`, `/dynamic_joint_states` |
| F7 | **QUEUE** | Task steps run one after the other (see [Queue](#queue)) | |
| F8 | **TOP CAMERA** | A second camera panel, beside CAMERA: the fixed scene camera (`top_camera:=true`) by default, any image topic from the list. Cubes and clicks as in the 3D view | `/top_camera/image_raw/compressed`, `/top_camera/camera_info`, `/top_camera/cubes/tracked` |
| F6 | **PLOTS** | One metric for all joints over 10, 30 or 60 s; click a joint in the legend to hide it; *pause* freezes the plot | the same |
| | status bar | Link state, `/joint_states` rate, camera rate, `ROS_DOMAIN_ID`, clock | |

The 3D view also checks its own forward kinematics against TF at the gripper frame (`FK/TF … mm`). It should read 0.0.

## Tasks

| Task | Does |
|---|---|
| SHOW | Runs `so101_bringup`'s `so101_showcase.py --go` (two loops): **fast** moves, and it does not see people. A second click within 3 s starts it; greyed out while a cube is held |
| UNFOLD | Runs `so101_bringup`'s `so101_ready.py`: out of the folded rest, elbow first |
| LIFT | Runs `so101_bringup`'s `so101_lift.py`: the hand straight up 4 cm, without MoveIt. For a hand resting on the table, which MoveIt sees inside the table and will not plan from |
| ZERO, REST, READY | The SRDF named states of `arm`, planned and executed by `move_group` |
| OPEN, CLOSE | The `gripper` named states |
| STOP, or Esc while a task runs | Also in the status bar, so it is there with the TASKS panel closed. Cancels the MoveIt goal and every goal on the trajectory controllers, and stops a running script: the arm holds where it is |
| TORQUE OFF / ON | All servos limp or holding (`so101_hardware` torque switch). OFF stops any motion first and needs a second click within 3 s: support the arm. ON holds the present pose and restarts the trajectory controllers. Tasks are disabled while the torque is off |

| PICK K*n* | `so101_manipulation`'s `/pick_cube` (`PickCube`, `cube_id` "*n*"): find the cube with the wrist camera, grasp it, lift it. Feedback phases (search, approach, refine, descend, grasp, verify, lift) show live in the status |
| PLACE AT x, y | `/place_cube` (`PlaceCube`) at the clicked table point, with the cube's yaw from the slider (or *any yaw*: NaN, the smallest wrist roll change). Phases carry, descend, release, retreat |
| STACK ON K*m* | `/place_cube` with `on_cube_id` "*m*": on top of that cube, with its yaw. Three-level towers built on the real arm; from the third level the hand leaves with the jaws wide open and a small lean |
| FAST K*n* → (x, y) | with a cube selected, a click on the table sets the target (a rose ghost cube and a line from the cube): runs `so101_manipulation`'s `so101_fast_pick` — LOOK, then pick and place in one ~3 s chain. No close-up, hover trim, contact watch or clutter check: a clear table only. A grip caught across an edge is put back and retried once |
| PUSH K*n* → (x, y) | The same target, but the cube is slid there over the table without being gripped (`so101_push`), around other cubes, and corrected with the camera; ~15–30 s. Its yaw ends along the last push |
| KNOCK OVER | runs `so101_topple` for the stack that holds the selected cube: closed-jaw sweeps through every level from the top down, along the chosen direction (*mid*: sideways toward the middle of the table, so the cubes stay in reach; *out*, *in*, *left*, *right*), then again for what still stands. *top only* sweeps the top level once: on a single cube it nudges it out of a cluster |
| LOOK | `/cube_pick_place/overview` (`std_srvs/Trigger`): the arm to a pose where the camera sees the table. Greyed out when the pick node does not offer the service |

Scripts (UNFOLD, LIFT, FAST, KNOCK OVER) are read as they run: their last output line is the live status detail and the result in the TASK LOG (e.g. `OK | at cube 0.99s | ... | done 3.06s`, or why it did not start). One task runs at a time. Named states are read from `so101_moveit_config/config/so101.srdf`. The planner (Pilz PTP or OMPL RRTConnect) and the velocity and acceleration scaling apply to the next task.

## Queue

Steps typed like the CLI, one per line: `pick 52`, `place 20 -18 [yaw]`, `stack 57`, `fast 53 17 6`, `push 53 17 6`, `knock 51 [mid|out|in|left|right] [top]`, `look` (cm, deg). The **+Q** buttons next to PICK, PLACE AT, STACK ON, FAST, PUSH and KNOCK OVER add the step for the present selection; *+ place there* adds a place at the last table click. **RUN** starts the first step not done yet, **PAUSE** lets the running step finish and starts nothing new, a failed step stops the queue with its result (fix it, then **RESUME**). Steps can be moved up and deleted; *save* / *load* use `~/.local/state/so101_dashboard/queue.txt` (plain lines, `#` comments). The queue runs with its panel closed.

## More cube tools

- **TASK LOG → PHASES:** each pick / place phase (or the `| step 1.23s` marks a helper script prints) as a coloured bar; hover for the phase and its time.
- **3D VIEW → pickability:** a ring under each cube on the table by its nearest neighbour: green ≥ 6 cm, amber 4–6 cm (depends on the closing direction), red < 4 cm (the pick node's clutter check will likely refuse; *KNOCK OVER* with *top only* nudges a cube out).
- **KNOCK OVER preview:** while its controls are hovered, the 3D view draws the sweep (down beside the stack, across, up).
- **CAMERA → click a cube:** on the wrist camera topics the cubes are put into the image (`/wrist_camera/camera_info`, equidistant fisheye, TF) and labelled; a click selects the nearest one within 40 px, the selected one is ringed.
- **TOP CAMERA → the same clicks as in the 3D view:** on the top camera topics (pinhole, `/top_camera/camera_info`, TF) each cube is drawn as an outline where the detector reads it (an outline beside its cube means the calibration is off). Click a cube to select it, the table for a place, push or fast target; the green lines are the place band, and the table point under the mouse is shown. Without a wrist camera the CAMERA panel shows this image too, and the cubes come from `/top_camera/cubes/*` while nothing publishes `/cubes/*` (named in the CUBES section).
- **Warnings**, also in the status bar: *DROPPED K<n>* when the pick node reports that the held cube fell out (until the next pick); *TOP CAMERA MOVED?* when it reads the last cubes put down more than 15 mm (mean of 2-3) from where the arm put them. The tooltip of *top camera* in the CUBES section shows that offset.
- **CALIBRATE FAST** (under *settings*): `so101_fast_pick --calibrate`, the arm's static error over 12 table points 5 cm up (~1 min); FAST adds it to its commands.

## Drag and drop

Press on a cube in the 3D view or on the top camera image, drag it to where it should go, let go: the arm picks it up and puts it there. Let go over another cube, and it is stacked on it.

- With **Shift** held at the release the cube is pushed there over the table instead, without being gripped (`push 53 24.7 -11.7`, see PUSH above); its ghost is amber.
- While dragging, a ghost cube shows the target: rose where the cube can go, red where it cannot (out of the place band; the reason is written at the mouse). Letting go on red, outside the view, or less than 2 cm from where the cube stands does nothing. **Esc** cancels the drag.
- A drop adds two steps to the [queue](#queue) (`pick 53`, then `place 24.7 -11.7` or `stack 57`) and starts it. More cubes can be dragged while the arm works: they wait their turn as faint ghosts.
- **The arm starts moving when the mouse button is released.** STOP, or Esc while a task runs, stops it and the queue with it.
- A drag is refused, with the reason, while the torque is off, another task runs, a cube is held, or the queue has typed steps left. When a pick or place fails the queue stops; the next drag starts afresh.
- It is the careful pick and place (`/pick_cube`, `/place_cube`), with its clutter check, not FAST.

## Pick and place a cube

Start the pick node next to the stack (`ros2 launch so101_manipulation pick_place.launch.py`, see [so101_manipulation](../so101_manipulation/README.md)); *pick node ready* in the TASKS panel says both action servers are there.

1. **Select:** click a cube in the 3D view. It gets a glowing outline and a *SELECTED* label, and a popup in the corner of the view away from it shows its position, its distance from the base axis and **PICK K*n***. A click on the table then sets where it goes (**PUSH**, **FAST**). Esc, or a second click on the cube, deselects.
2. **Pick:** PICK K*n* (popup or TASKS panel). The status line shows the phase and the node's detail; STOP cancels the goal (the arm stops where it is, the gripper is left as it is) and stops the trajectory controllers. PICK is disabled while a task runs, while the torque is off and while a cube is held.
3. **Choose where:** while a cube is held the reach band on the table brightens and narrows to the *place* band. It comes from the pick node's reach table (`/cube_pick_place/reach`, latched: per pan from −60° to +60°, the radii where some cube yaw / every cube yaw can be grasped, and where a held cube can be put down with vertical jaws), interpolated between the pans. With nothing held: the *every yaw* pick band drawn clearly, the *some yaw* band fainter (it reaches 43 cm with leaning jaws). Held: only the place band (12–32 cm at pan 0); a table without place columns shows the pick band as before. Without the topic (older pick node) it is the fixed 15–29 cm ring. Click the table inside it: a ghost cube marks the target and the popup shows **PLACE AT x, y** with the yaw slider. A click outside the place band (or the ring) is refused with a message that gives the band at that pan; so is a stack target (a cube) outside it. Clicking another cube instead offers **STACK ON K*m***.
4. **Place:** PLACE AT (or STACK ON). The held cube is drawn in the jaws; after the release it stays where it was put (faint) until the camera sees it there.

**Held cube.** The dashboard keeps its own record from the action results: a successful pick holds the cube; a successful place, a place stopped after the release (*retreat*) or refused because nothing is held, and a pick that failed before the grasp or lost the cube clear it; a pick stopped during the lift keeps it as *maybe*. *forget* in the TASKS panel drops the record (nothing moves). When the pick node publishes its own state (`/cube_pick_place/state`, latched `std_msgs/String` JSON with `busy` / `state` and `held` or `holding`: a cube id, an object with `cube`, or null), that is used instead, and the record falls back to the dashboard's own when the topic disappears.

## Controls

- **3D view:** drag to orbit, right drag to pan, wheel to zoom, double-click to reset. Dragging a cube moves it ([drag and drop](#drag-and-drop)). A **click** (left button, less than 4 px of mouse travel) selects a cube; while a cube is held it picks the place target (table) or the stack target (another cube). *labels* and *scanlines* toggle the overlays.
- **F12** or `kill -USR1 <pid>` saves `so101_dashboard.png` into the working directory.
- **F9** starts and stops a recording of the window (30 fps H.264, needs `ffmpeg`): `~/Videos/so101_dashboard_<time>.mp4`.
- `SO101_DASHBOARD_HEADLESS=1920x1080` draws into a hidden window of that size, on the GPU, for recordings that leave the desktop alone. It still needs an X display.
- Layout, open panels and table columns are saved in `~/.local/state/so101_dashboard/imgui.ini`.
- `SO101_DASHBOARD_TITLE` sets another window title (a test instance next to the real one).
- **Test hook** (it can move the arm: mock tests and scripted recordings only): with `SO101_DASHBOARD_TEST=1` the dashboard takes GUI actions as `std_msgs/String` on `/so101_dashboard/test`: `click_world x y z` (a click where that base_link point shows on screen, through the same ray picking), `click_view u v` (fractions of the view), `click_camera x y z` (the same on the top camera image), `pick`, `place`, `stack`, `yaw <deg>`, `look`, `fast`, `push`, `knock [dir] [top]`, `drag_world <cube> x y z` (that cube, dropped where this point shows on screen), `stop`, `shot <file.png>`, `rec <file.mp4>`, `rec stop`, a scripted mouse and keys that go through the normal input (`mouse x y [s]`, `mouse_down`, `mouse_up`, `mouse_wait s`, `key esc`, `shift 1`), `perf` (logs the frame rate and the mean frame and 3D view times). `SO101_DASHBOARD_UNCAPPED=1` turns vsync and the 60 fps cap off, to measure.

### Cubes in the 3D view

Each cube is a 30 mm box in the colour of its printed sheet (K0 pink, K1 blue, K2 green, K3 peach, K4 lilac, K5 magenta; the same values as the detector's markers), with a marker-like pattern on its top face and its id label. Its pose is smoothed (~150 ms to a new position or yaw, the shorter way round the 90° symmetry), so detector updates and moves by hand slide instead of jumping; a new cube fades in. The state decides the style:

| State | When | Drawn |
|---|---|---|
| **live** | `/cubes/tracked` says it was seen < 1.5 s ago (`header.stamp` = the last image it was in) | solid, label with x, y (and the height for a cube on a stack) |
| **remembered** | in the tracker's memory but not seen for ≥ 1.5 s (also while the arm moves: the detector skips those frames) | translucent ghost, fading over the 30 s memory, *last seen N s ago* |
| **held** | the held cube (`/cube_pick_place/state` `held`, or the dashboard's own record) | in the jaws: the gap midpoint between the fixed jaw tip (`gripper_frame_link`) and the moving jaw tip (its mesh vertex farthest from the joint), the gap capped at its width closed on a cube, 4 mm behind the tips (the grasp puts the tips 11 mm above the cube's bottom); tilted with the gripper. Its table position is not drawn |
| **placed** | the held cube was released during a place | where the jaws let it go (z snapped to the table or a stack level), then at the PlaceCube result's `placed_position`; faint, *placed, not seen yet*, until a detection newer than the release lies within 2 cm (then the detector's estimate takes over) or detections elsewhere persist for 4 s (moved by hand, or the place went wrong) |

A dashed outline means the track is not stable (`score` < 0.5), a `~` the same in the label. Cubes are drawn at the detector's z, so a cube on a stack sits on the one below. Cubes only in `/cubes/markers` (a detector without `/cubes/tracked`) still show, live while the marker is opaque.

### How the click finds its target

The mouse position (in render-texture pixels) becomes a ray from the 3D camera (`GetScreenToWorldRayEx`). Every cube box as drawn (except the one in the jaws) is tested in its own frame (the ray turned by −yaw about the cube centre, then an axis-aligned box 1.3× the edge), the nearest hit wins. Otherwise the ray meets the table plane at the height the grid is drawn at (the URDF `table` link's top = `table_z`).

## Build

The first build downloads raylib 5.5, Dear ImGui 1.92.9 (docking), rlImGui and ImPlot 1.1 at pinned commits (CMake `FetchContent`, see [`CMakeLists.txt`](CMakeLists.txt)). They need the X11 and OpenGL development headers (`libx11-dev`, `libxrandr-dev`, `libxinerama-dev`, `libxcursor-dev`, `libxi-dev`, `libgl-dev`). raylib brings its own GLFW.

```bash
cd ~/so101_ws && colcon build --packages-select so101_dashboard
```

| Path | Content |
|---|---|
| `src/main.cpp` | Window, docking layout, render loop; ROS spins on a background thread |
| `src/ros_link.*` | Subscriptions and the shared `State` (mutex-guarded) |
| `src/recorder.*`, `src/virtual_mouse.*` | F9 recording through `ffmpeg`; the test hook's mouse and keys |
| `src/robot_view.*` | 3D view: URDF and STL loading, forward kinematics, rim-light shader, table and shadows, cube states and smoothing, click picking, reach band, place ghost, popup, test hook |
| `src/camera_view.*` | Camera panel |
| `src/tasks.*` | `TaskRunner`: MoveIt goals, scripts, PickCube / PlaceCube goals, LOOK, held-cube record, STOP |
| `src/pick_place_ui.*` | Drag and drop, PICK / PLACE / STACK buttons and checks, shared by the popup and the TASKS panel's CUBES section |
| `src/panels.*` | Joints, plots, tasks, task log and status bar panels |
| `src/layout.*` | Menu bar, panel visibility (F1–F6, saved), dock space and default layout |
| `src/theme.*` | Colours, style, font |
| `fonts/` | [Share Tech Mono](https://fonts.google.com/specimen/Share+Tech+Mono), SIL Open Font License ([`OFL.txt`](fonts/OFL.txt)) |
