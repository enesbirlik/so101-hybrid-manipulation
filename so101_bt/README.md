# so101_bt

Behavior Tree orchestration of the SO-101 skills, on [BehaviorTree.CPP 4](https://www.behaviortree.dev/).
This is where the research question of the project lives: when should control pass from the classical
pipeline to a learned policy ([experiment plan](../docs/research/experiment-plan.md))?

## Status

| Tree | Condition | State |
|---|---|---|
| `trees/pick_place_classic.xml` | C, classical only | runs end to end in the MuJoCo sim |
| `trees/sort_table.xml` | cubes to one zone, socks to another, by camera and touch | runs end to end on the simulated servos with a fake table |
| learned-only tree (ACT / SmolVLA leaf) | L | planned |
| hybrid tree with a handover trigger | H | planned |

## Leaf nodes

Each leaf wraps one ROS 2 interface of `so101_manipulation` and never blocks: it sends its request in
`onStart()` and returns `RUNNING` until the answer is in. Halting a leaf cancels its goal.

| Node | Calls | Ports |
|---|---|---|
| `Overview` | service `/cube_pick_place/overview` | in `prefer`, `timeout_s`; out `cube_id`, `cube_count`, `cubes_json` |
| `PickCube` | action `/pick_cube` | in `cube_id`, `timeout_s`; out `failed_phase`, `message` |
| `PlaceCube` | action `/place_cube` | in `x_cm`, `y_cm` or `on_cube_id`, `timeout_s`; out `failed_phase`, `message` |
| `LookTable` | action `/table_sort/look` | out `object_id`, `table_clear`, `holding`, `message` |
| `PickObject` | action `/table_sort/pick` | in `object_id`; out `outcome`, `message` |
| `PlaceObject` | action `/table_sort/place` | in `zone` (empty: by what it is); out `outcome`, `message` |
| `CallTrigger` | any `std_srvs/Trigger` | in `service`, `timeout_s`; out `message` |

`RosActionNode<ActionT>` in `include/so101_bt/ros_nodes.hpp` is the base for action leaves: a new
action needs `setGoal()` and `onResult()` only.

## Run

The runner ticks the tree and spins the ROS node in one thread (tick, `spin_some`, sleep), so
callbacks never race the tree.

```bash
# needs the pick_place action server (and the arm or the sim) running
install/so101_bt/lib/so101_bt/so101_bt_run -set place_x_cm=18 -set place_y_cm=12 [-set cube=1]
```

- `-set key=value` puts a value on the blackboard (`place_x_cm`, `place_y_cm` required; `cube` optional).
- Every transition prints to the console; a `.btlog` goes to `~/so101_data/bt/` for replay in
  [Groot2](https://www.behaviortree.dev/groot/), which can also attach live on port 1667
  (`-groot-port 0` turns it off).
- A cube that falls out on the way is looked for and picked again (once); any other failed place is tried again
  with the cube still in hand. Real arm, 2026-12-22, jaws opened on purpose during the carry: SUCCESS after 39 s.
- Ctrl-C, SIGTERM or a closed terminal (SIGHUP) halts the tree, which cancels the running goal. While a goal runs its leaf publishes the goal's id on `/goal_heartbeat` at every tick; `table_sort` cancels a goal whose heartbeat stops, e.g. because the runner was killed.

In the sim (`ROS_DOMAIN_ID=42`, mock hardware with `sim_servo:=true`, `so101_sim` world, detector,
`pick_place.launch.py`) the classical tree succeeded twice in a row, 24.7 s and 25.8 s per pick and place.

## Tests

`colcon test --packages-select so101_bt`: every tree in `trees/` loads with the registered nodes
(names and ports checked), and `Overview` chooses cubes as the trees expect.
