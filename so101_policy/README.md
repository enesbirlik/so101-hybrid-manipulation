# so101_policy

Phase 6: demonstration data for a learned (ACT) policy.


> **Gripper change (2027-01-01).** The demos, checkpoints and success rates below are from the old jaws. Their gripper angles mean something else on the parallel gripper (an "open" 29° is a 10.7 mm gap there): do not run an old checkpoint on it. The takeover planner and the watch use the new hand's angles; they have passed their unit tests only.

## Automatic demonstrations

There is no leader arm. Demonstrations come from the classical fast pick-and-place chain
(`so101_fast_pick`). It moves one cube to random free points in the place band, and each move is one
episode:

```bash
# stack running (demo.launch.py, real hardware, camera, cubes:=tags)
ros2 run so101_policy so101_record_demos 54 --episodes 50 --scale 1.5
```

- **Recording window:** from the moment the chain has seen the cube at the LOOK pose until the hand has risen off the placed cube.
- **Sampled at 15 Hz:**
  - measured joints (`state`)
  - trajectory-controller references (`action`, what the controllers command)
  - every camera in `--cameras`
- **Successful episode:** the chain reported OK and the placed cube was seen within `--max-err-mm` of the target.
- **Output:** raw episodes in `~/so101_data/demos/raw/<session>/`.

Convert a session to a LeRobot dataset with the LeRobot venv:

```bash
env -u PYTHONPATH ~/.venvs/lerobot/bin/python so101_policy/scripts/to_lerobot.py \
    ~/so101_data/demos/raw/<session> --out ~/so101_data/demos/lerobot/<name>
```

- **Stored in the dataset:** joints in degrees, wrist camera as video.
- **Cameras:** taken from the session, so a session recorded with `--cameras wrist,top=/top_camera/image_raw` gets an `observation.images.top` feature with no other change.

Pilot (2026-12-12): 3 of 3 episodes successful, 6.4–7.0 s, ~100 frames each. The converted dataset loads in LeRobot 0.7.0.

Datasets and checkpoints are not committed to this repo.

## Run and evaluate a policy in sim

Mock stack with `sim_servo:=true` and `world_node.py` with one cube on `ROS_DOMAIN_ID=42` (`so101_sim/README.md`),
then, with ROS sourced, in the LeRobot venv:

```bash
# watch the actions first, nothing is sent
~/.venvs/lerobot/bin/python so101_policy/scripts/run_policy.py --policy <pretrained_model> --dry-run --seconds 5
# success rate on 16 fixed cube poses (10 inside the demos' range, 6 just outside) x 2 repeats
~/.venvs/lerobot/bin/python so101_policy/scripts/eval_policy_sim.py --policy <pretrained_model> --tag <name>
python3 so101_policy/scripts/eval_policy_sim.py --report <name> <other name>
```

- **Units:** the datasets are in degrees; `run_policy.py --units deg` (default) converts both ways.
- **Camera names:** a SmolVLA fine-tuned from `smolvla_base` sees `top` as `camera1` and `wrist` as `camera2`
  (the default `--rename-map`). A policy trained on the dataset's own names (ACT) needs `--rename-map '{}'`.
- **Chunks:** `select_action` keeps the policy's queue (ACT `n_action_steps`, SmolVLA 50) and runs the network
  only when it is empty; the arm holds the last target meanwhile.
- **Scoring:** from `/sim/cubes` and the jaw tip in TF, each trial is `success`, `no_approach`, `no_grasp`,
  `dropped`, `still_held` or `misplaced`. The demos carry no target in the observation, so a put-down is
  judged by being upright, inside the place band and away from the start, not by distance to a target.
- **Output:** `~/so101_data/eval/<tag>.jsonl`, with `--action-logs` also per-trial joints and actions.

## Takeover: from the policy to the classical planner

A policy that gets stuck does not have to fail the task. `--takeover` runs both parts in one trial:

```bash
~/.venvs/lerobot/bin/pip install scipy          # the planner's IK, once
~/.venvs/lerobot/bin/python so101_policy/scripts/eval_policy_sim.py --policy <pretrained_model> --rename-map '{}' \
    --cube 50 --target --takeover --tag <name>
```

- **Noticing (`watch.py`):** hanging still, no progress, closing on nothing, a cube caught across an edge, a drop, a
  stalled carry. It uses joints and the gripper only, no simulator truth, so it can run on the real arm. The
  thresholds were set on the sim runs of the v5 model and still have to be checked there.
- **Taking over (`expert.py`, `takeover.py`):** plans from the present joints with the same `GraspPlanner` as the fast
  pick. A hand low beside the cube rises first, a hand right over it goes straight on down, a cube already in the jaws
  is carried to the target. It can be stopped at any time and closes only with the torque limit on.
- **Cube pose:** in the evaluation the planner gets the cube's true pose; on the real arm it has to come from
  perception.

ACT v5 (60k steps on `so101_sim_v5`), scene as in its training data (tag cube, C270 pose of 2026-12-15, target disc),
16 poses x 2, success = cube upright within 20 mm of the target at the end (2026-12-24):

| | policy alone, 15 s | policy + takeover |
|---|---|---|
| success, all | 4/32 | 30/32 |
| in the demos' range | 4/20 | 18/20 |
| out of range | 0/12 | 12/12 |
| planner took over | - | 27 (27 finished) |
| cube at its place after (median of the successes) | 5.5 s | 12.2 s |

Runs of the same setup scatter: the policy alone also gave 6/32 (15 s, other judge) and 8/32 (30 s), policy +
takeover 28/32. The sim runs in real time, so repeats are not identical. Every failure with takeover was a cube the
policy itself put down more than 20 mm off the target: the watch does not see that. Of the 12-13 s in a run with
takeover, up to 7 s are the wait until `no_progress` fires (`approach_s`); no policy run gripped later than 4.5 s.

## Recovery data (DAgger)

The takeovers are also demonstrations, of exactly the states the policy gets stuck in and its own demos never show:

```bash
~/.venvs/lerobot/bin/python so101_policy/scripts/collect_recovery.py --policy <pretrained_model> --rename-map '{}' \
    --cube 50 --episodes 400 --session <session>          # ~160 clean ones per hour
env -u PYTHONPATH ~/.venvs/lerobot/bin/python so101_policy/scripts/to_lerobot.py \
    ~/so101_data/demos/raw/<original session> ~/so101_data/demos/raw/<session> --out ~/so101_data/demos/lerobot/<name>
```

- **Raw episodes** hold the whole run; `meta.json` has `takeover_frame` and the reason. The dataset gets only the
  frames from the planner's first command on, no frame with an action of the policy, and `meta/recovery.json` lists which of its episodes are
  recoveries.
- **Clean** = placed within 15 mm, upright, grasped at the first try. Everything else stays out of the dataset.
- Cube starts within 1 cm of the 16 evaluation poses are never used.

## Next

- A fixed top camera (a scene view next to the wrist view).
- 50–100 episodes, then an ACT policy trained on them.
- A ROS 2 node that runs the policy and sends its actions through `ros2_control`.
