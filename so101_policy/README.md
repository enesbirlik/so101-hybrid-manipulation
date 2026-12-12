# so101_policy

Phase 6: demonstration data for a learned (VLA) policy.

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

## Next

- A fixed top camera (SmolVLA expects a scene view next to the wrist view).
- 50–100 episodes, then a SmolVLA fine-tune in the cloud (the local GTX 1650 runs inference only).
- A ROS 2 node that runs the policy and sends its actions through `ros2_control`.
