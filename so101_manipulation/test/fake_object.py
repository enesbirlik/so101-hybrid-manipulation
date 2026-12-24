#!/usr/bin/env python3
"""MOCK ONLY: an object between the jaws of the simulated servos (sim_servo:=true), through /sim/blocked.

    export ROS_DOMAIN_ID=52
    ros2 launch so101_bringup so101_control.launch.py use_mock_hardware:=true sim_servo:=true &
    python3 test/fake_object.py sock &          # empty | cube | paper | sock
    so101_feel_collect --go --yes --label sock --object fake --closes 3 --out /tmp/feel

The wall moves with the command, as feel_synth's object would yield. The curve's shape is that guess: a run checks
the plumbing (goals, stops, torque limit, files), not the classifier. Refuses domain 0."""

import math
import os
import sys
from collections import deque
from pathlib import Path
from statistics import median

import rclpy
from rclpy.signals import SignalHandlerOptions
from control_msgs.msg import JointTrajectoryControllerState
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feel_synth import paper, rest_angle, sock, wall  # noqa: E402

OBJECTS = {"empty": None, "cube": wall(12.6), "paper": paper(), "sock": sock(25, 5)}


def main():
    if os.environ.get("ROS_DOMAIN_ID", "0") == "0":
        raise SystemExit("mock only: set ROS_DOMAIN_ID")
    force = OBJECTS[sys.argv[1]]
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("fake_object")
    pub = node.create_publisher(JointState, "/sim/blocked", 10)

    recent = deque(maxlen=5)

    def on_state(m):
        # a new goal reports the measured angle as its command for one cycle: a servo does not notice that
        recent.append(math.degrees(m.reference.positions[0]))
        x = rest_angle(median(recent), force)
        if force is not None and force(x) > 0:
            pub.publish(JointState(name=["gripper"], position=[math.radians(x)], effort=[1.0]))

    node.create_subscription(JointTrajectoryControllerState, "/gripper_controller/controller_state", on_state, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
