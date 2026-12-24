"""Nothing else moves the arm while /arm_owner says that somebody owns it.

The programs run as they are, against a stand-in for the control stack that writes down every goal and torque limit."""

import json
import math
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")

from control_msgs.action import FollowJointTrajectory                               # noqa: E402
from control_msgs.msg import JointTrajectoryControllerState                         # noqa: E402
from rclpy.action import ActionServer, GoalResponse                                 # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup                            # noqa: E402
from rclpy.executors import MultiThreadedExecutor                                   # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile                                  # noqa: E402
from sensor_msgs.msg import JointState                                              # noqa: E402
from std_msgs.msg import Float64MultiArray, String                                  # noqa: E402
from std_srvs.srv import Trigger                                                    # noqa: E402

from so101_manipulation.arm_owner import TOPIC, ArmOwner                            # noqa: E402
from so101_manipulation.kinematics import ARM                                       # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SORTING, FREE = json.dumps({"owner": "table_sort"}), json.dumps({"owner": ""})


@pytest.fixture(scope="module", autouse=True)
def ros():
    if os.environ.get("ROS_DOMAIN_ID", "") in ("", "0"):
        os.environ["ROS_DOMAIN_ID"] = "53"                  # never the real arm's domain
    rclpy.init()
    yield
    rclpy.shutdown()


# --- the rule ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("publishers, said, taken", [
    (0, None, False), (0, SORTING, False),                  # nobody there | whoever said it has died
    (1, SORTING, True), (1, FREE, False),
    (1, None, True), (1, "table_sort", True), (1, "[]", True), (2, FREE, True)])      # cannot be told: taken
def test_when_the_arm_is_taken(publishers, said, taken):
    o = ArmOwner(SimpleNamespace(create_subscription=lambda *a, **k: None, count_publishers=lambda _: publishers))
    o.said = said
    assert bool(o.taken()) is taken


# --- the programs --------------------------------------------------------------------------------------------------

class Stack:
    """Joint states, both trajectory controllers, and a node that owns the arm (or not)."""

    def __init__(self, owner):
        self.goals, self.torques = [], []
        n = self.node = rclpy.create_node("stand_in_stack")
        cg = ReentrantCallbackGroup()
        q = [math.radians(v) for v in (0.0, -74.3, 41.4, 90.0, -85.0)]
        js, arm, grip = (n.create_publisher(t, name, 10) for t, name in (
            (JointState, "/joint_states"), (JointTrajectoryControllerState, "/arm_controller/controller_state"),
            (JointTrajectoryControllerState, "/gripper_controller/controller_state")))

        def tick():
            m = JointState(name=ARM + ["gripper"], position=q + [0.0], velocity=[0.0] * 6, effort=[0.0] * 6)
            m.header.stamp = n.get_clock().now().to_msg()
            js.publish(m)
            for pub, names, at in ((arm, ARM, q), (grip, ["gripper"], [0.0])):
                s = JointTrajectoryControllerState(joint_names=names)
                s.header.stamp = m.header.stamp
                for part in (s.reference, s.feedback, s.error):
                    part.positions = part.velocities = [0.0] * len(names)
                s.reference.positions = s.feedback.positions = at
                pub.publish(s)
        n.create_timer(0.02, tick, callback_group=cg)
        for c in ("arm", "gripper"):
            ActionServer(n, FollowJointTrajectory, f"/{c}_controller/follow_joint_trajectory", execute_callback=lambda _: None,
                         goal_callback=lambda _, c=c: (self.goals.append(c), GoalResponse.REJECT)[1], callback_group=cg)
        n.create_subscription(Float64MultiArray, "/gripper_torque_controller/commands", lambda m: self.torques.append(list(m.data)), 10)
        self.owner = n.create_publisher(String, TOPIC, LATCHED)
        self.owner.publish(String(data=owner))
        self.ex = MultiThreadedExecutor(3)
        self.ex.add_node(n)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def close(self):
        self.ex.shutdown(2.0)
        self.node.destroy_node()


@pytest.mark.parametrize("program, args", [("push", ["1", "24", "0"]), ("touch", ["24", "0"]), ("fast_pick", ["1", "24", "0"])])
def test_programs_leave_an_owned_arm_alone(program, args):
    stack = Stack(SORTING)
    try:
        p = subprocess.run([sys.executable, "-m", f"so101_manipulation.{program}", *args], capture_output=True, text=True, timeout=60)
        time.sleep(0.3)
        assert p.returncode != 0 and "table_sort owns the arm" in p.stdout + p.stderr
        assert stack.goals == []
        assert stack.torques == []            # the jaws may hold something on the owner's low torque limit
    finally:
        stack.close()


def test_a_free_arm_is_moved():
    """The other half of the test above: with this stand-in a program does get as far as moving."""
    stack = Stack(FREE)
    try:
        subprocess.run([sys.executable, "-m", "so101_manipulation.touch", "24", "0"], capture_output=True, text=True, timeout=60)
        assert "arm" in stack.goals
    finally:
        stack.close()


def test_the_pick_node_refuses_goals_and_services():
    from so101_manipulation.pick_place_node import PickPlaceNode
    node = PickPlaceNode()
    try:
        node.motion.run = lambda *a, **k: pytest.fail("the arm would have moved")
        node.arm_owner.taken = lambda: ""
        assert node.on_goal(None) == GoalResponse.ACCEPT
        node.arm_owner.taken = lambda: "table_sort owns the arm"
        assert node.on_goal(None) == GoalResponse.REJECT
        for service in (node.on_open_gripper, node.on_overview):
            r = service(None, Trigger.Response())
            assert not r.success and "table_sort owns the arm" in r.message
        assert not node.busy.locked()
    finally:
        node.destroy_node()
