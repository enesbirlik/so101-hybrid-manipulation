"""Does another node own the arm? Read this before moving it.

A node that runs the arm for minutes (sort_node.py) says so on /arm_owner: std_msgs/String, transient local, JSON
{"owner": "table_sort"}, or {"owner": ""} while it does not. It is an agreement between nodes, not a lock: the
controllers still take goals from anybody."""

import json
import time

from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

TOPIC = "/arm_owner"


class ArmOwner:
    DISCOVERY_S = 1.5       # by then a node that is already running has been discovered and its latched message is here

    def __init__(self, node):
        self.node, self.born, self.said = node, time.monotonic(), None
        node.create_subscription(String, TOPIC, lambda m: setattr(self, "said", m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                                 callback_group=MutuallyExclusiveCallbackGroup())

    def taken(self) -> str:
        """Why the arm must be left alone, or ''. Whoever published last may have died since: without a publisher the
        arm is free. What cannot be told counts as taken."""
        n = self.node.count_publishers(TOPIC)
        if n == 0:
            return ""
        if n > 1:
            return f"{n} nodes speak for the owner of the arm on {TOPIC}"
        if self.said is None:
            return f"somebody may own the arm ({TOPIC} has a publisher, but no message yet)"
        try:
            owner = json.loads(self.said)["owner"]
        except (ValueError, KeyError, TypeError):
            return f"{TOPIC} is not readable: {self.said[:60]!r}"
        return f"{owner} owns the arm ({TOPIC})" if owner else ""

    def taken_after_discovery(self) -> str:
        """The same for a program that has only just started; the node must be spinning."""
        while time.monotonic() - self.born < self.DISCOVERY_S:
            time.sleep(0.02)
        return self.taken()
