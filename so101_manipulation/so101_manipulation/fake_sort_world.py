#!/usr/bin/env python3
"""FAKE table for mock runs of the sorting task: cubes and socks that can be missed, dropped and mistaken.

Needs the simulated servos (use_mock_hardware:=true sim_servo:=true). It follows the arm on /joint_states and plays
  /table_objects  what the top camera node would say (vision_msgs/Detection3DArray, 5 Hz): a cube under the hand
                  vanishes, a sock under the hand keeps its last pose with a falling score
  /sim/blocked    what the servos would feel: jaws stopped by a cube, slowed by a sock, the hand on the table
so the sorting node runs the same code as on the real arm.

Parameter `scenario`: JSON list of objects {id, truth, x, y (cm), yaw (deg)} with, optionally,
  "class": what the camera calls it (default: the truth)
  "miss": [dx, dy] cm        the camera has it this far off until the first try is over
  "drop_cm": d               the first time, it falls out after this much of the way
  "never": true              it always slips out of the jaws

It refuses to run on ROS domain 0: the real arm lives there and would go for objects that do not exist."""

import json
import math
import os

import numpy as np
import rclpy
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from .kinematics import ARM, GRIPPER, ArmModel

SIZE = {"cube": (0.03, 0.03, 0.03), "sock": (0.09, 0.06, 0.035)}
SCENARIO = [
    {"id": "cube_53", "truth": "cube", "x": 22, "y": 2, "yaw": 20, "miss": [3.0, 2.5]},
    {"id": "sock_1", "truth": "sock", "x": 20, "y": 12, "yaw": 60, "drop_cm": 5},
    {"id": "cube_9", "truth": "sock", "x": 26, "y": -5, "yaw": 100, "class": "cube"},
    {"id": "cube_54", "truth": "cube", "x": 17, "y": -4, "yaw": 0, "never": True},
]


class Thing:
    def __init__(self, d):
        self.id, self.truth = d["id"], d["truth"]
        self.kind = d.get("class", self.truth)
        self.xy = np.array([d["x"], d["y"]], float) / 100
        self.yaw = math.radians(d.get("yaw", 0.0))
        self.size = np.array(SIZE[self.truth])
        self.miss = np.array(d.get("miss", [0, 0]), float) / 100
        self.drop_m, self.never = d.get("drop_cm", 0) / 100, bool(d.get("never"))
        # jaw angle at which it is touched: gap = 13 mm + 1.35 mm/deg. A bunched sock is ~45 mm thick
        self.contact = ((30.0 if self.truth == "cube" else 45.0) - 13.0) / 1.35
        self.seen_at, self.score = None, 0.9

    def blocked_at(self, command):
        """Where the jaws stop for this command [deg]: a cube at its width, a sock gives way."""
        if self.truth == "cube":
            return self.contact - 0.2 * max(0.0, self.contact - command)
        return max(-4.0, self.contact - 0.7 * max(0.0, self.contact - command))


class FakeSortWorld(Node):
    def __init__(self):
        super().__init__("fake_sort_world")
        text = self.declare_parameter("scenario", "").value
        self.rng = np.random.default_rng(int(self.declare_parameter("seed", 1).value))
        self.things = [Thing(d) for d in (json.loads(text) if text else SCENARIO)]
        self.model = ArmModel()
        self.q, self.grip, self.command, self.mid = None, 0.0, math.nan, np.zeros(3)
        self.held, self.from_xy, self.wall, self.closed_on = None, None, None, set()
        self.create_subscription(JointState, "/joint_states", self.on_js, 20)
        self.create_subscription(JointTrajectoryControllerState, "/gripper_controller/controller_state", self.on_gripper, 20)
        self.pub = self.create_publisher(Detection3DArray, "/table_objects", 10)
        self.block = self.create_publisher(JointState, "/sim/blocked", 10)
        self.create_timer(0.2, self.look)
        self.get_logger().info("FAKE table: " + ", ".join(f"{t.id} ({t.truth})" for t in self.things))

    def on_gripper(self, m):
        if m.reference.positions:
            self.command = math.degrees(m.reference.positions[0])

    def on_js(self, m):
        d = dict(zip(m.name, m.position))
        if not all(n in d for n in ARM + [GRIPPER]):
            return
        self.q, self.grip = [d[n] for n in ARM], math.degrees(d[GRIPPER])
        _, fixed, moving = self.model.tips(self.q, d[GRIPPER])
        self.mid, tip = (fixed + moving) / 2, fixed[2] - self.model.table_z
        out = JointState()
        if self.held is not None:
            self.hold(tip)
        elif tip < 0.03:
            self.try_catch(fixed, moving, tip)
        if tip > 0.05:
            self.closed_on.clear()
        if self.held is not None:
            out.name.append(GRIPPER)
            out.position.append(math.radians(self.held.blocked_at(self.command)))
            out.effort.append(1.0)
        if tip < 0.03:
            self.table(out)
        else:
            self.wall = None
        if out.name:
            self.block.publish(out)

    def try_catch(self, fixed, moving, tip):
        u = (moving - fixed)[:2]
        gap = float(np.linalg.norm(u))
        u /= max(gap, 1e-9)
        for t in self.things:
            r = t.xy - self.mid[:2]
            along, across = abs(float(r @ u)), abs(float(r @ [-u[1], u[0]]))
            inside = along < max(gap / 2, 0.012) and across < (0.012 if t.truth == "cube" else 0.03) and tip < 0.6 * t.size[2]
            if self.grip > t.contact or not self.command < t.contact:
                continue
            if inside and not t.never:
                self.held, self.from_xy = t, t.xy.copy()
                self.get_logger().info(f"[fake] {t.id} is between the jaws")
                return
            if (inside or np.linalg.norm(r) < 0.06) and t.id not in self.closed_on:
                self.closed_on.add(t.id)
                self.get_logger().info(f"[fake] {t.id} slips out" if inside else f"[fake] the jaws close beside {t.id}")
                t.miss = np.zeros(2)                 # the camera gets it right from now on

    def hold(self, tip):
        t = self.held
        t.xy = self.mid[:2].copy()
        way = float(np.linalg.norm(t.xy - self.from_xy))
        if t.drop_m and way > t.drop_m:
            t.drop_m = 0.0
            self.get_logger().info(f"[fake] {t.id} falls at ({t.xy[0] * 100:.1f}, {t.xy[1] * 100:.1f}) cm")
            self.held = None
        elif self.grip > t.contact + 2:
            self.get_logger().info(f"[fake] {t.id} released at ({t.xy[0] * 100:.1f}, {t.xy[1] * 100:.1f}) cm, tip {tip * 100:.1f} cm up")
            self.held = None

    def table(self, out):
        """The hand on the table: shoulder_lift and elbow_flex stay where they were when it touched."""
        low = self.model.lowest(self.q, math.radians(self.grip))[1]
        if low > 0.001:
            self.wall = None
        elif low <= 0 and self.wall is None:
            self.wall = []
            for k in (1, 2):
                q = list(self.q)
                q[k] += 0.01
                rises = self.model.lowest(q, math.radians(self.grip))[1] > low
                self.wall.append((ARM[k], self.q[k], 1.0 if rises else -1.0))
        for name, at, side in self.wall or []:
            out.name.append(name)
            out.position.append(at)
            out.effort.append(side)

    def look(self):
        if self.q is None:
            return
        msg = Detection3DArray()
        msg.header.frame_id, msg.header.stamp = "base_link", self.get_clock().now().to_msg()
        for t in self.things:
            spot = t.xy if t.seen_at is None else t.seen_at
            under = np.linalg.norm(self.mid[:2] - spot) < 0.09 and self.mid[2] < 0.10
            if under and t.kind == "sock" and t.seen_at is not None:
                t.score -= 0.03                      # hidden: the last pose, less and less sure
                if t.score < 0.2:
                    continue
            elif under or self.held is t:
                continue                             # a tag under the hand is not seen, nor is a thing in the hand on the table
            else:
                t.score, t.seen_at = 0.9, t.xy + t.miss + self.rng.normal(0, 0.001, 2)
            d = Detection3D()
            d.header, d.id = msg.header, t.id
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = t.kind, float(t.score)
            d.results = [h]
            c = d.bbox.center
            c.position.x, c.position.y, c.position.z = float(t.seen_at[0]), float(t.seen_at[1]), float(t.size[2] / 2)
            c.orientation.z, c.orientation.w = math.sin(t.yaw / 2), math.cos(t.yaw / 2)
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = (float(v) for v in t.size)
            msg.detections.append(d)
        self.pub.publish(msg)


def main():
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        raise SystemExit("fake_sort_world: refusing on ROS domain 0, the real arm lives there (export ROS_DOMAIN_ID=53)")
    rclpy.init()
    node = FakeSortWorld()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
