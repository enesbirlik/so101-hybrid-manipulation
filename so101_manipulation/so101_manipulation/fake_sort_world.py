#!/usr/bin/env python3
"""FAKE table for mock runs of the sorting task: cubes and socks that can be missed, dropped and mistaken.

Needs the simulated servos (use_mock_hardware:=true sim_servo:=true). It follows the arm on /joint_states and plays
  /table_objects  what the top camera node says (so101_perception, table_objects_node.py): images are `delay_s` old
                  when they arrive, a thing under the hand is repeated with its last pose, the stamp of that image and
                  a falling score, one that is gone from plain view is dropped after 1 s; a sock has a second-best
                  grasp, the size of the whole sock, and a new id once it has been moved
  /table_objects/intruder  somebody at the table (std_msgs/Bool, 5 Hz and at every change)
  /sim/blocked    what the servos would feel: jaws stopped by a cube, slowed by a sock, the hand on the table
so the sorting node runs the same code as on the real arm.

Parameter `scenario`: JSON list of objects {id, truth, x, y (cm), yaw (deg)} with, optionally,
  "class": what the camera calls it (default: the truth)
  "miss": [dx, dy] cm        the camera has it this far off until the first try is over
  "drop_cm": d               the first time, it falls out after this much of the way
  "never": true              it always slips out of the jaws
  "shift_cm": [dx, dy]       somebody moves it this far as soon as the arm sets out for it, once
  "reach_in": "descent"      somebody reaches in for `reach_s` when the hand comes down on it, or ("carry") is 5 cm
                             on its way with it; once
  "thin": true               a sock of two layers: the jaws rest only ~1.1 deg above their floor (2026-12-24)

It refuses to run on ROS domain 0: the real arm lives there and would go for objects that do not exist."""

import json
import math
import os
import time
from collections import deque
from statistics import median

import numpy as np
import rclpy
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from .kinematics import ARM, GRIPPER, ArmModel

SIZE = {"cube": (0.03, 0.03, 0.03), "sock": (0.106, 0.178, 0.025)}      # the socks of 2026-12-24
SCORE = {"cube": 0.4, "sock": 0.85}                                      # and their usual scores
# where the things lay on 2026-12-24, with one fault each, and somebody who reaches in twice
SCENARIO = [
    {"id": "cube_53", "truth": "cube", "x": 27.0, "y": 1.1, "yaw": 0, "miss": [-2.0, 2.5], "reach_in": "descent"},
    {"id": "sock_1", "truth": "sock", "x": 19.1, "y": -8.0, "yaw": 75, "drop_cm": 5, "thin": True},
    {"id": "cube_9", "truth": "sock", "x": 17.2, "y": 9.8, "yaw": -60, "class": "cube", "reach_in": "carry"},
    {"id": "cube_52", "truth": "cube", "x": 18.5, "y": 0.6, "yaw": 3, "never": True},
]


class Thing:
    def __init__(self, d):
        self.id, self.truth = d["id"], d["truth"]
        self.kind = d.get("class", self.truth)
        self.xy = np.array([d["x"], d["y"]], float) / 100
        self.yaw = math.radians(d.get("yaw", 0.0))
        self.size = np.array(SIZE[self.kind])
        self.miss = np.array(d.get("miss", [0, 0]), float) / 100
        self.drop_m, self.never = d.get("drop_cm", 0) / 100, bool(d.get("never"))
        # jaw angle at which it is touched: gap = 13 mm + 1.35 mm/deg. A bunched sock is ~45 mm thick
        self.shift = np.array(d.get("shift_cm", [0, 0]), float) / 100
        self.thin, self.reach_in = bool(d.get("thin")), d.get("reach_in", "")
        self.contact = -7.4 if self.thin else ((30.0 if self.truth == "cube" else 45.0) - 13.0) / 1.35
        self.seen, self.last, self.gone_at = None, None, None      # (pose at) and time of the last image it was in

    def blocked_at(self, command):
        """Where the jaws stop for this command [deg]: a cube at its width, a sock gives way."""
        if self.truth == "cube":
            return self.contact - 0.2 * max(0.0, self.contact - command)
        if self.thin:
            return self.contact - 0.32 * max(0.0, self.contact - command)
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
        self.intruder = self.create_publisher(Bool, "/table_objects/intruder", 10)
        self.reach_s, self.gone_at = float(self.declare_parameter("reach_s", 3.0).value), 0.0
        self.create_timer(0.2, self.publish_intruder)
        self.block = self.create_publisher(JointState, "/sim/blocked", 10)
        self.delay_s = float(self.declare_parameter("delay_s", 1.0).value)
        self.looked_at = 0.0
        self.images, self.commands, self.socks = deque(), deque(maxlen=5), 10
        self.create_timer(0.25, self.take_image)
        self.create_timer(0.2, self.publish)
        self.get_logger().info("FAKE table: " + ", ".join(f"{t.id} ({t.truth})" for t in self.things))

    def on_gripper(self, m):
        if m.reference.positions:
            # a new goal reports the measured angle as its command for one cycle: a servo does not notice that
            self.commands.append(math.degrees(m.reference.positions[0]))
            self.command = median(self.commands)

    def publish_intruder(self):
        self.intruder.publish(Bool(data=time.monotonic() < self.gone_at))

    def reach_in(self, t, when):
        if t.reach_in == when:
            t.reach_in, self.gone_at = "", time.monotonic() + self.reach_s
            self.get_logger().info(f"[fake] somebody reaches in ({when}, {t.id})")
            self.publish_intruder()

    def on_js(self, m):
        d = dict(zip(m.name, m.position))
        if not all(n in d for n in ARM + [GRIPPER]):
            return
        self.q, self.grip = [d[n] for n in ARM], math.degrees(d[GRIPPER])
        _, fixed, moving = self.model.tips(self.q, d[GRIPPER])
        self.mid, tip = (fixed + moving) / 2, fixed[2] - self.model.table_z
        out = JointState()
        for t in self.things:
            if t.shift.any() and np.linalg.norm(self.mid[:2] - t.xy) < 0.14:
                self.get_logger().info(f"[fake] {t.id} is moved")
                t.xy, t.shift = t.xy + t.shift, np.zeros(2)
            if self.held is None and tip < 0.05 and np.linalg.norm(self.mid[:2] - t.xy) < 0.05:
                self.reach_in(t, "descent")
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
            # by the time a thin sock is felt the moving jaw has swept 4 cm of it up against the fixed one
            inside = along < (0.045 if t.thin else max(gap / 2, 0.012)) and across < (0.012 if t.truth == "cube" else 0.05) and tip < 0.018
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
        if way > 0.05:
            self.reach_in(t, "carry")
        if t.drop_m and way > t.drop_m:
            t.drop_m = 0.0
            self.get_logger().info(f"[fake] {t.id} falls at ({t.xy[0] * 100:.1f}, {t.xy[1] * 100:.1f}) cm")
            self.let_go()
        elif self.grip > t.contact + 2:
            self.get_logger().info(f"[fake] {t.id} released at ({t.xy[0] * 100:.1f}, {t.xy[1] * 100:.1f}) cm, tip {tip * 100:.1f} cm up")
            self.let_go()

    def let_go(self):
        if self.held.id.startswith("sock"):              # the tracker loses it on the way
            self.socks += 1
            self.held.id = f"sock_{self.socks}"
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

    def take_image(self):
        """(time, {thing: pose or None = hidden}); a thing that is missing is not in the picture."""
        if self.q is None:
            return
        seen = {}
        for t in self.things:
            spot = t.xy if t.seen is None else t.seen
            if np.linalg.norm(self.mid[:2] - spot) < 0.09 and self.mid[2] < 0.10:
                seen[t] = None
            elif self.held is not t:
                seen[t] = t.xy + t.miss + self.rng.normal(0, 0.001, 2)
        self.images.append((self.get_clock().now().nanoseconds * 1e-9, seen))

    def publish(self):
        now = self.get_clock().now()
        s = now.nanoseconds * 1e-9
        while self.images and s - self.images[0][0] >= self.delay_s:
            taken, seen = self.images.popleft()
            self.looked_at = taken
            for t in self.things:
                if t not in seen:
                    t.gone_at = t.gone_at or taken
                    if taken - t.gone_at >= 1.0:
                        t.seen = None                                  # given up
                else:
                    t.gone_at = None
                    if seen[t] is not None:
                        t.seen, t.last, t.name = seen[t], taken, t.id
        msg = Detection3DArray()
        msg.header.frame_id = "base_link"
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(self.looked_at), int((self.looked_at % 1) * 1e9)
        for t in self.things:
            if t.seen is None or s - t.last > 30.0:
                continue
            d = Detection3D(id=t.name)
            d.header.frame_id = "base_link"
            d.header.stamp.sec, d.header.stamp.nanosec = int(t.last), int((t.last % 1) * 1e9)
            score = SCORE[t.kind] * 0.5 ** (max(0.0, s - t.last - 0.5) / 8.0)
            across = np.array([-math.sin(t.yaw), math.cos(t.yaw)])
            for k in range(2 if t.kind == "sock" else 1):               # the second: 3 cm along the sock, turned
                h = ObjectHypothesisWithPose()
                h.hypothesis.class_id, h.hypothesis.score = t.kind, score * (1.0 - 0.4 * k)
                xy, yaw = t.seen + 0.03 * k * across, t.yaw + math.radians(45) * k
                p = h.pose.pose
                p.position.x, p.position.y, p.position.z = float(xy[0]), float(xy[1]), 0.012 if t.kind == "sock" else 0.015
                p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                d.results.append(h)
            d.bbox.center = d.results[0].pose.pose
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
