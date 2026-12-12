#!/usr/bin/env python3
"""MuJoCo world next to the ROS stack: cubes, contacts and the wrist camera for a mock-hardware run.

The ROS stack runs unchanged with mock hardware and the fitted servo model
(`use_mock_hardware:=true sim_servo:=true`): its /joint_states already carry the servo's stick-slip,
sag and delay. This node mirrors them into MuJoCo (stiff position actuators; the gripper force-limited,
so it stalls on a cube), steps the physics in real time and publishes what the real camera node does:

    wrist_camera/image_raw/compressed   sensor_msgs/CompressedImage   640x360 fisheye JPEG, 15 Hz
    wrist_camera/camera_info            sensor_msgs/CameraInfo
    sim/cubes                           vision_msgs/Detection3DArray  ground truth (id cube_<k>)
    sim/blocked                         sensor_msgs/JointState        joints held back by contact (see below)
    ~/reset                             std_srvs/Trigger              cubes back to their start poses

The cube detector then runs on the rendered frames as on the real ones (wrist_camera.launch.py
camera:=false cubes:=true), and the pick nodes on its detections.

Contact: the gripper is driven with the gripper controller's reference (the servo's goal: it keeps
squeezing with the force limit, as the real one does at its torque limit). When the jaws stall on a
cube, sim/blocked tells the SO101SimServo plugin, which stops its gripper there: /joint_states then
report the stall angle, as the real servo does, and the pick's grip check works on it. Contact of the
arm itself (the hand on the table) is not fed back yet.

Run (ROS sourced, MuJoCo venv):
    MUJOCO_GL=egl ~/.venvs/mujoco/bin/python so101_sim/so101_sim/world_node.py \
        --ros-args -p cubes:="0:22,-5,10;1:26,4,-25"
`cubes`: k:x_cm,y_cm[,yaw_deg] separated by ';'.
"""

from __future__ import annotations

import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from control_msgs.msg import JointTrajectoryControllerState
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from so101_sim import camera, scene  # noqa: E402


def parse_cubes(text: str) -> list[scene.Cube]:
    cubes = []
    for item in filter(None, (s.strip() for s in text.split(";"))):
        k, rest = item.split(":")
        v = [float(x) for x in rest.split(",")]
        cubes.append(scene.Cube(int(k), v[0] / 100, v[1] / 100, math.radians(v[2]) if len(v) > 2 else 0.0))
    return cubes


class World(Node):
    def __init__(self):
        super().__init__("so101_sim_world")
        dp = self.declare_parameter
        self.cubes = parse_cubes(dp("cubes", "0:22,-5,10;1:26,4,-25").value)
        self.fps = float(dp("fps", 15.0).value)
        self.frame_id = dp("frame_id", "wrist_camera_optical_frame").value
        self.jpeg_quality = int(dp("jpeg_quality", 80).value)
        self.block_tol = math.radians(float(dp("block_tol_deg", 0.5).value))
        # squeezing a 30 mm cube at the hold command, the MuJoCo jaws stall at 8.75 deg, the real ones at
        # 11.6-12.9 (fast_pick.grip_state, 2026-12-11): ROS angle = MuJoCo angle + this
        self.grip_offset = math.radians(float(dp("gripper_offset_deg", 3.5).value))
        cfg = os.path.join(get_package_share_directory("so101_perception"), "config")
        self.hand_eye = yaml.safe_load(open(dp("hand_eye_file", os.path.join(cfg, "wrist_camera_hand_eye.yaml")).value))
        self.calib = dp("calibration_file", os.path.join(cfg, "wrist_camera_fisheye.yaml")).value

        self.sim = None
        self.cam = None
        self.target = {}
        self.create_subscription(String, "robot_description", self.on_description,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(JointState, "joint_states", self.on_joints, 20)
        self.grip_ref = None
        self.create_subscription(JointTrajectoryControllerState, "gripper_controller/controller_state", self.on_grip_ref, 10)
        self.pub_blocked = self.create_publisher(JointState, "sim/blocked", 10)
        self.pub_jpeg = self.create_publisher(CompressedImage, "wrist_camera/image_raw/compressed", qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, "wrist_camera/camera_info", qos_profile_sensor_data)
        self.pub_truth = self.create_publisher(Detection3DArray, "sim/cubes", 10)
        self.create_service(Trigger, "~/reset", self.on_reset)
        self.get_logger().info("waiting for robot_description ...")

    def on_description(self, msg: String):
        if self.sim is not None:
            return
        t0 = time.monotonic()
        model, info = scene.build(scene.resolve_packages(msg.data), self.cubes, self.hand_eye)
        self.sim = scene.Sim(model)
        K, D, size = camera.load_fisheye(self.calib)
        self.cam = camera.FisheyeCamera(model, K, D, size)
        self.info = self.camera_info(K, D, size)
        self.start_q = None
        self.last = time.monotonic()
        self.create_timer(0.01, self.tick)
        self.create_timer(1.0 / self.fps, self.publish_camera)
        self.create_timer(0.1, self.publish_truth)
        if not info["split_collision"]:
            self.get_logger().warn("no convex jaw parts in the cache: run so101_sim/scripts/make_collision.py; "
                                   "the jaws are single hulls and push cubes away")
        self.get_logger().info(f"world built in {time.monotonic() - t0:.1f} s: {', '.join(info['cubes'])}, "
                               f"fisheye coverage {self.cam.coverage:.3f}")

    def camera_info(self, K, D, size):
        ci = CameraInfo()
        ci.width, ci.height = size
        ci.distortion_model = "equidistant"
        ci.d = [float(x) for x in D.ravel()]
        ci.k = [float(x) for x in K.ravel()]
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        ci.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        ci.header.frame_id = self.frame_id
        return ci

    def on_joints(self, msg: JointState):
        q = {n: p for n, p in zip(msg.name, msg.position) if n in scene.JOINTS}
        if not q:
            return
        self.target.update(q)
        if self.sim is not None and self.start_q is None and len(self.target) == len(scene.JOINTS):
            self.start_q = dict(self.target)
            self.sim.set_joints(self.start_q | {"gripper": self.start_q["gripper"] - self.grip_offset})

    def on_grip_ref(self, msg: JointTrajectoryControllerState):
        if "gripper" in msg.joint_names and msg.reference.positions:
            self.grip_ref = msg.reference.positions[msg.joint_names.index("gripper")]

    def tick(self):
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.05), now     # real time; a stall does not explode the step
        if self.start_q is None:
            return
        target = dict(self.target)
        if self.grip_ref is not None:
            target["gripper"] = self.grip_ref
        target["gripper"] -= self.grip_offset
        self.sim.command(target)
        self.sim.step(dt)
        self.publish_blocked(target)

    def publish_blocked(self, target):
        """The jaws on a cube, closing harder than they move: the gripper is stalled at its present angle."""
        q = self.sim.joints()["gripper"]
        touching = any(n.startswith("cube_") for n in self.sim.contacts_with("moving_jaw_so101_v1_link"))
        if touching and target["gripper"] < q - self.block_tol:
            msg = JointState(name=["gripper"], position=[q + self.grip_offset], effort=[1.0])   # +1: cannot close further
            msg.header.stamp = self.get_clock().now().to_msg()
            self.pub_blocked.publish(msg)

    def publish_camera(self):
        if self.start_q is None or (not self.pub_jpeg.get_subscription_count() and not self.pub_info.get_subscription_count()):
            return
        img = self.cam.render(self.sim.d)
        stamp = self.get_clock().now().to_msg()
        msg = CompressedImage(format="bgr8; jpeg compressed bgr8",
                              data=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])[1].tobytes())
        msg.header.stamp, msg.header.frame_id = stamp, self.frame_id
        self.pub_jpeg.publish(msg)
        self.info.header.stamp = stamp
        self.pub_info.publish(self.info)

    def publish_truth(self):
        if self.start_q is None:
            return
        out = Detection3DArray()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        for c in self.cubes:
            p, yaw, tilt = self.sim.cube_pose(c.name)
            d = Detection3D()
            d.header = out.header
            d.id = c.name
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in p)
            pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            d.bbox.center = pose
            d.bbox.size.x = d.bbox.size.y = d.bbox.size.z = c.edge
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id = c.name
            h.hypothesis.score = float(math.cos(tilt))       # 1 = upright
            h.pose.pose = pose
            d.results.append(h)
            out.detections.append(d)
        self.pub_truth.publish(out)

    def on_reset(self, req, resp):
        if self.sim is None:
            resp.success, resp.message = False, "no world yet"
            return resp
        for c in self.cubes:
            j = self.sim.m.joint(c.name)
            a, v = j.qposadr[0], self.sim.m.jnt_dofadr[j.id]
            z = self.sim.m.body(c.name).pos[2]
            self.sim.d.qpos[a:a + 7] = [c.x, c.y, z, math.cos(c.yaw / 2), 0, 0, math.sin(c.yaw / 2)]
            self.sim.d.qvel[v:v + 6] = 0
        resp.success, resp.message = True, f"{len(self.cubes)} cubes reset"
        return resp


def main():
    rclpy.init()
    node = World()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cam is not None:
            node.cam.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
