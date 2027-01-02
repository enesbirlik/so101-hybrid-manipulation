#!/usr/bin/env python3
"""MuJoCo world next to the ROS stack: cubes, contacts and the wrist camera for a mock-hardware run.

The ROS stack runs unchanged with mock hardware and the fitted servo model
(`use_mock_hardware:=true sim_servo:=true`): its /joint_states already carry the servo's stick-slip,
sag and delay. This node mirrors them into MuJoCo (stiff position actuators; the gripper force-limited,
so it stalls on a cube), steps the physics in real time and publishes what the real camera node does:

    wrist_camera/image_raw/compressed   sensor_msgs/CompressedImage   640x360 fisheye JPEG, 15 Hz
    wrist_camera/image_raw              sensor_msgs/Image             the same frame uncompressed (demo recorder)
    wrist_camera/camera_info            sensor_msgs/CameraInfo
    top_camera/image_raw[/compressed]   sensor_msgs/Image             fixed pinhole scene view (top_camera,
                                                                      top_fovy_deg, top_size parameters)
    sim/cubes                           vision_msgs/Detection3DArray  ground truth (id cube_<k>; "target" = the
                                                                      place target disc, when shown)
    sim/blocked                         sensor_msgs/JointState        joints held back by contact (see below)
    ~/reset                             std_srvs/Trigger              cubes back to their start poses
    ~/randomize                         std_srvs/Trigger              new light, table colour and top camera pose
                                                                      (domain randomization for demos; JSON answer)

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
`cubes`: k:x_cm,y_cm[,yaw_deg] separated by ';'; may change at run time (same cubes), applied by ~/reset.
`target`: x_cm,y_cm of the green place target disc ('' hides it); may change at run time.
"""

from __future__ import annotations

import math
import os
import sys
import time

import cv2
import mujoco
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from control_msgs.msg import JointTrajectoryControllerState
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from so101_sim import camera, scene  # noqa: E402


def parse_cubes(text: str, style: str = "paper") -> list[scene.Cube]:
    cubes = []
    for item in filter(None, (s.strip() for s in text.split(";"))):
        k, rest = item.split(":")
        v = [float(x) for x in rest.split(",")]
        cubes.append(scene.Cube(int(k), v[0] / 100, v[1] / 100, math.radians(v[2]) if len(v) > 2 else 0.0,
                                style=style))
    return cubes


def parse_target(text: str):
    """'x_cm,y_cm' -> (x, y) in m; '' -> None (no target shown)."""
    if not text.strip():
        return None
    x, y = (float(v) for v in text.split(","))
    return (x / 100, y / 100)


class World(Node):
    def __init__(self):
        super().__init__("so101_sim_world")
        dp = self.declare_parameter
        # "paper": coloured cubes with 6 ids (cubes:=true); "tag": wooden cubes, the number is the sticker id,
        # e.g. cubes:="50:22,-5" (the real arm's cubes, cubes:=tags)
        self.cube_style = dp("cube_style", "paper").value
        self.cubes = parse_cubes(dp("cubes", "0:22,-5,10;1:26,4,-25").value, self.cube_style)
        self.target_xy = parse_target(dp("target", "").value)
        # top camera: "eye_x,eye_y,eye_z,at_x,at_y,at_z" in m (base_link), vertical fov, image size
        tc = dp("top_camera", ",".join(str(v) for v in scene.TOP_CAMERA[0] + scene.TOP_CAMERA[1])).value
        v = [float(x) for x in tc.split(",")]
        self.top_camera = (tuple(v[:3]), tuple(v[3:6]))
        self.top_fovy = float(dp("top_fovy_deg", 60.0).value)
        # roll about the view axis, as so101_perception top_camera_calib.py reports it
        self.top_roll = math.radians(float(dp("top_roll_deg", 0.0).value))
        self.top_w, self.top_h = (int(x) for x in dp("top_size", "640x480").value.split("x"))
        # top_camera.yaml of the real top camera (top_camera_calib.py): its `sim` values replace the five above
        tf = dp("top_camera_file", "").value
        if tf:
            sim_cam = yaml.safe_load(open(os.path.expanduser(tf)))["sim"]
            v = [float(x) for x in sim_cam["top_camera"].split(",")]
            self.top_camera = (tuple(v[:3]), tuple(v[3:6]))
            self.top_fovy = float(sim_cam["top_fovy_deg"])
            self.top_roll = math.radians(float(sim_cam["top_roll_deg"]))
            self.top_w, self.top_h = (int(x) for x in sim_cam["top_size"].split("x"))
        self.arm_rgb = [float(x) for x in dp("arm_color", ",".join(str(v) for v in scene.ARM_RGB)).value.split(",")]
        self.fps = float(dp("fps", 15.0).value)
        self.frame_id = dp("frame_id", "wrist_camera_optical_frame").value
        self.jpeg_quality = int(dp("jpeg_quality", 80).value)
        self.block_tol = math.radians(float(dp("block_tol_deg", 0.5).value))
        # ROS angle = MuJoCo angle + this. 3.5 with the old jaws; 0 for the parallel gripper until its stall
        # angle on a real cube is measured
        self.grip_offset = math.radians(float(dp("gripper_offset_deg", 0.0).value))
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
        self.pub_raw = self.create_publisher(Image, "wrist_camera/image_raw", qos_profile_sensor_data)
        self.pub_top = self.create_publisher(Image, "top_camera/image_raw", qos_profile_sensor_data)
        self.pub_top_jpeg = self.create_publisher(CompressedImage, "top_camera/image_raw/compressed", qos_profile_sensor_data)
        self.top = None
        self.pub_truth = self.create_publisher(Detection3DArray, "sim/cubes", 10)
        self.create_service(Trigger, "~/reset", self.on_reset)
        self.create_service(Trigger, "~/randomize", self.on_randomize)
        self.add_on_set_parameters_callback(self.on_params)
        self.rng = np.random.default_rng(int(dp("seed", 0).value) or None)
        self.get_logger().info("waiting for robot_description ...")

    def on_description(self, msg: String):
        if self.sim is not None:
            return
        t0 = time.monotonic()
        model, info = scene.build(scene.resolve_packages(msg.data), self.cubes, self.hand_eye,
                                  top_camera=self.top_camera, top_fovy_deg=self.top_fovy)
        self.sim = scene.Sim(model)
        self.printed = scene.paint_arm(model, self.arm_rgb)
        self.sim.set_target(self.target_xy)
        K, D, size = camera.load_fisheye(self.calib)
        self.cam = camera.FisheyeCamera(model, K, D, size)
        self.info = self.camera_info(K, D, size)
        self.top = mujoco.Renderer(model, self.top_h, self.top_w)
        c = model.camera("top").id
        model.cam_quat[c] = self.top_quat(self.top_camera[0], self.top_camera[1])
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

    def top_quat(self, eye, at, extra_roll=0.0):
        """Orientation of the top camera looking from eye at at, turned by top_roll (+ extra_roll) about its axis."""
        q = scene.look_at_quat(np.asarray(eye, float), np.asarray(at, float))
        r = -(self.top_roll + extra_roll)                # MuJoCo turns the other way round
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, np.asarray(q, float), np.array([math.cos(r / 2), 0, 0, math.sin(r / 2)]))
        return out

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
        dt, self.last = min(now - self.last, 0.15), now     # real time; a stall does not explode the step
        if self.start_q is None:
            return
        target = dict(self.target)
        if self.grip_ref is not None:
            target["gripper"] = self.grip_ref
        target["gripper"] -= self.grip_offset
        self.sim.follow(target, dt)
        self.publish_blocked(target)

    def publish_blocked(self, target):
        """The jaws on a cube, closing harder than they move: the gripper is stalled at its present angle."""
        q = self.sim.joints()["gripper"]
        # both fingers: one alone still pushes the cube toward the middle
        touching = all(any(n.startswith("cube_") for n in self.sim.contacts_with(f)) for f in scene.FINGERS)
        if touching and target["gripper"] < q - self.block_tol:
            msg = JointState(name=["gripper"], position=[q + self.grip_offset], effort=[1.0])   # +1: cannot close further
            msg.header.stamp = self.get_clock().now().to_msg()
            self.pub_blocked.publish(msg)

    @staticmethod
    def raw(img, stamp, frame_id):
        m = Image(height=img.shape[0], width=img.shape[1], encoding="bgr8", step=img.shape[1] * 3, data=img.tobytes())
        m.header.stamp, m.header.frame_id = stamp, frame_id
        return m

    def jpeg(self, img, stamp, frame_id):
        m = CompressedImage(format="bgr8; jpeg compressed bgr8",
                            data=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])[1].tobytes())
        m.header.stamp, m.header.frame_id = stamp, frame_id
        return m

    def publish_camera(self):
        if self.start_q is None:
            return
        stamp = self.get_clock().now().to_msg()
        if self.pub_jpeg.get_subscription_count() or self.pub_raw.get_subscription_count() or self.pub_info.get_subscription_count():
            img = self.cam.render(self.sim.d)
            if self.pub_jpeg.get_subscription_count():
                self.pub_jpeg.publish(self.jpeg(img, stamp, self.frame_id))
            if self.pub_raw.get_subscription_count():
                self.pub_raw.publish(self.raw(img, stamp, self.frame_id))
            self.info.header.stamp = stamp
            self.pub_info.publish(self.info)
        if self.pub_top.get_subscription_count() or self.pub_top_jpeg.get_subscription_count():
            self.top.update_scene(self.sim.d, camera="top")
            img = cv2.cvtColor(self.top.render(), cv2.COLOR_RGB2BGR)
            if self.pub_top.get_subscription_count():
                self.pub_top.publish(self.raw(img, stamp, "top_camera"))
            if self.pub_top_jpeg.get_subscription_count():
                self.pub_top_jpeg.publish(self.jpeg(img, stamp, "top_camera"))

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
        if self.target_xy is not None:                       # the place target disc, id "target"
            d = Detection3D()
            d.header = out.header
            d.id = "target"
            d.bbox.center.position.x, d.bbox.center.position.y = self.target_xy
            d.bbox.size.x = d.bbox.size.y = 2 * scene.TARGET_RADIUS
            out.detections.append(d)
        self.pub_truth.publish(out)

    def on_randomize(self, req, resp):
        """Domain randomization of what the cameras see; the physics and the arm stay as they are."""
        if self.sim is None:
            resp.success, resp.message = False, "no world yet"
            return resp
        import json
        m, r = self.sim.m, self.rng
        if not hasattr(self, "nominal"):
            self.nominal = dict(light_diffuse=m.light_diffuse.copy(), light_pos=m.light_pos.copy(),
                                cam_pos=m.cam_pos[m.camera("top").id].copy(), cam_quat=m.cam_quat[m.camera("top").id].copy())
        out = {}
        # table: wood, grey or white (the real arm's table is covered with white paper), brighter or darker
        u = r.random()
        base = (np.array([0.55, 0.45, 0.35]) if u < 0.4 else np.full(3, r.uniform(0.3, 0.8)) if u < 0.7
                else np.full(3, r.uniform(0.85, 0.97)))
        rgb = np.clip(base * r.uniform(0.7, 1.3) + r.normal(0, 0.04, 3), 0.05, 1.0)
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name == "table":
                m.geom_rgba[g, :3] = rgb
        out["table_rgb"] = [round(float(v), 3) for v in rgb]
        # what lies around the table (the real top camera sees a carpet and furniture): any colour
        floor = r.uniform(0.1, 0.8, 3)
        m.geom_rgba[m.geom("floor").id, :3] = floor
        out["floor_rgb"] = [round(float(v), 3) for v in floor]
        # lights: intensity and position
        k = r.uniform(0.5, 1.3)
        m.light_diffuse[:] = self.nominal["light_diffuse"] * k
        m.light_pos[:] = self.nominal["light_pos"] + r.normal(0, 0.15, self.nominal["light_pos"].shape)
        out["light_gain"] = round(float(k), 3)
        # arm plastic: the same orange, a little lighter or darker and warmer or cooler
        rgb = np.clip(np.asarray(self.arm_rgb) * r.uniform(0.85, 1.15) + r.normal(0, 0.03, 3), 0.0, 1.0)
        scene.paint_arm(m, rgb, self.printed)
        out["arm_rgb"] = [round(float(v), 3) for v in rgb]
        # top camera: a few cm and degrees off its nominal place (it will not be mounted exactly there)
        c = m.camera("top").id
        eye = self.nominal["cam_pos"] + r.normal(0, 0.02, 3)
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, self.nominal["cam_quat"])
        at = eye + (-R0.reshape(3, 3)[:, 2]) * 0.5 + r.normal(0, 0.015, 3)
        m.cam_pos[c] = eye
        m.cam_quat[c] = self.top_quat(eye, at, r.normal(0, math.radians(1.5)))
        out["top_eye"] = [round(float(v), 3) for v in eye]
        resp.success, resp.message = True, json.dumps(out)
        return resp

    def on_params(self, params):
        """`cubes` may change at run time to new poses of the same cubes; ~/reset then puts them there."""
        for p in params:
            if p.name == "target":
                try:
                    xy = parse_target(p.value)
                except ValueError as e:
                    return SetParametersResult(successful=False, reason=f"bad target: {e}")
                self.target_xy = xy
                if self.sim is not None:
                    self.sim.set_target(xy)
                continue
            if p.name != "cubes":
                continue
            try:
                new = parse_cubes(p.value, self.cube_style)
            except (ValueError, IndexError) as e:
                return SetParametersResult(successful=False, reason=f"bad cubes: {e}")
            if sorted(c.k for c in new) != sorted(c.k for c in self.cubes):
                return SetParametersResult(successful=False, reason="the world has cubes "
                                           + ",".join(str(c.k) for c in self.cubes) + "; only their poses can change")
            self.cubes = new
        return SetParametersResult(successful=True)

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
        if node.top is not None:
            node.top.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
