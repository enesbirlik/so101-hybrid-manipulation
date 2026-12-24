#!/usr/bin/env python3
"""Socks and tag cubes on the table, from the fixed top camera -> /table_objects.

Subscribes  top_camera/image_full/compressed   1280x720 frames (published while subscribed)
            joint_states, robot_description    to cut the arm out of the image; without them only its colour
Publishes   table_objects                      vision_msgs/Detection3DArray in base_link, publish_hz
                                               and after every image looked at
            table_objects/intruder             std_msgs/Bool, publish_hz and at every change: somebody reaches into
                                               the work area (intruder.py), held for hold_s
            table_objects/compressed           annotated image, only while subscribed
Service     capture_table_reference            std_srvs/Trigger: the table is empty now, remember it
                                               (median of the last images -> reference_image)

The array's header.stamp is the time of the newest image that went through the detector (0: none yet), not of the
message: messages repeat the last picture, and an empty one without a new stamp says nothing about the table.

One Detection3D per object:
    id                              "sock_<n>" (stable while the sock is tracked) or "cube_<tag id>"
    header.stamp                    the image this pose was found in. Equal to the array's stamp: seen in the newest
                                    image. Older: only REMEMBERED (see below), do not go there because it is listed
    results[0].hypothesis           class_id "sock" | "cube", score 0..1
    results[0].pose.pose            same as bbox.center
    results[1]                      socks only, when there is one: a second-best grasp, same class_id, with a
                                    lower score; elsewhere on the sock or turned by 40 deg or more
    bbox.center                     sock: grasp point, yaw = closing direction of the jaws, in [-90, 90) deg
                                    cube: centre and yaw
    bbox.size                       sock: extent along the closing direction, across it, height (a guess)
A sock behind the arm keeps its last pose AND the stamp of that image, while its score halves every half_life_s.
The same when it is seen only in part, or as one heap with something that was not there before (another sock, a
hand, a sleeve): fabric is there, but nobody knows that it is the sock, or that the grasp is free. A heap that
stays for merged_s with nobody at the table is taken as it is, with a new grasp and a new stamp. A sock that is
gone from plain view is dropped after lost_s. A sock touching the hand's outline may be held: its score is halved.

table_objects/intruder: true is "stop". It is also true while there is no image younger than image_age_s: not
seeing is not the same as clear. Subscribers must treat a missing or old message as true. While it is true no
new sock is reported. It is a convenience, NOT a safety device: keep the emergency stop at hand.
"""

import os
import threading
import time
from collections import deque
from dataclasses import fields

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

import cube_detection as cd
import table_objects as to
from arm_mask import HAND_LINKS, ArmModel
from intruder import IntruderWatch, WatchParams

NEWEST = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def set_pose(p, x, y, z, yaw):
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.z, p.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))


class TableObjectsNode(Node):
    def __init__(self):
        super().__init__("table_objects")
        config = os.path.join(get_package_share_directory("so101_perception"), "config")

        def dp(name, default):
            return self.declare_parameter(name, default).value

        calib_file = dp("calibration_file", os.path.join(config, "top_camera.yaml"))
        cubes_file = dp("cubes_file", os.path.join(config, "cubes_wood_tags.yaml"))
        self.reference_image = os.path.expanduser(dp("reference_image", "~/.ros/so101_table_reference.png"))
        image_topic = dp("image_topic", "top_camera/image_full/compressed")
        self.frame = dp("target_frame", "base_link")
        self.max_hz = float(dp("max_detect_hz", 4.0))
        self.arm_margin_px = int(dp("arm_margin_px", 8))          # at 1280 wide
        self.joint_age_s = float(dp("joint_age_s", 0.3))       # older joint angles do not place the arm
        params = to.Params(**{f.name: f.type(dp(f.name, f.default)) for f in fields(to.Params)})
        track = to.TrackParams(**{f.name: f.type(dp(f.name, f.default)) for f in fields(to.TrackParams)})
        with open(calib_file) as f:
            calib = yaml.safe_load(f)
        watch = WatchParams(**{f.name: f.type(dp("intruder_" + f.name, f.default)) for f in fields(WatchParams)})
        self.watch_hz = float(dp("intruder_hz", 8.0))
        self.image_age_s = float(dp("image_age_s", 1.0))       # no image for this long: not known to be clear
        table_z, reference = self.table_z(dp), cv2.imread(self.reference_image)
        self.det = to.TableObjectDetector(calib, cd.load_cube_geometry(cubes_file), params, table_z, reference)
        self.watch = IntruderWatch(calib, watch, params, table_z, reference)
        self.socks, self.cubes = to.SockTracker(track), to.CubeMemory(track)
        self.lock = threading.Lock()                           # trackers, joints, frames
        self.arm, self.joints = None, deque(maxlen=400)
        self.new_reference, self.new_watch_reference = None, None
        self.looked_t = None
        self.looked_at = Time()                                # stamp of the newest image that was detected on
        self.frames, self.last_run = deque(maxlen=5), 0.0
        self.last_watch, self.watched, self.intruder = 0.0, None, None

        self.pub = self.create_publisher(Detection3DArray, "table_objects", 10)
        self.pub_image = self.create_publisher(CompressedImage, "table_objects/compressed", NEWEST)
        self.create_subscription(CompressedImage, image_topic, self.on_image, NEWEST,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        self.pub_intruder = self.create_publisher(Bool, "table_objects/intruder", 10)
        self.create_subscription(CompressedImage, image_topic, self.on_watch, NEWEST,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        light = MutuallyExclusiveCallbackGroup()
        self.create_subscription(JointState, "joint_states", self.on_joints, 50, callback_group=light)
        self.create_subscription(String, "robot_description", self.on_description, LATCHED, callback_group=light)
        self.create_service(Trigger, "capture_table_reference", self.on_capture, callback_group=light)
        self.create_timer(1.0 / float(dp("publish_hz", 5.0)), self.publish, callback_group=light)
        self.get_logger().info(
            f"{image_topic} -> table_objects; reference of the empty table: "
            + (self.reference_image if reference is not None else "none"))
        if reference is None:
            self.get_logger().warn("without a reference, things that always lie at the table's edge count as an "
                                   "intruder: clear the table and call capture_table_reference")

    def table_z(self, dp):
        z = float(dp("table_z", float("nan")))
        if not np.isnan(z):
            return z
        try:
            path = os.path.join(get_package_share_directory("so101_description"), "config", "so101_kinematics.yaml")
            with open(path) as f:
                return float(yaml.safe_load(f)["table_z"])
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"no table_z in so101_kinematics.yaml ({e}); using 0")
            return 0.0

    # -- the arm -------------------------------------------------------------------------
    def on_description(self, msg):
        try:
            self.arm = ArmModel(msg.data, base=self.frame)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"no arm model from robot_description ({e}); the arm is cut out by colour only")

    def on_joints(self, msg):
        t = stamp_s(msg.header.stamp) or self.get_clock().now().nanoseconds * 1e-9
        with self.lock:
            self.joints.append((t, dict(zip(msg.name, msg.position))))

    def arm_masks(self, t, det):
        """Silhouettes of the arm and of the hand around the time of the image, or None, None."""
        if self.arm is None:
            return None, None
        with self.lock:
            near = [(abs(tj - t), q) for tj, q in self.joints if abs(tj - t) <= self.joint_age_s]
        if not near:
            self.get_logger().warn("no joint_states at the time of the image; the arm is cut out by colour only",
                                   throttle_duration_sec=10.0)
            return None, None
        # the frame is stamped after it was taken: where the arm was shortly before counts too
        picks = [min(near, key=lambda n: n[0])[1], max(near, key=lambda n: (n[0] <= 0.12, n[0]))[1]]
        margin = round(self.arm_margin_px * det.size[1] / 1280)
        arm, hand = np.zeros(det.size, np.uint8), np.zeros(det.size, np.uint8)
        for q in picks:
            arm |= self.arm.mask(q, det.camera, det.size, margin)
            hand |= self.arm.mask(q, det.camera, det.size, margin, HAND_LINKS)
        return arm, hand

    # -- images --------------------------------------------------------------------------
    def on_image(self, msg):
        now = time.monotonic()
        if now - self.last_run < 1.0 / self.max_hz:
            return
        self.last_run = now
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        t = stamp_s(msg.header.stamp)
        with self.lock:
            self.frames.append(img)
            if self.new_reference is not None:
                self.det.set_reference(self.new_reference)
                self.new_reference = None
            known = [(tr.centre, tr.yaw, cd.geometry_of(self.det.geometry, k).edge) for k, tr, _ in self.cubes.items(t)]
        try:
            self.det.fit(img)                                  # its camera is needed for the silhouettes
            arm, hand = self.arm_masks(t, self.det)
            r = self.det.detect(img, arm, hand, known)
        except Exception as e:  # one bad image must not take the detector down
            self.get_logger().warn(f"detection failed on this image: {type(e).__name__}: {e}", throttle_duration_sec=5.0)
            return
        hidden = self.det.hidden_by(r.blocked)
        with self.lock:
            self.socks.update(r.socks, t, hidden, intruder=self.intruder_now())
            self.cubes.update(r.cubes, t, hidden)
            self.looked_at, self.looked_t = msg.header.stamp, t
            tracked = [(f"sock_{tr.k}", tr.sock, tr.grasps, self.socks.score(tr, t)) for tr in self.socks.confirmed()]
        self.publish()                                         # do not wait for the timer
        if self.pub_image.get_subscription_count():
            jpg = cv2.imencode(".jpg", to.draw(img, self.det, r, tracked), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
            self.pub_image.publish(CompressedImage(header=msg.header, format="jpeg", data=jpg.tobytes()))

    # -- people --------------------------------------------------------------------------
    def on_watch(self, msg):
        now = time.monotonic()
        if now - self.last_watch < 1.0 / self.watch_hz:
            return
        self.last_watch = now
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if img is None:
            return
        t = stamp_s(msg.header.stamp)
        with self.lock:
            ref, self.new_watch_reference = self.new_watch_reference, None
        try:
            if ref is not None:
                self.watch.set_reference(ref)
            img = self.watch.det.fit(img)
            arm, hand = self.arm_masks(t, self.watch.det)
            self.watch.update(img, t, arm, hand)
        except Exception as e:  # not looked at: image_age_s makes it an intruder
            self.get_logger().error(f"looking for people failed: {type(e).__name__}: {e}", throttle_duration_sec=5.0)
            return
        with self.lock:
            self.watched = t
            self.publish_intruder()

    def intruder_now(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        return self.watched is None or t - self.watched > self.image_age_s or self.watch.active(t)

    def publish_intruder(self):
        """With the lock held."""
        there = self.intruder_now()
        if there != self.intruder:
            blind = self.watched is None or not self.watch.active(self.get_clock().now().nanoseconds * 1e-9)
            self.get_logger().info("work area: " + ("clear" if not there else
                                                    "no fresh image, not known to be clear" if blind else
                                                    f"somebody is there ({self.watch.why})"))
            self.intruder = there
        self.pub_intruder.publish(Bool(data=there))

    def on_capture(self, _, response):
        with self.lock:
            frames = [f for f in self.frames if f.shape == self.frames[-1].shape] if self.frames else []
        if len(frames) < 3:
            response.success, response.message = False, "no images from the top camera yet"
            return response
        ref = np.median(np.stack(frames), axis=0).astype(np.uint8)
        os.makedirs(os.path.dirname(self.reference_image) or ".", exist_ok=True)
        if not cv2.imwrite(self.reference_image, ref):
            response.success, response.message = False, f"cannot write {self.reference_image}"
            return response
        with self.lock:
            on_table = len(self.socks.confirmed())
            self.new_reference = self.new_watch_reference = ref        # taken over with the next image
        response.success = True
        response.message = f"saved {self.reference_image}" + (
            f"; {on_table} sock-like thing(s) in view are now taken for a part of the table" if on_table else "")
        return response

    # -- output --------------------------------------------------------------------------
    def publish(self):
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        arr = Detection3DArray()
        arr.header.frame_id = self.frame
        with self.lock:
            self.publish_intruder()
            arr.header.stamp = self.looked_at
            socks = [(tr, self.socks.score(tr, t)) for tr in self.socks.confirmed() if tr.age(t) <= self.socks.p.hold_s]
            cubes = [c for c in self.cubes.items(t) if c[1].age(t) <= self.cubes.p.hold_s]
        p = self.det.p
        for tr, score in socks:
            d = self.detection(f"sock_{tr.k}", tr.last_seen)
            for i, g in enumerate(tr.grasps[:2]):
                h = ObjectHypothesisWithPose()
                h.hypothesis.class_id = "sock"
                h.hypothesis.score = float(score * (1.0 if i == 0 else 0.8 * min(1.0, g.score / max(tr.grasps[0].score, 1e-6))))
                set_pose(h.pose.pose, *g.xy, self.det.table_z + p.grasp_z, g.yaw)
                d.results.append(h)
            set_pose(d.bbox.center, *tr.grasps[0].xy, self.det.table_z + p.grasp_z, tr.grasps[0].yaw)
            d.bbox.size.x, d.bbox.size.y = tr.sock.size
            d.bbox.size.z = p.sock_height
            arr.detections.append(d)
        for k, tr, score in cubes:
            d = self.detection(f"cube_{k}", tr.last_stamp)
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = "cube", float(score)
            set_pose(h.pose.pose, *tr.centre, tr.yaw)
            d.results.append(h)
            set_pose(d.bbox.center, *tr.centre, tr.yaw)
            d.bbox.size.x = d.bbox.size.y = d.bbox.size.z = cd.geometry_of(self.det.geometry, k).edge
            arr.detections.append(d)
        self.pub.publish(arr)

    def detection(self, name, stamp):
        d = Detection3D(id=name)
        d.header.frame_id = self.frame
        if stamp == self.looked_t:                             # exactly the array's stamp, not rounded
            d.header.stamp = self.looked_at
        else:
            d.header.stamp.sec, d.header.stamp.nanosec = int(stamp), int((stamp - int(stamp)) * 1e9)
        return d


def main():
    rclpy.init()
    node = TableObjectsNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
