"""Transfer moves planned by MoveIt, executed by Motion (rclpy; moveit_py is not needed).

MoveIt only PLANS here (/plan_kinematic_path). The trajectory runs through motion.Motion, so the cancel, the watch for a
dropped object and the joint limits act on these moves exactly as on the straight descents.

- Goals are JOINT goals: the IK plugin solves position only on this 5-axis arm; poses come from grasp.py.
- Pilz PTP first: a straight joint-space move, the same every time. When it would collide (the pipeline's
  ValidateSolution checks it), a few OMPL plans, and the shortest one wins.
- Plans that turn wrist_roll beyond the camera cable's limit are dropped: MoveIt's own limits allow them.
- The scene: the table is part of the robot description; the objects on the table are boxes; the held object is
  attached to the hand, so its lower end is kept off the others.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, MoveItErrorCodes,
                             PlanningScene)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetStateValidity
from shape_msgs.msg import SolidPrimitive

from .kinematics import ARM, BASE, GRIPPER, HAND, within_limits
from .motion import MotionError, clamp_arm

HELD_ID = "held_object"
HAND_LINKS = ["gripper_link", "moving_jaw_so101_v1_link", "gripper_frame_link", "wrist_camera_mount_link", "wrist_camera_link"]
CODES = {v: k for k, v in vars(MoveItErrorCodes).items() if k.isupper() and isinstance(v, int)}


class PlanError(MotionError):
    def __init__(self, message, start_collision=False, touching=()):
        super().__init__(message)
        self.start_collision, self.touching = start_collision, set(touching)      # touching: names of the bodies


@dataclass
class JointPath:
    points: list
    velocities: list
    times: list
    planner: str = ""
    length: float = 0.0        # sum over the joints of the travel [rad]
    tried: list = field(default_factory=list)


def path_length(points) -> float:
    P = np.asarray(points, float)
    return float(np.sum(np.abs(np.diff(P, axis=0)))) if len(P) > 1 else 0.0


def shortest(paths, roll_limit):
    """The shortest path that keeps every joint inside the limits, or None."""
    ok = [p for p in paths if not any(within_limits(q, roll_limit, margin=1e-3) for q in p.points)]
    return min(ok, key=lambda p: p.length) if ok else None


def box(name, xyz, size, yaw=0.0) -> CollisionObject:
    o = CollisionObject(id=name, operation=CollisionObject.ADD)
    o.header.frame_id = BASE
    o.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size])]
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in xyz)
    p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    o.primitive_poses = [p]
    return o


class MoveItClient:
    def __init__(self, node, motion, callback_group, velocity=0.3, acceleration=0.3, ompl_plans=4, planning_time=1.0,
                 max_start_error=0.1):
        self.node, self.motion = node, motion
        self.velocity, self.acceleration = velocity, acceleration
        self.ompl_plans, self.planning_time = int(ompl_plans), planning_time
        self.max_start_error = max_start_error
        self.plan_client = node.create_client(GetMotionPlan, "/plan_kinematic_path", callback_group=callback_group)
        self.state_client = node.create_client(GetStateValidity, "/check_state_validity", callback_group=callback_group)
        self.scene_client = node.create_client(ApplyPlanningScene, "/apply_planning_scene", callback_group=callback_group)
        self.shown, self.attached = set(), False

    def ready(self, timeout=5.0) -> bool:
        return self.plan_client.wait_for_service(timeout) and self.state_client.wait_for_service(timeout) and self.scene_client.wait_for_service(timeout)

    def call(self, client, request, timeout):
        """Service call that a cancel interrupts (nothing moves while planning)."""
        fut = client.call_async(request)
        end = time.monotonic() + timeout
        while not fut.done():
            self.motion.check_cancel()
            if time.monotonic() > end:
                raise PlanError(f"no answer from move_group within {timeout:.0f} s")
            time.sleep(0.005)
        return fut.result()

    # --- scene ------------------------------------------------------------------------------------

    def set_scene(self, boxes, held_size=None, held_offset=None):
        """boxes: {name: (xyz, size, yaw)} on the table (replaces the previous set). held_size: box between the
        jaws, centred `held_offset` (in gripper_link)."""
        # Take the old things out first, each in its own diff: move_group refuses a whole diff when one removal names
        # something that is not there, and a detached object turns up in the world before it can be removed.
        a = AttachedCollisionObject(link_name=HAND)
        a.object.id, a.object.operation = HELD_ID, CollisionObject.REMOVE
        if self.attached:
            self.apply(self.diff(attached=[a]), strict=False)
            self.apply(self.diff(world=[CollisionObject(id=HELD_ID, operation=CollisionObject.REMOVE)]), strict=False)
            self.attached = False
        for name in sorted(self.shown - set(boxes)):
            self.apply(self.diff(world=[CollisionObject(id=name, operation=CollisionObject.REMOVE)]), strict=False)
            self.shown.discard(name)
        attached = []
        if held_size is not None:
            a = AttachedCollisionObject(link_name=HAND, touch_links=HAND_LINKS)
            a.object = box(HELD_ID, held_offset, held_size)
            a.object.header.frame_id = HAND
            attached, self.attached = [a], True
        self.shown |= set(boxes)
        self.apply(self.diff([box(name, *v) for name, v in boxes.items()], attached))

    @staticmethod
    def diff(world=(), attached=()):
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.world.collision_objects = list(world)
        scene.robot_state.attached_collision_objects = list(attached)
        return scene

    def apply(self, scene, strict=True):
        r = self.call(self.scene_client, ApplyPlanningScene.Request(scene=scene), 5.0)
        if strict and not r.success:
            raise PlanError("move_group refused the planning scene")

    # --- planning ---------------------------------------------------------------------------------

    def request(self, pipeline, planner, start, grip, goal, velocity):
        req = GetMotionPlan.Request()
        r = req.motion_plan_request
        r.group_name, r.pipeline_id, r.planner_id = "arm", pipeline, planner
        r.num_planning_attempts, r.allowed_planning_time = 1, float(self.planning_time)
        r.max_velocity_scaling_factor, r.max_acceleration_scaling_factor = float(velocity), float(self.acceleration)
        r.start_state.is_diff = True             # keeps the attached object
        r.start_state.joint_state.name = ARM + [GRIPPER]
        r.start_state.joint_state.position = [float(v) for v in start] + [float(grip)]
        r.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=n, position=float(v), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
            for n, v in zip(ARM, goal)])]
        res = self.call(self.plan_client, req, self.planning_time + 10.0).motion_plan_response
        code = res.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            return None, CODES.get(code, str(code))
        t = res.trajectory.joint_trajectory
        idx = [t.joint_names.index(n) for n in ARM]
        pts = [[float(p.positions[i]) for i in idx] for p in t.points]
        vel = [[float(p.velocities[i]) for i in idx] if p.velocities else [0.0] * len(ARM) for p in t.points]
        times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in t.points]
        return JointPath(pts, vel, times, f"{pipeline.split('_')[0]} {planner}", path_length(pts)), ""

    def touching(self, q, grip) -> list:
        """[(body, body)] in contact with the arm at these joints."""
        req = GetStateValidity.Request(group_name="arm")
        req.robot_state.is_diff = True               # keeps the attached object
        req.robot_state.joint_state.name = ARM + [GRIPPER]
        req.robot_state.joint_state.position = [float(v) for v in q] + [float(grip)]
        res = self.call(self.state_client, req, 5.0)
        return [] if res.valid else [(c.contact_body_1, c.contact_body_2) for c in res.contacts]

    def plan(self, goal, velocity=None, grip=None) -> JointPath:
        """Collision-free path from where the arm is to the joint goal. `grip` [rad]: plan with the jaws at this
        angle (they are opening meanwhile) instead of the measured one."""
        roll = self.motion.roll_limit
        why = within_limits(goal, roll)
        if why:
            raise PlanError(f"goal outside the limits: {why}")
        # the folded rest reads a hair outside the limits
        start, v = clamp_arm(self.motion.q_arm(), roll), velocity or self.velocity
        grip = self.motion.grip() if grip is None else grip
        path, code = self.request("pilz_industrial_motion_planner", "PTP", start, grip, goal, v)
        if path is not None:
            return path
        tried = [f"PTP {code}"]
        hits = self.touching(start, grip)            # the planners answer a plain FAILURE to that
        if hits:
            raise PlanError("in contact before the move: " + ", ".join(sorted({" - ".join(h) for h in hits})),
                            start_collision=True, touching={n for h in hits for n in h})
        found = []
        for _ in range(self.ompl_plans):
            path, code = self.request("ompl", "RRTConnect", start, grip, goal, v)
            tried.append(f"RRTConnect {code or f'{path.length:.2f} rad'}")
            if path is not None:
                found.append(path)
        best = shortest(found, roll)
        if best is None:
            raise PlanError("no plan: " + ", ".join(tried)
                            + (" (all of them turn the wrist beyond its limit)" if found else ""))
        best.tried = tried
        return best

    def execute(self, path: JointPath):
        """Run a plan through Motion. Refuses when the arm is no longer where the plan starts."""
        off = float(np.max(np.abs(np.asarray(path.points[0]) - clamp_arm(self.motion.q_arm(), self.motion.roll_limit))))
        if off > self.max_start_error:
            raise PlanError(f"the arm moved {math.degrees(off):.1f} deg since the plan was made")
        if len(path.points) < 2 or path.times[-1] < 0.05:
            return                                   # already there
        r = self.motion.run("arm", path.points[1:], times=path.times[1:], velocities=path.velocities[1:])
        if not r.ok:
            raise MotionError(f"arm move failed: {r.error}")
