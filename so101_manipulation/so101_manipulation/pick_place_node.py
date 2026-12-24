#!/usr/bin/env python3
"""Cube pick and place action server for the SO-101.

  /pick_cube   so101_manipulation_interfaces/action/PickCube    search, approach, refine, descend, grasp, verify, lift
  /place_cube  so101_manipulation_interfaces/action/PlaceCube   carry, refine (stacking), descend, release, retreat
  ~/open_gripper  std_srvs/Trigger   open the gripper slowly where the arm is (the only "let go" besides PlaceCube)
  ~/overview      std_srvs/Trigger   move to the overview pose, look, answer with the cubes seen (JSON)
  ~/state         std_msgs/String    (transient local) JSON: idle/busy, action, phase, cube held, last timing

Motion goes straight to arm_controller / gripper_controller as joint-space trajectories, each
segment checked against the table model (every link's mesh hull, the wrist camera and a carried
cube) before it is sent. See README.md for the parameters, the phases and the safety notes.
"""

from __future__ import annotations

import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Point
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from so101_manipulation_interfaces.action import PickCube, PlaceCube

from . import soft_grasp as sg
from .arm_owner import ArmOwner
from .cube_tracker import FrameClock, cube_key, edge_across, make_cube_tracker, stack_surface
from .kinematics import ARM, within_limits
from .grasp import (WEIGHT_TILTED, contact_watch, GraspPlanner, aim_view_pose, camera_pose, default_views, load_fisheye,
                    load_hand_eye, search_order, view_coverage, visible)
from . import clutter as cl
from .hooks import GripperTorqueLimitHook
from .kinematics import ArmModel, perception_config_dir
from .reach_map import publish_reach
from .motion import Canceled, Motion, MotionError
from .timing import PhaseTimer

NAN = float("nan")

# name: (default, description). Lengths in m unless _mm, angles in deg, speeds in rad/s on the
# joint that moves furthest unless _deg_s.
PARAMS = {
    # perception
    "cube_source": ("auto", "cube adapter: 'tracked' (/cubes/tracked, the detector's filter), 'detections' "
                            "(/cubes/detections + own median window), 'auto' (tracked when it reports the cube)"),
    "tracked_topic": ("/cubes/tracked", "filtered cubes (vision_msgs/Detection3DArray, score >= 0.5 = stable)"),
    "detections_topic": ("/cubes/detections", "per-frame cubes (vision_msgs/Detection3DArray)"),
    "obs_min_fresh": (3, "tracked: new image stamps after the arm stopped needed for a fresh stable estimate"),
    "cube_edge_mm": (30.0, "nominal cube edge: used when a detection carries no bbox.size (the ArUco detector "
                           "fills the nominal edge; the wood detector the measured box size)"),
    "obs_window_s": (1.5, "observations older than this (s) are not used for an estimate"),
    "obs_min_count": (5, "observations needed for a stable estimate"),
    "obs_max_spread_mm": (3.0, "stable: every observation within this of the median centre"),
    "obs_max_yaw_spread_deg": (4.0, "stable: every yaw (mod 90) within this of the median"),
    "obs_settle_s": (0.4, "after the arm stops, wait this long before observations count"),
    # search
    "search_pans_deg": ([0.0, -25.0, 25.0, -45.0, 45.0], "pan angles of the search views"),
    "search_initial_wait_s": (1.0, "first look for the cube where the arm is, this long"),
    "search_view_wait_s": (2.0, "wait for a stable cube at each view pose"),
    "search_gripper_deg": (12.0, "jaws nearly shut while searching (they hide less of the image); clamped to the floor"),
    "search_fresh_s": (1.0, "a stable estimate with obs_min_fresh observations from the last this many s skips the search"),
    "search_empty_frames": (6, "leave a view early once this many processed frames (/cubes/detections) after the "
                               "settle did not show the cube; 0 = always wait search_view_wait_s"),
    "search_aim_heights": ([0.22, 0.26, 0.18], "camera heights [m] tried for the first view, aimed at where the cube "
                                              "was last seen (the first that sees it wins)"),
    # overview
    "overview_poses_deg": ([0.0, -74.3, 41.4, 90.0, -85.0], "overview pose(s), 5 joints each (pan, lift, elbow, "
                                                             "wrist_flex, roll) [deg], flat list; grasp.overview_pose()"),
    "overview_wait_s": (3.0, "overview: wait at most this long per pose for fresh frames and stable tracks"),
    "overview_min_frames": (8, "overview: processed frames to see after the arm stopped"),
    # grasp geometry
    "open_deg": (30.0, "gripper opening for the approach (~53 mm gap)"),
    "grasp_tip_height": (0.011, "fixed jaw tip above the cube's bottom at the grasp (at most grasp_tip_frac x the "
                                "cube's height)"),
    "grasp_tip_frac": (0.45, "grasp tip at most this fraction of the cube's measured height above its bottom (cubes < 24 mm "
                              "only; lower tips push vertical jaws into the table clearance)"),
    "hover_height": (0.07, "fixed jaw tip above the cube's bottom at the hover (+ the cube's height over "
                           "cube_edge_mm for taller cubes)"),
    "retreat_clear_m": (0.02, "after a release the jaw tips rise this far over the released cube's top"),
    "retreat_wide_open_deg": (50.0, "...else the jaws open this wide and lean a little to rise off the cube"),
    "retreat_max_back_m": (0.08, "...drawing back toward the base by up to this when straight up is out of reach"),
    "stack_snap_m": (0.012, "stacking: nominal-size cubes: the lower cube's top snaps to a whole cube level when "
                            "this close; other sizes: a lower cube whose bottom is this close to the table has "
                            "its top at its measured height (or the top this node placed it at)"),
    "stack_min_rise_m": (0.01, "stacking: the lowest hover above the release height (vertical reach ends ~9 cm up)"),
    "hover_min_height": (0.05, "lowest hover tried when the hover is out of reach"),
    "descend_step": (0.01, "height step of the descent"),
    "gap_fraction": (0.5, "where the cube centre goes between the fixed (0) and moving (1) jaw tip; "
                          "0.5 = gap midpoint"),
    "allow_tilt": (True, "allow a tilted approach (<= max_tilt_deg) where vertical jaws do not reach"),
    "max_tilt_deg": (45.0, "largest jaw lean of the tilt sweep (far cubes lean out, near cubes lean in)"),
    "tilt_step_deg": (5.0, "lean step of the tilt sweep; the smallest lean that works is used"),
    "max_close_elev_deg": (20.0, "tilt sweep: closing direction at most this far off horizontal (jaw pads vs the "
                                 "cube's vertical faces)"),
    "tilt_contact_joint": ("auto", "contact joint for TILTED grasps: 'auto' = the joint a push against the jaw axis "
                                   "deflects most (Jacobian), or a joint name; vertical grasps use contact_joint"),
    "reach_file": ("", "reach table published on ~/reach (python3 -m so101_manipulation.reach_map); "
                       "'' = config/reach.yaml of this package"),
    "vertical_tol_deg": (3.0, "jaws count as vertical within this"),
    "freeze_lift_tilt_deg": (6.0, "lift / retreat of vertical grasps keep shoulder_lift still (its slow turn stick-slips "
                                  "against gravity); the jaws may lean this much above the grasp; 0 = off"),
    "ik_tolerance_mm": (2.0, "largest IK position error accepted"),
    "roll_limit_deg": (90.0, "|wrist_roll| never beyond this (camera cable)"),
    "min_final_clearance_mm": (3.0, "lowest point of the hand above the table at the grasp pose"),
    # close-up refinement
    "refine_max_iter": (1, "close-up refinements at the hover (1: re-target once, no second look; second looks only confirmed, 0.1-0.2 mm) (2026-12-11)"),
    "trim_tol_deg": (0.5, "hover trim: stop when every measured arm joint is within this of the plan (0.5 deg ~ 1.2 mm at the tip; with the friction offset the trims are <= 0.6 deg) (2026-12-11)"),
    "trim_max_iter": (1, "hover trim: correction moves at most (each applies the whole measured error; one pass placed cubes within 1-5 mm) (2026-12-11)"),
    "trim_max_bias_deg": (5.0, "hover trim: largest correction added to a joint command"),
    "trim_move_s": (0.4, "hover trim: duration of one correction move"),
    "trim_settle_s": (0.25, "hover trim: wait before each measurement"),
    "refine_min_shift_mm": (2.0, "re-target when the close-up estimate moved more than this"),
    "refine_max_shift_mm": (40.0, "abort when the close-up estimate moved more than this"),
    "refine_timeout_s": (3.0, "wait this long for refine_min_obs agreeing close-up observations"),
    "refine_extra_s": (2.0, "...and up to this much longer while the cube is seen but not yet agreed on"),
    "refine_min_obs": (4, "close-up: per-frame observations after the settle that must agree (the detector's "
                          "filter still holds the far view and is not used here)"),
    "refine_agree_mm": (3.0, "close-up: every observation within this of their median (and obs_max_yaw_spread_deg)"),
    "refine_look_rise_m": (0.04, "close-up: cube in none of the frames at the hover: look again from this much higher "
                                 "(0 = off)"),
    "refine_required": (False, "abort when the close-up sees no stable cube (else keep the far estimate)"),
    # contact on the way down (arm)
    "contact_joint": ("shoulder_lift", "joint whose lag (reference - feedback) shows a contact"),
    "descend_contact_lag_deg": (1.5, "contact zone: lag rise over the moving baseline = contact"),
    "free_descent_lag_deg": (4.5, "descent above the contact zone: lag over the hover baseline that stops it (safety net)"),
    "contact_warmup_s": (0.4, "contact zone: the first part of the move learns the moving lag baseline"),
    "contact_zone_speed_factor": (0.5, "contact zone: descent speed x this (0.5 of 0.4 = the old 0.2 rad/s; the free part above runs at 0.4; a 1 cm forced table touch stopped at 2.7-2.8 cm either way) (2026-12-11)"),
    "final_trim_tol_m": (0.003, "after the descent: trim again when the tip ended higher than its goal by more than this"),
    "contact_zone_m": (0.035, "the last part of the descent (tip within this of its goal) runs with the tight contact threshold"),
    "descend_lag_samples": (15, "controller states averaged after each step"),
    # soft grasp (gripper)
    "close_speed_deg_s": (6.0, "closing ramp speed inside the contact window (and close_slow_lead_deg above it)"),
    "close_fast_speed_deg_s": (20.0, "closing speed above the contact window + close_slow_lead_deg (no contact can "
                                     "count there); <= close_speed_deg_s: one slow ramp from open"),
    "close_slow_lead_deg": (3.5, "the slow part starts this far above the window (the contact baseline warms up)"),
    "open_during_approach": (True, "open the jaws during the move to the hover (the path is checked for closed, "
                                   "half-open and open jaws) instead of before it"),
    "open_speed_deg_s": (40.0, "opening speed (release, abort)"),
    "contact_lag_deg": (1.0, "contact when measured - commanded (= -(controller lag), positive when blocked) is this "
                                "far above its free-closing baseline"),
    "contact_samples": (3, "consecutive samples over the threshold"),
    "contact_load_pct": (0.0, "|load - baseline| that also counts as contact; 0 = off"),
    "squeeze_deg": (1.5, "hold target = contact angle - this, never below the floor"),
    "squeeze_mm": (1.5, "HARD FLOOR: no gripper command below the angle of a gap of (the cube's width between "
                        "the jaws) - this (30 mm -> ~11.5 deg); the closing ramp ends there"),
    "contact_window_deg": (5.0, "contact must lie within expected +- this, else abort"),
    "gap_zero_mm": (13.0, "jaw gap at 0 deg"),
    "gap_per_deg_mm": (1.35, "jaw gap per degree (<= 30 deg)"),
    "empty_deadband_deg": (0.56, "empty jaws stop this far above the command (servo deadband; real arm: "
                                 "command 11.48 -> 12.04 deg)"),
    "held_angle_margin_deg": (0.25, "held: measured > command + empty_deadband_deg + this"),
    "empty_angle_tol_deg": (0.15, "empty: measured <= command + empty_deadband_deg + this (and low current)"),
    "held_current_ma": (12.0, "held: or the gripper current at/above this (real arm: 13-20 mA with the cube, 6 empty)"),
    "empty_current_ma": (10.0, "empty: current below this"),
    "current_window_s": (0.3, "the current is averaged over this"),
    "drop_confirm_s": (0.25, "a held cube counts as dropped after the jaws read empty for this long"),
    "grip_settle_s": (0.4, "wait after the close before judging the grip"),
    "hold_ramp_s": (0.15, "time to move the command to the hold target"),
    "grasp_retries": (1, "retries after a contact outside the window"),
    "size_uncertainty_mm": (0.0, "paper profile: vision size error, widens the contact window (ArUco: nominal edge)"),
    "approach_side_mm": (11.5, "approach opening >= the angle of a gap of (cube width + 2 x this), at least open_deg"),
    "gripper_max_open_deg": (55.0, "largest approach opening (gap model extrapolated above 30 deg: the real gap is "
                                   "a little wider up to ~55 deg)"),
    "width_mismatch_mm": (6.0, "warn when the width measured at the contact differs from the vision width by more"),
    # grip profiles
    "grip_profile": ("paper", "'paper' (soft: gripper_torque_limit, squeeze_*, close_speed_deg_s) or 'wood' "
                              "(rigid: the wood_* values)"),
    "wood_hold_freeze_mm": (15.0, "wood: while a cube is held, no new cubes enter the memory and known ones move at most this "
                                  "(the held cube shows up as phantom boxes on the table)"),
    "wood_auto_id_min": (10, "cube ids >= this always use the wood profile (wood detector ids); <= 0 = off"),
    "wood_gripper_torque_limit": (300.0, "wood: gripper torque limit during the grasp, 0.1 % units (30 %)"),
    "wood_squeeze_deg": (4.0, "wood: hold target = contact angle - this (never below the floor)"),
    "wood_squeeze_mm": (4.0, "wood: floor = angle of (width - this - wood_size_uncertainty_mm); together capped at 10 mm (soft_grasp.MAX_SQUEEZE_MM)"),
    "wood_close_speed_deg_s": (16.0, "wood: closing speed inside the contact window (16: contact widths 29.6-30.9 mm for a 30 mm cube, same as at 8) (2026-12-11)"),
    "wood_size_uncertainty_mm": (6.0, "wood: vision size error (overview pose, synthetic: up to 5.8 mm), widens the contact window and lowers the floor"),
    "sim_contact_deg": (NAN, "MOCK ONLY: pretend a cube blocks the jaws at this angle (NaN = off); "
                             "refused unless robot_description uses mock_components"),
    "gripper_torque_limit": (200.0, "gripper torque limit during the grasp, 0.1 % units (200 = 20 %, holds a "
                                    "paper cube); <= 0 = do not touch it"),
    "gripper_torque_restore": (1000.0, "torque limit restored after the gripper opened (clamped by the hardware)"),
    "torque_limit_topic": ("/gripper_torque_controller/commands", "std_msgs/Float64MultiArray command topic"),
    "torque_limit_timeout_s": (3.0, "abort when the torque_limit readback does not match within this"),
    "torque_limit_required": (True, "abort when the torque limit interface is missing (skipped on mock hardware)"),
    # other cubes (clutter)
    "clutter_check": (True, "treat the other cubes the node knows (memory) as obstacles for the jaws"),
    "clutter_margin_mm": (5.0, "smallest distance between the hand (jaw / camera meshes below a cube's top + this) "
                               "and another cube along the hover-descent-grasp move"),
    "clutter_min_side_mm": (8.0, "smallest opening tried when the full one hits a neighbour: jaw gap = cube + 2 x this"),
    "clutter_max_age_s": (600.0, "cubes last seen longer ago than this are not obstacles"),
    # place
    "release_gap": (0.002, "release this much above the surface (contact stops earlier)"),
    "stack_max_age_s": (60.0, "the cube to stack on must have been seen this recently"),
    # motion / safety
    "transit_speed": (0.9, "rad/s, transit"),
    "approach_speed": (0.45, "rad/s, re-targeting at the hover"),
    "descend_speed": (0.4, "rad/s, descent above the contact zone (inside it: x contact_zone_speed_factor)"),
    "release_back_mm": (4.0, "after a release the jaws back off this far toward the fixed jaw before the hand rises "
                             "(rising at once pushed the cube ~7 mm forward); 0 = straight up"),
    "lift_speed": (0.45, "rad/s, lift / retreat"),
    "min_move_s": (0.8, "shortest move"),
    "settle_s": (0.3, "pause after each move"),
    "transit_clearance_mm": (45.0, "lowest point (arm, camera, carried cube) above the table on transits; "
                                   "a carried cube counts with its own height"),
    "via_height": (0.12, "tip height of the via pose above a target"),
    "table_z": (NAN, "table surface in base_link; NaN = so101_kinematics.yaml"),
}


class Fail(Exception):
    def __init__(self, phase, message):
        super().__init__(message)
        self.phase, self.message = phase, message


class PickPlaceNode(Node):
    def __init__(self):
        super().__init__("cube_pick_place")
        self.p = SimpleNamespace()
        for name, (default, desc) in PARAMS.items():
            setattr(self.p, name, self.declare_parameter(name, default, ParameterDescriptor(description=desc)).value)
        p = self.p
        self.arm_bias = None   # static servo error measured at the hover (trim_arm), reused for the descent
        self.cg = ReentrantCallbackGroup()
        self.model = ArmModel(table_z=p.table_z)
        self.roll_limit = math.radians(p.roll_limit_deg)
        self.planner = GraspPlanner(self.model, roll_limit=self.roll_limit, ik_tol_mm=p.ik_tolerance_mm,
                                    vertical_tol_deg=p.vertical_tol_deg, max_tilt_deg=p.max_tilt_deg,
                                    allow_tilt=p.allow_tilt, min_clearance=p.min_final_clearance_mm / 1000,
                                    tilt_step_deg=p.tilt_step_deg, max_close_elev_deg=p.max_close_elev_deg,
                                    freeze_lift_tilt_deg=p.freeze_lift_tilt_deg)
        self.reach_pub = publish_reach(self, p)     # HOOK(reach): latched ~/reach for the dashboard
        self.planner.roll_map()
        try:
            T_gc = load_hand_eye(perception_config_dir() / "wrist_camera_hand_eye.yaml")
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"no hand-eye file ({e}): only the near search views")
            T_gc = None
        self.T_gc = T_gc
        try:
            self.cam = load_fisheye(perception_config_dir() / "wrist_camera_fisheye.yaml")
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"no fisheye intrinsics ({e}): aimed views are not checked for visibility")
            self.cam = None
        self.views = default_views(self.model, T_gc, list(p.search_pans_deg))
        ov = [float(v) for v in p.overview_poses_deg]
        if len(ov) % 5:
            raise ValueError("overview_poses_deg: 5 joint angles per pose")
        self.overviews = [(f"overview{k}", np.radians(ov[5 * k:5 * k + 5])) for k in range(len(ov) // 5)]
        self.roll_limit_view = min(self.roll_limit, math.radians(85.0))
        for name, q in self.overviews:
            if np.any(np.abs(q[4]) > self.roll_limit + 1e-9):
                raise ValueError(f"{name}: wrist_roll beyond roll_limit_deg")
            cov = ""
            if T_gc is not None and self.cam is not None:
                f, _, _ = view_coverage(self.model, T_gc, self.cam, q, math.radians(p.search_gripper_deg))
                T = camera_pose(self.model, T_gc, q)
                cov = f": camera {(T[2, 3] - self.model.table_z) * 100:.0f} cm above the table, sees {f * 100:.0f} % " \
                      "of the 15-30 x +-15 cm work area"
            self.get_logger().info(f"{name} {np.degrees(q).round(1).tolist()} deg{cov}")
        self.frames = FrameClock(self, p.detections_topic, callback_group=self.cg)
        self.memory = {}     # cube -> {"centre": xyz or None (in the jaws), "yaw", "t" (monotonic, observation)}
        self.memory_lock = threading.Lock()
        self.tracker = make_cube_tracker(self, p.cube_source, p.detections_topic, p.tracked_topic,
                                         int(p.obs_min_fresh), window_s=p.obs_window_s,
                                         min_count=int(p.obs_min_count), max_spread_mm=p.obs_max_spread_mm,
                                         max_yaw_spread_deg=p.obs_max_yaw_spread_deg, callback_group=self.cg,
                                         default_edge=p.cube_edge_mm / 1000)
        self.motion = Motion(self, self.cg, p.min_move_s, self.roll_limit, p.settle_s)
        self.sg = sg.SoftGraspParams(
            closing_speed_deg_s=p.close_speed_deg_s, lag_deg=p.contact_lag_deg, samples=int(p.contact_samples),
            load_pct=p.contact_load_pct, squeeze_deg=p.squeeze_deg, window_deg=p.contact_window_deg,
            empty_deadband_deg=p.empty_deadband_deg, held_angle_margin_deg=p.held_angle_margin_deg,
            empty_angle_tol_deg=p.empty_angle_tol_deg, held_current_ma=p.held_current_ma, empty_current_ma=p.empty_current_ma,
            edge_mm=p.cube_edge_mm, squeeze_mm=p.squeeze_mm, gap_zero_mm=p.gap_zero_mm, gap_per_deg_mm=p.gap_per_deg_mm)
        self.floor_deg = sg.floor_deg(self.sg)
        # HARD RULE: every gripper goal this node sends is clamped to >= the floor (motion.py)
        self.motion.gripper_floor = math.radians(self.floor_deg)
        self.hook = GripperTorqueLimitHook(self, self.motion, p.gripper_torque_limit, p.gripper_torque_restore,
                                           p.torque_limit_topic, p.torque_limit_timeout_s, p.torque_limit_required)
        self.expected_contact = sg.expected_contact_deg(p.cube_edge_mm, p.gap_zero_mm, p.gap_per_deg_mm)
        self.edge = p.cube_edge_mm / 1000          # NOMINAL edge: fallback when a cube has no measured size
        self.nominal_floor_rad = math.radians(self.floor_deg)
        self.placed_tops = {}      # cube -> (xy, top above the table) where this node put it down
        # clutter: the jaws' and camera's mesh points (other cubes are obstacles), and the smallest
        # opening the fallback may use (never below the closing ramp's fast part)
        self.footprint = cl.HandFootprint(self.model)
        self.min_open_deg = self.min_open_for(self.sg)
        self.busy = threading.Lock()
        self.arm_owner = ArmOwner(self)
        self.status = {"state": "idle", "action": "", "cube": "", "phase": "", "held": None, "holding": None,
                       "last": None, "dropped": None}
        self.drop_watch = sg.DropWatch(p.drop_confirm_s)
        self.drop_reason = ""        # set by watch_grip during a goal, stops the carry
        self.state_pub = self.create_publisher(String, "~/state", QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._holding = None
        self.holding = None          # dict once a cube is held (property: publishes the state)
        self.timer = None
        self.is_mock = None
        self.create_subscription(String, "/robot_description", self.on_description,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL), callback_group=self.cg)
        self.goal = None
        self.pick_server = ActionServer(self, PickCube, "pick_cube", execute_callback=self.execute_pick,
                                        goal_callback=self.on_goal, cancel_callback=self.on_cancel,
                                        callback_group=self.cg)
        self.place_server = ActionServer(self, PlaceCube, "place_cube", execute_callback=self.execute_place,
                                         goal_callback=self.on_goal, cancel_callback=self.on_cancel,
                                         callback_group=self.cg)
        self.create_service(Trigger, "~/open_gripper", self.on_open_gripper, callback_group=self.cg)
        self.create_service(Trigger, "~/overview", self.on_overview, callback_group=self.cg)
        self.create_timer(0.5, self.update_memory, callback_group=self.cg)
        self.create_timer(1.0, self.publish_state, callback_group=self.cg)
        self.motion.abort_check = lambda: self.drop_reason
        self.create_timer(0.05, self.watch_grip, callback_group=MutuallyExclusiveCallbackGroup())
        sim ="" if math.isnan(p.sim_contact_deg) else f", SIMULATED contact at {p.sim_contact_deg:.1f} deg (mock only)"
        self.get_logger().info(
            f"ready: /pick_cube, /place_cube; table_z {self.model.table_z * 1000:.1f} mm, expected contact "
            f"{self.expected_contact:.1f} deg for a {p.cube_edge_mm:.0f} mm cube, gripper floor {self.floor_deg:.1f} deg, "
            f"{len(self.views)} search views + {len(self.overviews)} overview{sim}")

    # --- state topic, memory of where the cubes were ------------------------------------------

    @property
    def holding(self):
        return self._holding

    @holding.setter
    def holding(self, value):
        self._holding = value
        self.status["held"] = self.status["holding"] = None if value is None else value["cube"]
        self.status["held_size_mm"] = (None if value is None or value.get("size") is None
                                       else [round(float(v) * 1000, 1) for v in value["size"]])
        self.publish_state()

    def set_status(self, **kw):
        changed = any(self.status.get(k) != v for k, v in kw.items())
        self.status.update(kw)
        if changed:
            self.publish_state()

    def watch_grip(self):
        """While a cube is held (idle, lift, carry, descent; not while the jaws open): has it fallen out?
        Then the record is dropped, ~/state says so (`dropped`), and a running carry stops."""
        held = self.holding
        if held is None or self.status["phase"] == "release" or self.status["action"] == "open_gripper":
            self.drop_watch.reset()
            return
        try:
            g, cur = self.grip_measured_deg(), self.motion.gripper_current_ma(self.p.current_window_s)
        except KeyError:          # no /joint_states yet
            return
        gone = sg.lost(g, held["hold_deg"], held["held_deg"], held.get("sg", self.sg), cur)
        if not self.drop_watch.update(time.monotonic(), gone) or self.holding is not held:
            return
        why = f"the jaws closed from {held['held_deg']:.2f} to {g:.2f} deg, {cur:.0f} mA"
        phase = self.status["phase"] or "idle"
        self.get_logger().error(f"DROPPED {held['cube']} ({phase}): {why}")
        self.status["dropped"] = {"cube": held["cube"], "phase": phase}
        if self.goal is not None:
            self.drop_reason = f"dropped {held['cube']}: {why}"
        self.holding = None
        self.motion.gripper_floor = self.nominal_floor_rad
        self.drop_watch.reset()

    def publish_state(self):
        """~/state, JSON (see README "State topic")."""
        try:
            self.state_pub.publish(String(data=json.dumps(self.status, sort_keys=True)))
        except Exception:  # noqa: BLE001  (shutting down)
            pass

    def update_memory(self):
        """Per-cube memory for the whole session: the newest observation of every cube the tracker
        reports, unless the node knows better (picked: in the jaws; placed: where it was put).
        While a cube is held, observations near the jaw tip are the held cube itself (its marker can
        read as another id), not a cube in the scene: they are dropped."""
        tip = None
        if self.holding is not None:
            try:
                tip = np.asarray(self.model.tip(self.motion.q_arm()), float)
            except Exception:  # noqa: BLE001  (no joint state yet)
                tip = None
        for k in self.tracker.known():
            est = self.tracker.get(k)
            if est is None:
                continue
            if tip is not None and np.linalg.norm(np.asarray(est.centre, float) - tip) < 0.04:
                continue
            wood = self.profile_for(k).name == "wood"
            if wood and not est.stable:
                continue        # marker-less: one-off blobs (shadows, half-seen cubes) are not cubes yet
            t_obs = time.monotonic() - est.age_s
            with self.memory_lock:
                m = self.memory.get(k)
                if wood and self.holding is not None:
                    # the held cube is in the camera's view and, projected onto the table, shows up as
                    # boxes far from the jaw tip (real arm 2026-11-27: 6 phantom cubes during a stack,
                    # one refused the place). While holding: no new cubes, known ones must not move.
                    if m is None or m["centre"] is None or \
                            np.linalg.norm(np.asarray(est.centre, float)[:2] - m["centre"][:2]) > self.p.wood_hold_freeze_mm / 1000:
                        continue
                if m is None or t_obs > m["t"] + 1e-3:
                    c = np.array(est.centre, float)
                    self.memory[k] = {"centre": c, "yaw": float(est.yaw), "t": t_obs, "size": self.size_of(est)}
                    # two cubes cannot fill the same space: an older entry this close is the same cube
                    # under an id the detector has since replaced (wood ids, 2026-11-27: every cube
                    # listed twice after a two-pose overview). Stacked cubes differ by a cube in z.
                    near = 0.6 * float(np.min(self.memory[k]["size"]))
                    for j in [j for j, o in self.memory.items() if j != k and o["centre"] is not None
                              and o["t"] < t_obs and np.linalg.norm(o["centre"] - c) < near
                              and (self.holding is None or self.holding.get("cube") != j)]:
                        del self.memory[j]

    def remember(self, cube, centre, yaw=0.0, size=None):
        with self.memory_lock:
            old = self.memory.get(cube, {}).get("size")
            self.memory[cube] = {"centre": None if centre is None else np.array(centre, float), "yaw": float(yaw),
                                 "t": time.monotonic(), "size": old if size is None else np.asarray(size, float)}

    def mem_size(self, cube):
        with self.memory_lock:
            m = self.memory.get(cube)
        s = None if m is None else m.get("size")
        return np.full(3, self.edge) if s is None else np.asarray(s, float)

    def last_seen(self, cube):
        with self.memory_lock:
            m = self.memory.get(cube)
        return None if m is None else m["centre"]

    # --- plumbing -----------------------------------------------------------------------------

    def on_description(self, msg):
        self.is_mock = "mock_components/GenericSystem" in msg.data

    def on_goal(self, _goal):
        if self.busy.locked():
            self.get_logger().warn("goal rejected: another pick/place is running")
            return GoalResponse.REJECT
        if taken := self.arm_owner.taken():
            self.get_logger().warn(f"goal rejected: {taken}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_cancel(self, _gh):
        return CancelResponse.ACCEPT

    def feedback(self, phase, detail=""):
        self.get_logger().info(f"[{phase}] {detail}")
        self.set_status(phase=phase)
        if self.goal is None:
            return
        fb = self.goal.feedback_cls()
        fb.phase, fb.detail = phase, detail
        if hasattr(fb, "gripper_deg"):
            try:
                fb.gripper_deg = float(self.grip_measured_deg())
            except Exception:  # noqa: BLE001
                pass
        self.goal.handle.publish_feedback(fb)

    def begin(self, gh, feedback_cls, action="", cube=""):
        self.busy.acquire()
        self.goal = SimpleNamespace(handle=gh, feedback_cls=feedback_cls)
        self.motion.cancel_check = lambda: gh.is_cancel_requested
        self.timer = PhaseTimer()
        self.drop_reason = ""
        if action == "pick":
            self.status["dropped"] = None
        self.set_status(state="busy", action=action, cube=cube, phase="setup")

    def enter(self, phase):
        """Start timing `phase`; returns it (phase = self.enter("search"))."""
        if self.timer is not None:
            self.timer.enter(phase)
        return phase

    def finish_timing(self, action, cube, ok, failed_phase=""):
        """Stop the phase timer; log it and put it on ~/state; returns ' | timing [s]: ...'."""
        if self.timer is None:
            return ""
        self.timer.stop()
        tot = self.timer.totals()
        self.get_logger().info(f"{action} {cube} timing [s]: {self.timer.summary()}")
        self.status["last"] = {"action": action, "cube": cube, "success": bool(ok), "failed_phase": failed_phase,
                               "timing_s": tot}
        return f" | timing [s]: {self.timer.summary()}"

    def end(self):
        self.motion.cancel_check = lambda: False
        self.drop_reason = ""
        self.goal = None
        self.timer = None
        self.set_status(state="idle", action="", cube="", phase="")
        self.busy.release()

    def check_preconditions(self):
        if not self.motion.ready(5.0):
            raise Fail("setup", "no /joint_states or controller action servers (is the control stack running?)")
        if not math.isnan(self.p.sim_contact_deg) and self.is_mock is not True:
            raise Fail("setup", "sim_contact_deg is set but robot_description is not mock hardware: refusing")

    # --- gripper state (with the mock-only simulated cube) ------------------------------------

    def grip_sample(self):
        """(commanded deg, measured deg) of the gripper, measured with the simulated cube if enabled."""
        got = self.motion.samples_since("gripper", time.monotonic() - 0.5)
        if not got:
            g = math.degrees(self.motion.grip())
            return g, sg.simulated_measurement(g, g, self.p.sim_contact_deg)
        s = got[-1]
        ref, fb = math.degrees(s.ref["gripper"]), math.degrees(s.fb["gripper"])
        return ref, sg.simulated_measurement(ref, fb, self.p.sim_contact_deg)

    def grip_measured_deg(self):
        return self.grip_sample()[1]

    def gripper_to(self, deg, speed_deg_s):
        cur = math.degrees(self.motion.grip())
        dur = max(0.3, abs(cur - deg) / max(1.0, speed_deg_s))
        r = self.motion.run("gripper", [[math.radians(deg)]], times=[dur])
        if not r.ok:
            self.get_logger().warn(f"gripper move: {r.error}")

    # --- transit with clearance checks --------------------------------------------------------

    def raise_pose(self, q):
        up = np.array(q, float)
        up[1] = min(up[1], 0.0)
        up[2] = min(up[2], 0.3)
        up[4] = float(np.clip(up[4], -self.roll_limit, self.roll_limit))
        return up

    def above_pose(self, q_goal, grip):
        """Tip `via_height` above the goal's tip, jaws as vertical as reachable, same roll."""
        tip = self.model.tip(q_goal)
        off = self.model.gap_offset(q_goal, grip, self.p.gap_fraction)
        r = self.planner.solve((tip + off)[:2], self.p.via_height, None, grip, self.p.gap_fraction, WEIGHT_TILTED,
                               roll_hint=q_goal[4], roll_weight=0.5)
        return r.q if r.pos_err_mm < 10 else None

    def plan_path(self, q_goal, grip, load_below=0.0, with_above=True):
        """List of arm poses from here to q_goal whose straight joint moves keep the clearance.
        `grip` [rad] may be a list: the jaws move during the transit, every angle is checked."""
        need = self.p.transit_clearance_mm / 1000
        grips = list(grip) if isinstance(grip, (list, tuple)) else [grip]
        grip = grips[-1]
        qa = np.array(self.motion.q_arm())
        q_goal = np.array(q_goal, float)
        start_low = min(self.model.lowest_with_load(qa, g, load_below) for g in grips)
        goal_low = min(self.model.lowest_with_load(q_goal, g, load_below) for g in grips)
        vias = {"raise": self.raise_pose(qa)}
        if with_above:
            a = self.above_pose(q_goal, grip)
            if a is not None:
                vias["above"] = a
        cands = [[], ["above"], ["raise", "above"], ["raise"]]
        tried = []
        for c in cands:
            if any(v not in vias for v in c):
                continue
            path = [vias[v] for v in c] + [q_goal]
            pts = [qa] + path
            worst, ok = [], True
            for i in range(len(pts) - 1):
                req = need
                if i == 0:
                    req = min(req, start_low - 0.002)      # leaving a low pose: just do not go lower
                if i == len(pts) - 2:
                    req = min(req, goal_low - 0.002)       # arriving at a low pose
                clr = min(self.model.path_clearance(pts[i], pts[i + 1], g, load_below, n=25) for g in grips)
                worst.append(clr)
                if clr < req:
                    ok = False
                    break
            tried.append(f"{'+'.join(c) or 'direct'}: " + ", ".join(f"{w * 1000:.0f}" for w in worst) + " mm")
            if ok:
                return path
        raise Fail("transit", "no path with enough clearance (" + "; ".join(tried) + ")")

    def transit(self, q_goal, grip_deg, phase, load_below=0.0, speed=None, with_above=True, grip_from_deg=None):
        """Clearance-checked move to q_goal. grip_from_deg: the jaws move from there to grip_deg
        DURING the move (the path is checked for the start, middle and end angle)."""
        if grip_from_deg is None:
            path = self.plan_path(q_goal, math.radians(grip_deg), load_below, with_above)
            gh = None
        else:
            grips = [math.radians(a) for a in (grip_from_deg, (grip_from_deg + grip_deg) / 2, grip_deg)]
            path = self.plan_path(q_goal, grips, load_below, with_above)
            dur = max(0.3, abs(grip_deg - grip_from_deg) / max(1.0, self.p.open_speed_deg_s))
            gh = self.motion.send_async("gripper", [[math.radians(grip_deg)]], [dur])
        r = self.motion.run("arm", path, speed or self.p.transit_speed)
        if not r.ok:
            raise Fail(phase, f"arm move failed: {r.error}")
        if gh is not None and not self.motion.wait_result(gh, 5.0):
            raise Fail(phase, "gripper move failed")

    def continuous(self, points, speed, bias=None):
        """One move through `points` without stopping at the inner ones (like the descent): timed
        from the largest joint change per segment at `speed`, >= min_move_s in all."""
        q = np.asarray(self.motion.q_arm(), float) - (0.0 if bias is None else bias)
        d = [float(np.max(np.abs(np.asarray(points[0], float) - q)))]
        d += [float(np.max(np.abs(np.asarray(b, float) - np.asarray(a, float)))) for a, b in zip(points, points[1:])]
        total = max(self.motion.min_move_s, sum(d) / max(1e-3, speed))
        cum = np.cumsum(np.maximum(d, 1e-4))
        times = [float(total * c / cum[-1]) for c in cum]
        return self.motion.run("arm", points, times=times, bias=bias, through=True)

    # --- perception helpers -------------------------------------------------------------------

    def size_of(self, est):
        """[x, y, z] m of a cube estimate (x along its yaw axis), the nominal edge if it has none."""
        s = getattr(est, "size", None)
        return np.full(3, self.edge) if s is None else np.asarray(s, float)

    def surface_base(self, est):
        """Height of the cube's bottom above the table (0 on the table, ~edge on another cube)."""
        b = float(est.centre[2] - self.size_of(est)[2] / 2 - self.model.table_z)
        return b if b > 0.008 else 0.0

    # --- per-cube grip ------------------------------------------------------------------------

    def profile_for(self, cube) -> sg.GripProfile:
        """Grip profile of a cube: grip_profile, or 'wood' for ids >= wood_auto_id_min."""
        p = self.p
        name = str(p.grip_profile).strip().lower()
        try:
            k = int(cube_key(cube)[5:])
        except ValueError:
            k = -1
        if int(p.wood_auto_id_min) > 0 and k >= int(p.wood_auto_id_min):
            name = "wood"
        if name == "wood":
            return sg.GripProfile("wood", p.wood_gripper_torque_limit, p.wood_squeeze_deg, p.wood_squeeze_mm,
                                  p.wood_close_speed_deg_s, p.wood_size_uncertainty_mm)
        if name != "paper":
            raise Fail("setup", f"unknown grip_profile '{p.grip_profile}' (paper, wood)")
        return sg.GripProfile("paper", p.gripper_torque_limit, p.squeeze_deg, p.squeeze_mm, p.close_speed_deg_s,
                              p.size_uncertainty_mm)

    def min_open_for(self, P):
        """Smallest opening the clutter fallback may use for grasp params P (never below the fast part
        of the closing ramp)."""
        p = self.p
        expected = sg.expected_contact_deg(P.edge_mm, P.gap_zero_mm, P.gap_per_deg_mm)
        return max(cl.min_open_deg(P.edge_mm, p.clutter_min_side_mm, p.gap_zero_mm, p.gap_per_deg_mm),
                   expected + P.window_deg + 1.0, sg.floor_deg(P) + 2.0)

    def grip_for(self, cube, est, close_yaw=None):
        """Grasp parameters of THIS cube: width between the jaws (the edge across close_yaw; the wider
        horizontal edge when close_yaw is None), SoftGraspParams (floor, expected contact, window),
        approach opening, smallest clutter opening, profile."""
        p = self.p
        size = self.size_of(est)
        prof = self.profile_for(cube)
        width = (max(size[0], size[1]) if close_yaw is None else edge_across(size, est.yaw, close_yaw)) * 1000
        P = sg.params_for_width(self.sg, width, prof)
        wide = sg.params_for_width(self.sg, max(size[0], size[1]) * 1000, prof)
        open_deg = sg.approach_open_deg(max(size[0], size[1]) * 1000, p.open_deg, p.approach_side_mm,
                                        p.gripper_max_open_deg, p.gap_zero_mm, p.gap_per_deg_mm)
        return SimpleNamespace(profile=prof, size=size, width_mm=width, P=P,
                               expected=sg.expected_contact_deg(width, P.gap_zero_mm, P.gap_per_deg_mm),
                               floor=sg.floor_deg(P), open_deg=open_deg,
                               min_open_deg=min(open_deg, self.min_open_for(wide)))

    def heights_for(self, est):
        """(hover, lowest hover, grasp tip) above the table for this cube: the tip stays at most
        grasp_tip_frac x its height above its bottom; taller cubes hover higher by the extra height."""
        p = self.p
        base = self.surface_base(est)
        h = float(self.size_of(est)[2])
        extra = max(0.0, h - self.edge)
        return (p.hover_height + base + extra, p.hover_min_height + base + extra,
                base + min(p.grasp_tip_height, p.grasp_tip_frac * h))

    def look(self, cube, since, timeout):
        """Stable estimate of `cube` from observations after `since`, or None. Gives up early once
        search_empty_frames processed frames after `since` did not show the cube at all (it is not
        in view); while it is seen but not yet stable, waits up to `timeout`."""
        end = time.monotonic() + timeout
        n_empty = int(self.p.search_empty_frames)
        while time.monotonic() < end:
            self.motion.check_cancel()
            est = self.tracker.get(cube, since=since)
            if est is not None and est.stable:
                return est
            seen = est is not None and time.monotonic() - est.age_s >= since
            if not seen and n_empty > 0 and self.frames.count_since(since) >= n_empty:
                return None
            time.sleep(0.05)
        return None

    def aimed_view(self, centre, height=None):
        """A view with the camera looking down at `centre` (the cube's last known position), from
        the first of search_aim_heights that sees its top face past the jaws; None if none does."""
        if self.T_gc is None or centre is None:
            return None
        grip = math.radians(max(self.p.search_gripper_deg, self.floor_deg))
        top = np.array([centre[0], centre[1], centre[2] + (self.edge if height is None else height) / 2])
        for h in self.p.search_aim_heights:
            q = aim_view_pose(self.model, self.T_gc, top, float(h), self.roll_limit_view)
            if self.model.lowest(q, grip)[1] < self.p.transit_clearance_mm / 1000:
                continue
            if self.cam is None or visible(self.model, self.T_gc, self.cam, q, grip, top[None, :])[0]:
                return q
        return None

    def search_views(self, cube):
        """Where to look, in order: aimed at where the cube was last seen (this session), the
        overview pose(s), then autograb's views sorted by how close their optical axis points to
        that last known position."""
        hint = self.last_seen(cube)
        return search_order(self.model, self.T_gc, self.views, self.overviews, hint,
                            self.aimed_view(hint, float(self.mem_size(cube)[2])))

    def search(self, cube):
        p = self.p
        self.feedback("search", f"looking for {cube}")
        # already fresh and stable (e.g. right after an overview): no wait, no move
        est = self.tracker.get(cube, since=time.monotonic() - p.search_fresh_s)
        if est is not None and est.stable:
            self.feedback("search", f"{cube} fresh and stable: no search")
            return est
        est = self.look(cube, time.monotonic(), p.search_initial_wait_s)
        if est is not None:
            self.feedback("search", f"{cube} seen from here")
            return est
        views = self.search_views(cube)
        close_after_move = self.holding is None and abs(math.degrees(self.motion.grip()) - p.search_gripper_deg) > 2
        grip = math.degrees(self.motion.grip())
        for name, q in views:
            self.feedback("search", f"view {name}")
            try:
                self.transit(q, grip, "search", with_above=False)
            except Fail as e:
                self.get_logger().warn(f"view {name} skipped: {e.message}")
                continue
            if close_after_move:        # never close the jaws where the hand stood (see overview)
                self.gripper_to(p.search_gripper_deg, p.open_speed_deg_s)
                close_after_move = False
                grip = math.degrees(self.motion.grip())
            est = self.look(cube, time.monotonic() + p.obs_settle_s, p.search_view_wait_s)
            if est is not None:
                self.feedback("search", f"{cube} found from view {name}: ({est.centre[0] * 100:.1f}, "
                                        f"{est.centre[1] * 100:.1f}) cm, yaw {math.degrees(est.yaw):+.0f} deg")
                return est
        raise Fail("search", f"{cube} not found from {len(views)} view poses")

    # --- pick ---------------------------------------------------------------------------------

    # --- other cubes as obstacles (clutter) ----------------------------------------------------

    def neighbours(self, exclude, xy, bottom=0.0):
        """Obstacles: every cube in the memory (seen within clutter_max_age_s, not in the jaws) except
        `exclude`, within reach of the hand at xy. A cube's top comes from its height (stacks). Cubes
        under the target (xy within half an edge, top <= `bottom`, the target's bottom above the
        table, + 8 mm) are its support, like the table, not obstacles."""
        p = self.p
        if not p.clutter_check:
            return []
        self.update_memory()          # the 0.5 s timer may not have run yet (e.g. right after start-up)
        now = time.monotonic()
        with self.memory_lock:
            items = [(k, dict(m)) for k, m in self.memory.items()]
        out = []
        for k, m in items:
            if k in exclude or m["centre"] is None or now - m["t"] > p.clutter_max_age_s:
                continue
            c = np.asarray(m["centre"], float)
            size = np.full(3, self.edge) if m.get("size") is None else np.asarray(m["size"], float)
            foot = float(max(size[0], size[1]))       # square footprint of the longer edge (conservative)
            top = float(c[2] + size[2] / 2 - self.model.table_z)
            if np.linalg.norm(c[:2] - np.asarray(xy, float)[:2]) < foot / 2 and top <= bottom + 0.008:
                continue            # under the target: its support
            out.append(cl.Obstacle(k, c[:2].copy(), float(m["yaw"]), max(top, float(size[2])), foot))
        return cl.near(out, xy)

    def clutter_accept(self, obstacles, grips_deg, release_deg=None, edge=None):
        """accept(plan) for the planner (clutter.make_accept with this node's margin and the cube's edge)."""
        return cl.make_accept(self.footprint, obstacles, grips_deg, self.p.clutter_margin_mm / 1000,
                              self.edge if edge is None else edge, release_deg=release_deg)

    def openings(self, obstacles, open_deg=None, min_deg=None):
        """Jaw openings to try [deg], largest first (clutter.openings)."""
        return cl.openings(self.p.open_deg if open_deg is None else open_deg,
                           self.min_open_deg if min_deg is None else min_deg, obstacles)

    def clutter_refusal(self, what, xy, accepts, min_deg=None):
        return cl.refusal(what, xy, accepts, self.p.clutter_margin_mm / 1000,
                          self.min_open_deg if min_deg is None else min_deg)

    def plan_grasp(self, cube, est, prefer_roll=None):
        """Grasp plan for `cube` at `est`, clear of the other cubes the node knows (clutter.plan_among:
        a closing direction whose jaws stay clear, else a smaller opening, else a refusal naming the
        neighbour). plan.open_deg = the jaw opening to approach with."""
        base = self.surface_base(est)
        p = self.p
        obstacles = self.neighbours({cube}, est.centre[:2], base)
        t0 = time.monotonic()
        g = self.grip_for(cube, est)
        size = g.size
        hover_h, hover_min_h, grasp_h = self.heights_for(est)
        # an irregular box: close across its narrower edge first (smaller width, less opening)
        narrow = None
        if abs(size[0] - size[1]) > 0.004:
            narrow = [y for y in self.planner.close_options(est.yaw)
                      if edge_across(size, est.yaw, y) <= min(size[0], size[1]) + 1e-9]

        def plan_fn(open_deg, accept):
            res = None
            for yaws in ([narrow] if narrow else []) + [None]:
                res = self.planner.plan_cube(est.centre[:2], est.yaw, math.radians(open_deg), hover_h, hover_min_h,
                                             grasp_h, p.descend_step, p.gap_fraction, prefer_roll=prefer_roll,
                                             close_yaws=yaws, cube_bottom=base, edge=float(size[2]), accept=accept)
                if res[0] is not None:
                    break
            return res
        plan, msg, accepts = cl.plan_among(plan_fn, self.footprint, obstacles, g.open_deg, g.min_open_deg,
                                           p.clutter_margin_mm / 1000, float(max(size[0], size[1])))
        if plan is None:
            raise Fail("approach", self.clutter_refusal(f"no clear grasp of {cube}", est.centre[:2], accepts,
                                                        g.min_open_deg) or msg)
        plan.grasp_tip_rel = grasp_h - base      # fixed tip above the cube's bottom at the grasp
        if obstacles:
            near_ = min(obstacles, key=lambda o: np.linalg.norm(o.xy - est.centre[:2]))
            self.get_logger().info(
                f"clutter: {len(obstacles)} cube(s) near {cube} (closest {near_.describe(est.centre[:2])}): closing along "
                f"{math.degrees(plan.close_yaw):+.0f} deg, jaws {plan.open_deg:.1f} deg, hand {plan.clutter_m * 1000:.0f} mm "
                f"from {plan.clutter_with or '-'}; {sum(a.stats['rejected'] for a in accepts)} option(s) dropped "
                f"({'; '.join(sorted({o.name for o in obstacles}))}); {time.monotonic() - t0:.1f} s")
        return plan

    def close_up(self, cube, since):
        """Close-up estimate from per-frame detections taken after `since` (not the detector's filter,
        whose window still holds the far view): stable once refine_min_obs of them agree within
        refine_agree_mm. Waits refine_timeout_s after `since`, and up to refine_extra_s longer while
        the cube is seen but not yet agreed on. (estimate or None, why)."""
        p = self.p
        n_min, agree = int(p.refine_min_obs), float(p.refine_agree_mm)
        end = since + p.refine_timeout_s
        hard_end = end + max(0.0, p.refine_extra_s)
        est = None
        while True:
            self.motion.check_cancel()
            now = time.monotonic()
            est = self.tracker.fresh(cube, since, n_min, agree, p.obs_max_yaw_spread_deg)
            if est is not None and est.stable:
                return est, ""
            if now > hard_end or (now > end and est is None):
                break
            time.sleep(0.05)
        frames = self.frames.count_since(since)
        if frames == 0:
            return None, ("the detector processed no frame since the arm stopped (is it running? its motion gate "
                          "ignores frames while a joint reports > max_joint_speed)")
        if est is None:
            return None, f"{cube} in none of the {frames} frames since the arm stopped"
        return None, (f"{est.count} close-up observations in {frames} frames do not agree: spread "
                      f"{est.spread_mm:.1f} mm / {est.yaw_spread_deg:.1f} deg (limit {agree:.1f} mm)")

    def refine(self, cube, est, plan):
        """Close-up re-detection at the hover from fresh per-frame detections (close_up). Any face of
        the cube counts (the 2026-11-21 scripts skipped the refinement when the close-up saw another
        part of the object). Returns (est, plan, total shift mm)."""
        p = self.p
        total = 0.0
        for k in range(int(p.refine_max_iter)):
            since = time.monotonic() + p.obs_settle_s
            new, why = self.close_up(cube, since)
            if new is None and "in none of" in why and p.refine_look_rise_m > 0:
                # the cube is in no frame from the hover (behind a jaw, or off the image): look again from
                # higher up, then come back down to the (re-planned) hover
                up = self.planner.solve_at(plan, plan.hover_h + p.refine_look_rise_m,
                                           math.radians(plan.open_deg or p.open_deg))
                if up.ok:
                    self.feedback("refine", f"{why}: looking from {p.refine_look_rise_m * 100:.0f} cm higher")
                    r = self.motion.run("arm", [up.q], p.approach_speed)
                    if not r.ok:
                        raise Fail("refine", f"look-up move failed: {r.error}")
                    new, why = self.close_up(cube, time.monotonic() + p.obs_settle_s)
                    if new is None:
                        r = self.motion.run("arm", [plan.hover.q], p.approach_speed)
                        if not r.ok:
                            raise Fail("refine", f"move back to the hover failed: {r.error}")
            if new is None:
                if p.refine_required:
                    raise Fail("refine", f"no stable close-up view of {cube}: {why}")
                self.feedback("refine", f"no stable close-up estimate ({why}): keeping the far one")
                break
            shift = float(np.linalg.norm(new.centre[:2] - est.centre[:2]) * 1000)
            dyaw = math.degrees(sg_fold(new.yaw - est.yaw))
            self.feedback("refine", f"close-up {k + 1}: ({new.centre[0] * 100:.1f}, {new.centre[1] * 100:.1f}) cm from "
                                    f"{new.count} frames (spread {new.spread_mm:.1f} mm), shift {shift:.1f} mm, "
                                    f"yaw {dyaw:+.1f} deg")
            if shift > p.refine_max_shift_mm:
                raise Fail("refine", f"close-up estimate {shift:.0f} mm from the far one (max {p.refine_max_shift_mm:.0f}): "
                                     "wrong cube or bad calibration")
            at_hover = np.max(np.abs(np.asarray(self.motion.q_arm()) - np.asarray(plan.hover.q))) < math.radians(2.0)
            if shift <= p.refine_min_shift_mm and abs(dyaw) < 3.0 and at_hover:
                est = new
                break
            old_open = plan.open_deg or p.open_deg
            plan = self.plan_grasp(cube, new, prefer_roll=plan.roll)
            total += shift
            est = new
            if abs((plan.open_deg or p.open_deg) - old_open) > 0.5:      # the clutter check chose another opening
                self.gripper_to(plan.open_deg, p.open_speed_deg_s)
            r = self.motion.run("arm", [plan.hover.q], p.approach_speed)
            if not r.ok:
                raise Fail("refine", f"re-target move failed: {r.error}")
        return est, plan, total

    def trim(self, q):
        p = self.p
        return self.motion.trim_arm(q, p.trim_tol_deg, int(p.trim_max_iter), p.trim_max_bias_deg,
                                    move_s=p.trim_move_s, settle_s=p.trim_settle_s)

    def clear_released(self, plan, surface, held, open_deg=None):
        """After a release: get the jaw tips `retreat_clear_m` above the released cube's top. A stack
        hover can sit only ~1 cm over the release (vertical reach ends ~9 cm up), where the open jaws
        still straddle the cube; closing them there later carried the top cube off (2026-11-22). Rise
        straight up if reachable, else rise while drawing back toward the base."""
        p = self.p
        hsize = np.asarray(held.get("size") if held.get("size") is not None else np.full(3, self.edge), float)
        top = surface + float(hsize[2])                              # released cube's top above the table
        goal_h = top + p.retreat_clear_m
        q_now = np.asarray(self.motion.q_arm())
        h_now = float(self.model.tip(q_now)[2] - self.model.table_z)
        if h_now >= goal_h:
            return
        grip = math.radians(p.open_deg if open_deg is None else open_deg)
        xy0 = np.asarray(plan.centre_xy, float)
        u = xy0 / max(1e-9, float(np.linalg.norm(xy0)))
        for d in np.arange(0.0, p.retreat_max_back_m + 1e-6, 0.01):
            r = self.planner.check(self.planner.solve(xy0 - u * d, goal_h, plan.close_yaw, grip, 0.5,
                                                      roll_hint=float(q_now[4]), seeds=[q_now]), grip)
            if r.ok:
                self.feedback("retreat", f"clear of the cube: tip {h_now * 100:.1f} -> {goal_h * 100:.1f} cm"
                                         + (f", {d * 100:.0f} cm back" if d > 0 else ""))
                self.motion.run("arm", [r.q], p.lift_speed)
                return
        # Out of vertical reach (third level): open the jaws wide (the moving jaw swings up and away) and
        # let them lean a little, rising straight up; every jaw tip over the cube may only go up along
        # the joint-space path (how the real arm got off a 3-level stack, 2026-11-22).
        wide = math.radians(p.retreat_wide_open_deg)
        self.gripper_to(p.retreat_wide_open_deg, p.open_speed_deg_s)
        q_now = np.asarray(self.motion.q_arm())
        start = self.model.tips(q_now, wide)[1:]
        foot = float(max(hsize[0], hsize[1])) / 2 + 0.014

        def over(pt):
            return abs(pt[0] - xy0[0]) < foot and abs(pt[1] - xy0[1]) < foot
        mid = (start[0][:2] + start[1][:2]) / 2
        for h in (goal_h, goal_h - 0.005, goal_h - 0.01):
            r = self.planner.solve(mid, h, None, wide, 0.5, vertical_weight=15.0, roll_hint=float(q_now[4]),
                                   seeds=[q_now], roll_weight=0.05)
            q1 = np.asarray(r.q)
            if r.pos_err_mm > 3 or abs(q1[4]) > self.roll_limit or within_limits(q1, self.roll_limit):
                continue
            rises = all(pt[2] >= st[2] - 3e-4
                        for s_ in np.linspace(0, 1, 40)
                        for pt, st in zip(self.model.tips(q_now + s_ * (q1 - q_now), wide)[1:], start) if over(st))
            if rises:
                self.feedback("retreat", f"clear of the cube: jaws {p.retreat_wide_open_deg:.0f} deg, leaning "
                                         f"{r.tilt_deg:.0f} deg, tip {h_now * 100:.1f} -> {h * 100:.1f} cm")
                self.motion.run("arm", [q1], p.lift_speed * 0.5)
                return
        self.get_logger().warn(f"no pose {p.retreat_clear_m * 100:.0f} cm over the released cube: the jaws stay at "
                               f"{h_now * 100:.1f} cm (cube top {top * 100:.1f} cm)")

    def descend(self, plan, grip_deg, stop_on_contact_ok=False):
        """One continuous move down through plan.descent with a contact stop. Returns the index of the
        descent point nearest to where the hand ended; raises on contact unless stop_on_contact_ok
        (place: contact = the cube is down)."""
        p = self.p
        j, sgn = p.contact_joint, 1.0
        if plan.line is not None and p.tilt_contact_joint:      # HOOK(tilt): contact joint of a tilted grasp
            j, sgn = contact_watch(self.model, plan, p.tilt_contact_joint)
        # at the hover, in free space: take out the servos' static error, and reuse it below
        self.arm_bias = self.trim(plan.hover.q)
        self.feedback("descend", "hover trim " + ", ".join(f"{n.split('_')[1]} {math.degrees(b):+.1f}"
                                                         for n, b in zip(ARM, self.arm_bias) if abs(b) > 1e-4))
        # Gravity alone drifts the lag as the arm goes down (+1.1 deg over 6 cm at servo P 32; up to
        # +2.8 deg at full stretch with lift P 24, 2026-11-22, nothing touched). Nothing can be touched
        # until the tip is near its goal, so the descent is two moves: down to `contact_zone_m` above the
        # goal with only a wide safety threshold, then the lag baseline is measured again and the last
        # part runs with the tight one.
        # In the contact zone the baseline is measured WHILE moving: at full stretch the tracking lag of a
        # moving shoulder alone is ~2.8 deg, so a baseline taken standing still stopped the arm at once.
        # The first `contact_warmup_s` of that move learn it; contact = a rise over it. The wide
        # threshold over the hover baseline stays active throughout.
        peak = [0.0]
        hover_base = sgn * self.motion.mean_lag(j, int(p.descend_lag_samples))
        state = {"zone": False, "t0": 0.0, "dyn": [], "base": None}

        def monitor(samples):
            for s_ in samples:
                lag = sgn * math.degrees(s_.ref[j] - s_.fb[j])
                if lag - hover_base > p.free_descent_lag_deg:
                    peak[0] = max(peak[0], lag - hover_base)
                    return True
                if not state["zone"]:
                    continue
                if s_.t - state["t0"] < p.contact_warmup_s:
                    state["dyn"].append(lag)
                    continue
                if state["base"] is None:
                    state["base"] = float(np.median(state["dyn"][len(state["dyn"]) // 2:])) if state["dyn"] else lag
                ex = lag - state["base"]
                peak[0] = max(peak[0], ex)
                if ex > p.descend_contact_lag_deg:
                    return True
            return False
        pts = [r.q for r in plan.descent]
        hs = list(plan.heights)
        k = next((n for n, h in enumerate(hs) if h <= hs[-1] + p.contact_zone_m + 1e-6), 0)
        phases = ([(pts[:k], False)] if k > 0 else []) + [(pts[k:], True)]
        self.feedback("descend", f"down to {hs[-1] * 100:.1f} cm; contact watch tight below {hs[k] * 100:.1f} cm")
        # ONE trajectory through both phases (two goals stopped the arm between them, and every new goal
        # made the servos restart from rest: a visible jerk, 2026-11-23). The tight watch starts when
        # the trajectory's clock reaches the contact zone; the speed changes there without a stop.
        prev_q = np.asarray(plan.hover.q)
        all_pts, times, t_end, t_zone = [], [], 0.0, 0.0
        for seg, zone in phases:
            if not seg:
                continue
            speed = p.descend_speed * (p.contact_zone_speed_factor if zone else 1.0)
            span = float(np.max(np.abs(np.asarray(seg[-1]) - prev_q)))
            total = max(self.motion.min_move_s, span / max(1e-3, speed))
            if zone:
                total = max(total, p.contact_warmup_s * 3)
                t_zone = t_end
            times += [t_end + total * (n + 1) / len(seg) for n in range(len(seg))]
            all_pts += list(seg)
            t_end += total
            prev_q = np.asarray(seg[-1])
        run_t0 = time.monotonic()

        def monitor_timed(samples):
            for s_ in samples:
                if not state["zone"] and s_.t - run_t0 >= t_zone:
                    state.update(zone=True, t0=s_.t, dyn=[], base=None)
                if monitor([s_]):
                    return True
            return False
        res = self.motion.run("arm", all_pts, times=times, monitor=monitor_timed, bias=self.arm_bias, through=True)
        h_now = float(self.model.tip(np.asarray(self.motion.q_arm()))[2] - self.model.table_z)
        i = int(np.argmin([abs(h - h_now) for h in plan.heights]))
        if res.stopped:
            msg = f"contact at {h_now * 100:.1f} cm ({j} lag rise {peak[0]:+.1f} deg)"
            if stop_on_contact_ok:
                self.feedback("descend", msg + ": stopping here")
                return i
            self.feedback("descend", msg + ": backing up")
            if plan.line is not None:       # HOOK(tilt): back out along the jaw axis
                self.continuous(plan.retreat_poses(i, exit=False), p.lift_speed, bias=self.arm_bias)
            else:
                self.motion.run("arm", [plan.hover.q], p.lift_speed, bias=self.arm_bias)
            raise Fail("descend", f"something under the jaws: {msg}")
        if not res.ok:
            raise Fail("descend", f"arm move failed: {res.error}")
        self.feedback("descend", f"down at {h_now * 100:.1f} cm, {j} lag rise peak {peak[0]:+.2f} deg")
        # At full stretch the hover trim does not hold down to the bottom (35 cm, 10 deg lean: the tip
        # stopped 13 mm high, the jaws held the cube by its top edge and lost it in the lift,
        # 2026-11-22). No contact was seen, so the jaws are still free around the cube: trim again here.
        if not stop_on_contact_ok and h_now - hs[-1] > p.final_trim_tol_m:
            self.arm_bias = self.trim(pts[-1])
            h2 = float(self.model.tip(np.asarray(self.motion.q_arm()))[2] - self.model.table_z)
            self.feedback("descend", f"bottom trim: tip {h_now * 100:.1f} -> {h2 * 100:.1f} cm (goal {hs[-1] * 100:.1f})")
        return len(plan.descent) - 1

    def soft_close(self, P=None, expected=None):
        """Close slowly down to the floor (never lower), stop early on a contact, then judge the grip.
        P / expected: this grasp's SoftGraspParams and expected contact angle (grip_for), default the
        nominal cube's.

        Returns (state, hold command deg, contact event or None, why) with state one of
        sg.HELD / sg.EMPTY / sg.UNCERTAIN, or "early" for a contact above the window (something
        wider than the cube between the jaws; the jaws are frozen there)."""
        p = self.p
        P = self.sg if P is None else P
        expected = self.expected_contact if expected is None else expected
        # static baseline: the gripper standing open
        t0 = time.monotonic()
        time.sleep(0.3)
        lags = []
        for s in self.motion.samples_since("gripper", t0):
            ref, fb = math.degrees(s.ref["gripper"]), math.degrees(s.fb["gripper"])
            lags.append(sg.simulated_measurement(ref, fb, p.sim_contact_deg) - ref)
        load0 = self.motion.gripper_load()
        start = self.grip_measured_deg()
        end = sg.ramp_end_deg(expected, P)          # = the floor
        # fast down to slow_from (above the window, where no contact counts), slow from there to the floor
        ramp, slow_from = sg.close_ramp(start, expected, P, p.close_fast_speed_deg_s, p.close_slow_lead_deg)
        assert ramp[-1][0] == end and all(a >= end for a, _ in ramp)     # HARD RULE: never below the floor
        dur = ramp[-1][1]
        det = sg.ContactDetector(P, static_baseline_lag=float(np.median(lags)) if lags else 0.0,
                                 static_baseline_load=0.0 if math.isnan(load0) else load0,
                                 ignore_above_deg=expected + P.window_deg,
                                 baseline_below_deg=slow_from + 1e-6)
        self.feedback("grasp", f"closing {start:.1f} -> {slow_from:.1f} fast, -> {end:.2f} deg (floor) at "
                               f"{P.closing_speed_deg_s:.0f} deg/s, {dur:.1f} s in all; contact expected at "
                               f"{expected:.1f} deg, abort above {expected + P.window_deg:.1f}")
        traj = sg.ramp_trajectory(start, ramp, P)
        assert traj[-1][0] == end and all(a >= end for a, _, _ in traj)
        dur = traj[-1][2]
        gh = self.motion.send_async("gripper", [[math.radians(a)] for a, _, _ in traj], [t for _, _, t in traj],
                                    velocities=[[math.radians(v)] for _, v, _ in traj])
        res = gh.get_result_async()
        last = time.monotonic()
        ev = None
        done_at = None
        deadline = last + dur + 3.0
        while ev is None and time.monotonic() < deadline:
            if self.motion.cancel_check():
                self.motion.stop_all()
                raise Canceled()
            for s in self.motion.samples_since("gripper", last):
                last = s.t
                ref, fb = math.degrees(s.ref["gripper"]), math.degrees(s.fb["gripper"])
                ev = det.update(s.t, ref, sg.simulated_measurement(ref, fb, p.sim_contact_deg), self.motion.gripper_load())
                if ev:
                    break
            # the ramp is over: 0.3 s more of samples for a late contact, then judge the grip
            # (the controller state never stops coming, so "no sample for 0.3 s" never happened:
            # every close without contact used to run into the deadline, 3 s later)
            if ev is None and res.done():
                done_at = done_at or time.monotonic()
                if time.monotonic() - done_at > 0.3:
                    break
            time.sleep(0.005)
        hold = end
        if ev is not None:
            if ev.angle_deg > expected + P.window_deg:
                # freeze where the jaws are (no further squeeze); the caller opens again
                self.motion.run("gripper", [[math.radians(ev.angle_deg)]], times=[0.1], settle=False)
                return "early", NAN, ev, (f"contact at {ev.angle_deg:.1f} deg, expected {expected:.1f} "
                                          f"+- {P.window_deg:.1f} (width {P.edge_mm:.1f} mm)")
            hold = sg.hold_target_deg(ev.angle_deg, P)              # >= the floor
            self.motion.run("gripper", [[math.radians(hold)]], times=[p.hold_ramp_s], settle=False)
            meas = sg.gap_mm(ev.angle_deg, P)
            self.feedback("grasp", f"contact at {ev.angle_deg:.2f} deg (by {ev.by}): measured width {meas:.1f} mm "
                                   f"(vision {P.edge_mm:.1f}), holding at {hold:.2f} deg")
            if abs(meas - P.edge_mm) > p.width_mismatch_mm:
                self.get_logger().warn(f"width at the contact {meas:.1f} mm vs vision {P.edge_mm:.1f} mm "
                                       f"(> {p.width_mismatch_mm:.0f} mm apart): holding on the measured contact")
        # judge the grip standing still: angle vs where empty jaws stop, and the current
        time.sleep(p.grip_settle_s)
        g = self.grip_measured_deg()
        cur = self.motion.gripper_current_ma(p.current_window_s)
        state, why = sg.grip_state(g, hold, P, cur)
        return state, hold, ev, why

    def back_off(self, plan, phase, why):
        """Open slowly and rise to the hover (after a miss at the bottom)."""
        self.feedback(phase, f"{why}: opening and backing up")
        self.gripper_to(plan.open_deg or self.p.open_deg, self.p.open_speed_deg_s)
        self.hook.restore()
        self.continuous(plan.retreat_poses(), self.p.lift_speed, bias=self.arm_bias)   # tilted: along the line, then up
        self.motion.gripper_floor = self.nominal_floor_rad

    def execute_pick(self, gh):
        res = PickCube.Result()
        res.contact_angle_deg = res.hold_angle_deg = res.held_angle_deg = NAN
        try:
            cube = cube_key(gh.request.cube_id)
        except ValueError:
            cube = str(gh.request.cube_id)
        self.begin(gh, PickCube.Feedback, "pick", cube)
        phase = self.enter("setup")
        try:
            self.check_preconditions()
            cube = cube_key(gh.request.cube_id)
            if self.holding is not None:
                # the record may be stale: someone took the cube out of the jaws by hand
                g = self.grip_measured_deg()
                state, why = sg.grip_state(g, self.holding["hold_deg"], self.holding.get("sg", self.sg),
                                           self.motion.gripper_current_ma(self.p.current_window_s))
                if state != sg.EMPTY:
                    raise Fail("setup", f"already holding {self.holding['cube']}: place it first ({why})")
                self.feedback("setup", f"{self.holding['cube']} is no longer between the jaws ({why})")
                self.holding = None
                self.motion.gripper_floor = self.nominal_floor_rad
                self.hook.restore()
            p = self.p
            phase = self.enter("search")
            est = self.search(cube)
            plan = None
            for attempt in range(int(p.grasp_retries) + 1):
                phase = self.enter("approach")
                plan = self.plan_grasp(cube, est, prefer_roll=None if plan is None else plan.roll)
                open_deg = plan.open_deg
                self.feedback("approach", plan.summary() + (
                    f"; clutter: jaws {open_deg:.1f} deg, hand {plan.clutter_m * 1000:.0f} mm from {plan.clutter_with}"
                    if plan.clutter_with else ""))
                grip_now = math.degrees(self.motion.grip())
                if abs(grip_now - open_deg) > 2:
                    q_now = self.motion.q_arm()
                    if self.model.lowest(q_now, math.radians(open_deg))[1] < 0.02:
                        raise Fail("approach", "too low to open the jaws here")
                    if p.open_during_approach:
                        # the jaws open on the way; the path is checked for closed, half-open and open jaws
                        self.transit(plan.hover.q, open_deg, "approach", grip_from_deg=grip_now)
                    else:
                        self.gripper_to(open_deg, p.open_speed_deg_s)
                        self.transit(plan.hover.q, open_deg, "approach")
                else:
                    self.transit(plan.hover.q, open_deg, "approach")
                phase = self.enter("refine")
                est, plan, shift = self.refine(cube, est, plan)
                res.refine_shift_mm = float(shift)
                res.cube_position = Point(x=float(est.centre[0]), y=float(est.centre[1]), z=float(est.centre[2]))
                res.cube_yaw_deg = float(math.degrees(est.yaw))
                res.wrist_roll_deg = float(math.degrees(plan.roll))
                res.jaw_tilt_deg = float(plan.grasp.tilt_deg)
                if gh.request.hover_only:
                    bias = self.trim(plan.hover.q)
                    self.feedback("refine", "hover trim " + ", ".join(
                        f"{n.split('_')[1]} {math.degrees(b):+.1f}" for n, b in zip(ARM, bias) if abs(b) > 1e-4))
                    res.success, res.message = True, f"hovering over {cube} (dry run): {plan.summary()}"
                    res.message += self.finish_timing("pick", cube, True)
                    gh.succeed()
                    return res
                phase = self.enter("descend")
                # this cube's grip: the width between the jaws for the chosen closing direction
                grip = self.grip_for(cube, est, plan.close_yaw)
                self.feedback("descend", f"{grip.profile.name} grip: {grip.width_mm:.1f} mm between the jaws (box "
                                         f"{'x'.join(f'{v * 1000:.0f}' for v in grip.size)} mm), contact expected at "
                                         f"{grip.expected:.1f} deg, floor {grip.floor:.2f} deg, window "
                                         f"+-{grip.P.window_deg:.1f}, torque limit {grip.profile.torque_limit:.0f}")
                # HOOK(torque-limit): 20 % (paper) / 45 % (wood) during the grasp, confirmed by the
                # readback; checked here while the arm is still at the hover
                self.hook.set_grasp_limit(grip.profile.torque_limit)
                ok, why = self.hook.lower(is_mock=self.is_mock is True)
                self.feedback("descend", why)
                if not ok:
                    raise Fail("grasp", f"{why}: not grasping")
                self.descend(plan, plan.open_deg)
                phase = self.enter("grasp")
                # HARD RULE: this cube's floor for every gripper goal while it may be between the jaws
                self.motion.gripper_floor = math.radians(grip.floor)
                state, hold, ev, why = self.soft_close(grip.P, grip.expected)
                if ev is not None:
                    res.contact_angle_deg = float(ev.angle_deg)
                if state == "early":
                    self.back_off(plan, "grasp", why)
                    if attempt < int(p.grasp_retries):
                        self.feedback("grasp", f"retry {attempt + 1}")
                        continue
                    raise Fail("grasp", why)
                res.hold_angle_deg = float(hold)
                phase = self.enter("verify")
                self.feedback("verify", f"{state}: {why}")
                if state != sg.HELD:
                    self.back_off(plan, "verify", "not held")
                    raise Fail("verify", f"not held: {why}")
                if ev is None:
                    res.contact_angle_deg = float(self.grip_measured_deg())
                # the held cube's size: vision, with the edge between the jaws as measured at the contact
                held_size = np.array(grip.size, float)
                width = sg.gap_mm(res.contact_angle_deg, grip.P) if ev is not None else grip.width_mm
                if abs(width - grip.width_mm) > p.width_mismatch_mm:
                    d = plan.close_yaw - est.yaw
                    held_size[0 if abs(math.cos(d)) >= abs(math.sin(d)) else 1] = width / 1000
                self.holding = {"cube": cube, "hold_deg": hold, "contact_deg": res.contact_angle_deg,
                                "held_deg": float(self.grip_measured_deg()),
                                "grasp_h": getattr(plan, "grasp_tip_rel", p.grasp_tip_height), "roll": plan.roll,
                                "size": held_size, "width_mm": width, "sg": grip.P, "open_deg": grip.open_deg,
                                "min_open_deg": grip.min_open_deg}
                if plan.line is not None:
                    # HOOK(tilt): a tilted hold is placed with the same hand orientation (lean + roll)
                    self.holding.update(lean=plan.lean, cube_in_hand=plan.cube_in_hand,
                                        grasp_h=plan.grasp_h - self.surface_base(est))
                phase = self.enter("lift")
                self.remember(cube, None)        # in the jaws now, not where it was seen
                self.feedback("lift", f"to {plan.hover_h * 100:.1f} cm")
                # one continuous move back up through the descent points (no stop at each)
                # tilted grasps: back out along the jaw axis first, then up (retreat_poses)
                r = self.continuous(plan.retreat_poses(), p.lift_speed, bias=self.arm_bias)
                if not r.ok:
                    raise Fail("lift", f"lift failed: {r.error}")
                time.sleep(0.3)
                g = self.grip_measured_deg()
                res.held_angle_deg = float(g)
                ok, why = sg.held(g, hold, grip.P, self.motion.gripper_current_ma(p.current_window_s))
                if not ok:
                    self.holding = None
                    self.motion.gripper_floor = self.nominal_floor_rad
                    raise Fail("lift", f"lost the cube while lifting: {why} (gripper left as it is)")
                res.success = True
                res.message = (f"holding {cube}: contact {res.contact_angle_deg:.2f} deg ({width:.1f} mm), hold "
                               f"command {hold:.2f}, measured {g:.2f} after the lift")
                self.feedback("lift", res.message)
                res.message += self.finish_timing("pick", cube, True)
                gh.succeed()
                return res
            raise Fail(phase, "out of retries")
        except Canceled:
            res.message, res.failed_phase = f"canceled during {phase}: motion stopped where it was", phase
            res.message += self.finish_timing("pick", cube, False, phase)
            self.get_logger().warn(res.message)
            gh.canceled()
            return res
        except (Fail, MotionError) as e:
            res.failed_phase = getattr(e, "phase", phase)
            res.message = getattr(e, "message", str(e))
            self.get_logger().error(f"pick failed in {res.failed_phase}: {res.message}")
            res.message += self.finish_timing("pick", cube, False, res.failed_phase)
            gh.abort()
            return res
        finally:
            if self.holding is None:
                self.motion.gripper_floor = self.nominal_floor_rad
            self.end()

    # --- place --------------------------------------------------------------------------------

    def execute_place(self, gh):
        res = PlaceCube.Result()
        self.begin(gh, PlaceCube.Feedback, "place", "" if self.holding is None else self.holding["cube"])
        phase = self.enter("setup")
        held = None
        try:
            self.check_preconditions()
            if self.holding is None:
                # e.g. after a restart of this node with a cube still between the jaws: trust the grip
                # itself (same rule as the verify after a pick), never an uncertain one
                g = self.grip_measured_deg()
                # only closed jaws can hold a cube: open jaws (29.6 deg) are far "above empty" too, and
                # were taken for a held cube once (2026-11-22)
                top = self.expected_contact + self.sg.window_deg
                if g > top:
                    raise Fail("setup", f"not holding a cube (PickCube first): jaws open at {g:.1f} deg "
                                        f"(a held {self.p.cube_edge_mm:.0f} mm cube keeps them below {top:.1f})")
                state, why = sg.grip_state(g, self.floor_deg, self.sg,
                                           self.motion.gripper_current_ma(self.p.current_window_s))
                if state != sg.HELD:
                    raise Fail("setup", f"not holding a cube (PickCube first): {why}")
                self.holding = {"cube": "cube (held at start)", "hold_deg": self.floor_deg, "contact_deg": g, "held_deg": g,
                                "grasp_h": self.p.grasp_tip_height, "roll": self.motion.q_arm()[4],
                                "size": np.full(3, self.edge), "sg": self.sg}
                self.feedback("setup", f"a cube is between the jaws: {why}")
            p, req, held = self.p, gh.request, self.holding
            grip = held["hold_deg"]
            hsize = np.asarray(held.get("size") if held.get("size") is not None else np.full(3, self.edge), float)
            held_h, held_foot = float(hsize[2]), float(max(hsize[0], hsize[1]))
            rel_open = held.get("open_deg", p.open_deg)
            rel_min = held.get("min_open_deg", self.min_open_deg)
            yaws = None
            target = np.array([req.x, req.y], float)
            surface = 0.0
            on = req.on_cube_id.strip()
            if on:
                lower = self.tracker.get(on)
                if lower is None or lower.age_s > p.stack_max_age_s:
                    raise Fail("setup", f"{cube_key(on)} not seen in the last {p.stack_max_age_s:.0f} s")
                target = lower.centre[:2].copy()
                surface, how = stack_surface(lower.centre, self.size_of(lower), self.model.table_z, self.edge,
                                             p.stack_snap_m, self.placed_tops.get(cube_key(on)))
                self.feedback("setup", f"{cube_key(on)}: top {surface * 1000:.1f} mm above the table ({how}); "
                                       f"held cube {held_h * 1000:.0f} mm tall")
                yaws = self.planner.close_options(lower.yaw)
            elif not math.isnan(req.yaw_deg):
                yaws = self.planner.close_options(math.radians(req.yaw_deg))
            release_h = surface + held["grasp_h"] + p.release_gap
            hover_h = release_h + (p.hover_height - p.grasp_tip_height)
            # the other cubes (not the held one, not the one to stack on, not the ones under it)
            skip = {held["cube"]} | ({cube_key(on)} if on else set())

            def plan_at(xy, yaws_):
                obstacles = self.neighbours(skip, xy, surface)
                acc = (self.clutter_accept(obstacles, [grip], release_deg=self.openings(obstacles, rel_open, rel_min),
                                           edge=held_foot)
                       if obstacles else None)
                where = f"({xy[0] * 100:.1f}, {xy[1] * 100:.1f}) cm"
                if held.get("lean") is not None:
                    # HOOK(tilt): same lean and roll as at the grasp, so the cube stays flat; its yaw
                    # follows from the pan (no closing-direction choice)
                    pl, why = self.planner.plan_place_held(
                        xy, surface + held_h / 2 + p.release_gap, held["cube_in_hand"], held["lean"], held["roll"],
                        math.radians(grip), p.hover_height - p.grasp_tip_height, p.descend_step, edge=held_h)
                    if pl is None:
                        raise Fail("carry", f"no place pose at {where} for a cube "
                                            f"held at {math.degrees(held['lean']):+.0f} deg lean: {why}")
                    if acc is not None and not acc(pl)[0]:
                        raise Fail("carry", self.clutter_refusal(f"no clear place at {where}", xy, [acc], rel_min))
                    pl.release_deg = pl.release_deg or rel_open
                    return pl
                heights = list(np.arange(hover_h, release_h + (p.stack_min_rise_m if on else 0.03) - 1e-4, -0.005))
                options = [yaws_ if yaws_ is not None else [None]]
                if yaws_ is None and acc is not None:
                    # free yaw: if the roll-free solution meets a neighbour, try other closing directions
                    pan = math.atan2(xy[1], xy[0])
                    options.append([pan + math.radians(15.0 * k) for k in range(6)])
                pl, reasons = None, []
                for ys in options:
                    for tilted in ((False, True) if p.allow_tilt else (False,)):
                        pl, more = self.planner.plan_vertical(xy, ys, math.radians(grip), heights, release_h,
                                                              p.descend_step, 0.5, prefer_roll=self.motion.q_arm()[4],
                                                              tilted=tilted, accept=acc)
                        reasons += more
                        if pl is not None:
                            break
                    if pl is not None or acc is None or acc.stats["rejected"] == 0:
                        break
                if pl is None:
                    why = self.clutter_refusal(f"no clear place at {where}", xy, [acc], rel_min) if acc is not None else ""
                    raise Fail("carry", why or f"no place pose at {where}: " + " | ".join(reasons[:3]))
                pl.release_deg = pl.release_deg or rel_open
                if obstacles:
                    self.get_logger().info(f"clutter: {len(obstacles)} cube(s) near the place {where}: closing along "
                                           f"{math.degrees(pl.close_yaw):+.0f} deg, release opening {pl.release_deg:.1f} "
                                           f"deg, hand {pl.clutter_m * 1000:.0f} mm from {pl.clutter_with or '-'}")
                return pl
            phase = self.enter("carry")
            plan = plan_at(target, yaws)
            self.feedback("carry", plan.summary())
            self.transit(plan.hover.q, grip, "carry", load_below=held["grasp_h"])
            if on:
                phase = self.enter("refine")
                new, why = self.close_up(cube_key(on), time.monotonic() + p.obs_settle_s)
                if new is not None:
                    shift = float(np.linalg.norm(new.centre[:2] - target) * 1000)
                    self.feedback("refine", f"{cube_key(on)} close-up shift {shift:.1f} mm")
                    if shift > p.refine_max_shift_mm:
                        raise Fail("refine", f"{cube_key(on)} moved {shift:.0f} mm: not stacking")
                    if shift > p.refine_min_shift_mm:
                        target = new.centre[:2].copy()
                        plan = plan_at(target, self.planner.close_options(new.yaw))
                        r = self.motion.run("arm", [plan.hover.q], p.approach_speed)
                        if not r.ok:
                            raise Fail("refine", r.error)
                else:
                    self.feedback("refine", f"lower cube: no stable close-up ({why}): using the remembered pose")
            if self.drop_reason:      # fell out between two moves
                raise MotionError(self.drop_reason)
            phase = self.enter("descend")
            i = self.descend(plan, grip, stop_on_contact_ok=True)
            phase = self.enter("release")
            self.feedback("release", f"opening slowly to {plan.release_deg:.1f} deg")
            self.gripper_to(plan.release_deg, p.open_speed_deg_s)
            self.hook.restore()
            q_rel = plan.descent[i].q
            tip = self.model.tip(q_rel)
            centre = tip + self.model.gap_offset(q_rel, math.radians(grip), 0.5)
            if plan.cube_in_hand is not None:
                Th = self.model.hand(q_rel)
                centre = Th[:3, :3] @ plan.cube_in_hand + Th[:3, 3]
            res.placed_position = Point(x=float(centre[0]), y=float(centre[1]),
                                        z=float(self.model.table_z + surface + held_h / 2))
            self.holding = None
            self.motion.gripper_floor = self.nominal_floor_rad
            if held["cube"].startswith("cube_"):
                self.remember(held["cube"], [centre[0], centre[1], res.placed_position.z], size=hsize)
                self.placed_tops[held["cube"]] = (np.array(centre[:2], float), float(surface + held_h))
            phase = self.enter("retreat")
            self.feedback("retreat", "up to the hover")
            # one continuous move up, with the bias the descent used
            # the fixed jaw backs off the cube face before the hand rises (no push on the way up)
            up = self.planner.backed_retreat(plan, math.radians(plan.release_deg), p.release_back_mm / 1000,
                                             surface + held_h + 0.005, i)
            r = self.continuous(up, p.lift_speed, bias=self.arm_bias)
            if not r.ok:
                raise Fail("retreat", r.error)
            self.clear_released(plan, surface, held, plan.release_deg)
            res.success = True
            res.message = (f"placed {held['cube']} at ({centre[0] * 100:.1f}, {centre[1] * 100:.1f}) cm"
                           + (f" on {cube_key(on)}" if on else ""))
            self.feedback("retreat", res.message)
            res.message += self.finish_timing("place", held["cube"], True)
            gh.succeed()
            return res
        except Canceled:
            res.message, res.failed_phase = f"canceled during {phase}: motion stopped, gripper unchanged", phase
            res.message += self.finish_timing("place", held["cube"] if held else "", False, phase)
            self.get_logger().warn(res.message)
            gh.canceled()
            return res
        except (Fail, MotionError) as e:
            res.failed_phase = getattr(e, "phase", phase)
            res.message = getattr(e, "message", str(e))
            self.get_logger().error(f"place failed in {res.failed_phase}: {res.message}")
            if self.drop_reason:
                self.drop_reason = ""
                self.hook.restore()   # nothing between the jaws: the gripper's normal torque limit
            res.message += self.finish_timing("place", held["cube"] if held else "", False, res.failed_phase)
            gh.abort()
            return res
        finally:
            self.end()

    # --- open gripper service ---------------------------------------------------------------------

    def on_open_gripper(self, _req, resp):
        if taken := self.arm_owner.taken():
            resp.success, resp.message = False, taken
            return resp
        if not self.busy.acquire(blocking=False):
            resp.success, resp.message = False, "busy with a pick/place goal"
            return resp
        try:
            self.set_status(state="busy", action="open_gripper", cube="", phase="")
            q = self.motion.q_arm()
            if self.model.lowest(q, math.radians(self.p.open_deg))[1] < 0.0:
                resp.success, resp.message = False, "the open jaws would reach into the table here"
                return resp
            self.gripper_to(self.p.open_deg, self.p.open_speed_deg_s)
            self.hook.restore()
            self.holding = None
            resp.success, resp.message = True, f"gripper open at {self.p.open_deg:.0f} deg"
        except Exception as e:  # noqa: BLE001
            resp.success, resp.message = False, str(e)
        finally:
            self.set_status(state="idle", action="", cube="", phase="")
            self.busy.release()
        return resp

    # --- overview service -------------------------------------------------------------------------

    def cubes_seen_since(self, since):
        """[{id, x_cm, y_cm, z_cm, yaw_deg, stable, age_s}] of every cube observed after `since`."""
        out = []
        for k in self.tracker.known():
            est = self.tracker.get(k, since=since)
            if est is None or time.monotonic() - est.age_s < since:
                continue
            out.append({"id": k, "x_cm": round(float(est.centre[0]) * 100, 1), "y_cm": round(float(est.centre[1]) * 100, 1),
                        "z_cm": round(float(est.centre[2]) * 100, 1), "yaw_deg": round(math.degrees(est.yaw), 1),
                        "stable": bool(est.stable), "age_s": round(float(est.age_s), 2),
                        "size_mm": [round(float(v) * 1000, 1) for v in self.size_of(est)]})
        return out

    def on_overview(self, _req, resp):
        """Move to the overview pose(s), look, answer with the cubes seen (JSON in resp.message)."""
        if taken := self.arm_owner.taken():
            resp.success, resp.message = False, json.dumps({"error": taken, "cubes": []})
            return resp
        if not self.busy.acquire(blocking=False):
            resp.success, resp.message = False, json.dumps({"error": "busy with a pick/place goal", "cubes": []})
            return resp
        t0 = time.monotonic()
        out = {"cubes": [], "frames": 0, "views": [], "holding": None, "duration_s": 0.0}
        try:
            self.set_status(state="busy", action="overview", cube="", phase="overview")
            self.check_preconditions()
            p = self.p
            if not self.overviews:
                raise Fail("overview", "no overview pose (overview_poses_deg is empty)")
            load_below = 0.0
            if self.holding is not None:
                # carrying a cube: keep the grip, count the cube in the clearance
                load_below = self.holding["grasp_h"]
                out["holding"] = self.holding["cube"]
            close_after_move = self.holding is None and abs(math.degrees(self.motion.grip()) - p.search_gripper_deg) > 2
            grip = math.degrees(self.motion.grip())
            seen = {}
            for name, q in self.overviews:
                self.transit(q, grip, "overview", load_below=load_below, with_above=False)
                if close_after_move:
                    # never close the jaws where the hand stands: right after a stack the open jaws
                    # still straddle the top cube, and closing them carried it off (2026-11-22)
                    self.gripper_to(p.search_gripper_deg, p.open_speed_deg_s)
                    close_after_move = False
                    grip = math.degrees(self.motion.grip())
                since = time.monotonic() + p.obs_settle_s
                end = since + p.overview_wait_s
                while True:
                    time.sleep(0.05)
                    n = self.frames.count_since(since)
                    cubes = self.cubes_seen_since(since)
                    if n >= int(p.overview_min_frames) and all(c["stable"] for c in cubes):
                        break
                    if time.monotonic() > end:
                        break
                out["frames"] += n
                out["views"].append(name)
                for c in cubes:
                    if c["id"] not in seen or (c["stable"] and not seen[c["id"]]["stable"]):
                        seen[c["id"]] = c
            out["cubes"] = sorted(seen.values(), key=lambda c: c["id"])
            out["duration_s"] = round(time.monotonic() - t0, 1)
            resp.success = out["frames"] > 0
            if not resp.success:
                out["error"] = "no frames from the cube detector after the arm stopped (is it running?)"
            self.get_logger().info(f"overview: {len(out['cubes'])} cubes, {out['frames']} frames, "
                                   f"{out['duration_s']:.1f} s: " + ", ".join(
                                       f"{c['id']} ({c['x_cm']:.1f}, {c['y_cm']:.1f}){'' if c['stable'] else '~'}"
                                       for c in out["cubes"]))
        except (Fail, MotionError, Canceled) as e:
            out["error"] = getattr(e, "message", str(e)) or type(e).__name__
            out["duration_s"] = round(time.monotonic() - t0, 1)
            resp.success = False
            self.get_logger().error(f"overview failed: {out['error']}")
        finally:
            self.set_status(state="idle", action="", cube="", phase="")
            self.busy.release()
        resp.message = json.dumps(out)
        return resp


def sg_fold(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def another_server_running(timeout_s=2.0) -> bool:
    """True if a /pick_cube action server already exists on this ROS domain. Two of them would both
    accept a goal and drive the arm against each other (happened on 2026-11-22 after a restart left
    an old node running)."""
    probe = rclpy.create_node("cube_pick_place_probe")
    try:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if probe.count_publishers("/pick_cube/_action/status") > 0:
                return True
            time.sleep(0.1)
        return False
    finally:
        probe.destroy_node()


def main():
    rclpy.init()
    if another_server_running():
        print("cube_pick_place: another /pick_cube server is already running on this ROS domain; "
              "stop it first (two servers would both drive the arm). Exiting.", flush=True)
        rclpy.try_shutdown()
        raise SystemExit(1)
    node = PickPlaceNode()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.motion.stop_all()
        except Exception:  # noqa: BLE001  (context already shut down)
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
