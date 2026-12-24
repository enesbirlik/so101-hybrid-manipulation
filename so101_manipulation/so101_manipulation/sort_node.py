#!/usr/bin/env python3
"""Sorts what lies on the table: cubes to one zone, socks to another, by camera and by touch.

  ~/look    so101_manipulation_interfaces/action/LookTable    clear the view, look, choose the next object
  ~/pick    so101_manipulation_interfaces/action/PickObject   go there, close with feeling, lift
  ~/place   so101_manipulation_interfaces/action/PlaceObject  carry to a free point of the zone, let go
  ~/start   std_srvs/Trigger   begin a run (new log, empty history); needed before anything moves
  ~/stop    std_srvs/Trigger   stop the arm now, at any phase, and refuse goals until the next ~/start
  ~/report  std_srvs/Trigger   end the run and answer with its summary
  ~/state   std_msgs/String    (transient local) JSON: run, action, phase, what is held
  /arm_owner  std_msgs/String  (transient local) JSON {"owner": "table_sort"} from ~/start until the run ends, else
                               {"owner": ""}: others that move the arm ask arm_owner.py first

A goal runs only as long as its own client says that it is alive: /goal_heartbeat (std_msgs/String) with the goal's id
in hex, at least once per `client_lost_s`. so101_bt's leaves send it; `ros2 action send_goal` does not.

/table_objects/intruder (std_msgs/Bool) true, or not heard for 1 s, stops the arm where it is, at any phase, and keeps
every motion from starting; what is held stays held. ~/look waits until the table has been clear for 2 s and goes on
by itself. A convenience, not a safety device.

so101_bt's sort_table.xml calls them in turn. Every attempt becomes one line in ~/so101_data/touch_sort/runs/*.jsonl
(sort_log.py; `so101_sort summary` prints it), the closing curves go next to it (*_curves.jsonl).

`dry` (the default) goes through every motion `dry_height` above its real height and never closes the jaws. Nothing
moves when `expect_mock` does not match the robot that is really there (/robot_description)."""

from __future__ import annotations

import json
import math
import re
import signal
import threading
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3DArray

from so101_manipulation_interfaces.action import LookTable, PickObject, PlaceObject

from . import sort_book as sb
from . import sort_log
from . import soft_grasp as sg
from .kinematics import ArmModel
from .motion import Canceled, Motion, MotionError
from .moveit_client import MoveItClient
from .sort_skills import TIP_TO_LOWEST, Skills, SortFail
from .timing import PhaseTimer

# name: (default, description). (TBM) = a guess, to be measured on the real arm.
PARAMS = {
    "dry": (True, "go through every motion dry_height above its real height, jaws never close"),
    "expect_mock": (False, "whoever starts this node says which arm it is for; nothing moves when the other one is there"),
    "dry_height": (0.04, "dry: how much higher [m]"),
    "objects_topic": ("/table_objects", "vision_msgs/Detection3DArray, base_link"),
    "intruder_stop": (True, "stop while /table_objects/intruder says that somebody is at the table, or says nothing"),
    "intruder_topic": ("/table_objects/intruder", "std_msgs/Bool, 5 Hz"),
    "intruder_stale_s": (1.0, "no message for this long counts as somebody there"),
    "intruder_clear_s": (2.0, "nobody there for this long: a look goes on"),
    "intruder_wait_s": (600.0, "a look waits at most this long for that (shorter than the tree's timeout_s)"),
    "max_intruder_stops": (20, "after this many in one run a look asks for help: probably false alarms (TBM)"),
    "runs_dir": (sort_log.RUNS_DIR, "where the JSONL logs go"),
    # zones, base_link [cm]
    "cube_zone_cm": ([17.0, -14.0], "centre of the cubes' zone"),
    "sock_zone_cm": ([9.0, 21.5], "centre of the socks' zone"),
    "cube_zone_radius_cm": (7.0, "cubes are put down within this of the centre"),
    "sock_zone_radius_cm": (6.0, "socks are put down within this of the centre"),
    "cube_spacing_cm": (6.5, "cubes in the zone at least this far apart, centre to centre (the jaws need the room)"),
    "sock_spacing_cm": (6.0, "socks likewise; when the zone is full they are piled (TBM)"),
    "place_points": (14, "drop points tried before a place gives up"),
    # how often
    "max_attempts": (3, "picks per object before it is given up"),
    "max_drops": (2, "an object that fell out more often than this is given up"),
    "max_picks": (40, "picks per run, whatever the camera reports"),
    "max_place_failures": (3, "failed places in a row before the run asks for help (something stays in the jaws)"),
    # looking
    "look_deg": ([0.0, -74.3, 41.4, 90.0, -85.0], "arm pose that leaves the table free for the top camera"),
    "look_settle_s": (0.3, "images taken earlier than this after the arm stopped do not count"),
    "look_wait_s": (6.0, "look at most this long; it ends as soon as every listed object was seen in new images"),
    "look_min_images": (3, "images an object must be seen in, no two of them more than 1 cm apart"),
    "max_unsettled": (2, "an object that does not lie still in this many looks in a row is given up"),
    "hover_check_s": (4.0, "at the hover: wait at most this long for the camera's word that the object is still there"),
    "sight_age_s": (15.0, "with the hand hiding it: the last sighting must not be older (TBM; look -> hover takes 5-10 s)"),
    "moved_cube_mm": (12.0, "at the hover: a cube further than this from where it was seen has moved"),
    "moved_sock_mm": (30.0, "the same for the grasp point of a sock"),
    "min_score": (0.2, "detections below this score are ignored (real tag cubes come with 0.36-0.44)"),
    "object_offset_mm": ([0.0, 0.0], "added to every detected x, y: corrects a camera that turned since its calibration (TBM)"),
    "confirm_s": (2.5, "over the zone: wait at most this long for the camera to say the object left its place"),
    "feel_trust": (0.55, "the fingers overrule the camera from this confidence on (a thin sock reads 0.60, empty 0.75-0.85)"),
    # grasp
    "hover_height": (0.09, "fixed jaw tip above the table before the descent, lower where the arm does not reach that [m]"),
    "cube_open_deg": (30.0, "jaw opening for a cube (~53 mm)"),
    "sock_open_deg": (55.0, "jaw opening for a sock (~87 mm; fabric of 63-75 mm seen), also to let go of it (TBM)"),
    "min_open_deg": (24.5, "smallest opening tried when a neighbour is in the way"),
    "cube_edge_mm": (30.0, "nominal cube edge"),
    "cube_grasp_height": (0.011, "fixed jaw tip above the table when a cube is gripped [m]"),
    "sock_press_mm": (6.0, "the descent to a sock may be commanded this far under the table (TBM; so101_touch goes to 12)"),
    "sock_release_height": (0.035, "fixed jaw tip above the table (or the pile) when a sock is let go [m] (TBM)"),
    "sock_hang": (0.04, "a held sock reaches this far under the jaw tips [m] (TBM)"),
    "sock_core_mm": (50.0, "of a neighbouring sock the jaws keep clear of this much round its grasp point"),
    "clutter_margin_mm": (4.0, "smallest distance of the hand to another object on the way down"),
    "allow_tilt": (True, "lean the jaws where straight down does not reach"),
    "max_tilt_deg": (30.0, "largest lean"),
    "roll_limit_deg": (90.0, "|wrist_roll| never beyond this (camera cable)"),
    # contact on the way down
    "watch_above_mm": (50.0, "the contact watch is armed before the hand is this low: the tallest thing it may meet"),
    "slow_speed": (0.02, "tip speed of the descent [m/s] (the watch was tuned at this speed)"),
    "descent_bias_max_deg": (2.0, "largest correction of a joint's static error on the way down (1-2 deg measured)"),
    "contact_rise_deg": (0.65, "lift + elbow lag rise that is a contact (so101_touch, real arm, jaws closed)"),
    "contact_wide_deg": (4.5, "shoulder_lift lag over its value at the hover that always stops the descent"),
    "cube_contact_ok_mm": (5.0, "a contact this close to the end of a cube descent is the table: grip anyway"),
    "sock_contact_max_mm": (20.0, "a contact higher than this above the table is not the table (TBM)"),
    # closing
    "close_slow_from_deg": (40.0, "slow closing, watched by the feel, from here on (67 mm gap)"),
    "close_speed_deg_s": (6.0, "slow closing speed; feel.py is made for this speed"),
    "open_speed_deg_s": (40.0, "opening, and closing above close_slow_from_deg"),
    "max_lead_deg": (3.5, "the closing ends once the jaws are this far behind their command, whatever the feel says"),
    "hold_lead_deg": (1.5, "hold and carry with the command this far below where the jaws stopped; larger = firmer, at most "
                           "max_lead_deg (TBM: too weak shows as drops in the carry)"),
    "grip_torque_limit": (200.0, "gripper torque limit from the hover to the release, 0.1 % units (<= 300)"),
    "held_current_ma": (12.0, "above the closing floor: gripper current that means something is squeezed (cube 46-67 mA, empty 6; at the "
                              "floor the angle alone decides); the simulated "
                              "servo invents 35 mA for empty jaws, so the mock launch raises it"),
    "stale_s": (0.3, "joint or controller states older than this stop the arm"),
    "client_lost_s": (1.0, "a goal without a /goal_heartbeat from its client for this long is canceled"),
    "drop_confirm_s": (0.25, "empty jaws for this long = dropped"),
    # moving
    "velocity_scale": (0.3, "MoveIt transfers: fraction of the 3 rad/s limit (slow moves shake: stay above 0.1)"),
    "acceleration_scale": (0.3, "fraction of 8 rad/s^2"),
    "ompl_plans": (4, "OMPL plans to choose the shortest from when the straight move would collide"),
    "lift_speed": (0.45, "rad/s, lift and retreat"),
    "release_back_mm": (4.0, "after letting go of a cube the jaws draw back this far before rising"),
    "clear_height": (0.03, "below this the hand goes straight up before MoveIt plans [m]"),
    "object_pad": (0.005, "objects in the planning scene grow by this per side [m]"),
}


class SortNode(Node):
    def __init__(self):
        super().__init__("table_sort")
        p = self.p = SimpleNamespace(**{
            n: self.declare_parameter(n, d, ParameterDescriptor(description=text)).value for n, (d, text) in PARAMS.items()})
        if not 0.1 <= p.velocity_scale * 3.0:
            raise ValueError("velocity_scale below 0.034: joints slower than 0.1 rad/s shake")
        if p.dry and p.dry_height < 0.03:
            raise ValueError("dry_height below 3 cm would brush the objects")
        self.cg = ReentrantCallbackGroup()
        self.is_mock, self.descriptions = None, set()
        self.model = ArmModel()
        self.motion = Motion(self, self.cg, roll_limit=math.radians(p.roll_limit_deg), stale_s=p.stale_s)
        self.moveit = MoveItClient(self, self.motion, self.cg, p.velocity_scale, p.acceleration_scale, p.ompl_plans)
        self.arm = Skills(self, p, self.model, self.motion, self.moveit, self.cg)
        self.motion.gripper_floor = self.arm.floor_nominal
        self.table = sb.ObjectTable(p.min_score, int(p.look_min_images))
        self.to_monotonic = time.monotonic() - self.get_clock().now().nanoseconds * 1e-9
        self.lock = threading.Lock()
        self.intruder = sb.Intruder(bool(p.intruder_stop), p.intruder_stale_s, p.intruder_clear_s)
        self.looked_t = -math.inf        # since when the last look has watched the table
        self.new_book()
        self.held = None                 # dict of what is between the jaws
        self.log = None                  # RunLog of the run
        self.stopped = True              # ~/stop, or no ~/start yet: no goal is accepted
        self.busy = threading.Lock()
        self.goal, self.timer, self.phase = None, None, ""
        self.drop_reason = ""
        self.drop_watch = sg.DropWatch(p.drop_confirm_s)
        self.other_node = {}
        self.owned = None
        self.motion.abort_check = lambda: self.drop_reason
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, "~/state", latched)
        self.owner_pub = self.create_publisher(String, "/arm_owner", latched)
        self.create_subscription(String, "/robot_description", self.on_description, latched, callback_group=self.cg)
        self.create_subscription(String, "/cube_pick_place/state", lambda m: self.other_node.update(json.loads(m.data)),
                                 latched, callback_group=self.cg)
        self.create_subscription(Detection3DArray, p.objects_topic, self.on_objects, 10, callback_group=self.cg)
        self.create_timer(0.05, self.watch_grip, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_subscription(Bool, p.intruder_topic, self.on_intruder, 10, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_subscription(String, "/goal_heartbeat", self.on_heartbeat, 10, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(0.2, self.watch_others, callback_group=MutuallyExclusiveCallbackGroup())
        for name, cb in (("start", self.on_start), ("stop", self.on_stop), ("report", self.on_report)):
            self.create_service(Trigger, f"~/{name}", cb, callback_group=self.cg)
        self.servers = [ActionServer(self, kind, f"~/{name}", execute_callback=run, goal_callback=self.on_goal,
                                     cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=self.cg)
                        for name, kind, run in (("look", LookTable, self.look), ("pick", PickObject, self.pick),
                                                ("place", PlaceObject, self.place))]
        self.publish_state()
        self.get_logger().info(f"ready{' (DRY: ' + str(p.dry_height * 100) + ' cm up, jaws stay open)' if p.dry else ''}: cubes "
                               f"to {list(p.cube_zone_cm)}, socks to {list(p.sock_zone_cm)} cm")

        self.warn_unguarded()

    # --- inputs and state -----------------------------------------------------------------------------

    def new_book(self):
        p = self.p

        def zone(kind, pile):
            get = lambda n: getattr(p, f"{kind}_{n}")          # noqa: E731
            return sb.Zone(kind, np.array(get("zone_cm"), float) / 100, get("zone_radius_cm") / 100, get("spacing_cm") / 100, pile)
        self.book = sb.SortBook([zone(sb.CUBE, False), zone(sb.SOCK, True)], int(p.max_attempts), int(p.max_drops))
        self.world = {}                  # id -> Seen, from the last look, corrected for what was moved since
        self.pickable = set()            # ids of those that lay still in the last look
        self.picks = self.place_failures = self.intruder_stops = 0
        self.to_check = None             # last thing put down: does the camera see it there?

    def on_description(self, m):
        plugins = set(re.findall(r"<plugin>\s*([^<\s]+)\s*</plugin>", m.data))
        if plugins:                          # a description only for viewing has none: says nothing about the arm
            self.is_mock = plugins <= {"mock_components/GenericSystem", "so101_hardware/SO101SimServo"}
            self.descriptions.add(self.is_mock)

    def wrong_arm(self) -> str:
        """Why this is not the arm the node was started for, or ''."""
        if not self.descriptions:
            return "no /robot_description with a hardware plugin yet"
        if len(self.descriptions) > 1:
            return "both a real and a simulated arm have announced themselves on this ROS domain"
        if self.is_mock != bool(self.p.expect_mock):
            there, meant = ("simulated" if m else "REAL" for m in (self.is_mock, self.p.expect_mock))
            return f"the arm on this ROS domain is {there}, but this node was started for the {meant} one (mock:=, expect_mock)"
        return ""

    def other_busy(self) -> str:
        """Why another node may be moving the arm, or ''."""
        topic = "/cube_pick_place/state"
        if not self.count_publishers(topic):
            return ""
        if not self.other_node:
            return "the pick node (cube_pick_place) is running, but its state is not known yet"
        if self.other_node.get("state") == "busy" or self.other_node.get("held"):
            return "the pick node (cube_pick_place) is busy or holds a cube"
        return ""

    def on_heartbeat(self, m):
        """Counted by goal id: the topic itself says nothing, anybody may listen or talk there."""
        goal = self.goal
        if goal is not None and m.data == goal.id:
            goal.beat = time.monotonic()

    def watch_others(self):
        """During a goal: has its client gone, or did the pick node start to move? Then the goal is canceled."""
        goal = self.goal
        if goal is None:
            return
        if time.monotonic() - goal.beat > self.p.client_lost_s:
            goal.give_up = goal.give_up or "its client has gone: no /goal_heartbeat"
        goal.give_up = goal.give_up or self.other_busy()
        if self.intruded(goal):
            self.motion.stop_all()                            # the goal's thread does this too, unless it hangs

    def on_intruder(self, m):
        self.intruder.hear(m.data, time.monotonic())
        goal = self.goal
        if m.data and goal is not None and self.intruded(goal):
            self.motion.stop_all()

    def intruded(self, goal) -> bool:
        """Does this goal have to stop for somebody at the table? Remembered: it does not go on when they leave."""
        if goal.guarded and not goal.intruder:
            goal.intruder = self.intruder.why(time.monotonic())
        return bool(goal.intruder)

    def warn_unguarded(self):
        if not self.intruder.on:
            self.get_logger().error("INTRUDER STOP IS OFF (parameter intruder_stop): the arm will NOT stop when somebody reaches in")

    def on_objects(self, m):
        if m.header.frame_id not in ("", "base_link"):
            self.get_logger().error(f"{self.p.objects_topic} is in {m.header.frame_id}, not base_link: ignored", throttle_duration_sec=5.0)
            return
        now, seen, off = time.monotonic(), [], np.array([*self.p.object_offset_mm, 0.0]) / 1000

        def pose(p):
            return np.array([p.position.x, p.position.y, p.position.z]) + off, 2 * math.atan2(p.orientation.z, p.orientation.w)
        for d in m.detections:
            if not d.results or not d.id:
                continue
            h, s = d.results[0].hypothesis, d.bbox.size
            if h.class_id not in (sb.CUBE, sb.SOCK):
                continue
            taken = (d.header.stamp.sec + d.header.stamp.nanosec * 1e-9) + self.to_monotonic
            xyz, yaw = pose(d.bbox.center)
            second = None
            if h.class_id == sb.SOCK and len(d.results) > 1:
                at, turn = pose(d.results[1].pose.pose)
                second = (at[:2], turn)
            seen.append(sb.Seen(d.id, h.class_id, xyz, yaw, np.array([s.x, s.y, s.z]), float(h.score), min(taken, now), second))
        with self.lock:
            self.table.update(now, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 + self.to_monotonic, seen)

    def publish_state(self):
        owned = not self.stopped or self.goal is not None or bool(self.held and not self.held.get("dry"))
        if owned != self.owned:
            self.owned = owned
            self.owner_pub.publish(String(data=json.dumps({"owner": "table_sort" if owned else ""})))
        self.state_pub.publish(String(data=json.dumps({
            "state": "busy" if self.goal else "stopped" if self.stopped else "idle", "phase": self.phase, "dry": bool(self.p.dry),
            "held": self.held and {"id": self.held["id"], "kind": self.held["kind"]}, "log": self.log and self.log.path})))

    def watch_grip(self):
        """Has the held object fallen out? Stops a running carry (motion.abort_check)."""
        held = self.held
        if held is None or held.get("dry") or self.drop_reason or self.phase in ("grasp", "release", "retreat"):
            self.drop_watch.reset()
            return
        at = self.arm.hand_xy()
        if at is None or np.linalg.norm(at - held["xy"]) < 0.12:
            held["away_since"] = None                         # the hand hides the place it was taken from
        elif held.get("away_since") is None:
            held["away_since"] = time.monotonic()
        if self.drop_watch.update(time.monotonic(), self.arm.lost(held)) and self.held is held:
            why = f"{held['id']} fell out of the jaws ({self.phase or 'idle'})"
            self.get_logger().error(why)
            if self.goal is None:
                self.dropped(held, held["rec"], why)      # nothing is moving: only the books
            else:
                self.drop_reason = why

    # --- goals -----------------------------------------------------------------------------------------

    def on_goal(self, _):
        why = "stopped, call ~/start first" if self.stopped else "busy" if self.busy.locked() else self.wrong_arm() or self.other_busy()
        if why:
            self.get_logger().warn(f"goal refused: {why}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def enter(self, phase, detail=""):
        self.motion.check_cancel()
        if phase != self.phase:
            self.phase = self.timer.enter(phase)
            self.publish_state()
        if detail:
            self.get_logger().info(f"[{phase}] {detail}")
        fb = self.goal.feedback(phase=phase, detail=detail)
        try:
            fb.gripper_deg = float(self.arm.grip_sample()[1])
        except KeyError:
            pass
        self.goal.handle.publish_feedback(fb)

    def run(self, gh, kind, body):
        """Frame of the three actions: one at a time, cancel and ~/stop in force, every ending reported.
        body(res) fills the result. Returns (result, outcome)."""
        res = kind.Result()
        if not self.busy.acquire(blocking=False):
            res.message = "busy"
            gh.abort()
            return res, "error"
        name = {LookTable: "look", PickObject: "pick", PlaceObject: "place"}[kind]
        goal = self.goal = SimpleNamespace(handle=gh, feedback=kind.Feedback, name=name, id=bytes(gh.goal_id.uuid).hex(),
                                           beat=time.monotonic(), give_up="", intruder="",
                                           guarded=kind is not LookTable)      # a look first waits for a clear table
        self.timer, self.phase, outcome = PhaseTimer(), "", ""
        self.motion.cancel_check = lambda: self.stopped or gh.is_cancel_requested or bool(goal.give_up) or self.intruded(goal)
        try:
            self.enter("setup")
            if not self.motion.ready(5.0):
                raise SortFail("error", "no /joint_states or controllers (is the control stack running?)")
            if not self.moveit.ready(5.0):
                raise SortFail("error", "move_group is not running")
            body(res)
            res.success, outcome = True, "ok"
        except Canceled:
            why = goal.give_up or goal.intruder
            outcome, res.message = "canceled", (f"stopped during {self.phase or 'setup'}: the arm holds where it is, gripper unchanged"
                                                + (f" ({why})" if why else ""))
            if goal.intruder and not (self.stopped or gh.is_cancel_requested or goal.give_up):
                outcome = "intruder"
                self.note_intruder(goal)
        except SortFail as e:
            outcome, res.message = e.outcome, str(e)
        except MotionError as e:
            outcome, res.message = "error", str(e)
        except Exception as e:  # noqa: BLE001  (never leave a move running behind a dead goal)
            outcome, res.message = "error", f"{type(e).__name__}: {e}"
            self.get_logger().error(res.message)
        if outcome not in ("ok", "canceled", "intruder"):
            self.motion.stop_all()            # e.g. the jaws still opening when the approach failed
        return res, outcome

    def note_intruder(self, goal):
        """One line in the log for every stop, so that false alarms can be counted."""
        if self.phase in ("", "setup", "wait"):
            return                                            # nothing had started yet
        self.intruder_stops += 1
        self.get_logger().warn(f"INTRUDER STOP {self.intruder_stops} in {goal.name}/{self.phase}: {goal.intruder}")
        at = self.arm.hand_xy()
        self.log.write("intruder_stop", action=goal.name, phase=self.phase, why=goal.intruder, held=self.held and self.held["id"],
                       hand_cm=None if at is None else [at[0] * 100, at[1] * 100, self.arm.height() * 100])

    def finish(self, gh, res, outcome):
        self.timer.stop()
        if not res.success:
            self.get_logger().warn(f"{outcome} in {self.phase}: {res.message}")
        if outcome == "canceled" and gh.is_cancel_requested:
            gh.canceled()
        elif outcome == "canceled":
            gh.abort()                   # by ~/stop, or the client has gone
        else:
            gh.succeed()                 # the goal ran to its end; res.success says how
        self.motion.cancel_check = lambda: False
        self.drop_reason = ""
        if self.held is None:
            self.motion.gripper_floor = self.arm.floor_nominal
        self.goal, self.phase = None, ""
        self.publish_state()
        self.busy.release()
        return res

    # --- services ---------------------------------------------------------------------------------------

    def on_start(self, _, resp):
        if self.busy.locked():
            resp.message = "busy"
        elif not self.motion.ready(3.0) or self.motion.stale():
            resp.message = f"no /joint_states or controllers {self.motion.stale()}"
        elif self.wrong_arm() or self.other_busy():
            resp.message = self.wrong_arm() or self.other_busy()
        elif self.p.dry is False and not math.isfinite(self.arm.grip.age()):
            resp.message = "no gripper telemetry (/gripper_controller/controller_state)"
        else:
            self.new_book()
            if self.log is not None:
                self.log.end(result="superseded")
            self.log = sort_log.RunLog(self.p.runs_dir, dry=self.p.dry, mock=self.is_mock,
                                       params={k: v for k, v in vars(self.p).items() if k != "runs_dir"})
            self.warn_unguarded()
            self.stopped = False
            resp.success, resp.message = True, self.log.path
        self.publish_state()
        return resp

    def on_stop(self, _, resp):
        self.stopped = True                                   # every wait and move checks this within 10 ms ...
        self.motion.stop_all()                                # ... but the arm stops also if that thread hangs
        end = time.monotonic() + 5.0
        while self.busy.locked() and time.monotonic() < end:
            time.sleep(0.02)
        if self.log is not None:
            self.log.end(result="stopped", **self.totals())
        resp.success = not self.busy.locked()
        resp.message = ("stopped" if resp.success else "still stopping") + (
            f"; {self.held['id']} is still in the jaws, gripper torque limit left low" if self.held and not self.held.get("dry") else "")
        self.publish_state()
        return resp

    def on_report(self, _, resp):
        if self.log is None or self.busy.locked():
            resp.message = "no run" if self.log is None else "busy"
            return resp
        t = self.totals()
        self.log.end(result="table clear" if not t["remaining"] and not t["skipped"] else "finished with leftovers", **t)
        self.stopped = True
        resp.success, resp.message = True, sort_log.text(sort_log.read(self.log.path))
        self.publish_state()
        return resp

    def totals(self):
        todo, done, skipped = self.book.split(self.world)
        why = {h.id: h.skipped for h in self.book.items}
        return {"remaining": len(todo), "sorted": len(done), "skipped": [{"id": o.id, "why": why.get(o.id, "")} for o in skipped]}

    def write(self, rec, outcome, message, timer=None):
        """The attempt's line in the log."""
        rec = dict(rec)
        timing = dict(rec.pop("timing", {}))
        for k, v in (timer or self.timer).totals().items():
            timing[k] = round(timing.get(k, 0.0) + v, 1)
        self.log.write("attempt", **rec, outcome=outcome, message=message, dry=self.p.dry,
                       failed_phase="" if outcome in ("sorted", "dry") else self.phase, timing=timing, duration_s=timing.pop("total", 0.0))

    # --- look --------------------------------------------------------------------------------------------

    def boxes(self, without=()):
        """The objects on the table for the planning scene."""
        pad = 2 * self.p.object_pad
        out = {}
        for k, o in self.world.items():
            if k not in without:
                h = float(max(o.size[2], 0.01)) + pad / 2
                out[k] = ([o.xy[0], o.xy[1], self.model.table_z + h / 2 + 0.001], [o.size[0] + pad, o.size[1] + pad, h], o.yaw)
        return out

    def others(self, without=()):
        """The same for the jaws' own clearance check (Skills.obstacles)."""
        return {k: (o.xyz, o.size, o.yaw, self.book.kind_of(o)) for k, o in self.world.items() if k not in without}

    def look(self, gh):
        res, outcome = self.run(gh, LookTable, self.look_body)
        if self.drop_reason and self.held is not None:
            self.dropped(self.held, self.held["rec"], self.drop_reason)
        return self.finish(gh, res, outcome)

    def look_body(self, res):
        """Look as soon as nobody is at the table. Somebody comes back meanwhile: stop, wait, and once more."""
        goal, end = self.goal, time.monotonic() + self.p.intruder_wait_s
        while True:
            self.wait_clear(end)
            goal.guarded = True
            try:
                return self.look_once(res)
            except Canceled:
                if not goal.intruder or self.stopped or goal.handle.is_cancel_requested or goal.give_up:
                    raise
                self.note_intruder(goal)
            finally:
                goal.guarded = False                          # first this: another thread may be looking
                goal.intruder = ""

    def wait_clear(self, end):
        if self.intruder_stops >= self.p.max_intruder_stops:
            raise SortFail("error", f"stopped {self.intruder_stops} times because somebody was at the table: false alarms? Help needed")
        told = -math.inf
        while not self.intruder.clear(now := time.monotonic()):
            why = self.intruder.why(now) or f"clear for {now - self.intruder.raised_t:.1f} s"
            if now > end:
                raise SortFail("error", f"waited {self.p.intruder_wait_s:.0f} s for a clear table: {why}")
            if now - told > 10.0:
                self.enter("wait", why)
                told = now
            self.arm.pause(0.05)

    def look_once(self, res):
        p, held = self.p, self.held
        if self.place_failures >= p.max_place_failures:
            raise SortFail("error", f"{held['id'] if held else 'an object'} could not be placed {self.place_failures} times: help needed")
        self.enter("clear")
        if self.arm.ensure_clear(held is not None):
            self.enter("clear", "the hand was at the table: moved straight up")
        if held is None and self.arm.hand.lowered:            # after a drop or a stop
            self.arm.free_jaws(p.cube_open_deg)
        self.enter("transit")
        path = self.arm.transfer(np.radians(p.look_deg), self.boxes(), held=held)
        self.enter("transit", f"look pose by {path.planner}")
        self.enter("look")
        since = time.monotonic() + p.look_settle_s
        end = since + p.look_wait_s
        ours = held["id"] if held is not None and not held.get("dry") else None
        while True:
            self.arm.pause(0.1)
            with self.lock:
                seen, unsettled, hidden = self.table.look(since)
                clock = self.table.clock
            for d in (seen, unsettled, hidden):
                d.pop(ours, None)
            if (clock > since + 0.4 and not unsettled and not hidden) or time.monotonic() > end:
                break
        if clock < since:
            raise SortFail("error", f"nothing new on {p.objects_topic} in {p.look_wait_s:.0f} s: is the camera side running?")
        self.looked_t = since
        snap = {**seen, **unsettled}
        self.world, self.pickable = {**hidden, **snap}, set(seen)      # the others stay in the way, but are not picked
        for o in seen.values():
            if self.book.find(o) is not None:
                self.book.find(o).unsettled = 0
        moving = self.book.split(unsettled)[0]
        for o in moving:
            h = self.book.history(o)
            h.unsettled += 1
            if h.unsettled >= p.max_unsettled:
                h.skipped = "does not lie still"
        self.check_placed(snap)
        todo, done, skipped = self.book.split(snap)
        nxt = self.book.next(seen) if self.picks < p.max_picks else None
        unseen = [o.id for o in self.book.split(hidden)[0]]
        moving = [o.id for o in moving if not self.book.history(o).skipped]
        if nxt is None and held is None and moving:
            raise SortFail("error", f"{', '.join(moving)} did not lie still: look again")
        if nxt is None and held is None and (unseen or (not snap and self.book.placed)):
            raise SortFail("error", (f"{', '.join(unseen)} listed, but in no new image" if unseen else
                                     "not even what was put down is seen") + ": camera blocked or stopped?")
        res.holding = held is not None
        res.table_clear = nxt is None and held is None
        res.remaining, res.sorted, res.skipped = len(todo), len(done), len(skipped)
        if nxt is not None:
            res.object_id, res.class_id = nxt.id, self.book.kind_of(nxt)
            res.attempt = self.book.history(nxt).attempts + 1
        res.message = (f"{len(todo)} to sort, {len(done)} sorted, {len(skipped)} given up"
                       + (f", not in view: {', '.join(unseen)}" if unseen else "")
                       + (f"; next {nxt.id} ({res.class_id}), attempt {res.attempt}" if nxt is not None else ""))
        self.enter("look", res.message)

    def check_placed(self, snap):
        """Log where the camera sees the thing that was put down last."""
        c, self.to_check = self.to_check, None
        if c is None:
            return
        near = [o for o in snap.values() if np.linalg.norm(o.xy - c["xy"]) < 0.05 + self.book.reach(o)]
        best = min(near, key=lambda o: np.linalg.norm(o.xy - c["xy"])) if near else None
        self.log.write("placed_check", object=c["id"], seen=best is not None, seen_as=best and best.id,
                       error_mm=best and np.linalg.norm(best.xy - c["xy"]) * 1000)

    # --- pick ---------------------------------------------------------------------------------------------

    def pick(self, gh):
        rec = {}
        res, outcome = self.run(gh, PickObject, lambda r: self.pick_body(r, gh.request.object_id, rec))
        res.outcome = ("dry" if self.p.dry else "held") if res.success else outcome
        if not res.success:
            res.failed_phase = self.phase
            if self.drop_reason and self.held is not None:
                outcome = res.outcome = "lost_in_lift"
                self.let_go()
            if rec:
                self.write(rec, outcome, res.message)
            if outcome == "intruder" and "variant" in rec and self.held is None:      # nobody's failure: it was not tried
                h = self.book.history(self.world[rec["object"]])
                h.attempts, self.picks = h.attempts - 1, self.picks - 1
                h.used.remove(rec["variant"])
        elif self.held is not None:
            self.timer.stop()
            self.held["rec"]["timing"] = self.timer.totals()       # the place finishes this record
        return self.finish(gh, res, outcome)

    def pick_body(self, res, obj_id, rec):
        p, arm, book = self.p, self.arm, self.book
        if self.held is not None:
            raise SortFail("error", f"already holding {self.held['id']}: place it first")
        obj = self.world.get(obj_id)
        if obj is None:
            raise SortFail("error", f"{obj_id} was not seen in the last look")
        if obj_id not in self.pickable:
            raise SortFail("error", f"{obj_id} was hidden or moving in the last look: look again")
        self.need_new_look()
        hist, kind = book.history(obj), book.kind_of(obj)
        hist.attempts += 1
        self.picks += 1
        book.last = obj.id
        rec.update(object=obj.id, class_camera=obj.kind, score=obj.score, attempt=hist.attempts,
                   pose={"x_cm": obj.xyz[0] * 100, "y_cm": obj.xyz[1] * 100, "z_cm": obj.xyz[2] * 100,
                         "yaw_deg": math.degrees(obj.yaw), "size_mm": obj.size * 1000})
        self.enter("plan")
        try:
            plan, variant = arm.plan_pick(obj, kind, hist.used, self.others({obj.id}))
        except SortFail as e:
            hist.skipped = hist.skipped or "out of reach"      # nothing moved: trying again would change nothing
            raise e
        hist.used.append(variant)
        rec.update(variant=variant, grasp={"roll_deg": math.degrees(plan.roll), "tilt_deg": plan.grasp.tilt_deg,
                                           "close_yaw_deg": math.degrees(plan.close_yaw), "open_deg": plan.open_deg,
                                           "q_hover_deg": np.degrees(plan.hover.q)})
        self.enter("plan", f"{obj.id} as a {kind}, attempt {hist.attempts}, grasp '{variant}': {plan.summary()}")
        self.enter("approach")
        # open on the way; planned with the jaws already open, which is the wider hand
        dur = max(0.3, abs(math.degrees(self.motion.grip()) - plan.open_deg) / p.open_speed_deg_s)
        self.motion.need_fresh()
        opening = self.motion.send_async("gripper", [[math.radians(plan.open_deg)]], [dur])
        path = arm.transfer(plan.hover.q, self.boxes(), near=obj.xy, grip_deg=plan.open_deg)
        if not self.motion.wait_result(opening, 5.0):
            raise SortFail("error", "the gripper did not open")
        rec["planner"] = path.planner
        self.enter("check")
        ok, why = self.still_there(obj, time.monotonic())
        rec["at_hover"] = why
        if not ok:
            self.motion.check_cancel()                         # somebody at the table: that is the reason to log
            hist.used.remove(variant)                          # it was not tried
            raise SortFail("moved", f"not going down to {obj.id}: {why}")
        self.enter("check", why)
        if not p.dry:
            self.enter("approach", arm.prepare_grip())
        self.enter("descend")
        d = arm.descend(plan, self.floor(kind == sb.SOCK))
        rec["descent"] = {"contact": d.contact, "low_mm": d.low_mm, "rise_deg": d.rise_deg}
        self.enter("descend", f"{'contact' if d.contact else 'no contact'}, lowest point {d.low_mm:.1f} mm over the table")
        limit = p.sock_contact_max_mm if kind == sb.SOCK else (plan.grasp_h - TIP_TO_LOWEST) * 1000 + p.cube_contact_ok_mm
        if d.contact and (d.low_mm > limit or p.dry):
            self.enter("retreat")
            arm.back_up(plan, d.index, plan.open_deg)
            raise SortFail("contact", f"something under the jaws {d.low_mm:.0f} mm over the table")
        if p.dry:
            self.enter("lift", "dry: jaws stay open")
            arm.back_up(plan, d.index)
            self.held = {"id": obj.id, "dry": True, "kind": kind, "size": obj.size, "xy": obj.xy.copy(),
                         "command_deg": plan.open_deg, "measured_deg": plan.open_deg, "open_deg": plan.open_deg, "below": 0.0,
                         "grasp_h": p.cube_grasp_height, "rec": {**rec, "label": kind}}
            res.label, res.message = kind, f"dry: went to {obj.id} and back up"
            return
        # with contact 1.5 mm up: on its arc the moving jaw goes up to 2.8 mm lower than the fixed one (near 10 deg) and
        # ends 1-2 mm higher at the floor of the close
        arm.ease(plan, 0.0015 if d.contact else 0.0)
        self.enter("grasp")
        g = arm.close()
        f = g.feel
        v = sb.judge(kind, f.label, f.confidence, g.held, p.feel_trust)
        rec.update(label_feel=f.label, confidence=f.confidence, features=f.features, contradiction=v.kind not in ("", obj.kind),
                   grip={"held": g.held, "command_deg": g.command_deg, "measured_deg": g.measured_deg, "why": g.why,
                                                                              "stopped_by": g.close.stopped_by, "feel_why": f.why})
        self.save_curve(obj.id, f.label, g.close.samples)
        self.enter("grasp", f"{v.why}; grip: {g.why}")
        if not v.held:
            self.enter("retreat")
            arm.back_up(plan, d.index, plan.open_deg)
            raise SortFail("miss", v.why)
        hist.felt = v.kind
        if v.kind != obj.kind:
            self.get_logger().warn(f"{obj.id}: the camera says {obj.kind}, the fingers say {v.kind}: it is a {v.kind}")
        rec["label"] = res.label = v.kind
        res.confidence, res.contradiction = float(f.confidence), v.kind != obj.kind
        self.held = {"id": obj.id, "kind": v.kind, "size": obj.size, "xy": obj.xy.copy(), "command_deg": g.command_deg,
                     "measured_deg": g.measured_deg, "open_deg": self.arm.open_deg(v.kind, obj.size),
                     "below": p.sock_hang if v.kind == sb.SOCK else p.cube_grasp_height, "grasp_h": max(plan.grasp_h, 0.005),
                     "rec": rec}
        self.enter("lift")
        arm.back_up(plan, d.index)
        arm.pause(0.3)
        ok, why = arm.still_held(self.held)
        if not ok:
            self.drop_reason = self.drop_reason or f"lost while lifting: {why}"
            raise SortFail("lost_in_lift", self.drop_reason)
        self.world.pop(obj.id, None)
        book.forget_place(obj.id)
        res.message = f"holding {obj.id} as a {v.kind}: {v.why}; after the lift {why}"
        self.enter("lift", res.message)

    def floor(self, press=False) -> float:
        """The lowest a descent may be COMMANDED, lowest point of the hand over the table [m]."""
        if self.p.dry:
            return self.p.dry_height - 0.01
        return -self.p.sock_press_mm / 1000 if press else -min(3.0, self.p.sock_press_mm) / 1000

    def need_new_look(self):
        if self.intruder.since(self.looked_t):
            raise SortFail("intruder", "somebody was at the table after the last look: look again")

    def still_there(self, obj, since):
        """(yes?, why) at the hover, before going down: does the object lie where the grasp was planned for?"""
        p, why = self.p, ""
        moved_m = (p.moved_sock_mm if obj.kind == sb.SOCK else p.moved_cube_mm) / 1000
        while time.monotonic() < since + p.hover_check_s:
            with self.lock:
                ok, why = self.table.still_at(obj.id, obj.xy, since, time.monotonic(), p.sight_age_s, moved_m,
                                              self.intruder.raised_t if self.intruder.on else -math.inf)
            if ok is not None:
                return ok, why
            self.arm.pause(0.05)
        return False, why

    def save_curve(self, obj_id, label, curve):
        path = self.log.path.replace(".jsonl", "_curves.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(sort_log.clean({"n": self.log.n + 1, "object": obj_id, "label_feel": label, "columns": [
                "t_s", "command_deg", "measured_deg", "load_pct", "current_a"], "rows": curve})) + "\n")

    def let_go(self):
        """The jaws are empty (dropped): forget the object; the next approach opens them. The torque limit goes back up
        only with them open."""
        self.held = None
        self.drop_watch.reset()

    def dropped(self, held, rec, why):
        """A held object fell out: counted, logged, and back in the queue (the next look finds it)."""
        h = next((h for h in self.book.items if h.id == held["id"]), None)
        if h is not None:
            h.drops += 1
            at = self.arm.hand_xy()
            if at is not None:
                h.xy = at                                      # the camera may give it a new id where it lies now
            h.attempts = max(0, h.attempts - 1)            # the grasp itself worked: counted as a drop only
        self.place_failures = 0
        self.let_go()
        self.write(rec, "dropped", why, self.timer or PhaseTimer())

    # --- place ----------------------------------------------------------------------------------------------

    def place(self, gh):
        held = self.held
        extra = {}
        res, outcome = self.run(gh, PlaceObject, lambda r: self.place_body(r, gh.request.zone, extra))
        res.outcome = ("dry" if self.p.dry else "sorted") if res.success else outcome
        if not res.success:
            res.failed_phase = self.phase
        if held is not None:
            rec = {**held["rec"], **extra}
            if self.drop_reason and self.held is held:
                res.dropped, res.message = True, self.drop_reason
                outcome = res.outcome = "dropped"
                self.dropped(held, rec, self.drop_reason)
                return self.finish(gh, res, outcome)
            if outcome in ("canceled", "intruder", "error", "place_failed") and self.held is not None:
                self.place_failures += outcome not in ("canceled", "intruder")
                held["rec"]["timing"] = {}                     # still in the jaws: a later place gets its own line
            else:
                self.place_failures = 0
            self.write(rec, res.outcome, res.message)
        return self.finish(gh, res, outcome)

    def place_body(self, res, zone_name, extra):
        p, arm, held = self.p, self.arm, self.held
        if held is None:
            raise SortFail("error", "nothing in the jaws")
        self.need_new_look()
        zone = self.book.zones.get(zone_name or held["kind"])
        if zone is None:
            raise SortFail("error", f"no zone '{zone_name}'")
        extra["zone"] = zone.kind
        self.enter("plan")
        others = {k: o for k, o in self.world.items() if k != held["id"]}
        points = sb.drop_points(zone, [o.xy for o in others.values()] + [q["xy"] for q in self.book.placed if q["id"] not in others
                                                                         and q["id"] != held["id"]])

        def pile_top(xy):
            return max((float(o.size[2]) for o in others.values() if np.linalg.norm(o.xy - xy) < zone.spacing), default=0.03)
        plan, xy, free = arm.plan_place(held, points, self.others({held["id"]}), pile_top)
        extra["target"] = {"x_cm": xy[0] * 100, "y_cm": xy[1] * 100, "free": free}
        self.enter("carry", f"{held['id']} to the {zone.kind} zone, ({xy[0] * 100:.1f}, {xy[1] * 100:.1f}) cm{'' if free else ', on the pile'}")
        path = arm.transfer(plan.hover.q, self.boxes({held["id"]}), near=xy, held=None if held.get("dry") else held)
        extra["carry_planner"] = path.planner
        self.enter("confirm")
        left = sb.UNKNOWN if held.get("dry") else self.confirm(held)
        extra["left_place"] = left
        self.enter("confirm", f"camera: the old place is {'empty' if left == sb.LEFT else left}")
        if self.drop_reason:
            raise MotionError(self.drop_reason)
        self.enter("descend")
        d = arm.descend(plan, self.floor())
        self.enter("release")
        if self.drop_reason:
            raise MotionError(self.drop_reason)
        if held.get("dry"):
            arm.back_up(plan, d.index)
        else:
            arm.ease(plan)
            arm.release(plan, d.index, plan.release_deg, p.release_back_mm if held["kind"] == sb.CUBE else 0.0)
        self.held = None
        res.placed_position = Point(x=float(xy[0]), y=float(xy[1]), z=float(self.model.table_z + held["size"][2] / 2))
        if held.get("dry"):                                    # it still lies where it was: once is enough
            next(h for h in self.book.items if h.id == held["id"]).skipped = "dry run"
            res.message = f"dry: went to ({xy[0] * 100:.1f}, {xy[1] * 100:.1f}) cm in the {zone.kind} zone and back up"
            self.enter("release", res.message)
            return
        if left == sb.STILL_THERE:
            for h in self.book.items:
                if h.id == held["id"]:
                    h.felt = ""          # it was something else that was felt
            raise SortFail("unconfirmed", f"put something down, but the camera still sees {held['id']} where it was")
        self.book.note_place(held["id"], held["kind"], xy, held["size"])
        self.world[held["id"]] = sb.Seen(held["id"], held["kind"], np.array([xy[0], xy[1], held["size"][2] / 2]), 0.0,
                                         held["size"], 1.0, time.monotonic())
        self.to_check = {"id": held["id"], "xy": xy}
        res.message = f"{held['id']} put down in the {zone.kind} zone at ({xy[0] * 100:.1f}, {xy[1] * 100:.1f}) cm"
        self.enter("release", res.message)

    def confirm(self, held) -> str:
        """Over the zone the arm no longer hides the old place: has the object left it?"""
        since = time.monotonic()
        while True:
            with self.lock:
                left = self.table.left_place(held["id"], held["xy"], held.get("away_since"), time.monotonic(),
                                             0.07 if held["kind"] == sb.SOCK else 0.04)
            if left != sb.UNKNOWN or time.monotonic() - since > self.p.confirm_s or self.drop_reason:
                return left
            self.arm.pause(0.1)


def main():
    # our own signal handling: rclpy's shuts the context down first, and then the arm cannot be stopped any more
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    quit_ = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: quit_.set())
    probe = rclpy.create_node("table_sort_probe")
    time.sleep(1.5)
    twice = probe.count_publishers("/table_sort/pick/_action/status") > 0
    probe.destroy_node()
    if twice:
        rclpy.shutdown()
        raise SystemExit("another table_sort node is running on this ROS domain: two would both drive the arm")
    node = SortNode()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    try:
        while not quit_.wait(0.2) and spin.is_alive():
            pass
        node.on_stop(None, Trigger.Response())
        node.motion.stop_all()
        if node.held is None:
            node.arm.hand.make_safe()
    finally:
        ex.shutdown(2.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
