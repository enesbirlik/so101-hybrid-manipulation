"""Runs the classical planner's plan (expert.py) after a policy was stopped: the handover from policy to planner.

    io = ArmIO(node)                                  # the node is spun by the caller's executor
    r = Takeover(io, Expert(planner)).run(cube_pose, target_xy, holding, abort)

`cube_pose()` -> (x, y, z, yaw) in base_link [m, rad] or None is asked before every pick, so a cube that was pushed or
dropped is picked where it is now. `abort()` -> True stops the arm where it is, between any two joint readings; stale
joint states do the same. The gripper closes with the torque limit on (as so101_fast_pick) and a held cube is never
squeezed or loosened by the handover itself: the gripper keeps the command the policy gave it.

Takeover talks to the arm only through ArmIO, so the tests run it on a fake.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from so101_manipulation.fast_pick import bias_at, finite_difference_velocities, grip_state

from .expert import Expert

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class Stopped(Exception):
    """abort() or a lost arm: the hand holds where it was."""


class ArmIO:
    """Joint states in, joint trajectories out (topics of the trajectory controllers)."""

    def __init__(self, node):
        from control_msgs.msg import JointTrajectoryControllerState
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray
        from trajectory_msgs.msg import JointTrajectory
        self.state, self.t_state, self.refs = {}, 0.0, {}
        node.create_subscription(JointState, "/joint_states", self._on_js, 50)
        for c in ("arm", "gripper"):
            node.create_subscription(JointTrajectoryControllerState, f"/{c}_controller/controller_state", self._on_ref, 20)
        self.pub_arm = node.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.pub_grip = node.create_publisher(JointTrajectory, "/gripper_controller/joint_trajectory", 10)
        self.pub_torque = node.create_publisher(Float64MultiArray, "/gripper_torque_controller/commands", 10)

    def _on_js(self, m):
        self.state.update(zip(m.name, m.position))
        self.t_state = time.monotonic()

    def _on_ref(self, m):
        self.refs.update(zip(m.joint_names, m.reference.positions))

    def age(self):
        return time.monotonic() - self.t_state

    def q(self):
        return np.array([self.state[j] for j in ARM])

    def grip_deg(self):
        return math.degrees(self.state["gripper"])

    def reference(self):
        """What the controllers command now; a new trajectory starts from here (interpolate_from_desired_state)."""
        return np.array([self.refs.get(j, self.state[j]) for j in ARM])

    @staticmethod
    def _msg(names, points, vels, times):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        return JointTrajectory(joint_names=names, points=[JointTrajectoryPoint(
            positions=[float(v) for v in p], velocities=[float(v) for v in w],
            time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))) for p, w, t in zip(points, vels, times)])

    def arm(self, points, times):
        v = finite_difference_velocities([self.reference()] + list(points), [0.0] + list(times))
        self.pub_arm.publish(self._msg(ARM, points, v, times))

    def gripper(self, deg, t):
        self.pub_grip.publish(self._msg(["gripper"], [[math.radians(deg)]], [[0.0]], [t]))

    def torque(self, limit):
        from std_msgs.msg import Float64MultiArray
        self.pub_torque.publish(Float64MultiArray(data=[float(limit)]))

    def hold(self):
        """Stop the arm where it is; the gripper keeps its command (a held cube stays held)."""
        self.arm([self.q()], [0.2])


@dataclass
class Result:
    ok: bool                         # the chain finished: a cube was held and let go at the target
    why: str = ""
    attempts: int = 0                # picks tried (0 = the policy already held the cube)
    steps: list = field(default_factory=list)        # (name, s since the start of the takeover)
    entry: int = 0                   # >0: went straight on down from the policy's pose
    plan_s: float = 0.0


class Takeover:
    def __init__(self, io, expert: Expert, scale=1.5, torque=180.0, max_picks=2, max_grip_deg=73.5, arrive_deg=2.5,
                 release_deg=91.0, bias_points=(), clock=time.monotonic, sleep=time.sleep):
        self.io, self.ex = io, expert
        self.scale, self.torque, self.max_picks = scale, torque, max_picks
        self.max_grip_deg, self.arrive_deg, self.release_deg = max_grip_deg, arrive_deg, release_deg
        self.bias_points = list(bias_points)         # static joint error of the real arm (so101_fast_pick --calibrate)
        self.clock, self.sleep = clock, sleep
        self.abort = lambda: False
        self.on_start = None
        self.max_age_s = 0.5

    # --- waiting, always interruptible

    def _tick(self):
        if self.abort():
            raise Stopped("aborted")
        if self.io.age() > self.max_age_s:
            raise Stopped(f"joint states {self.io.age():.1f} s old")
        self.sleep(0.005)

    def _wait(self, cond, tmax):
        end = self.clock() + tmax
        while self.clock() < end:
            self._tick()
            if cond():
                return True
        return False

    def _arrived(self, target, tol_deg):
        """Condition: every joint within tol_deg of target and still for 30 ms (as fast_pick.arrive)."""
        mem = {"q": self.io.q(), "t": self.clock()}

        def cond():
            q = self.io.q()
            if np.max(np.abs(np.degrees(q - mem["q"]))) > 0.2:
                mem.update(q=q, t=self.clock())
            return np.max(np.abs(np.degrees(q - target))) < tol_deg and self.clock() - mem["t"] >= 0.03
        return cond

    def _jaws_settled(self):
        mem = {"g": self.io.grip_deg(), "t": self.clock()}

        def cond():
            g = self.io.grip_deg()
            if abs(g - mem["g"]) > 0.15:
                mem.update(g=g, t=self.clock())
            return self.clock() - mem["t"] >= 0.08 and g < self.ex.p.open_deg - 5.0
        return cond

    # --- the chain

    def _mark(self, name):
        self.res.steps.append((name, round(self.clock() - self.t0, 2)))

    def _go(self, path, bias=None):
        pts = [np.asarray(p, float) + (0.0 if bias is None else bias) for p in path.points]
        self.io.arm(pts, path.times)
        self._wait(lambda: False, 0.8 * path.times[-1])
        ok = self._wait(self._arrived(path.end, self.arrive_deg), 0.2 * path.times[-1] + 1.0)
        self._mark(path.name if ok else path.name + " (late)")

    def _begin(self):
        """First motion of the takeover: tell the recorder."""
        if self.on_start is not None:
            f, self.on_start = self.on_start, None
            f()

    def _pick(self, cube_pose, target_xy):
        """-> '' (held) or why not. The place is planned here too, before anything moves: planning it with the cube
        in the jaws left the arm standing for 1-2 s, and a policy trained on that learns to stand still."""
        p, S = self.ex.p, self.scale
        c = cube_pose()
        if c is None:
            return "cube not known"
        t = self.clock()
        pp, why = self.ex.pick(self.io.q(), self.io.grip_deg(), np.array(c[:2]), c[3])
        self.placing = None
        if pp is not None:
            self.placing, why = self.ex.place(pp.plan.grasp.q, target_xy, pp.plan)
        self.res.plan_s += self.clock() - t
        if self.placing is None:
            return why
        self._begin()
        if self.res.attempts == 0:
            self.res.entry = pp.entry
        self.res.attempts += 1
        self.io.torque(self.torque)
        b = bias_at(self.bias_points, c[:2])
        for path in pp.paths:
            if path.name == "approach":
                self.io.gripper(p.open_deg, 0.17 * S)
            if path.name == "descend":       # the fingers open slower than the arm moves: never come down on the cube
                self._wait(lambda: self.io.grip_deg() >= p.open_deg - 8.0, 2.5)
                if self.io.grip_deg() < p.open_deg - 8.0:
                    return "the gripper did not open"
            self._go(path, b if path.name == "descend" else None)
        self.io.gripper(p.hold_deg, 0.15 * S)
        self._wait(lambda: False, 0.1)
        self._wait(self._jaws_settled(), 1.5)
        self._mark("closed")
        g = self.io.grip_deg()
        gs = grip_state(g, p.hold_deg, self.max_grip_deg)
        if gs != "held":
            self._mark(gs)
            self.io.gripper(p.open_deg, 0.15 * S)
            self._wait(lambda: self.io.grip_deg() >= self.release_deg, 1.5)
            self._go(self.ex.retreat(pp.plan))
            return f"{gs}: jaws at {g:.1f} deg"
        self.grip_at = g
        return ""

    def _still_held(self):
        return self.io.grip_deg() > self.grip_at - 1.0

    def _place(self, target_xy):
        p, S = self.ex.p, self.scale
        pp = self.placing
        if pp is None:                   # the policy picked the cube
            t = self.clock()
            pp, why = self.ex.place(self.io.q(), target_xy)
            self.res.plan_s += self.clock() - t
            if pp is None:
                return why
            self._begin()
        b = bias_at(self.bias_points, target_xy)
        for path in pp.paths:
            self._go(path, b if path.name == "descend" else None)
            if not self._still_held():
                return "lost the cube on the way"
        self.io.gripper(p.open_deg, 0.15 * S)
        self._wait(lambda: self.io.grip_deg() >= self.release_deg, 1.5)
        self._mark("released")
        self._go(self.ex.retreat(pp.plan))
        return ""

    def run(self, cube_pose, target_xy, holding=False, abort=None, on_start=None):
        """The whole takeover from the present state -> Result. Never raises for a stopped arm."""
        self.abort = abort or (lambda: False)
        self.on_start = on_start
        self.res = Result(False)
        self.placing = None              # the way from the last pick to the target (None: the policy picked the cube)
        self.t0 = self.clock()
        target_xy = np.asarray(target_xy, float)
        why = ""
        try:
            self.grip_at = self.io.grip_deg()
            if holding and self.grip_at > self.max_grip_deg:
                holding = False          # across an edge: it falls out in the carry; let go and take it again
                self.io.gripper(self.ex.p.open_deg, 0.3)
                self._wait(lambda: self.io.grip_deg() >= self.release_deg, 1.5)
            while True:
                if not holding:
                    if self.res.attempts >= self.max_picks:
                        break
                    why = self._pick(cube_pose, target_xy)
                    if why:
                        if "deg" not in why:             # no plan: trying again changes nothing
                            break
                        continue
                else:
                    self.io.torque(self.torque)
                why = self._place(target_xy)
                holding = False
                if not why:
                    self.res.ok = True
                    break
                if not why.startswith("lost"):
                    break
        except Stopped as e:
            why = str(e)
            self.io.hold()
        self.res.why = why
        if self.io.grip_deg() >= self.release_deg:       # else a cube may still be in the jaws: the limit stays
            self.io.torque(250.0)        # the ceiling of the printed gripper
        return self.res
