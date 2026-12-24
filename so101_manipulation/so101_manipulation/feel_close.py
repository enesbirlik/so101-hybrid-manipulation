"""Close the gripper slowly and feel what is between the jaws, without ever pressing hard.

    grip = RosGripper(node, motion)              # motion: motion.Motion
    with FeelClose(grip) as hand:                # leaving the block makes the gripper safe, also on an error or Ctrl-C
        r = hand.close()                         # r.feel.label: empty | cube | sock | unsure
        ...                                      # still held, torque limit still low
        hand.release()                           # opens, then gives the torque back

How the force stays bounded (each one alone keeps a paper cube whole, 2026-11-22):
- the gripper's torque limit is lowered and READ BACK before anything closes, and watched while closing;
- the command goes down in short stages of `stage_deg`. The next one is sent only if the jaws followed, so nothing
  that stops this program leaves a goal running far below the object;
- a firm grip (GripFeel.firm) stops the current stage at once, max_lead_deg stops it whatever GripFeel says.

The torque comes back only after the command is near the measured angle again: restoring it with the command
inside the object would crush it. If that cannot be confirmed (no telemetry, no controller) it stays low."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from .feel import FeelParams, FeelResult, GripFeel


@dataclass
class CloseParams:
    open_deg: float = 30.0           # start of the close and the release (~53 mm gap)
    speed_deg_s: float = 6.0         # as the pick node's close, used on the real arm
    open_speed_deg_s: float = 30.0
    stage_deg: float = 1.0
    settle_s: float = 0.4            # stand at the floor before judging
    torque_limit: float = 200.0      # 0.1 % units; 20 % held a paper and a wooden cube
    torque_restore: float = 1000.0   # clamped to the torque_limit parameter by the hardware
    max_lead_deg: float = 3.5        # measured - commanded never beyond this: ~17 % load
    hold_lead_deg: float = 1.5       # command below the stop angle while holding, ~8 % load (to be measured: carrying)
    safe_lead_deg: float = 1.2       # the torque comes back only below this (the deadband alone is 0.56)
    stale_s: float = 0.3             # no gripper sample for this long stops the close


@dataclass
class CloseResult:
    feel: FeelResult
    stopped_by: str                  # firm | floor | lead | telemetry | torque_limit
    stop_deg: float                  # measured angle when the close stopped
    hold_deg: float                  # command now (NaN: empty or not trusted, the jaws stand where they stopped)
    seconds: float
    samples: list = field(default_factory=list)   # (t, command, measured, load, current)


class FeelError(RuntimeError):
    pass


class FeelClose:
    def __init__(self, grip, params: CloseParams | None = None, feel: FeelParams | None = None, model=None):
        self.grip, self.p, self.feel_params, self.model = grip, params or CloseParams(), feel or FeelParams(), model
        self.lowered = False
        # lead of the hold: never more than what the low torque limit was tested with
        if self.p.hold_lead_deg > self.p.max_lead_deg:
            raise ValueError("hold_lead_deg > max_lead_deg")
        if not 0 < self.p.torque_limit <= 300:
            raise ValueError("feeling needs a low torque limit (0 < torque_limit <= 300)")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.make_safe()

    # --- close --------------------------------------------------------------------------------

    def close(self) -> CloseResult:
        """From where the jaws stand (open them first) down to a firm grip or the floor. Leaves the torque limit
        low and the object held. Raises FeelError, with nothing moved, if the limit cannot be confirmed."""
        p, g = self.p, self.grip
        if g.latest() is None or g.age() > p.stale_s:
            raise FeelError("no gripper telemetry")
        self.lowered = True                      # from the first publish on, whatever the readback says
        if not g.set_limit(p.torque_limit):
            raise FeelError(f"torque limit {p.torque_limit:.0f} not confirmed: not closing")
        try:
            return self._close()
        except BaseException:
            g.halt()
            raise

    def _close(self):
        p, g = self.p, self.grip
        feel, floor = GripFeel(self.feel_params, self.model), self.feel_params.floor_deg
        samples, t0, why = [], g.now(), ""
        g.drain()

        def watch():
            """feed the new samples; a reason to stop closing, or ''"""
            for s in g.drain():
                samples.append(s)
                feel.update(*s)
                if s[2] - s[1] > p.max_lead_deg:
                    return "lead"
            if feel.firm:
                return "firm"
            if g.age() > p.stale_s:
                return "telemetry"
            lim = g.limit()
            return "" if lim is not None and lim <= p.torque_limit + 0.5 else "torque_limit"

        _, cmd, meas = g.latest()[:3]
        if not abs(cmd - meas) <= p.max_lead_deg:
            cmd = meas
        while not why and cmd > floor + 1e-6:
            target = max(floor, cmd - p.stage_deg)
            why = g.stage(cmd, target, (cmd - target) / p.speed_deg_s, watch)
            cmd = target
        end = g.now() + (0.0 if why else p.settle_s)
        while not why and g.now() < end:
            g.sleep(0.02)
            why = watch()
        res = feel.result()
        stop = g.latest()[2]
        hold = math.nan
        if why in ("firm", "lead") and math.isfinite(stop):
            hold = max(floor, stop - p.hold_lead_deg)
            g.goto(hold, 0.2)
        elif why:
            g.halt()
        elif res.label != "empty":
            hold = floor                         # reached it: the soft thing is pressed as hard as it will be
        if why in ("telemetry", "torque_limit"):
            res = FeelResult("unsure", 0.0, res.features, f"the close was stopped: {why}")
        return CloseResult(res, why or "floor", stop, hold, g.now() - t0, samples)

    # --- and back -----------------------------------------------------------------------------

    def open(self, deg=None):
        """Open (or go to `deg`) at the torque in force."""
        deg = self.p.open_deg if deg is None else deg
        s = self.grip.latest()
        secs = max(0.4, abs(deg - s[2]) / self.p.open_speed_deg_s) if s and math.isfinite(s[2]) else 1.0
        self.grip.goto(deg, secs)

    def release(self) -> bool:
        """Open the jaws, then give the torque back."""
        self.open()
        return self.make_safe()

    def make_safe(self) -> bool:
        """Take the command back to where the jaws are, then restore the torque limit. Never raises; False = the
        limit stays low (the safe side) because the command could not be shown to be off the object."""
        if not self.lowered:
            return True
        g = self.grip
        try:
            for attempt in range(3):
                if self._relaxed():
                    if g.set_limit(self.p.torque_restore, at_least=True):
                        self.lowered = False
                        return True
                    break
                g.halt()
        except Exception as e:  # noqa: BLE001 - a cleanup must not hide the first error
            g.error(f"gripper cleanup: {e}")
        g.error("gripper torque limit left LOW: the command was not confirmed near the jaws. "
                "Open the gripper, then publish [1000.0] on /gripper_torque_controller/commands")
        return False

    def _relaxed(self, timeout=0.6) -> bool:
        """fresh telemetry shows the jaws not pressing: |measured - commanded| small, three samples in a row"""
        g, ok = self.grip, 0
        g.drain()
        end = g.now() + timeout
        while g.now() < end:
            for s in g.drain():
                ok = ok + 1 if abs(s[2] - s[1]) <= self.p.safe_lead_deg else 0
                if ok >= 3:
                    return True
            g.sleep(0.02)
        return False


class RosGripper:
    """The gripper through ros2_control. Samples pair the command and the angle of one controller cycle
    (/gripper_controller/controller_state, 50 Hz) with the newest load and current (/dynamic_joint_states, 100 Hz).
    `recorder` (feel_collect) gets every message of both."""

    JOINT = "gripper"

    def __init__(self, node, motion, callback_group=None, recorder=None):
        from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
        from .hooks import GripperTorqueLimitHook
        self.node, self.motion, self.recorder = node, motion, recorder
        self.hook = GripperTorqueLimitHook(node, motion)
        self.lock, self.new = threading.Lock(), deque(maxlen=2000)
        self.last, self.t_last, self.t0 = None, -math.inf, None
        self.load = self.current = math.nan
        node.create_subscription(JointTrajectoryControllerState, "/gripper_controller/controller_state", self._on_state,
                                 50, callback_group=callback_group)
        node.create_subscription(DynamicJointState, "/dynamic_joint_states", self._on_dynamic, 50, callback_group=callback_group)

    def _on_dynamic(self, m):
        if self.recorder is not None:
            self.recorder.dynamic(m)
        if self.JOINT in m.joint_names:
            iv = m.interface_values[list(m.joint_names).index(self.JOINT)]
            v = dict(zip(iv.interface_names, iv.values))
            with self.lock:
                self.load, self.current = v.get("load", math.nan), v.get("current", math.nan)

    def _on_state(self, m):
        if self.recorder is not None:
            self.recorder.state(m)
        if not m.reference.positions or not m.feedback.positions:
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 or time.monotonic()
        with self.lock:
            self.t0 = t if self.t0 is None else self.t0
            s = (t - self.t0, math.degrees(m.reference.positions[0]), math.degrees(m.feedback.positions[0]), self.load, self.current)
            if math.isfinite(s[1]) and math.isfinite(s[2]):
                self.last, self.t_last = s, time.monotonic()
            self.new.append(s)

    def now(self):
        return time.monotonic()

    def sleep(self, s):
        time.sleep(s)

    def latest(self):
        return self.last

    def age(self):
        return time.monotonic() - self.t_last

    def drain(self):
        with self.lock:
            out = list(self.new)
            self.new.clear()
        return out

    def limit(self):
        return self.motion.gripper_torque_limit()

    def set_limit(self, value, at_least=False):
        """Publish until the readback agrees. at_least: the hardware may clamp a restore to its own ceiling, so
        any rise that stays put counts."""
        before = self.limit()
        if self.hook.apply(value):
            return True
        now = self.limit()
        return bool(at_least and None not in (before, now) and before < now <= value)

    def stage(self, start_deg, end_deg, secs, watch):
        """Command start -> end in `secs`; watch() -> reason stops it. The start is sent as well: the controller
        begins a goal at the MEASURED angle, which is above the command and would drop the pressure each stage."""
        why = []

        def monitor(_):
            why[:] = [watch()]
            return bool(why[0])

        r = self.motion.run("gripper", [[math.radians(start_deg)], [math.radians(end_deg)]], times=[0.02, 0.02 + secs],
                            monitor=monitor, settle=False, through=True)
        if r.error:
            raise FeelError(r.error)
        return (why[0] if why else "") or watch()

    def goto(self, deg, secs):
        """Without cancel checks, so it also works in a cleanup."""
        self.motion.send_async("gripper", [[math.radians(deg)]], [secs])
        time.sleep(secs + 0.1)

    def halt(self):
        """Command the angle the jaws have now. Never raises."""
        try:
            self.motion.stop("gripper")
            if self.last is not None and self.age() < 1.0:
                self.goto(self.last[2], 0.1)
        except Exception as e:  # noqa: BLE001
            self.error(f"gripper halt: {e}")

    def error(self, text):
        self.node.get_logger().error(text)
