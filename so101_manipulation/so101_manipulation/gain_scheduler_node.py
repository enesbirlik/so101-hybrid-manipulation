"""Fuzzy gain scheduler node: sets the servos' P / I at 20 Hz from the tracking error, the reference
speed and the arm's reach (rules: config/fuzzy_gains.yaml, engine: fuzzy_gains.py).

    ros2 run so101_manipulation fuzzy_gain_scheduler --ros-args -p mode:=shadow
    ros2 param set /fuzzy_gain_scheduler mode active      # off | shadow | active

  off     nothing published but the state topic at 1 Hz
  shadow  rules evaluated and published on /fuzzy_gains/state, NOTHING sent to the servos
  active  /gain_p_controller/commands, /gain_i_controller/commands (shoulder_pan, shoulder_lift, elbow_flex,
          wrist_flex; -1 = the joint's parameter gain) and /gain_heartbeat_controller/commands (a
          counter; the hardware drops back to the parameter gains when it stops for 0.5 s).
          -1 = the joint's parameter gain (not NaN: forward_command_controller drops a message
          that holds a NaN)

Inputs older than `stale_s` -> -1 gains (parameter values). Leaving active mode or shutting down
sends -1 gains once; the heartbeat stops, so the hardware also falls back after 0.5 s. /fuzzy_gains/state (std_msgs/String, JSON) per cycle:
inputs, memberships, rule strengths, raw rule output, smoothed command, gains the hardware reports.
"""
import json
import math
import time
from pathlib import Path

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from so101_manipulation.fuzzy_gains import JointScheduler, RuleBase

GAIN_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]   # order of the gain controllers
NAN = float("nan")
DEFAULT = -1.0   # = the joint's parameter gain (forward_command_controller drops messages holding a NaN)


class ReachModel:
    """Horizontal distance shoulder_lift axis -> wrist_flex axis (cm), from the URDF chains."""

    def __init__(self):
        from so101_manipulation.kinematics import ArmModel, BASE, load_chain
        m = ArmModel()
        self.sh = load_chain(m.urdf, BASE, "upper_arm_link", m.kinematics)
        self.wr = load_chain(m.urdf, BASE, "wrist_link", m.kinematics)

    def reach_cm(self, q: dict) -> float:
        a = self.sh.forward(q)[:3, 3]
        b = self.wr.forward(q)[:3, 3]
        ra, rb = math.hypot(a[0], a[1]), math.hypot(b[0], b[1])
        return 100.0 * math.copysign(math.hypot(b[0] - a[0], b[1] - a[1]), rb - ra)


def load_schedulers(path, joints):
    cfg = yaml.safe_load(open(path))
    out = {}
    for j in joints:
        c = cfg["joints"][j]
        rb = RuleBase.from_dict(dict(inputs=cfg["inputs"], rules=c["rules"]))
        bounds = {k: (float(v[0]), float(v[1])) for k, v in c["bounds"].items()}
        for o, (lo, hi) in bounds.items():
            rlo, rhi = rb.output_range(o)
            if rlo is not None and (rlo < lo or rhi > hi):
                raise ValueError(f"{j}: rule constants of {o} {rlo}..{rhi} outside the bounds {lo}..{hi}")
        out[j] = JointScheduler(j, rb, bounds, c.get("deadband", {}), c.get("rate", {}))
    return out


class GainSchedulerNode(Node):
    def __init__(self):
        super().__init__("fuzzy_gain_scheduler")
        default_cfg = str(Path(get_package_share_directory("so101_manipulation")) / "config" / "fuzzy_gains.yaml")
        self.declare_parameter("config_file", default_cfg)
        self.declare_parameter("mode", "shadow")
        self.declare_parameter("joints", ["shoulder_lift"])
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("stale_s", 0.2)
        self.mode = self.get_parameter("mode").value
        if self.mode not in ("off", "shadow", "active"):
            raise ValueError(f"mode {self.mode}: off, shadow or active")
        self.joints = list(self.get_parameter("joints").value)
        for j in self.joints:
            if j not in GAIN_JOINTS:
                raise ValueError(f"joint {j}: one of {GAIN_JOINTS}")
        self.sched = load_schedulers(self.get_parameter("config_file").value, self.joints)
        self.stale_s = float(self.get_parameter("stale_s").value)
        self.reach = ReachModel()
        self.state = None
        self.state_wall = 0.0
        self.applied = {}
        self.beat = 0
        self.last_t = None
        self.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state", self.on_state, 10)
        self.create_subscription(DynamicJointState, "/dynamic_joint_states", self.on_dyn, 10)
        self.pub_p = self.create_publisher(Float64MultiArray, "/gain_p_controller/commands", 10)
        self.pub_i = self.create_publisher(Float64MultiArray, "/gain_i_controller/commands", 10)
        self.pub_hb = self.create_publisher(Float64MultiArray, "/gain_heartbeat_controller/commands", 10)
        self.pub_state = self.create_publisher(String, "/fuzzy_gains/state", 10)
        self.add_on_set_parameters_callback(self.on_params)
        self.timer = self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.tick)
        self.get_logger().info(f"mode {self.mode}, joints {self.joints}, rules {self.get_parameter('config_file').value}")

    def on_params(self, params):
        for p in params:
            if p.name == "mode":
                if p.value not in ("off", "shadow", "active"):
                    return SetParametersResult(successful=False, reason="off, shadow or active")
                if self.mode == "active" and p.value != "active":
                    self.release()
                for s in self.sched.values():
                    s.reset()
                self.mode = p.value
                self.get_logger().info(f"mode {self.mode}")
            elif p.name in ("joints", "config_file", "rate_hz"):
                return SetParametersResult(successful=False, reason="restart the node to change it")
        return SetParametersResult(successful=True)

    def on_state(self, m):
        self.state = m
        self.state_wall = time.monotonic()

    def on_dyn(self, m):
        for n, iv in zip(m.joint_names, m.interface_values):
            if n in GAIN_JOINTS:
                d = dict(zip(iv.interface_names, iv.values))
                if "p_coefficient" in d:
                    self.applied[n] = [d.get("p_coefficient"), d.get("i_coefficient")]

    def release(self):
        """-1 gains (= the parameter gains); the heartbeat stops with them (watchdog: 0.5 s)."""
        d = Float64MultiArray(data=[DEFAULT] * len(GAIN_JOINTS))
        self.pub_p.publish(d)
        self.pub_i.publish(d)

    def tick(self):
        now = time.monotonic()
        dt = 0.05 if self.last_t is None else now - self.last_t
        self.last_t = now
        msg = dict(t=time.time(), mode=self.mode, joints={})
        if self.mode == "off":
            if int(now) != int(now - dt):
                self.pub_state.publish(String(data=json.dumps(msg)))
            return
        s = self.state
        stale = s is None or now - self.state_wall > self.stale_s
        p_cmd = [DEFAULT] * len(GAIN_JOINTS)
        i_cmd = [DEFAULT] * len(GAIN_JOINTS)
        if stale:
            msg["stale"] = True
            for sch in self.sched.values():
                sch.reset()
        else:
            names = list(s.joint_names)
            q = dict(zip(names, s.feedback.positions))
            reach = self.reach.reach_cm(q)
            msg["reach_cm"] = reach
            vel = list(s.reference.velocities) if len(s.reference.velocities) == len(names) else [0.0] * len(names)
            for j, sch in self.sched.items():
                k = names.index(j)
                err = math.degrees(s.reference.positions[k] - s.feedback.positions[k])
                r = sch.step(err, math.degrees(vel[k]), reach, dt)
                gi = GAIN_JOINTS.index(j)
                p, i = r["out"].get("P"), r["out"].get("I")
                p_cmd[gi] = DEFAULT if p is None else float(round(p))
                i_cmd[gi] = DEFAULT if i is None else float(round(i))
                msg["joints"][j] = dict(err_deg=err, inputs=r["inputs"], mu=r["mu"], weights=r["weights"],
                                        raw=r["raw"], P=p_cmd[gi], I=i_cmd[gi], applied=self.applied.get(j))
        if self.mode == "active":
            self.beat += 1
            self.pub_p.publish(Float64MultiArray(data=p_cmd))
            self.pub_i.publish(Float64MultiArray(data=i_cmd))
            self.pub_hb.publish(Float64MultiArray(data=[float(self.beat % 1000000)]))
        self.pub_state.publish(String(data=json.dumps(msg, default=lambda o: None if o is None else str(o))))


def main():
    # Own SIGINT / SIGTERM handling: rclpy's handler invalidates the context first, and the
    # "back to the parameter gains" message could then not be sent (the watchdog would still
    # catch it after 0.5 s).
    import signal
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    node = GainSchedulerNode()
    try:
        while rclpy.ok() and not stop:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        try:
            if node.mode == "active":
                node.release()
                time.sleep(0.2)
                node.get_logger().info("released: parameter gains")
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
