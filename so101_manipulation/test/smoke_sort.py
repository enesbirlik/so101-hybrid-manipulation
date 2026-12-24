#!/usr/bin/env python3
"""Stops the MOCK sorting stack in every phase and checks that the arm really stands still (not run by colcon test).

  export ROS_DOMAIN_ID=53
  ros2 launch so101_bt sort_table.launch.py &        # mock by default, run:=false
  python3 test/smoke_sort.py [phase ...]

For each phase it starts a run, waits for the phase on ~/state, then stops: in turn by ~/stop and by canceling the
action goal. Checked: the goal ends within 1 s, from 0.3 s later on no joint moves more than 0.5 deg in 1 s (nor does its
command), goals are refused after ~/stop, and the next run gets the arm out of there again."""

import json
import os
import sys
import threading
import time

if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
    sys.exit("refusing: set ROS_DOMAIN_ID (e.g. 53) to the mock stack's domain; the real arm runs on 0")

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from control_msgs.msg import JointTrajectoryControllerState  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from std_msgs.msg import Bool, Float64MultiArray, String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from so101_manipulation_interfaces.action import LookTable, PickObject, PlaceObject  # noqa: E402

PHASES = ["transit", "look", "plan", "approach", "check", "descend", "grasp", "lift", "carry", "place_descend", "release"]
LONG = ["transit", "descend", "grasp", "carry"]       # phases that outlast client_lost_s


def wait(fut, secs):
    end = time.monotonic() + secs
    while not fut.done() and time.monotonic() < end:
        time.sleep(0.005)
    assert fut.done(), "no answer in time"
    return fut.result()


class Driver:
    def __init__(self):
        rclpy.init()
        self.node = n = rclpy.create_node("smoke_sort")
        self.state, self.track = {}, {"arm": [], "gripper": []}
        n.create_subscription(String, "/table_sort/state", lambda m: self.state.update(json.loads(m.data)),
                              QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for c in self.track:
            n.create_subscription(JointTrajectoryControllerState, f"/{c}_controller/controller_state",
                                  lambda m, c=c: self.track[c].append((time.monotonic(), np.degrees(m.reference.positions),
                                                                       np.degrees(m.feedback.positions))), 50)
        self.actions = {k: ActionClient(n, t, f"/table_sort/{k}") for k, t in
                        (("look", LookTable), ("pick", PickObject), ("place", PlaceObject))}
        self.services = {k: n.create_client(Trigger, f"/table_sort/{k}") for k in ("start", "stop")}
        self.goals, self.heartbeat = [], n.create_publisher(String, "/goal_heartbeat", 10)
        n.create_timer(0.1, self.beat)
        self.intruder, self.torques = n.create_publisher(Bool, "/table_objects/intruder", 10), []
        n.create_subscription(Float64MultiArray, "/gripper_torque_controller/commands",
                              lambda m: self.torques.append((time.monotonic(), m.data[0])), 50)
        ex = MultiThreadedExecutor(3)
        ex.add_node(n)
        threading.Thread(target=ex.spin, daemon=True).start()
        for c in list(self.actions.values()) + list(self.services.values()):
            assert (c.wait_for_server if hasattr(c, "wait_for_server") else c.wait_for_service)(30.0), "the stack is not up"

    def beat(self):
        for gh in list(self.goals):
            self.heartbeat.publish(String(data=bytes(gh.goal_id.uuid).hex()))

    def call(self, name):
        return wait(self.services[name].call_async(Trigger.Request()), 10)

    def send(self, name, **goal):
        c = self.actions[name]
        gh = wait(c.send_goal_async(c._action_type.Goal(**goal)), 5)
        self.goals = [gh] if gh.accepted else []
        return gh, gh.get_result_async() if gh.accepted else None

    def run(self, name, **goal):
        gh, fut = self.send(name, **goal)
        assert gh.accepted, f"{name} refused"
        return wait(fut, 90).result

    def spread(self, t0, t1):
        """largest change of any joint, command and measured [deg] between two times"""
        out = 0.0
        for rows in self.track.values():
            for k in (1, 2):
                P = np.array([r[k] for r in rows if t0 <= r[0] <= t1])
                assert len(P) > 20, "no controller states"
                out = max(out, float(np.max(np.ptp(P, axis=0))))
        return out


def check(d, phase, by):
    r = d.call("start")
    assert r.success, r.message
    look_first = phase in ("transit", "look")
    if not look_first:
        look = d.run("look")
        assert look.success, look.message
        if look.holding:
            p = d.run("place")
            assert p.success, p.message
            look = d.run("look")
        assert look.object_id, f"nothing to pick: {look.message}"
    want = phase
    if look_first:
        gh, fut = d.send("look")
    elif phase in ("carry", "place_descend", "release"):
        want = "descend" if phase == "place_descend" else phase
        pick = d.run("pick", object_id=look.object_id)
        assert pick.success, pick.message
        gh, fut = d.send("place")
    else:
        gh, fut = d.send("pick", object_id=look.object_id)
    end = time.monotonic() + 60
    while d.state.get("phase") != want:
        assert time.monotonic() < end and not fut.done(), f"never got to {phase}"
        time.sleep(0.002)
    time.sleep(0.25 if phase != "grasp" else 1.5)
    t0 = time.monotonic()
    if by == "stop":
        said = d.call("stop")
        assert said.success, said.message
    elif by == "vanish":
        d.goals = []                     # the client is dead; this node goes on listening to the feedback
    elif by == "intruder":
        d.intruder.publish(Bool(data=True))         # one message; the fake table goes on saying false
    else:
        gh.cancel_goal_async()
    res = wait(fut, 5)
    took = time.monotonic() - t0
    time.sleep(1.4)
    moved = d.spread(t0 + took + 0.3, t0 + took + 1.3)
    held = d.state.get("held")
    print(f"{phase:14} by {by:6}: ended after {took * 1000:4.0f} ms ({res.result.message[:60]}), then moved {moved:.2f} deg"
          + (f", still holding {held['id']}" if held else ""), flush=True)
    assert took < (1.6 if by == "vanish" else 1.0) and moved < 0.5 and not res.result.success
    assert not [v for t, v in d.torques if t0 + 0.05 < t < t0 + took + 1.3], "the gripper's torque limit was touched"
    if by == "stop":
        gh, _ = d.send("look")
        assert not gh.accepted, "a goal was accepted after ~/stop"


def main():
    d, bad = Driver(), 0
    for k, phase in enumerate(sys.argv[1:] or PHASES):
        for by in (("stop", "cancel") if k % 2 == 0 else ("cancel", "stop")) + (() if phase in ("transit", "look") else ("intruder",)) + (("vanish",) if phase in LONG else ()):
            d.track = {c: [] for c in d.track}
            try:
                check(d, phase, by)
            except AssertionError as e:
                bad += 1
                print(f"{phase:14} by {by:6}: FAILED: {e}", flush=True)
                d.call("stop")
    print("all stopped" if not bad else f"{bad} failed")
    rclpy.shutdown()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
