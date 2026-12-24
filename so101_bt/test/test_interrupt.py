"""so101_bt_run and Ctrl-C: the goal must be canceled whenever the signal comes, also before the server has answered.
And when the runner is killed outright, its heartbeat must end, so that the server can do it."""

import os
import signal
import statistics
import subprocess
import threading
import time

import pytest
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String

from so101_manipulation_interfaces.action import PickObject

TREE = """<root BTCPP_format="4" main_tree_to_execute="T"><BehaviorTree ID="T">
  <PickObject object_id="cube_1" timeout_s="30"/></BehaviorTree></root>"""


class Server:
    """/table_sort/pick that takes `answer_s` to accept a goal and then runs until it is canceled."""

    def __init__(self, answer_s):
        self.asked, self.started, self.canceled, self.answer_s = threading.Event(), threading.Event(), threading.Event(), answer_s
        self.done, self.goal_id, self.beats = threading.Event(), None, []
        self.node = rclpy.create_node("fake_table_sort")
        self.action = ActionServer(self.node, PickObject, "/table_sort/pick", execute_callback=self.run, goal_callback=self.on_goal,
                                   cancel_callback=self.on_cancel, callback_group=ReentrantCallbackGroup())
        self.node.create_subscription(String, "/goal_heartbeat", lambda m: self.beats.append((time.monotonic(), m.data)), 50)
        self.ex = MultiThreadedExecutor(4)
        self.ex.add_node(self.node)
        self.spin = threading.Thread(target=self.ex.spin, daemon=True)
        self.spin.start()

    def on_goal(self, _):
        self.asked.set()
        time.sleep(self.answer_s)
        return GoalResponse.ACCEPT

    def on_cancel(self, _):
        self.canceled.set()
        return CancelResponse.ACCEPT

    def run(self, gh):
        self.goal_id = bytes(gh.goal_id.uuid).hex()
        self.started.set()
        end = time.monotonic() + 8.0
        while not gh.is_cancel_requested and not self.done.is_set() and time.monotonic() < end:
            time.sleep(0.01)
        (gh.canceled if gh.is_cancel_requested else gh.abort)()
        return PickObject.Result()

    def close(self):
        self.done.set()
        self.ex.shutdown(2.0)
        self.action.destroy()              # destroy_node() leaves it, and the next runner sends its goal to a ghost
        self.node.destroy_node()


@pytest.fixture(scope="module", autouse=True)
def ros():
    os.environ.setdefault("ROS_DOMAIN_ID", "53")            # never the real arm's domain
    if os.environ["ROS_DOMAIN_ID"] in ("", "0"):
        os.environ["ROS_DOMAIN_ID"] = "53"
    rclpy.init()
    yield
    rclpy.shutdown()


def run_tree(tmp_path):
    (tmp_path / "tree.xml").write_text(TREE)
    return subprocess.Popen([os.environ["RUNNER"], str(tmp_path / "tree.xml"), "-groot-port", "0", "-log-dir", str(tmp_path)],
                            preexec_fn=lambda: [signal.signal(s, signal.SIG_DFL) for s in (signal.SIGINT, signal.SIGHUP)])


def test_heartbeat_names_the_goal_and_dies_with_the_runner(tmp_path):
    server = Server(0.0)
    p = run_tree(tmp_path)
    try:
        assert server.started.wait(10.0), "the goal never came"
        time.sleep(1.5)
        t = [at for at, goal in server.beats if goal == server.goal_id]
        # The rate, not the longest gap: a busy CI machine delivers the beats in bunches (0.9 s apart, 2026-12-25).
        assert len(t) == len(server.beats) > 10 and statistics.median(b - a for a, b in zip(t, t[1:])) < 0.2
        p.kill()
        time.sleep(0.3)
        n = len(server.beats)
        time.sleep(0.5)
        assert len(server.beats) == n
    finally:
        p.kill()
        server.close()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize("answer_s, wait_for", [(0.0, "started"), (0.8, "asked")])
def test_interrupt_cancels_the_goal(tmp_path, sig, answer_s, wait_for):
    server = Server(answer_s)
    p = run_tree(tmp_path)
    try:
        assert getattr(server, wait_for).wait(10.0), "the goal never came"
        p.send_signal(sig)
        assert server.canceled.wait(3.0), "the arm would have gone on"
        assert p.wait(5.0) == 1
    finally:
        p.kill()
        server.close()


def test_interrupt_cancels_a_goal_whose_answer_was_lost(tmp_path, monkeypatch):
    """The server runs it, the runner has never heard that it was accepted (seen while the nodes were discovering each other)."""
    server = Server(0.0)
    monkeypatch.setattr(type(server.action._handle), "send_goal_response", lambda *_: None)
    p = run_tree(tmp_path)
    try:
        assert server.started.wait(10.0), "the goal never came"
        time.sleep(0.5)
        assert server.beats == []                          # nor does it claim to look after the goal
        p.send_signal(signal.SIGINT)
        assert server.canceled.wait(3.0), "the arm would have gone on"
    finally:
        p.kill()
        server.close()
