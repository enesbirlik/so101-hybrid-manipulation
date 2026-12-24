"""so101_bt_run and Ctrl-C: the goal must be canceled whenever the signal comes, also before the server has answered."""

import os
import signal
import subprocess
import threading
import time

import pytest
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from so101_manipulation_interfaces.action import PickObject

TREE = """<root BTCPP_format="4" main_tree_to_execute="T"><BehaviorTree ID="T">
  <PickObject object_id="cube_1" timeout_s="30"/></BehaviorTree></root>"""


class Server:
    """/table_sort/pick that takes `answer_s` to accept a goal and then runs until it is canceled."""

    def __init__(self, answer_s):
        self.asked, self.started, self.canceled, self.answer_s = threading.Event(), threading.Event(), threading.Event(), answer_s
        self.done = threading.Event()
        self.node = rclpy.create_node("fake_table_sort")
        ActionServer(self.node, PickObject, "/table_sort/pick", execute_callback=self.run, goal_callback=self.on_goal,
                     cancel_callback=self.on_cancel, callback_group=ReentrantCallbackGroup())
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
        self.started.set()
        end = time.monotonic() + 8.0
        while not gh.is_cancel_requested and not self.done.is_set() and time.monotonic() < end:
            time.sleep(0.01)
        (gh.canceled if gh.is_cancel_requested else gh.abort)()
        return PickObject.Result()

    def close(self):
        self.done.set()
        self.ex.shutdown(2.0)
        self.node.destroy_node()


@pytest.fixture(scope="module", autouse=True)
def ros():
    os.environ.setdefault("ROS_DOMAIN_ID", "53")            # never the real arm's domain
    if os.environ["ROS_DOMAIN_ID"] in ("", "0"):
        os.environ["ROS_DOMAIN_ID"] = "53"
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("answer_s, wait_for", [(0.0, "started"), (0.8, "asked")])
def test_interrupt_cancels_the_goal(tmp_path, sig, answer_s, wait_for):
    server = Server(answer_s)
    (tmp_path / "tree.xml").write_text(TREE)
    p = subprocess.Popen([os.environ["RUNNER"], str(tmp_path / "tree.xml"), "-groot-port", "0", "-log-dir", str(tmp_path)],
                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    try:
        assert getattr(server, wait_for).wait(10.0), "the goal never came"
        p.send_signal(sig)
        assert server.canceled.wait(3.0), "the arm would have gone on"
        assert p.wait(5.0) == 1
    finally:
        p.kill()
        server.close()
