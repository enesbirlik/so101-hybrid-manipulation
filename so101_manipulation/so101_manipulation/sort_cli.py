"""so101_sort: stop a sorting run, or read what one did.

    so101_sort stop               # stop the arm now, at any phase (also after the tree has gone)
    so101_sort state
    so101_sort summary [FILE]     # default: the newest run in ~/so101_data/touch_sort/runs
    so101_sort list"""

import argparse
import os
import sys

from . import sort_log


def call_stop() -> int:
    import rclpy
    from std_srvs.srv import Trigger
    rclpy.init()
    node = rclpy.create_node("so101_sort_stop")
    try:
        client = node.create_client(Trigger, "/table_sort/stop")
        if not client.wait_for_service(5.0):
            print("table_sort is not running on this ROS domain")
            return 1
        fut = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, fut, timeout_sec=8.0)
        if not fut.done():
            print("no answer: use the power switch if the arm still moves")
            return 1
        print(fut.result().message)
        return 0 if fut.result().success else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def show_state() -> int:
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String
    rclpy.init()
    node, got = rclpy.create_node("so101_sort_state"), []
    node.create_subscription(String, "/table_sort/state", lambda m: got.append(m.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    for _ in range(30):
        rclpy.spin_once(node, timeout_sec=0.1)
        if got:
            break
    node.destroy_node()
    rclpy.try_shutdown()
    print(got[-1] if got else "table_sort is not running on this ROS domain")
    return 0 if got else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["stop", "state", "summary", "list"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--dir", default=sort_log.RUNS_DIR)
    a = ap.parse_args()
    if a.command == "stop":
        sys.exit(call_stop())
    if a.command == "state":
        sys.exit(show_state())
    if a.command == "list":
        for path in sort_log.runs(a.dir):
            s = sort_log.summarise(sort_log.read(path))
            print(f"{os.path.basename(path)}: {s['sorted']} sorted / {s['attempts']} attempts, {s['end'] or 'no end'}")
        return
    path = a.file or next(iter(sort_log.runs(a.dir)[::-1]), None)
    if path is None or not os.path.exists(path):
        sys.exit(f"no run log in {a.dir}")
    print(path)
    print(sort_log.text(sort_log.read(path)))


if __name__ == "__main__":
    main()
