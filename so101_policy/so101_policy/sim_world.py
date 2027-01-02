"""Test bench side of the MuJoCo world node (so101_sim world_node.py): put the cube somewhere, know where it really is.

Used by the scripts that judge or produce episodes in simulation (eval_policy_sim.py, collect_recovery.py). Ground
truth: nothing that has to run on the real arm may import this.
"""

import json
import math
import threading
import time


class SimWorld:
    def __init__(self, node, cube: int, name="/so101_sim_world"):
        from rcl_interfaces.srv import SetParameters
        from std_srvs.srv import Trigger
        from vision_msgs.msg import Detection3DArray
        self.id, self.cube_no = f"cube_{cube}", cube
        self.lock = threading.Lock()
        self.pose = None                 # (x, y, z, yaw, upright 0..1, time received)
        node.create_subscription(Detection3DArray, "/sim/cubes", self._on_cubes, 10)
        self.set_par = node.create_client(SetParameters, f"{name}/set_parameters")
        self.reset_srv = node.create_client(Trigger, f"{name}/reset")
        self.rand_srv = node.create_client(Trigger, f"{name}/randomize")

    def _on_cubes(self, m):
        for d in m.detections:
            if d.id == self.id:
                p, o = d.bbox.center.position, d.bbox.center.orientation
                up = d.results[0].hypothesis.score if d.results else 1.0
                with self.lock:
                    self.pose = (p.x, p.y, p.z, 2 * math.atan2(o.z, o.w), up, time.monotonic())

    def cube(self):
        """(x, y, z, yaw, upright) in m / rad, or None."""
        with self.lock:
            return None if self.pose is None else self.pose[:5]

    @staticmethod
    def _call(cli, req, what, timeout=5.0):
        if not cli.wait_for_service(timeout_sec=10):
            raise SystemExit(f"no {what}: is world_node.py running on this ROS_DOMAIN_ID?")
        f = cli.call_async(req)
        t = time.monotonic()
        while not f.done() and time.monotonic() - t < timeout:
            time.sleep(0.01)
        if not f.done():
            raise SystemExit(f"{what} did not answer")
        return f.result()

    def place(self, x_cm, y_cm, yaw_deg, target_cm=None, randomize=False):
        """Cube to this pose, target disc to target_cm (None hides it), new looks if asked -> the scene's values."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        from std_srvs.srv import Trigger

        def sv(v):
            return ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=v)
        res = self._call(self.set_par, SetParameters.Request(parameters=[
            Parameter(name="cubes", value=sv(f"{self.cube_no}:{x_cm},{y_cm},{yaw_deg}")),
            Parameter(name="target", value=sv(f"{target_cm[0]},{target_cm[1]}" if target_cm else ""))]), "set_parameters")
        if not all(r.successful for r in res.results):
            raise SystemExit(f"world refused the cube pose / target: {[r.reason for r in res.results]}")
        self._call(self.reset_srv, Trigger.Request(), "~/reset")
        if not randomize:
            return None
        return json.loads(self._call(self.rand_srv, Trigger.Request(), "~/randomize").message)
