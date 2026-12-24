"""What must not happen on the real arm (safety review of 2026-12-24): each test fails without the guard it names."""

import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("moveit_msgs")
rclpy = pytest.importorskip("rclpy")

from rclpy.action import GoalResponse                                               # noqa: E402
from rclpy.task import Future                                                       # noqa: E402
from std_msgs.msg import Bool, String                                                 # noqa: E402
from std_srvs.srv import Trigger                                                    # noqa: E402

from so101_manipulation import sort_book as sb                                      # noqa: E402
from so101_manipulation import sort_node as sn                                      # noqa: E402
from so101_manipulation import sort_skills as sk                                    # noqa: E402
from so101_manipulation.kinematics import ARM, ArmModel                             # noqa: E402
from so101_manipulation.motion import Motion, MotionError, MotionResult, StateSample     # noqa: E402

MODEL = ArmModel()


# --- the way down --------------------------------------------------------------------------------------------

class SimArm:
    """Stands in for Motion. The servos end `sag` [deg] short of their command; the hand cannot go lower than `top` [m]."""

    def __init__(self, sag=(0, 0, 0, 0, 0), top=-1.0, watched=True):
        self.sag, self.top, self.watched, self.roll_limit = np.radians(sag), top, watched, math.pi / 2
        self.q, self.g, self.cmds, self.stopped_at = np.radians([0, -74.3, 41.4, 90.0, -85.0]), math.radians(55), [], None

    def check_cancel(self):
        pass

    def q_arm(self):
        return list(self.q)

    def grip(self):
        return self.g

    def trim_arm(self, target, tol_deg, max_iter, max_bias_deg):
        self.q = np.array(target, float)
        return np.clip(self.sag, -math.radians(max_bias_deg), math.radians(max_bias_deg))

    def mean_lag(self, joint, n):
        return math.degrees(self.sag[ARM.index(joint)])

    def run(self, ctrl, points, times, monitor=None, **_):
        start, t0 = self.q + self.sag, time.monotonic()
        self.cmds += [np.array(p) for p in points]
        T, Q = np.r_[0.0, times], np.vstack([start, points])
        for t in np.arange(0.02, times[-1] + 0.3, 0.02):
            cmd = np.array([np.interp(t, T, Q[:, k]) for k in range(5)])
            fb = cmd - self.sag
            if MODEL.lowest(fb, self.g)[1] < self.top:              # it stands on something: the joints stay behind
                fb = self.q
            self.q = fb
            s = StateSample(t0 + t, dict(zip(ARM, cmd)), dict(zip(ARM, fb)))
            if monitor is not None and self.watched and monitor([s]):
                self.stopped_at = MODEL.lowest(cmd, self.g)[1]
                return MotionResult(ok=False, stopped=True)
        return MotionResult(ok=True)


def skills(motion, **kw):
    p = SimpleNamespace(**{**{k: v[0] for k, v in sn.PARAMS.items()}, "dry": False, **kw})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sk, "RosGripper", lambda *_: None)
        return sk.Skills(None, p, MODEL, motion, None)


def obj(kind, x, y, yaw=0.0):
    size = [0.03, 0.03, 0.03] if kind == "cube" else [0.106, 0.178, 0.025]
    return sb.Seen(f"{kind}_1", kind, np.array([x / 100, y / 100, size[2] / 2]), math.radians(yaw), np.array(size), 0.9, 0.0)


@pytest.mark.parametrize("sag", [(0, 4, 4, -4, 0), (0, -4, 5, 0, 0), (0, 5, 5, 5, 0)])
def test_the_command_stays_above_the_press_limit_whatever_the_servo_correction(sag):
    arm = skills(SimArm(sag, watched=False))
    plan, _ = arm.plan_pick(obj("sock", 21, 4, 30), "sock", [], {})
    arm.motion.q = np.array(plan.hover.q)
    arm.descend(plan, -arm.p.sock_press_mm / 1000)
    low = min(MODEL.lowest(q, arm.motion.g)[1] for q in arm.motion.cmds) * 1000
    assert low >= -arm.p.sock_press_mm - 0.05
    assert np.max(np.abs(arm.bias)) <= math.radians(arm.p.descent_bias_max_deg) + 1e-9


@pytest.mark.parametrize("sag", [(0, 0, 0, 0, 0), (0, 2, 2, 0, 0)])
def test_after_a_contact_nobody_noticed_the_command_does_not_stay_below(sag):
    arm = skills(SimArm(sag, top=0.0, watched=False))
    plan, _ = arm.plan_pick(obj("sock", 21, 4, 30), "sock", [], {})
    arm.motion.q = np.array(plan.hover.q)
    d = arm.descend(plan, -0.006)
    assert not d.contact and MODEL.lowest(arm.motion.cmds[-1], arm.motion.g)[1] < -0.004       # it does press
    arm.ease(plan)
    assert MODEL.lowest(arm.motion.cmds[-1], arm.motion.g)[1] >= -1e-4


@pytest.mark.parametrize("sag", [(0, -1.0, -0.1, 0, 0), (0, -1.3, -0.7, 0, 0), (0, -1.6, -1.3, 0, 0)])      # as measured, 2026-11-22
@pytest.mark.parametrize("table_mm", [0.0, -2.0, -2.6])                                                    # so101_touch: +2.0 .. -2.6
def test_the_jaws_close_on_a_flat_sock_when_the_descent_felt_nothing(sag, table_mm):
    """Fabric 2-3 mm thick: the tips have to be under its top, on the table that is really there."""
    arm = skills(SimArm(sag, top=table_mm / 1000, watched=False))
    arm.motion.g = math.radians(55)
    plan, _ = arm.plan_pick(obj("sock", 21, 4, 30), "sock", [], {})
    arm.motion.q = np.array(plan.hover.q)
    arm.descend(plan, -arm.p.sock_press_mm / 1000)
    arm.ease(plan)
    assert 1000 * arm.height() - table_mm < 1.0


@pytest.mark.parametrize("kind", ["cube", "sock"])
@pytest.mark.parametrize("top_mm", [50, 35, 0])
def test_contact_is_felt_from_five_centimetres_down(kind, top_mm):
    arm = skills(SimArm(top=top_mm / 1000))
    arm.motion.g = math.radians(arm.open_deg(kind, [0.03, 0.03]))
    plan, _ = arm.plan_pick(obj(kind, 21, 4, 30), kind, [], {})
    arm.motion.q = np.array(plan.hover.q)
    d = arm.descend(plan, -arm.p.sock_press_mm / 1000)
    if kind == "cube" and top_mm == 0:
        assert not d.contact                                 # it ends above the table: no false alarm on the way
        return
    assert d.contact and top_mm - 1000 * arm.motion.stopped_at < 5.0


def test_no_hover_is_too_low_for_the_contact_watch():
    arm = skills(SimArm())
    for grasp_h in (0.001, 0.011, 0.05):
        for top in (0.0, 0.03):
            low = min(arm.hovers(grasp_h, top))
            assert low - sk.TIP_TO_LOWEST - arm.p.slow_speed * sk.WATCH_ARMS_S >= 0.05


def test_a_leaning_descent_watches_the_joint_that_feels_it():
    arm = skills(SimArm())
    plan, _ = arm.plan_pick(obj("cube", 21, 4), "cube", [], {})
    assert arm.contact_signal(plan) == {"shoulder_lift": 1.0, "elbow_flex": 1.0}
    lean = math.radians(25)
    plan.line = np.array([-math.sin(lean), 0.0, -math.cos(lean)])
    (joint, sign), = arm.contact_signal(plan).items()
    q = np.array(plan.grasp.q)
    q[ARM.index(joint)] += sign * 1e-4
    assert (MODEL.tip(q) - MODEL.tip(plan.grasp.q)) @ plan.line > 0


# --- the node ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ros():
    domain = int(os.environ.get("ROS_DOMAIN_ID") or 0) or 53            # never the real arm's
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain)
    yield ctx
    rclpy.shutdown(context=ctx)


@pytest.fixture
def node(ros, monkeypatch, tmp_path):
    init = rclpy.node.Node.__init__
    monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, name, **kw: init(self, name, context=ros, **kw))
    n = sn.SortNode()
    n.p.runs_dir = str(tmp_path)
    n.intruder.on = False                      # its tests turn it on
    monkeypatch.setattr(n.motion, "ready", lambda *_: True)
    monkeypatch.setattr(n.motion, "stale", lambda: "")
    monkeypatch.setattr(n.arm.grip, "age", lambda: 0.0)
    yield n
    n.destroy_node()


def urdf(mock):
    import xacro
    from ament_index_python.packages import get_package_share_directory
    args = {"ros2_control": "true", "use_mock_hardware": "true", "sim_servo": "true"} if mock else {"ros2_control": "true", "use_mock_hardware": "false"}
    path = os.path.join(get_package_share_directory("so101_description"), "urdf", "so101.urdf.xacro")
    return String(data=xacro.process_file(path, mappings=args).toxml())


def start(n):
    return n.on_start(None, Trigger.Response())


def test_dry_is_the_default(node):
    assert node.p.dry is True and node.p.expect_mock is False


@pytest.mark.parametrize("expect_mock, there_mock, allowed", [(True, False, False), (False, True, False), (True, True, True), (False, False, True)])
def test_moves_only_the_arm_it_was_started_for(node, expect_mock, there_mock, allowed):
    """`sort_table.launch.py control:=false run:=true` next to the real stack, mock:=false forgotten"""
    node.p.expect_mock = expect_mock
    assert not start(node).success                       # nobody has said yet which arm this is
    node.on_description(urdf(there_mock))
    assert start(node).success is allowed
    node.stopped = False
    assert (node.on_goal(None) == GoalResponse.ACCEPT) is allowed


def test_two_arms_on_one_domain(node):
    node.on_description(urdf(True))
    node.on_description(urdf(False))
    assert not start(node).success


def test_refuses_while_the_pick_node_works(node, monkeypatch):
    node.on_description(urdf(False))
    monkeypatch.setattr(node, "count_publishers", lambda _: 1)
    assert not start(node).success                       # it is there, its state is not known
    for state, ok in (({"state": "busy", "held": None}, False), ({"state": "idle", "held": "cube_3"}, False), ({"state": "idle", "held": None}, True)):
        node.other_node = state
        assert start(node).success is ok
        node.stopped = False
        assert (node.on_goal(None) == GoalResponse.ACCEPT) is ok
        node.stopped = True


def test_says_that_it_owns_the_arm(node, monkeypatch):
    said = []
    monkeypatch.setattr(node, "owner_pub", SimpleNamespace(publish=lambda m: said.append(json.loads(m.data)["owner"])))
    node.on_description(urdf(False))
    start(node)
    node.on_stop(None, Trigger.Response())
    assert said == ["table_sort", ""]


def test_stop_stops_the_arm_itself(node, monkeypatch):
    calls = []
    monkeypatch.setattr(node.motion, "stop_all", lambda: calls.append(1))
    node.on_stop(None, Trigger.Response())
    assert calls


def run_goal(node, body, kind=sn.PickObject):
    gh = SimpleNamespace(is_cancel_requested=False, publish_feedback=lambda _: None, abort=lambda: None, canceled=lambda: None,
                                   succeed=lambda: None, goal_id=SimpleNamespace(uuid=np.arange(16, dtype=np.uint8)))
    node.stopped = False
    node.moveit.ready = lambda *_: True
    res, outcome = node.run(gh, kind, body)
    node.finish(gh, res, outcome)
    return res, outcome


def test_a_failed_goal_leaves_nothing_moving(node, monkeypatch):
    calls = []
    monkeypatch.setattr(node.motion, "stop_all", lambda: calls.append(1))

    def body(_):
        raise MotionError("the approach failed while the jaws were opening")
    assert run_goal(node, body)[1] == "error" and calls


OURS = "000102030405060708090a0b0c0d0e0f"           # the id of run_goal's goal


@pytest.mark.parametrize("beats, outcome", [([OURS] * 30, "ok"), ([OURS] * 3, "canceled"), ([], "canceled"), (["ff" * 16] * 30, "canceled")])
def test_a_goal_lives_as_long_as_its_own_client(node, monkeypatch, beats, outcome):
    """Alive | died in the middle | died before it said anything | somebody else's client. Who listens to the feedback
    (a rosbag, a dashboard) does not count."""
    monkeypatch.setattr(node, "count_subscribers", lambda _: 5)
    monkeypatch.setattr(node.motion, "stop_all", lambda: None)
    node.p.client_lost_s = 0.1

    def body(_):
        for k in range(30):
            if k < len(beats):
                node.on_heartbeat(String(data=beats[k]))
            node.watch_others()
            node.motion.check_cancel()
            time.sleep(0.01)
    res, got = run_goal(node, body)
    assert got == outcome and (outcome == "ok" or "client" in res.message)


# --- only what lies still, and is still there -----------------------------------------------------------------------------

def talk(node, detections, image_age=0.0, second=None):
    """One message of the camera node into the table, the image taken `image_age` ago."""
    now = time.monotonic()
    with node.lock:
        node.table.update(now, now - image_age, [sb.Seen(i, i.split("_")[0], np.array([x, y, 1.5]) / 100, 0.0, np.array([0.03] * 3), 0.4,
                                                         now - age, second) for i, x, y, age in detections])


@pytest.fixture
def looking(node, monkeypatch):
    """The node with an arm that is where it should be; script(k) is called at every pause."""
    steps = []
    arm = SimpleNamespace(floor_nominal=0.0, ensure_clear=lambda _: False, hand=SimpleNamespace(lowered=False), transfer=lambda *a, **k: SimpleNamespace(planner="x"),
                          pause=lambda s: (steps.append(1), node.script(len(steps)), time.sleep(0.01)), grip_sample=lambda: (0, 0), hand_xy=lambda: None)
    monkeypatch.setattr(node, "arm", arm)
    monkeypatch.setattr(node.motion, "stop_all", lambda: None)
    node.p.look_settle_s, node.p.look_wait_s = 0.0, 0.8
    node.log = SimpleNamespace(write=lambda *a, **k: None, path="")
    node.steps = steps
    return node


def look(node):
    return run_goal(node, node.look_body, sn.LookTable)


def test_a_rolling_cube_is_not_picked(looking):
    looking.script = lambda k: talk(looking, [("cube_1", 20 + 1.5 * (k % 7), 0, 0.0)])
    res, outcome = look(looking)
    assert outcome == "error" and "look again" in res.message and not res.object_id
    res, outcome = look(looking)                                                      # and is given up at last
    assert outcome == "ok" and res.table_clear and res.skipped == 1
    assert looking.book.items[0].skipped == "does not lie still"

    def pick(r):
        looking.pick_body(r, "cube_1", {})
    assert "look again" in run_goal(looking, pick)[0].message


def test_a_still_cube_is_picked_before_a_rolling_one(looking):
    looking.script = lambda k: talk(looking, [("cube_1", 20 + 1.5 * (k % 7), 0, 0.0), ("cube_2", 25, 9, 0.0)])
    assert look(looking)[0].object_id == "cube_2"


def test_a_clear_table_needs_a_new_image(looking):
    old = time.monotonic() - 1.0
    looking.script = lambda k: talk(looking, [], image_age=time.monotonic() - old)      # messages come, always about the same picture
    res, outcome = look(looking)
    assert outcome == "error" and not res.table_clear
    looking.script = lambda k: talk(looking, [])
    assert look(looking)[0].table_clear


@pytest.mark.parametrize("then, goes_down", [("same", True), ("moved", False), ("gone", False), ("quiet", False)])
def test_goes_down_only_to_what_is_still_there(looking, then, goes_down):
    looking.script = lambda k: talk(looking, [("cube_1", 20, 0, 0.0)])
    assert look(looking)[0].object_id == "cube_1"
    plan = SimpleNamespace(roll=0.0, grasp=SimpleNamespace(tilt_deg=0.0), close_yaw=0.0, open_deg=30.0, hover=SimpleNamespace(q=np.zeros(5)),
                           summary=lambda: "")
    down = []

    def descend(*_):
        down.append(1)
        raise sk.SortFail("test", "went down")
    looking.arm.plan_pick, looking.arm.descend = lambda *a: (plan, "best"), descend
    looking.arm.height, looking.arm.prepare_grip = lambda: 0.07, lambda: ""
    looking.motion.grip, looking.motion.need_fresh = lambda: 0.0, lambda: None
    looking.motion.send_async, looking.motion.wait_result = lambda *a, **k: None, lambda *a: True
    looking.p.hover_check_s = 0.5
    looking.script = {"same": lambda k: talk(looking, [("cube_1", 20, 0, 0.0)]), "moved": lambda k: talk(looking, [("cube_1", 22, 0, 0.0)]),
                      "gone": lambda k: talk(looking, []), "quiet": lambda k: None}[then]
    outcome = run_goal(looking, lambda r: looking.pick_body(r, "cube_1", {}))[1]
    assert bool(down) is goes_down and outcome == ("test" if goes_down else "moved")
    assert looking.book.items[0].used == (["best"] if goes_down else [])


def test_no_descent_ends_with_the_arm_still_pushing(looking, monkeypatch):
    """The jaws close, and open to let go, only after the command went up to where the hand is, contact seen or not."""
    looking.script = lambda k: talk(looking, [("cube_1", 20, 0, 0.0)])
    look(looking)
    did, arm = [], looking.arm
    plan = SimpleNamespace(roll=0.0, grasp=SimpleNamespace(tilt_deg=0.0), close_yaw=0.0, open_deg=30.0, hover=SimpleNamespace(q=np.zeros(5)),
                           summary=lambda: "", grasp_h=0.011, release_deg=30.0)

    def close():
        did.append("close")
        raise sk.SortFail("test", "")
    arm.plan_pick, arm.plan_place = lambda *a: (plan, "best"), lambda *a: (plan, np.array([0.17, -0.14]), True)
    arm.descend, arm.ease, arm.close = lambda *a: did.append("down") or sk.Descent(3, False, 4.0, 0.0), lambda *a: did.append("ease"), close
    arm.release, arm.prepare_grip = lambda *a: did.append("release"), lambda: ""
    looking.motion.grip, looking.motion.need_fresh = lambda: 0.0, lambda: None
    looking.motion.send_async, looking.motion.wait_result = lambda *a, **k: None, lambda *a: True
    looking.p.dry = False
    monkeypatch.setattr(looking, "confirm", lambda _: sb.LEFT)
    assert run_goal(looking, lambda r: looking.pick_body(r, "cube_1", {}))[1] == "test"
    looking.held = {"id": "cube_1", "kind": "cube", "size": np.array([0.03] * 3), "xy": np.array([0.2, 0.0]), "command_deg": 10.0,
                    "measured_deg": 12.0, "open_deg": 30.0, "rec": {}}
    looking.world.pop("cube_1")
    assert run_goal(looking, lambda r: looking.place_body(r, "", {}), sn.PlaceObject)[1] == "ok"
    assert did == ["down", "ease", "close", "down", "ease", "release"]


# --- somebody at the table -------------------------------------------------------------------------------------------------

@pytest.fixture
def watched(looking, monkeypatch):
    """`looking` with the intruder stop on, nobody there at first; .rows: the log; .stops: times the arm was stopped."""
    n = looking
    n.intruder = sb.Intruder(True, 0.3, 0.2)
    n.rows, n.stops = [], []
    n.log = SimpleNamespace(write=lambda kind, **k: n.rows.append((kind, k)), path="", n=0)
    n.arm.height = lambda: 0.05
    monkeypatch.setattr(n.motion, "stop_all", lambda: n.stops.append(time.monotonic()))
    return n


def says(node, there):
    node.on_intruder(Bool(data=there))


def test_the_intruder_stop_is_on_by_default():
    assert sn.PARAMS["intruder_stop"][0] is True and sn.PARAMS["intruder_topic"][0] == "/table_objects/intruder"


@pytest.mark.parametrize("kind", [sn.PickObject, sn.PlaceObject])
@pytest.mark.parametrize("then", ["true", "one true", "silence"])
def test_somebody_at_the_table_stops_a_motion(watched, kind, then):
    """True | true for one message only | no message any more."""
    says(watched, False)
    began = []

    def body(_):
        watched.phase = "carry"
        began.append(time.monotonic())
        for k in range(100):
            if k == 5 and then != "silence":
                says(watched, True)
                assert watched.stops                          # from the message itself, whatever this thread does
            if then == "one true" and k < 5 or then == "one true" and k == 6:
                says(watched, False)
            time.sleep(0.01)
            watched.motion.check_cancel()
    res, outcome = run_goal(watched, body, kind)
    assert outcome == "intruder" and not res.success and watched.stops[0] - began[0] < 0.5
    (row, what), = watched.rows
    assert row == "intruder_stop" and what["phase"] == "carry"


def test_no_goal_starts_with_somebody_at_the_table(watched):
    says(watched, True)
    ran = []
    assert run_goal(watched, lambda _: ran.append(1))[1] == "intruder"
    watched.intruder = sb.Intruder(True, 0.3, 0.2)                # and none before the camera has said anything
    assert run_goal(watched, lambda _: ran.append(1))[1] == "intruder"
    assert not ran and not watched.rows                         # nothing moved: not a stop to count


def test_a_look_waits_until_the_table_is_clear_and_goes_on_after_a_stop(watched):
    """There for 10 steps; comes back once while the arm is on its way to the look pose."""
    went = []

    def script(k):
        talk(watched, [("cube_1", 20, 0, 0.0)])
        says(watched, k <= 10)

    def transfer(*_, **__):
        went.append((time.monotonic(), watched.intruder.raised_t))
        if len(went) == 1:
            says(watched, True)
            watched.motion.check_cancel()
        return SimpleNamespace(planner="x")
    watched.script, watched.arm.transfer = script, transfer
    res, outcome = look(watched)
    assert outcome == "ok" and res.object_id == "cube_1" and len(went) == 2
    assert all(t - raised >= 0.2 for t, raised in went)
    assert [k["phase"] for kind, k in watched.rows if kind == "intruder_stop"] == ["transit"]


def test_a_look_gives_up_after_too_many_stops(watched):
    watched.script = lambda k: says(watched, False)
    watched.intruder_stops = watched.p.max_intruder_stops
    res, outcome = look(watched)
    assert outcome == "error" and "false alarms" in res.message


def test_after_somebody_was_there_only_a_new_look_counts(watched):
    def script(_):
        talk(watched, [("cube_1", 20, 0, 0.0)])
        says(watched, False)
    watched.script = script
    assert look(watched)[0].object_id == "cube_1"
    says(watched, True)                                      # between two goals
    says(watched, False)
    watched.arm.plan_pick = lambda *_: pytest.fail("planned on an old look")
    res, outcome = run_goal(watched, lambda r: watched.pick_body(r, "cube_1", {}))
    assert outcome == "intruder" and "look again" in res.message
    watched.held = {"id": "cube_1", "kind": "cube", "size": np.array([0.03] * 3), "xy": np.array([0.2, 0.0])}
    assert run_goal(watched, lambda r: watched.place_body(r, "", {}), sn.PlaceObject)[1] == "intruder"


def test_an_intruder_stop_is_no_failed_attempt_and_lets_go_of_nothing(watched, monkeypatch):
    def script(_):
        talk(watched, [("cube_1", 20, 0, 0.0)])
        says(watched, False)
    watched.script = script
    look(watched)
    plan = SimpleNamespace(roll=0.0, grasp=SimpleNamespace(tilt_deg=0.0), close_yaw=0.0, open_deg=30.0, hover=SimpleNamespace(q=np.zeros(5)),
                           summary=lambda: "")

    def transfer(*_, **__):
        says(watched, True)
        watched.motion.check_cancel()
    a, m = watched.arm, watched.motion
    a.plan_pick, a.plan_place = lambda *_: (plan, "best"), lambda *_: (plan, np.array([0.17, -0.14]), True)
    to_look_pose, a.transfer = a.transfer, transfer
    m.grip, m.need_fresh, m.send_async = lambda: 0.0, lambda: None, lambda *_, **__: None
    gh = SimpleNamespace(request=SimpleNamespace(object_id="cube_1", zone=""), is_cancel_requested=False, publish_feedback=lambda _: None,
                         succeed=lambda: None, abort=lambda: None, goal_id=SimpleNamespace(uuid=bytes(16)))
    assert watched.pick(gh).outcome == "intruder"
    h, = watched.book.items
    assert (h.attempts, h.used, watched.picks) == (0, [], 0)
    a.transfer = to_look_pose
    assert look(watched)[1] == "ok"
    with monkeypatch.context() as at_hover:                  # the table's word is heard a moment before the stop
        at_hover.setattr(m, "wait_result", lambda *_: True)
        at_hover.setattr(watched, "still_there", lambda *_: watched.intruder.hear(True, time.monotonic()) or (False, ""))
        assert watched.pick(gh).outcome == "intruder" and h.used == []
    assert look(watched)[1] == "ok"
    a.transfer = transfer
    watched.held = held = {"id": "cube_1", "kind": "cube", "size": np.array([0.03] * 3), "xy": np.array([0.2, 0.0]), "rec": {"object": "cube_1"}}
    monkeypatch.setattr(watched.arm, "release", lambda *_: pytest.fail("let go"), raising=False)
    assert watched.place(gh).outcome == "intruder"
    assert watched.held is held and watched.place_failures == 0
    assert [k["phase"] for kind, k in watched.rows if kind == "intruder_stop"] == ["approach", "check", "carry"]


def test_switched_off_it_says_so_loudly(watched, monkeypatch):
    said = []
    monkeypatch.setattr(watched, "get_logger", lambda: SimpleNamespace(error=said.append, info=print, warn=print))
    watched.warn_unguarded()
    assert not said
    watched.intruder.on = False
    watched.warn_unguarded()
    assert "OFF" in said[0]
    says(watched, True)
    assert run_goal(watched, lambda _: None)[1] == "ok"


# --- Motion ------------------------------------------------------------------------------------------------------------------

def bare_motion(**kw):
    n = SimpleNamespace(create_subscription=lambda *a, **k: None, get_logger=lambda: SimpleNamespace(warn=print))
    with pytest.MonkeyPatch.context() as m:
        m.setattr("so101_manipulation.motion.ActionClient", lambda *a, **k: None)
        return Motion(n, None, **kw)


class Handle:
    accepted = True

    def __init__(self):
        self.canceled, self.result = 0, Future()

    def cancel_goal_async(self):
        self.canceled += 1
        f = Future()
        f.set_result(None)
        return f

    def get_result_async(self):
        return self.result


def feed(m):
    m.on_js(SimpleNamespace(name=ARM + ["gripper"], position=[0.0] * 6))
    for c, names in m.joints.items():
        pt = SimpleNamespace(positions=[0.0] * len(names))
        m.on_state(c, SimpleNamespace(joint_names=names, reference=pt, feedback=pt))


def test_a_goal_accepted_late_is_canceled():
    m, answer = bare_motion(), Future()
    m.accept_s = 0.05
    m.clients["arm"] = SimpleNamespace(wait_for_server=lambda **_: True, send_goal_async=lambda _: answer)
    with pytest.raises(MotionError):
        m.run("arm", [[0.1] * 5], times=[1.0])
    gh = Handle()
    answer.set_result(gh)
    answer._invoke_callbacks() if hasattr(answer, "_invoke_callbacks") else None
    assert gh.canceled


def test_old_states_keep_a_motion_from_starting():
    m, sent = bare_motion(stale_s=0.05), []
    m.clients["arm"] = SimpleNamespace(wait_for_server=lambda **_: True, send_goal_async=lambda g: sent.append(g))
    feed(m)
    time.sleep(0.1)
    with pytest.raises(MotionError, match="not moving"):
        m.run("arm", [[0.1] * 5], times=[1.0])
    assert not sent


@pytest.mark.parametrize("silent", ["/joint_states", "/arm_controller/controller_state"])
def test_states_that_stop_coming_stop_the_motion(silent):
    m, gh, fut = bare_motion(stale_s=0.2), Handle(), Future()
    fut.set_result(gh)
    m.clients["arm"] = SimpleNamespace(wait_for_server=lambda **_: True, send_goal_async=lambda _: fut)
    feed(m)
    t0 = time.monotonic()

    def cancel_check():                                      # called all the time: everything but one topic goes on
        with m.lock:
            js_t, arm = m.js_t, m.samples["arm"][-1]
        feed(m)
        if silent == "/joint_states":
            m.js_t = js_t
        else:
            m.samples["arm"].append(arm)
        return False
    m.cancel_check = cancel_check
    with pytest.raises(MotionError, match=silent):
        m.run("arm", [[0.1] * 5], times=[3.0])
    assert gh.canceled and time.monotonic() - t0 < 1.0


def test_first_real_runs_go_straight_down():
    import yaml
    with open(os.path.join(os.path.dirname(__file__), "..", "config", "sort_table.yaml")) as f:
        assert yaml.safe_load(f)["table_sort"]["ros__parameters"]["allow_tilt"] is False
