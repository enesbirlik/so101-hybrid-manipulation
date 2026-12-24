"""Sock and cube detector on synthetic frames, the tracker, the arm mask, the camera drift check, and (only
where they exist: they are private) the real frames."""

import os

import cv2
import numpy as np
import pytest

from table_sim import H, W, Scene, calibration, capsule, geometry
import table_objects as to  # noqa: I100  (path set by table_sim)
from arm_mask import ArmModel
from camera_drift import camera_drift, corrected_rotation
from intruder import IntruderWatch

REAL = os.path.expanduser("~/so101_data/touch_sort/top_20261224_{}.jpg")


def detector(**kw):
    return to.TableObjectDetector(calibration(), geometry(), **kw)


def angle_to(a, b):
    return abs(np.degrees(to.fold_pi(a - b)))


def test_grid_and_camera_round_trip():
    g = to.Grid(0, 0.4, -0.3, 0.3)
    xy = np.array([[0.123, -0.21], [0.3, 0.1]])
    assert np.allclose(g.to_xy(g.to_cell(xy)), xy)
    cam = to.Camera.from_calibration(calibration(), W)
    px, _ = cam.project([[0.2, 0.05, 0.012]])
    q = cam.plane_homography(0.012) @ [0.2, 0.05, 1.0]
    assert np.allclose(q[:2] / q[2], px[0])


def test_empty_table_with_shadows_has_no_sock():
    s = Scene(1)
    g = s.grid
    s.shadow(capsule(g, (0.05, 0.0), (0.45, -0.05), 0.04), 0.72, 2.0)
    s.shadow(capsule(g, (0.10, -0.25), (0.25, -0.2), 0.03), 0.8, 8.0)
    r = detector().detect(s.render())
    assert r.socks == [] and r.cubes == []


@pytest.mark.parametrize("grey", [20.0, 95.0, 135.0])
def test_sock_in_and_out_of_the_shadow(grey):
    """Black, mid and light grey; the light one is about as bright as the shadowed table."""
    s = Scene(2)
    g = s.grid
    s.shadow(capsule(g, (0.05, 0.12), (0.45, 0.12), 0.05), 0.75, 2.0)
    s.sock(capsule(g, (0.20, 0.08), (0.27, 0.10), 0.032), grey)
    s.cube(52, 0.20, -0.10, 0.3)
    r = detector().detect(s.render())
    assert len(r.socks) == 1 and [e.cube for e in r.cubes] == [52]
    assert np.linalg.norm(r.socks[0].centroid - [0.235, 0.09]) < 0.012
    assert np.linalg.norm(r.cubes[0].centre - [0.20, -0.10, 0.015]) < 0.004


def test_grasp_closes_across_the_narrow_axis_inside_the_reach():
    for direction in (0.0, 0.6, -1.1):
        s = Scene(3)
        c, u = np.array([0.235, 0.02]), np.array([np.cos(direction), np.sin(direction)])
        s.sock(capsule(s.grid, c - 0.07 * u, c + 0.07 * u, 0.026), 25.0)
        r = detector().detect(s.render())
        assert len(r.socks) == 1
        best, second = r.socks[0].grasps
        assert angle_to(best.yaw, direction + np.pi / 2) <= 20
        assert 0.045 < best.width < 0.066 and not best.pinch
        assert np.linalg.norm(best.xy - c) < 0.05
        assert best.score >= second.score
        for q in (best, second):
            assert 0.18 <= np.hypot(*q.xy) <= 0.29


def test_long_sock_beyond_the_reach_is_still_grasped_inside():
    s = Scene(4)
    s.sock(capsule(s.grid, (0.14, 0.04), (0.38, 0.06), 0.032), 22.0, stripes=(0.13, 0.19, 0.022, 160.0))
    r = detector().detect(s.render())
    assert len(r.socks) == 1, "white stripes must not split a sock"
    assert not r.socks[0].maybe_two
    assert all(0.18 <= np.hypot(*q.xy) <= 0.29 for q in r.socks[0].grasps)


def test_cube_next_to_the_sock_blocks_the_finger():
    s = Scene(5)
    s.sock(capsule(s.grid, (0.20, 0.0), (0.28, 0.0), 0.025), 25.0)
    s.cube(53, 0.235, 0.046)
    det = detector()
    r = det.detect(s.render())
    assert len(r.socks) == 1 and len(r.cubes) == 1
    for q in r.socks[0].grasps:
        u = np.array([np.cos(q.yaw), np.sin(q.yaw)])
        for side in (-1, 1):
            tip = q.xy + side * (q.width / 2 + 0.008) * u
            assert np.max(np.abs(tip - [0.235, 0.046])) > 0.015, "a finger would land on the cube"


def test_two_touching_socks():
    s = Scene(6)
    g = s.grid
    m = np.maximum(capsule(g, (0.17, -0.10), (0.24, -0.10), 0.055), capsule(g, (0.20, 0.05), (0.27, 0.05), 0.055))
    m = np.maximum(m, capsule(g, (0.215, -0.10), (0.215, 0.05), 0.012))
    s.sock(m, 25.0)
    assert len(detector().detect(s.render()).socks) == 2          # a clear neck
    s = Scene(6)
    s.sock(capsule(g, (0.21, -0.10), (0.21, 0.10), 0.065), 25.0)   # one big blob: cannot tell
    r = detector().detect(s.render())
    assert len(r.socks) == 1 and r.socks[0].maybe_two and r.socks[0].score < 0.6


def test_arm_is_never_a_sock_and_hides_only_a_part():
    s = Scene(7)
    s.orange_arm([(480, 250), (620, 260), (800, 420)])
    assert detector().detect(s.render()).socks == []
    s.sock(capsule(s.grid, (0.18, 0.09), (0.32, 0.09), 0.03), 25.0)
    px, _ = s.cam.project([[0.25, 0.09, 0.012]])
    s.orange_arm([(480, 250), (620, 260), tuple(px[0])], width=34)
    r = detector().detect(s.render())
    assert len(r.socks) == 1 and r.socks[0].occluded


def test_reference_removes_what_is_always_there():
    s = Scene(8)
    s.sock(capsule(s.grid, (0.22, -0.12), (0.26, -0.12), 0.035), 25.0)     # a dark patch of the table
    empty = s.render()
    assert len(detector().detect(empty).socks) == 1
    s.sock(capsule(s.grid, (0.22, 0.08), (0.27, 0.08), 0.03), 60.0)
    r = detector(reference=empty).detect(s.render())
    assert len(r.socks) == 1 and r.socks[0].centroid[1] > 0.05


# -- people --------------------------------------------------------------------------------------
# start outside the picture, fingertips: over the far edge, over the edge behind the robot, over the right and
# over the lower border of the image
WAYS = {"far": ((0.20, 0.62), (0.20, 0.10)), "behind": ((-0.33, 0.30), (0.20, 0.16)),
        "right": ((0.72, 0.05), (0.25, 0.03)), "below": ((0.25, -0.63), (0.22, -0.08))}
KINDS = {"bare": {"sleeve": None}, "sleeve and hand": {}, "sleeve": {"bare": 0}}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("way", WAYS)
def test_arm_of_a_person_is_an_intruder_not_a_sock(way, kind):
    s = Scene(20).room().person(*WAYS[way], **KINDS[kind])
    s.sock(capsule(s.grid, (0.20, -0.30 if way == "below" else -0.12), (0.28, -0.12), 0.028), 25.0)
    img = s.render()
    for t in detector().detect(img).socks:
        assert t.centroid[1] < -0.09 and t.area_cm2 < 230, "the sleeve is taken for a sock"
    assert IntruderWatch(calibration()).update(img, 0.0), "nobody was seen"


@pytest.mark.parametrize("way", WAYS)
def test_moving_sleeve_starts_no_sock_and_is_held_for_a_while(way):
    start, end = (np.array(q) for q in WAYS[way])
    det, watch, tracker = detector(), IntruderWatch(calibration()), to.SockTracker()
    empty = Scene(21).room().render()
    assert not watch.update(empty, 0.0)
    seen = []
    for i, f in enumerate((0.55, 0.7, 0.85, 1.0, 1.0)):
        img = Scene(21).room().person(start, start + f * (end - start), bare=0).render()
        t = 0.4 * (i + 1)
        seen.append(watch.update(img, t))
        tracker.update(det.detect(img).socks, t, intruder=seen[-1])
        assert tracker.confirmed() == []
    assert all(seen[-3:])
    assert watch.update(empty, 2.4) and watch.reason == "moving"        # it is gone: that is movement too
    assert watch.update(empty, 3.8)
    assert not watch.update(empty, 4.0)


def test_thing_moved_by_nobody_known_is_an_intruder_but_not_by_the_robot_or_its_shadow():
    def scene(y, arm=False, shadow_y=None):
        s = Scene(22)
        s.sock(capsule(s.grid, (0.20, y), (0.28, y), 0.028), 25.0)
        if shadow_y is not None:
            s.shadow(capsule(s.grid, (0.05, shadow_y), (0.40, shadow_y), 0.04), 0.72, 2.0)
        if arm:
            px, _ = s.cam.project([[0.24, y, 0.03]])
            s.orange_arm([(480, 250), (560, 250), tuple(px[0])], width=60)
        return s.render()

    def moving(a, b):
        w = IntruderWatch(calibration())
        w.update(a, 0.0)
        assert w.reason == ""
        w.update(b, 0.4)
        return w.reason

    assert moving(scene(0.0), scene(0.05)) == "moving"
    assert moving(scene(0.0, arm=True), scene(0.05, arm=True)) == ""
    assert moving(scene(0.0, shadow_y=-0.15), scene(0.0, shadow_y=-0.22)) == ""


def test_sleeve_across_the_table_up_to_the_robots_foot():
    """Cut twice, by the image border and by the masked foot: each cut counts."""
    img = Scene(24).room().person((0.28, -0.55), (0.15, 0.05), sleeve=8.0, bare=0, z=0.075).render()
    assert detector().detect(img).socks == []
    assert IntruderWatch(calibration()).update(img, 0.0)


def test_phone_is_not_a_sock():
    s = Scene(23)
    m = np.zeros(s.grid.shape, np.uint8)
    corners = s.grid.to_cell(np.array([[0.18, -0.04], [0.33, -0.04], [0.33, 0.035], [0.18, 0.035]]))
    cv2.fillConvexPoly(m, np.round(corners).astype(np.int32), 255)
    r = detector().detect(s.sock(m, 20.0).render())
    assert r.socks == [] and [b.person for b in r.refused] == ["rectangle"]


def test_tracker_starts_nothing_while_somebody_is_there():
    tr = to.SockTracker()
    tr.update([make_sock(0.2, 0.1)], 0.0)
    tr.update([make_sock(0.2, 0.1)], 0.2)
    for i in range(5):                                     # the known sock stays, the sleeve does not come in
        tr.update([make_sock(0.2, 0.1), make_sock(0.25, -0.1)], 0.4 + 0.2 * i, intruder=True)
    assert len(tr.confirmed()) == 1
    tr.update([make_sock(0.24, 0.08)], 1.4, intruder=True)  # nor does a sock wander off with somebody's hand
    assert np.allclose(tr.confirmed()[0].grasps[0].xy, [0.2, 0.1])
    fresh = to.SockTracker()
    fresh.update([make_sock(0.2, 0.1)], 0.0)
    fresh.update([make_sock(0.2, 0.1)], 0.2, intruder=True)
    assert fresh.tracks == {}


# -- tracker ------------------------------------------------------------------------------------
def make_sock(x, y, yaw=0.0, score=0.9):
    a = np.linspace(0, 2 * np.pi, 20)
    return to.Sock(np.array([x, y]), 80.0, [to.Grasp(np.array([x, y]), yaw, 0.05, 0.8)], (0.05, 0.1), score,
                   contour=np.column_stack([x + 0.04 * np.cos(a), y + 0.04 * np.sin(a)]))


def test_tracker_keeps_ids_and_forgets():
    tr = to.SockTracker()
    assert tr.update([make_sock(0.2, 0.1), make_sock(0.25, -0.1)], 0.0) == []       # one view is not enough
    ids = {t.k: t.sock.centroid[1] for t in tr.update([make_sock(0.25, -0.1), make_sock(0.2, 0.1)], 0.2)}
    assert len(ids) == 2
    after = {t.k: t.sock.centroid[1] for t in tr.update([make_sock(0.252, -0.102), make_sock(0.2, 0.1)], 0.4)}
    assert all(abs(ids[k] - after[k]) < 0.01 for k in ids)
    # the arm hides one, the other was taken away in plain view
    gone = [t for t in tr.confirmed() if t.sock.centroid[1] > 0][0]
    for t in np.arange(0.6, 8.6, 0.2):
        tr.update([], t, hidden=lambda xy: xy[1] < 0)
    left = tr.confirmed()
    assert len(left) == 1 and left[0].k != gone.k
    assert 0.3 < tr.score(left[0], 8.4) / left[0].sock.score < 0.7
    tr.update([], 60.0, hidden=lambda xy: True)
    assert tr.confirmed() == []


def test_tracker_grasp_does_not_flip_on_one_frame():
    tr = to.SockTracker()
    for i in range(3):
        tr.update([make_sock(0.2, 0.1)], 0.2 * i)
    tr.update([make_sock(0.2, 0.1, yaw=1.2)], 0.6)
    assert abs(tr.confirmed()[0].grasps[0].yaw) < 0.1
    for i in range(6):
        tr.update([make_sock(0.2, 0.1, yaw=1.2)], 0.8 + 0.2 * i)
    assert abs(tr.confirmed()[0].grasps[0].yaw - 1.2) < 0.1


def test_tracker_keeps_the_full_view_when_the_arm_covers_a_part():
    tr = to.SockTracker()
    for i in range(3):
        tr.update([make_sock(0.2, 0.1)], 0.2 * i)
    part = make_sock(0.22, 0.11, yaw=1.2)
    part.occluded = True
    for i in range(10):
        tr.update([part], 0.6 + 0.2 * i)
    (t,) = tr.confirmed()
    assert np.allclose(t.grasps[0].xy, [0.2, 0.1])
    assert t.last_seen == pytest.approx(0.4), "an old grasp must not carry the time of a view that did not show it"
    assert tr.score(t, 2.4) < 0.9 * t.sock.score
    tr.update([make_sock(0.2, 0.1)], 2.6)                           # in full view again
    assert t.last_seen == 2.6


def test_sock_that_grew_together_with_something_is_remembered_not_seen():
    """A hand or a sleeve on a sock makes one bigger blob whose middle still lies in the old outline."""
    tr = to.SockTracker()
    for i in range(3):
        tr.update([make_sock(0.2, 0.1)], 0.2 * i)
    heap = make_sock(0.21, 0.11, yaw=1.2)
    heap.area_cm2 *= 1.8
    for i in range(10):
        tr.update([heap], 0.6 + 0.2 * i)                            # up to 2.4
        (t,) = tr.confirmed()
        assert t.last_seen == pytest.approx(0.4) and np.allclose(t.grasps[0].xy, [0.2, 0.1])
    for i in range(30):                                             # not while somebody is there
        tr.update([heap], 2.6 + 0.2 * i, intruder=True)
    assert tr.confirmed()[0].last_seen == pytest.approx(0.4)
    for i in range(20):                                             # it stays like that: a heap, seen afresh
        tr.update([heap], 8.6 + 0.2 * i)
    (t,) = tr.confirmed()
    assert t.last_seen == pytest.approx(12.4) and np.allclose(t.grasps[0].xy, [0.21, 0.11])


def test_grasp_that_is_off_the_fabric_is_replaced_at_once():
    tr = to.SockTracker()
    for i in range(3):
        tr.update([make_sock(0.2, 0.1)], 0.2 * i)
    now = make_sock(0.225, 0.1, yaw=1.2)
    now.contour = now.contour + [0.03, 0.0]                         # the fabric no longer reaches the old grasp
    tr.update([now], 0.6)
    assert np.allclose(tr.confirmed()[0].grasps[0].xy, [0.225, 0.1])


def test_cube_memory():
    s = Scene(9).cube(52, 0.2, 0.05)
    det = detector()
    mem = to.CubeMemory()
    for i in range(8):
        mem.update(det.detect(s.render()).cubes, 0.2 * i)
    (k, tr, score), = mem.items(1.4)
    assert k == 52 and score >= 0.5 and np.linalg.norm(tr.centre[:2] - [0.2, 0.05]) < 0.004
    mem.update([], 3.0, hidden=lambda xy: True)
    assert mem.items(3.0)[0][2] < score
    mem.update([], 3.2)
    mem.update([], 4.4)
    assert mem.items(4.4) == []


# -- arm mask, drift ------------------------------------------------------------------------------
def _box_stl(path, size):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size / 2
    tri = v[[[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]]].reshape(-1, 9)
    rec = np.zeros(len(tri), np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    rec["v"] = tri
    path.write_bytes(b"\0" * 80 + np.uint32(len(tri)).tobytes() + rec.tobytes())


def test_arm_mask_follows_the_joint(tmp_path):
    _box_stl(tmp_path / "box.stl", 0.04)
    urdf = f"""<robot name="r"><link name="base_link"/>
      <link name="gripper_link"><visual><origin xyz="0.2 0 0"/><geometry>
        <mesh filename="file://{tmp_path}/box.stl"/></geometry></visual></link>
      <joint name="pan" type="revolute"><parent link="base_link"/><child link="gripper_link"/>
        <origin xyz="0 0 0.02"/><axis xyz="0 0 1"/></joint></robot>"""
    m, cam = ArmModel(urdf), to.Camera.from_calibration(calibration(), W)
    for q in (0.0, 0.7):
        mask = m.mask({"pan": q}, cam, (H, W))
        px, _ = cam.project([[0.2 * np.cos(q), 0.2 * np.sin(q), 0.02]])
        ys, xs = np.nonzero(mask)
        assert np.hypot(xs.mean() - px[0, 0], ys.mean() - px[0, 1]) < 5
    assert not m.mask({"pan": 0.0}, cam, (H, W), links=("other",)).any()


def test_camera_drift():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (H, W), np.uint8), (0, 0), 3)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    cam = to.Camera.from_calibration(calibration(), W)
    turn = np.radians([0.3, -0.1, 0.05])                       # ray then = turn @ ray now
    M = cam.K @ cv2.Rodrigues(turn)[0] @ np.linalg.inv(cam.K)  # pixel now -> pixel then
    now = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    d = camera_drift(img, now, cam.K)
    assert d.reliable and np.allclose(np.degrees(d.rotvec), np.degrees(turn), atol=0.01)
    new = to.Camera(cam.K, corrected_rotation(cam.R, d), cam.t)
    P = [[0.2, 0.1, 0.0]]
    p_then, p_now = cam.project(P)[0][0], new.project(P)[0][0]
    q = M @ [*p_now, 1.0]
    assert np.allclose(q[:2] / q[2], p_then, atol=0.3)


# -- the real frames (private: not in the repository) -----------------------------------------------
def real(name):
    path = REAL.format(name)
    if not os.path.exists(path):
        pytest.skip("private camera frames are not on this machine")
    return cv2.imread(path)


@pytest.mark.parametrize("with_reference", [True, False])
@pytest.mark.parametrize("name,socks,cubes", [
    ("empty", [], []),
    ("layout2", [(0.23, -0.08), (0.255, 0.13)], [(0.18, 0.02), (0.30, 0.03)]),
    ("layout3", [(0.225, -0.075), (0.22, 0.13)], [(0.18, 0.02), (0.27, 0.02)])])
def test_real_layouts(name, socks, cubes, with_reference):
    r = detector(reference=real("empty") if with_reference else None).detect(real(name))
    assert len(r.socks) == len(socks) and len(r.cubes) == len(cubes)
    for want in socks:                                          # positions by eye, +-2 cm, and centroids of a shape
        assert min(np.linalg.norm(s.centroid - want) for s in r.socks) < 0.04
    for want in cubes:
        assert min(np.linalg.norm(c.centre[:2] - want) for c in r.cubes) < 0.025
    for s in r.socks:
        assert all(0.18 <= np.hypot(*q.xy) <= 0.29 for q in s.grasps)


def test_real_frame_with_the_arm_up():
    """From the ROS topic: brighter exposure than the reference, both socks in full view."""
    r = detector(reference=real("empty")).detect(real("layout3_arm_up"))
    assert len(r.socks) == 2 and sorted(e.cube for e in r.cubes) == [52, 53]
    assert not any(s.occluded for s in r.socks)
    where = {e.cube: e.centre[:2] for e in r.cubes}
    assert np.linalg.norm(where[52] - [0.185, 0.006]) < 0.003 and np.linalg.norm(where[53] - [0.270, 0.011]) < 0.003


@pytest.mark.parametrize("name", ["before", "layout1"])
def test_real_heaps_of_two_socks_are_reported_as_uncertain(name):
    r = detector(reference=real("empty")).detect(real(name))
    assert 1 <= len(r.socks) <= 2 and all(s.score < 0.7 for s in r.socks)


def test_real_person_is_an_intruder_not_a_sock():
    """Black sleeve over the robot, the bare hand holding a grey sock, two black socks on the table."""
    img, empty = real("person"), real("empty")
    assert detector(reference=empty).detect(img).socks == []        # the hand and the socks it covers: one heap
    assert IntruderWatch(calibration(), reference=empty).update(img, 0.0)


@pytest.mark.parametrize("name", ["empty", "before", "layout1", "layout2", "layout3", "layout3_arm_up", "layout3b"])
def test_real_table_without_a_person_has_no_intruder(name):
    w = IntruderWatch(calibration(), reference=real("empty"))
    img = real(name)
    assert not any(w.update(img, 0.4 * i) for i in range(3)), w.why


def test_the_message_carries_the_time_of_the_last_image():
    """A stuck detector or camera goes on publishing: only an image that was really looked at makes a new stamp."""
    pytest.importorskip("rclpy")
    from rclpy.clock import Clock
    from sensor_msgs.msg import CompressedImage
    import threading
    from types import SimpleNamespace
    import table_objects_node as ton
    n, sent = ton.TableObjectsNode.__new__(ton.TableObjectsNode), []
    n.lock, n.frames, n.new_reference, n.looked_at, n.looked_t = threading.Lock(), [], None, ton.Time(), None
    n.det, n.frame, n.max_hz, n.last_run = detector(), "base_link", 1000.0, 0.0
    n.socks, n.cubes = to.SockTracker(), to.CubeMemory()
    n.get_clock, n.pub = Clock, SimpleNamespace(publish=sent.append)
    n.pub_image = SimpleNamespace(get_subscription_count=lambda: 0)
    n.get_logger = lambda: SimpleNamespace(warn=lambda *a, **k: None)
    n.arm_masks, n.arm_margin_px = lambda *a: (None, None), 8
    n.intruder_now, n.publish_intruder = lambda: False, lambda: None
    n.publish()
    assert sent[-1].header.stamp.sec == 0
    ok, bad = (CompressedImage(data=cv2.imencode(".jpg", im)[1].tobytes()) for im in (np.full((H, W, 3), 200, np.uint8), np.zeros((8, 8, 3), np.uint8)))
    ok.header.stamp.sec, bad.header.stamp.sec = 100, 200
    n.on_image(ok)
    n.publish()
    assert sent[-1].header.stamp.sec == 100
    n.det.detect = None                                 # from here on every detection fails
    n.on_image(bad)
    n.publish()
    assert sent[-1].header.stamp.sec == 100
