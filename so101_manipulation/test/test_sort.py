"""The sorting task without ROS: what counts as seen, what comes next, where things may land, whose word counts."""

import json
import math

import numpy as np
import pytest

from so101_manipulation import sort_book as sb
from so101_manipulation import sort_log


def seen(id_, x, y, t=0.0, kind=None, score=0.9):
    return sb.Seen(id_, kind or id_.split("_")[0], np.array([x, y, 1.5]) / 100, 0.0, np.array([0.03, 0.03, 0.03]), score, t)


def book(**kw):
    return sb.SortBook([sb.Zone("cube", np.array([0.17, -0.14]), 0.07, 0.065),
                        sb.Zone("sock", np.array([0.10, 0.25]), 0.06, 0.06, pile=True)], **kw)


# --- the camera's word ---------------------------------------------------------------------------

def camera(tb, t0, t1, objects, delay=1.0, dt=0.25, listed=()):
    """Images from t0 to t1, each arriving `delay` later; `listed`: repeated from earlier (hidden things)."""
    for t in np.arange(t0, t1, dt):
        tb.update(t + delay, t, [seen(i, x, y, t, score=0.4) for i, x, y in objects] + list(listed))
    return tb


def test_seen_means_in_new_images():
    tb = camera(sb.ObjectTable(), 0.0, 2.0, [("cube_1", 20, 0)])
    assert set(tb.look(1.0)[0]) == {"cube_1"}                       # 0.4 is the usual score of a real tag cube
    s, u, h = tb.look(2.0)                                          # it came in after that, but was seen before
    assert (s, u) == ({}, {}) and set(h) == {"cube_1"} and tb.clock < 2.0
    s, u, _ = tb.look(1.4)
    assert s == {} and set(u) == {"cube_1"}                         # two images are not enough


@pytest.mark.parametrize("xs, still", [((20, 22), False), ((20, 20.8, 21.6), False), ((20, 21, 21, 22), False), ((20, 20.9, 20.1), True)])
def test_settled_means_no_two_sightings_apart(xs, still):
    """20 and 22 cm are both 1 cm from their median, 21."""
    tb = sb.ObjectTable(min_images=2)
    for k, x in enumerate(xs):
        tb.update(0.25 * k, 0.25 * k, [seen("cube_1", x, 0, 0.25 * k)])
    assert bool(tb.look(-1.0)[0]) is still


def test_a_repeated_message_is_one_sighting():
    tb = sb.ObjectTable()
    for k in range(5):
        tb.update(1.0 + 0.2 * k, 0.9, [seen("sock_1", 20, 0, 0.9)])
    assert set(tb.look(0.5)[1]) == {"sock_1"}


def test_rolling_cube_is_not_settled():
    tb = sb.ObjectTable()
    for k in range(6):
        tb.update(0.2 * k, 0.2 * k, [seen("cube_1", 20 + 2 * k, 0, 0.2 * k)])
    assert tb.look(-1.0)[0] == {} and tb.look(-1.0)[1]["cube_1"].xy[0] == pytest.approx(0.30)


SPOT = [0.20, 0.0]


def test_left_place_waits_for_an_image_without_the_hand():
    tb = camera(sb.ObjectTable(), 0.0, 2.0, [("sock_1", 20, 0)])
    assert tb.left_place("sock_1", SPOT, None, 2.8) == sb.UNKNOWN           # the hand never left
    assert tb.left_place("sock_1", SPOT, 2.0, 2.8) == sb.UNKNOWN            # all these images are older
    assert tb.left_place("sock_1", SPOT, 1.0, 2.8) == sb.STILL_THERE


def test_listed_is_not_there():
    hidden = seen("sock_1", 20, 0, 1.0)
    tb = camera(sb.ObjectTable(), 0.0, 1.1, [("sock_1", 20, 0)])
    camera(tb, 1.5, 4.0, [("cube_2", 25, 9)], listed=[hidden])
    assert tb.left_place("sock_1", SPOT, 2.0, 4.8) == sb.UNKNOWN            # neither there nor gone
    camera(tb, 4.0, 5.0, [("cube_2", 25, 9)])
    assert tb.left_place("sock_1", SPOT, 2.0, 5.8) == sb.LEFT
    assert tb.left_place("sock_1", SPOT, 2.0, 9.0) == sb.UNKNOWN            # the camera has gone quiet


def test_an_empty_message_needs_a_new_image():
    tb = camera(sb.ObjectTable(), 0.0, 1.0, [("sock_1", 20, 0)])
    for t in np.arange(1.8, 6.0, 0.2):                                      # the detector is stuck: the same picture again and again
        tb.update(t, 0.75, [])
    assert tb.clock < 1.0 and tb.left_place("sock_1", SPOT, 1.4, 6.0) == sb.UNKNOWN
    tb.update(6.0, 5.0, [])
    assert tb.clock == 5.0 and tb.left_place("sock_1", SPOT, 1.4, 6.0) == sb.LEFT


def at_hover(tb, now, since=2.0, moved=0.012, age=15.0, name="cube_1"):
    return tb.still_at(name, SPOT, since, now, age, moved)[0]


def test_still_there_by_a_new_image():
    tb = camera(sb.ObjectTable(), 0.0, 3.0, [("cube_1", 20.3, 0)])
    assert at_hover(tb, 3.8) is True
    assert at_hover(camera(sb.ObjectTable(), 0.0, 3.0, [("cube_1", 22, 0)]), 3.8) is False


def test_still_there_behind_the_hand():
    last = seen("cube_1", 20, 0, 1.0)
    tb = camera(sb.ObjectTable(), 0.0, 1.1, [("cube_1", 20, 0)])
    camera(tb, 1.25, 2.1, [], listed=[last])
    assert at_hover(tb, 2.9) is None                       # in no new image: hidden, or taken away a moment ago?
    camera(tb, 2.1, 3.0, [], listed=[last])
    assert at_hover(tb, 3.8) is True                       # the detector would have dropped it by now
    assert at_hover(tb, 3.8, age=2.0) is False             # too long ago
    assert at_hover(tb, 9.0) is None                       # camera quiet
    camera(tb, 3.0, 3.3, [])
    assert at_hover(tb, 4.1) is False                      # gone


def test_not_behind_the_hand_when_somebody_was_there():
    last = seen("cube_1", 20, 0, 1.0)
    tb = camera(sb.ObjectTable(), 0.0, 1.1, [("cube_1", 20, 0)])
    camera(tb, 1.25, 3.0, [], listed=[last])
    for raised, there in ((0.5, True), (1.4, False)):          # before | after the last sighting at 1.0
        assert tb.still_at("cube_1", SPOT, 2.0, 3.8, 15.0, 0.012, raised)[0] is there


def test_intruder_needs_word_from_the_camera():
    i = sb.Intruder()
    assert i.why(0.0) and not i.clear(0.0)                  # nothing heard yet
    for t in np.arange(0.0, 3.1, 0.2):
        i.hear(False, t)
        assert not i.why(t) and i.clear(t) is (t >= 2.0)
    assert i.why(4.2) and not i.clear(4.2)                  # silence
    i.hear(False, 5.0)
    assert not i.why(5.0) and not i.clear(6.0) and i.since(4.9)
    i.hear(True, 6.0)
    assert i.why(6.0)


def test_the_two_grasps_of_a_sock_may_change_places():
    tb = sb.ObjectTable()
    d = sock("sock_1", 24, 0)
    d.t, d.second = 3.0, (np.array(SPOT), 0.5)
    tb.update(4.0, 3.0, [d])
    assert at_hover(tb, 4.0, moved=0.03, name="sock_1") is True


# --- what next -------------------------------------------------------------------------------------

def test_retry_stays_with_the_object_then_gives_up():
    b = book(max_attempts=2)
    snap = {o.id: o for o in (seen("cube_1", 20, 0), seen("cube_2", 28, 5), seen("sock_1", 21, 4))}
    first = b.next(snap)
    assert first.id == "cube_2"                       # most room
    for _ in range(2):
        assert b.next(snap).id == "cube_2"
        b.history(first).attempts += 1
        b.last = "cube_2"
    assert b.next(snap).id != "cube_2"
    _, _, skipped = b.split(snap)
    assert [o.id for o in skipped] == ["cube_2"]


def test_history_survives_a_new_track_id():
    b = book(max_attempts=2)
    b.history(seen("sock_1", 20, 0)).attempts = 2
    assert b.next({"sock_7": seen("sock_7", 21, 1)}) is None
    assert b.next({"sock_8": seen("sock_8", 27, 5)}) is not None


def sock(id_, x, y):
    o = seen(id_, x, y)
    o.size = np.array([0.106, 0.178, 0.025])
    return o


def test_a_placed_sock_is_known_although_id_and_grasp_point_change():
    b = book()
    b.note_place("sock_1", "sock", [0.13, 0.30], [0.106, 0.178, 0.025])
    assert b.is_sorted(sock("sock_4", 18, 36))
    assert not b.is_sorted(sock("sock_5", 17.2, 9.8))


def test_what_lies_in_the_wrong_zone_goes_first():
    b = book()
    snap = {o.id: o for o in (seen("cube_53", 27, 1.1), sock("sock_1", 19.1, -8), sock("sock_2", 17.2, 9.8), seen("cube_52", 18.5, 0.6))}
    assert b.next(snap).id == "sock_1"


def test_run_ends_even_when_it_keeps_dropping():
    b = book(max_drops=2)
    o = seen("sock_1", 20, 0)
    b.history(o).drops = 3
    assert b.next({"sock_1": o}) is None


def test_felt_class_decides_what_is_sorted():
    b = book()
    in_sock_zone = seen("cube_9", 10, 25)
    assert not b.is_sorted(in_sock_zone)
    b.history(in_sock_zone).felt = "sock"
    assert b.is_sorted(in_sock_zone)
    # the same thing under a new id, still taken for a cube: known by where it was put
    b.note_place("cube_9", "sock", [0.10, 0.25], [0.09, 0.06, 0.03])
    assert b.is_sorted(seen("cube_12", 11, 26))
    assert not b.is_sorted(seen("cube_9", 20, 0, kind="cube"))


def test_variants_new_ones_first():
    assert [v[0] for v in sb.variants_left("cube", [])][0] == "best"
    left = [v[0] for v in sb.variants_left("sock", ["best", "turned 90"])]
    assert left[0] == "12 mm out" and left[-2:] == ["best", "turned 90"]
    assert [v[0] for v in sb.variants_left("sock", ["best"], second=True)][0] == "second"


def test_close_yaws_of_a_cube_are_face_normals():
    assert np.allclose(sorted(sb.close_yaws("cube", 0.3, 90.0)), [0.3 + math.pi / 2, 0.3 + 1.5 * math.pi])


# --- drop points -----------------------------------------------------------------------------------------

def test_drop_points_free_and_inside():
    z = book().zones["cube"]
    pts = sb.drop_points(z, [])
    assert np.allclose(pts[0][0], z.xy)
    taken = [z.xy]
    pts = sb.drop_points(z, taken)
    assert pts and all(np.linalg.norm(p - z.xy) >= z.spacing for p, _ in pts)
    assert all(np.linalg.norm(p - z.xy) <= z.radius + 1e-9 for p, _ in pts)


def test_seven_cubes_fit_although_none_lands_exactly():
    z, rng, taken = book().zones["cube"], np.random.default_rng(3), []
    for _ in range(7):
        pts = sb.drop_points(z, taken)
        assert pts, len(taken)
        taken.append(pts[0][0] + rng.normal(0, 0.001, 2))


def test_full_zone_refuses_cubes_and_piles_socks():
    z = book().zones
    ring = [np.array([0.05 * math.cos(a), 0.05 * math.sin(a)]) for a in np.arange(0, 6.28, 0.6)]
    assert sb.drop_points(z["cube"], [z["cube"].xy + r for r in ring]) == []
    pts = sb.drop_points(z["sock"], [z["sock"].xy + r for r in ring])
    assert pts and not any(free for _, free in pts)


# --- camera or fingers ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("camera, label, conf, grip, held, kind, contradiction", [
    ("cube", "cube", 0.9, True, True, "cube", False),
    ("cube", "sock", 0.9, True, True, "sock", True),
    ("cube", "sock", 0.4, True, True, "cube", False),      # not sure enough to overrule the camera
    ("sock", "empty", 0.9, True, False, "", False),
    ("sock", "empty", 0.4, True, True, "sock", False),
    ("sock", "unsure", 0.0, True, True, "sock", False),
    ("sock", "unsure", 0.0, False, False, "", False),
])
def test_judge(camera, label, conf, grip, held, kind, contradiction):
    v = sb.judge(camera, label, conf, grip)
    assert (v.held, v.kind, v.contradiction) == (held, kind, contradiction)


# --- log -----------------------------------------------------------------------------------------------------------

def test_log_and_summary(tmp_path):
    log = sort_log.RunLog(str(tmp_path), dry=False, mock=True)
    log.write("attempt", object="cube_1", class_camera="cube", outcome="miss", duration_s=10.0, features={"x": float("nan")})
    log.write("attempt", object="cube_1", class_camera="cube", label="sock", label_feel="sock", contradiction=True,
              outcome="sorted", duration_s=np.float64(20.0), pose=np.array([1.0, 2.0]))
    log.end(result="finished with leftovers", skipped=[{"id": "cube_2", "why": "3 attempts"}])
    log.end(result="again")                                   # only one end
    with open(tmp_path / "x_curves.jsonl", "w") as f:
        f.write("{}\n")
    assert sort_log.runs(str(tmp_path)) == [log.path]
    rows = sort_log.read(log.path)
    assert [r["type"] for r in rows] == ["run_start", "attempt", "attempt", "run_end"]
    assert rows[1]["features"]["x"] is None                   # valid JSON
    json.dumps(rows, allow_nan=False)
    s = sort_log.summarise(rows)
    assert s["sorted"] == 1 and s["first_try"] == 0 and s["contradictions"] == 1 and s["confusion"] == {"cube -> sock": 1}
    assert "given up: cube_2" in sort_log.text(rows)
