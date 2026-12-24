"""The sorting task without ROS: what counts as seen, what comes next, where things may land, whose word counts."""

import json
import math

import numpy as np
import pytest

from so101_manipulation import sort_book as sb
from so101_manipulation import sort_feel as sf
from so101_manipulation import sort_log


def seen(id_, x, y, t=0.0, kind=None, score=0.9):
    return sb.Seen(id_, kind or id_.split("_")[0], np.array([x, y, 1.5]) / 100, 0.0, np.array([0.03, 0.03, 0.03]), score, t)


def table(*objects, scores=(0.9,) * 6, t0=0.0):
    tb = sb.ObjectTable()
    for k, s in enumerate(scores):
        t = t0 + 0.2 * (k + 1)
        tb.update(t, [seen(i, x, y, t, score=s) for i, x, y in objects])
    return tb


def book(**kw):
    return sb.SortBook([sb.Zone("cube", np.array([0.17, -0.14]), 0.07, 0.065),
                        sb.Zone("sock", np.array([0.10, 0.25]), 0.06, 0.06, pile=True)], **kw)


# --- the camera's word ---------------------------------------------------------------------------

def test_snapshot_needs_fresh_steady_sightings():
    assert set(table(("cube_1", 20, 0)).snapshot(0.0)) == {"cube_1"}
    assert table(("cube_1", 20, 0)).snapshot(5.0) == {}                       # nothing since then
    tb = sb.ObjectTable()
    for k in range(6):
        tb.update(0.2 * k, [seen("cube_1", 20 + 2 * k, 0, 0.2 * k)])          # still rolling
    assert tb.snapshot(-1.0) == {}


def test_falling_score_is_not_a_sighting():
    tb = table(("sock_1", 20, 0), scores=(0.9, 0.9, 0.9, 0.8, 0.7, 0.6, 0.55))
    spot = [0.20, 0.0]
    far = [0.10, 0.25]
    assert tb.left_place("sock_1", spot, 0.6, far, 1.4) == sb.UNKNOWN          # hidden, not gone and not there


def test_left_place():
    tb = table(("sock_1", 20, 0))
    spot, far = [0.20, 0.0], [0.10, 0.25]
    assert tb.left_place("sock_1", spot, 0.0, far, 1.2) == sb.STILL_THERE
    assert tb.left_place("sock_1", spot, 0.0, [0.21, 0.02], 1.2) == sb.UNKNOWN  # the hand is over it
    assert tb.left_place("sock_1", spot, 1.2, far, 1.3) == sb.UNKNOWN           # no message since
    for k in range(4):
        tb.update(1.4 + 0.2 * k, [])
    assert tb.left_place("sock_1", spot, 1.3, far, 2.1) == sb.LEFT
    assert tb.left_place("sock_1", spot, 1.3, far, 9.0) == sb.UNKNOWN           # the camera has gone quiet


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


# --- closing ---------------------------------------------------------------------------------------------------

def close_on(contact, follow, end=-7.0, max_blocked=3.5):
    """A close from 40 deg on something that stops the jaws at `contact` and then lets them follow by `follow`."""
    f, stop = sf.SimpleFeel(), sf.BlockWatch(max_blocked)
    cmd, t = 40.0, 0.0
    while cmd > end:
        wall = -99 if contact is None else contact - follow * max(0.0, contact - cmd)
        meas = max(cmd + 0.5, wall)
        f.update(t, cmd, meas)
        if stop.update(cmd, meas):
            break
        cmd, t = cmd - 0.06, t + 0.01
    return f.result(), cmd, meas


@pytest.mark.parametrize("contact, follow, label", [(None, 0, "empty"), (12.6, 0.2, "cube"), (24.0, 0.7, "sock"), (28.0, 0.1, "unsure")])
def test_simple_feel(contact, follow, label):
    assert close_on(contact, follow)[0].label == label


def test_close_stops_soon_after_a_block():
    _, cmd, meas = close_on(12.6, 0.0)
    assert meas - cmd < 3.5 + 0.3


def test_hold_command_never_tighter_than_the_close():
    sq = {"cube": 4.0, "sock": 4.0}
    assert sf.hold_command("cube", 9.0, 12.5, -7.0, sq) == 9.0
    assert sf.hold_command("sock", -7.0, -5.0, -7.0, sq) == -7.0
    assert sf.hold_command("cube", 2.0, 12.0, -7.0, sq) == 8.0


def test_closing_trajectory_is_monotonic_and_ends_at_the_end():
    tr = sf.closing_trajectory(55.0, -7.0, 40.0, 6.0, 40.0)
    a, t = [p[0] for p in tr], [p[2] for p in tr]
    assert all(x > y for x, y in zip(a, a[1:])) and all(x < y for x, y in zip(t, t[1:]))
    assert a[-1] == pytest.approx(-7.0) and tr[0][0] == pytest.approx(40.0)
    assert tr[-1][1] == 0.0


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
