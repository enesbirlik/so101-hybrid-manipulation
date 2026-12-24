"""GripFeel, FeelClose and the training command on synthetic curves (no ROS graph, no hardware)."""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from feel_synth import Jaws, close, paper, sock, wall  # noqa: E402
from so101_manipulation import feel_train as ft  # noqa: E402
from so101_manipulation.feel import FeelParams, GripFeel  # noqa: E402
from so101_manipulation.feel_close import CloseParams, FeelClose, FeelError  # noqa: E402

SEEDS = range(25)
SOCKS = dict(thick=sock(35, 8), middle=sock(25, 5), dense=sock(18, 2.5), thin=sock(4, 3), flat=sock(6, 4, 0.3, solid=1))


def labels(force, params=None, stop=True, mangle=None, start=30.0, **jaws):
    return [close(GripFeel(params), Jaws(force, s, **jaws), start=start, stop=stop, mangle=mangle,
                  floor=(params or FeelParams()).floor_deg).label for s in SEEDS]


# --- the classifier ------------------------------------------------------------------------------

def test_empty_jaws():
    assert set(labels(None)) == {"empty"}


@pytest.mark.parametrize("contact,k", [(12.6, 20), (13.2, 20), (12.6, 10)])
def test_cube_face_to_face(contact, k):
    assert set(labels(wall(contact, k))) == {"cube"}


def test_cube_off_centre():
    """pushed along the table first (a bump in the lag), gripped across an edge: still a cube, but less sure"""
    square = close(GripFeel(), Jaws(wall(12.6), 1))
    for s in SEEDS:
        r = close(GripFeel(), Jaws(wall(15.0), s, bump=0.5))
        assert r.label == "cube" and r.confidence < square.confidence


@pytest.mark.parametrize("name", SOCKS)
def test_socks(name):
    assert set(labels(SOCKS[name])) == {"sock"}


def test_a_sock_already_touching_the_open_jaws():
    assert set(labels(sock(40, 8))) == {"sock"}


def test_thin_sock_is_never_a_cube_and_may_be_unsure():
    for f0 in (0.1, 0.3, 1.0):
        assert set(labels(sock(-3, 2, f0))) <= {"empty", "unsure", "sock"}


def test_resting_angle_tells_a_thin_sock_from_nothing():
    """real arm 2026-12-24, floor -9: empty jaws rest 0.65-0.74 deg above the command, two layers of a sock 1.09"""
    def standing(rest_deg, load_pct):
        def at_rest(k, s):
            return s if s[1] > -8.99 else (s[0], s[1], s[1] + rest_deg, load_pct, s[4])
        return close(GripFeel(), Jaws(None, 1), mangle=at_rest).label
    assert standing(0.74, 4.4) == "empty" and standing(0.65, 4.4) == "empty"
    assert standing(1.09, 6.0) == "sock"


def test_a_slipping_sock_is_unsure_or_sock_never_a_cube():
    said = labels(sock(25, 7), slip_at=14.0)          # felt, then it slid out before it was firm
    assert set(said) == {"unsure"}
    r = close(GripFeel(), Jaws(sock(25, 7), 0, slip_at=14.0))
    assert r.features["slipped"] and "gone again" in r.why


def test_heavier_noise():
    rng = np.random.default_rng(0)

    def noisy(k, s):
        return s[0], s[1], s[2] + rng.normal(0, 0.15), s[3] + rng.normal(0, 1.0), s[4] + abs(rng.normal(0, 0.01))
    for force, label in ((None, "empty"), (wall(12.6), "cube"), (SOCKS["middle"], "sock")):
        said = labels(force, mangle=noisy)
        assert said.count(label) >= 0.9 * len(said) and set(said) <= {label, "unsure"}


# --- bad telemetry -------------------------------------------------------------------------------

def test_single_dropouts_and_nan_do_not_matter():
    def holes(k, s):
        return None if k % 7 == 0 else (s[0], s[1], math.nan, math.nan, math.nan) if k % 11 == 0 else s
    for force, label in ((None, "empty"), (wall(12.6), "cube"), (SOCKS["thick"], "sock")):
        assert set(labels(force, mangle=holes)) == {label}


def test_no_load_and_current_at_all():
    def blind(k, s):
        return s[0], s[1], s[2], math.nan, None
    for force, label in ((None, "empty"), (wall(12.6), "cube"), (SOCKS["thick"], "sock")):
        assert set(labels(force, mangle=blind)) == {label}


def test_a_frozen_reading_is_not_a_cube():
    """a failed bus read repeats the last state: under the falling command that looks like a wall at 12.7 deg"""
    said = [close(GripFeel(), Jaws(None, s, freeze=(2.85, 9.0))) for s in SEEDS]
    assert {r.label for r in said} == {"unsure"}
    assert "frozen" in said[0].why


def test_a_short_freeze_in_free_closing_stays_empty():
    assert set(labels(None, freeze=(2.0, 2.15))) <= {"empty", "unsure"}


def test_hole_at_the_contact_is_unsure():
    assert set(labels(wall(12.6), mangle=lambda k, s: None if 12.5 > s[1] > 10.0 else s)) == {"unsure"}


def test_nothing_or_all_nan():
    assert GripFeel().result().label == "unsure"
    assert set(labels(wall(12.6), mangle=lambda k, s: (s[0], s[1], math.nan, s[3], s[4]))) == {"unsure"}


def test_an_unfinished_close_is_unsure():
    g, j = GripFeel(), Jaws(None)
    for k in range(100):
        g.update(k / 50, 30 - 6 * k / 50, *j.step(0, 30 - 6 * k / 50))
    assert g.result().label == "unsure" and not g.firm


def test_reopening_is_not_part_of_the_close():
    g, j = GripFeel(), Jaws(wall(12.6))
    r = close(g, j)
    n = len(g.rows)
    for k in range(50):
        g.update(100 + k / 50, 10 + k, *j.step(0, 10 + k))
    assert len(g.rows) == n and g.result().label == r.label == "cube"


def test_a_goal_that_starts_at_the_measured_angle_is_skipped():
    """every new gripper goal reports the measured angle as its command for a cycle or two"""
    for force, label in ((None, "empty"), (wall(12.6), "cube"), (SOCKS["middle"], "sock")):
        assert set(labels(force, mangle=lambda k, s: (s[0], s[2], *s[2:]) if k % 16 < 2 else s)) == {label}


def test_the_sign_of_the_load_does_not_matter():
    for force, label in ((wall(12.6), "cube"), (SOCKS["middle"], "sock")):
        assert set(labels(force, mangle=lambda k, s: (*s[:3], -s[3], s[4]))) == {label}


REAL = Path.home() / "so101_data" / "gripper"


@pytest.mark.skipif(not (REAL / "20261122_144024-squeeze.jsonl").exists(), reason="real recordings are not in the repo")
def test_real_recordings():
    """2026-11-22: empty jaws are empty, the paper cube that was crushed is soft (0.65), not a wall"""
    def run(name, limit, floor):
        g = GripFeel(FeelParams(floor_deg=floor))
        for line in open(REAL / name):
            s = json.loads(line)
            if s["type"] == "sample" and s["phase"] == "close" and s["limit_cmd"] == limit and not g.firm:
                g.update(s["t"], s["cmd_deg"], s["pos_deg"], s["load_pct"], s["current_a"])
        return g.result()
    assert run("20261122_144349-squeeze.jsonl", 200, 11.48).label == "empty"
    assert run("20261122_144635-squeeze.jsonl", 200, 11.48).label == "unsure"      # the cube, 1.5 mm of squeeze
    r = run("20261122_144024-squeeze.jsonl", 200, -10.0)
    assert r.label == "sock" and 0.6 < r.features["follow"] < 0.7 and r.features["load_confirms"]


# --- the close-and-feel routine, on a fake gripper in its own time --------------------------------

class FakeGrip:
    """RosGripper's interface over a synthetic object. Records the largest lead and every torque limit."""

    def __init__(self, force=None, limit_works=True, fail_at=None, freeze_at=None, raise_at=None):
        self.jaws, self.t, self.cmd, self.lim = Jaws(force, 3), 0.0, 30.0, 1000.0
        self.limit_works, self.fail_at, self.freeze_at, self.raise_at = limit_works, fail_at, freeze_at, raise_at
        self.queue, self.log, self.max_lead, self.last, self.t_last, self.errors = [], [], 0.0, None, 0.0, []
        self.tick()

    def tick(self, dt=0.02):
        self.t += dt
        if self.freeze_at is not None and self.cmd < self.freeze_at:
            self.freeze_at = 99.0                                # telemetry gone for good
            return
        self.jaws.limit = self.lim / 10
        m, load, cur = self.jaws.step(self.t, self.cmd)
        self.last, self.t_last = (self.t, self.cmd, m, load, cur), self.t
        self.queue.append(self.last)
        self.max_lead = max(self.max_lead, m - self.cmd)

    now = lambda self: self.t                                    # noqa: E731
    latest = lambda self: self.last                              # noqa: E731
    age = lambda self: self.t - self.t_last                      # noqa: E731
    limit = lambda self: self.lim                                # noqa: E731

    def sleep(self, s):
        for _ in range(max(1, round(s / 0.02))):
            self.tick()

    def drain(self):
        q, self.queue = self.queue, []
        return q

    def set_limit(self, v, at_least=False):
        self.log.append((v, self.last[2] - self.last[1]))        # with the lead at that moment
        if self.limit_works:
            self.lim = v
        return self.limit_works

    def stage(self, start, end, secs, watch):
        n = max(1, round(secs / 0.02))
        for k in range(1, n + 1):
            self.cmd = start + (end - start) * k / n
            if self.raise_at is not None and self.cmd < self.raise_at:
                raise KeyboardInterrupt
            if self.fail_at is not None and self.cmd < self.fail_at:
                self.lim = 1000.0                                # another node restored the torque
            self.tick()
            why = watch()
            if why:
                self.cmd = self.last[2]                          # a canceled goal holds the measured angle
                return why
        return ""

    def goto(self, deg, secs):
        self.cmd = deg
        self.sleep(secs)

    def halt(self):
        self.cmd = self.last[2]
        self.sleep(0.2)

    def error(self, text):
        self.errors.append(text)


@pytest.mark.parametrize("force,label,stopped", [(None, "empty", "floor"), (wall(12.6), "cube", "firm"),
                                                 (paper(), "sock", "firm"), (SOCKS["thick"], "sock", "firm")])
def test_close_and_feel(force, label, stopped):
    g = FakeGrip(force)
    with FeelClose(g) as hand:
        r = hand.close()
        assert (r.feel.label, r.stopped_by) == (label, stopped)
        assert g.lim == 200.0                                    # still low while holding
        assert g.max_lead < 3.5                                  # a cube is never pressed harder than ~17 %
        assert math.isnan(r.hold_deg) == (label == "empty")
        assert hand.release()
    assert g.lim == 1000.0 and abs(g.log[-1][1]) <= 1.2 and not g.errors


def test_nothing_closes_without_the_torque_limit():
    g = FakeGrip(wall(12.6), limit_works=False)
    with pytest.raises(FeelError):
        FeelClose(g).close()
    assert g.cmd == 30.0


@pytest.mark.parametrize("at", [20.0, 11.5, 10.7])
def test_ctrl_c_stops_pressing_before_the_torque_returns(at):
    g = FakeGrip(wall(12.6), raise_at=at)
    with pytest.raises(KeyboardInterrupt):
        with FeelClose(g) as hand:
            hand.close()
    assert g.lim == 1000.0 and abs(g.log[-1][1]) <= 1.2 and g.cmd >= 12.0


def test_lost_telemetry_stops_and_keeps_the_limit_low():
    g = FakeGrip(wall(12.6), freeze_at=20.0)
    with FeelClose(g) as hand:
        r = hand.close()
        assert r.stopped_by == "telemetry" and r.feel.label == "unsure" and g.cmd > 17.0
    assert g.lim == 200.0 and g.errors


def test_a_restored_torque_stops_the_close():
    g = FakeGrip(wall(12.6), fail_at=18.0)
    with FeelClose(g) as hand:
        assert hand.close().stopped_by == "torque_limit"
    assert g.cmd > 15.0


def test_a_high_torque_limit_is_refused():
    for bad in (0.0, 500.0):
        with pytest.raises(ValueError):
            FeelClose(FakeGrip(), CloseParams(torque_limit=bad))


# --- training ------------------------------------------------------------------------------------

def record(label, name, force, rnd, seed):
    g = GripFeel()
    close(g, Jaws(force, seed))
    return dict(label=label, object=name, round=rnd, session="s", file=f"{label}{seed}", rows=np.array(g.rows))


def dataset(cube_k=(20, 15, 12), n=5):
    out = []
    for r in range(3):
        out += [record("empty", "nothing", None, r, 100 * r + k) for k in range(n)]
        out += [record("cube", f"cube_{r}", wall(12.6 + 0.2 * r, cube_k[r]), r, 100 * r + k + 20) for k in range(n)]
        out += [record("sock", f"sock_{r}", sock(20 + 5 * r, 4 + r), r, 100 * r + k + 40) for k in range(n)]
    return out


def test_model_is_not_used_when_the_thresholds_are_already_right():
    r = ft.compare(dataset())
    assert r["score"]["thresholds"] == 45 and r["wrong"]["thresholds"] == 0
    assert not r["beats"]


def test_model_wins_when_the_guessed_thresholds_are_wrong():
    """jaws that flex far more than guessed: the thresholds call cubes unsure, the model learns them"""
    r = ft.compare(dataset(cube_k=(4.0, 4.5, 5.0)))
    assert r["score"]["thresholds"] < 45
    assert r["beats"] and r["wrong"]["model"] == 0


def test_whole_objects_are_left_out():
    g = ft.groups_of(dataset())
    assert len({x for x in g if x.startswith("cube")}) == 3 and len({x for x in g if x.startswith("empty")}) == 3


def test_too_little_data_never_enables_a_model():
    r = ft.compare([c for c in dataset(cube_k=(4.0, 4.5, 5.0)) if c["object"] in ("nothing", "cube_0", "sock_0")])
    assert r["too_little"] and not r["beats"]


def test_train_command_and_model_file(tmp_path, monkeypatch, capsys):
    s = tmp_path / "20270101_000000"
    os.makedirs(s)
    for k, c in enumerate(dataset(cube_k=(4.0, 4.5, 5.0))):
        meta = {key: c[key] for key in ("label", "object", "round")}
        np.savez(s / f"close_{k:03d}.npz", samples=c["rows"], meta=json.dumps(dict(meta, mock=False)))
    monkeypatch.setattr(sys, "argv", ["so101_feel_train", "--data", str(tmp_path)])
    ft.main()
    assert "the model is used from now on" in capsys.readouterr().out
    model = ft.load_model(tmp_path / "model.json")
    assert close(GripFeel(model=model), Jaws(wall(12.6, 4.5), 7)).label == "cube"
    assert close(GripFeel(model=model), Jaws(None, 7, freeze=(2.85, 9.0))).label == "unsure"      # the gates stay
    d = json.load(open(tmp_path / "model.json"))
    json.dump(dict(d, beats_thresholds=False), open(tmp_path / "model.json", "w"))
    assert ft.load_model(tmp_path / "model.json") is None and ft.load_model(tmp_path / "none.json") is None
