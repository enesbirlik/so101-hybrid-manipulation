"""Contact signals in the demos: old sessions stay readable, --contact adds a feature. LeRobot is replaced by a stub."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
spec = importlib.util.spec_from_file_location("to_lerobot", Path(__file__).resolve().parents[1] / "scripts" / "to_lerobot.py")
tl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tl)


class Dataset:
    made = None

    @classmethod
    def create(cls, **kw):
        cls.made = d = cls()
        d.features, d.frames, d.episodes = kw["features"], [], 0
        return d

    def add_frame(self, f):
        assert set(f) == set(self.features) | {"task"}
        self.frames.append(f)

    def save_episode(self):
        self.episodes += 1


@pytest.fixture
def lerobot(monkeypatch):
    m = types.ModuleType("lerobot.datasets.lerobot_dataset")
    m.LeRobotDataset = Dataset
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, m.__name__, m)


def session(root, contact, n=4):
    ep = root / "ep_0000"
    (ep / "images" / "wrist").mkdir(parents=True)
    (root / "session.json").write_text(json.dumps(dict(joints=JOINTS, cameras={"wrist": "/w"}, fps=15, task="t")))
    (ep / "meta.json").write_text(json.dumps(dict(success=True)))
    for k in range(n):
        Image.fromarray(np.zeros((4, 6, 3), np.uint8)).save(ep / "images" / "wrist" / f"{k:05d}.jpg")
    arr = dict(t=np.arange(n), state=np.zeros((n, 6), np.float32), action=np.zeros((n, 6), np.float32))
    np.savez_compressed(ep / "frames.npz", **arr, **contact)
    return root


def convert(monkeypatch, root, out, *args):
    monkeypatch.setattr(sys, "argv", ["to_lerobot.py", str(root), "--out", str(out), *args])
    tl.main()
    return Dataset.made


def test_old_session_converts_without_contact(tmp_path, monkeypatch, lerobot):
    s = session(tmp_path / "old", {})
    d = convert(monkeypatch, s, tmp_path / "ds")
    assert d.episodes == 1 and not any("contact" in k for k in d.features)
    with pytest.raises(SystemExit, match="no load / current"):
        convert(monkeypatch, s, tmp_path / "ds2", "--contact")


def test_new_session_is_the_same_without_the_option(tmp_path, monkeypatch, lerobot):
    s = session(tmp_path / "new", dict(load=np.ones((4, 6)), current=np.ones((4, 6))))
    d = convert(monkeypatch, s, tmp_path / "ds")
    assert set(d.features) == {"observation.state", "action", "observation.images.wrist"}


def test_contact_feature(tmp_path, monkeypatch, lerobot):
    load, cur = np.arange(24.0).reshape(4, 6), np.full((4, 6), 0.013)
    load[0, 5] = load[2, 0] = np.nan
    s = session(tmp_path / "new", dict(load=load, current=cur))
    d = convert(monkeypatch, s, tmp_path / "ds", "--contact", "--contact-key", "observation.environment_state")
    ft = d.features["observation.environment_state"]
    assert ft["shape"] == (12,) and ft["names"][5] == "gripper.load" and ft["names"][11] == "gripper.current"
    x = np.array([f["observation.environment_state"] for f in d.frames])
    assert x.dtype == np.float32 and np.isfinite(x).all()
    assert x[0, 5] == load[1, 5] and x[2, 0] == load[1, 0]          # filled from the neighbours
    assert np.allclose(x[:, 6:], 13.0)                               # mA


def test_a_silent_channel_skips_the_episode(tmp_path, monkeypatch, lerobot, capsys):
    s = session(tmp_path / "new", dict(load=np.ones((4, 6)), current=np.full((4, 6), np.nan)))
    assert convert(monkeypatch, s, tmp_path / "ds", "--contact").episodes == 0
    assert "without load or current" in capsys.readouterr().out
