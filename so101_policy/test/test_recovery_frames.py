"""Which frames of a recovery episode go into the dataset (scripts/to_lerobot.py)."""
import importlib.util
import os

import numpy as np
import pytest

pytest.importorskip("PIL")
spec = importlib.util.spec_from_file_location(
    "to_lerobot", os.path.join(os.path.dirname(__file__), "..", "scripts", "to_lerobot.py"))
to_lerobot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(to_lerobot)


def run(policy=20, wait=5, expert=40, pause=0):
    """Commands of one joint: the policy moves, its last command stands while the planner plans, the planner moves."""
    a = np.concatenate([np.arange(policy), np.full(wait, policy - 1.0), policy - 1.0 - np.arange(1, expert + 1),
                        np.full(pause, policy - 1.0 - expert)])
    return np.stack([a] + [np.zeros_like(a)] * 5, axis=1)


@pytest.mark.parametrize("mark", [20, 22, 25])
def test_starts_with_the_planners_first_command(mark):
    a = run()
    k = to_lerobot.recovery_start(a, mark)
    assert k == 25                                   # wherever in the wait the mark fell
    assert a[k, 0] != a[k - 1, 0]


def test_longest_still():
    assert to_lerobot.longest_still(run()[25:]) == 0
    assert to_lerobot.longest_still(run(pause=18)[25:]) == 18
