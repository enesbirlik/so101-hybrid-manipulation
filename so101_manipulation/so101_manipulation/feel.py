"""What did the jaws close on? Nothing, a rigid 30 mm cube or a soft sock, from the closing curve (no ROS).

    feel = GripFeel(FeelParams())
    feel.update(t_s, command_deg, measured_deg, load_pct, current_a)   # every sample of a slow close
    feel.result()  ->  FeelResult(label, confidence, features)         # "empty" | "cube" | "sock" | "unsure"

The gripper servo is a position loop, so an object shows as the jaw staying above the falling command:
blocked = measured - commanded. The EXCESS over its free-closing baseline is the force signal.

  empty   no rise down to the end of the close
  cube    the jaw stops: nearly all further command travel turns into excess, near the angle of a 30 mm gap
  sock    the jaw keeps moving while the excess grows: a late, gradual rise, at any angle
  unsure  anything between, or data that cannot be trusted. A thin sock can compress to nothing and then
          feels empty: the camera has to decide there.

`follow` = jaw travel / command travel between the first touch and the firm grip: 0 = a wall, 1 = nothing there.

Measured (real arm, 2026-11-22, 2 deg/s, 4 closes, ~/so101_data/gripper): free closing blocked 0.43 +-0.09 deg
(0.25..0.67) and load 3.2 +-0.6 %; empty jaws stand 0.56 deg above the command; load = 1.3 % + 4.5 %/deg x blocked;
a PAPER cube yields a lot, follow 0.65. The wooden cubes hold at 11.6-12.9 deg face to face, 14.8 across an edge.
Measured (real arm, 2026-12-24, 6 deg/s, floor -9, hand-held objects): 10 closes on 2 wooden cubes: follow 0.24-0.32,
stop 12.4-13.5 deg. 15 closes on 2 socks: four layers or crumpled 0.9-1.8 deg excess at the floor, two layers only 0.4-0.5,
but they hold the jaws 0.35 deg (4 ticks) further open than nothing does, every time (rest_sock_deg). 8 empty closes.
All 36 are labelled right, but rest_sock_deg was chosen on this data. Not tried: one layer, thick wool, a grasp from the table.

A failed bus read repeats the last state (so101_hardware read()): a frozen reading under a falling command looks
exactly like a wall. The load does not rise then, so a rise without load is never called an object. The load and
current of the simulated servo are made up; only "the load rose at least this much" is asked of them."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

EMPTY, CUBE, SOCK, UNSURE = "empty", "cube", "sock", "unsure"
LABELS = (EMPTY, CUBE, SOCK)


@dataclass
class FeelParams:
    floor_deg: float = -9.0          # lowest command of the close (empty jaws rest ~1.8 mm apart). At -7 they rested
                                     # 4 mm apart and never touched 2-3 layers of a sock (2026-12-24)
    # baseline: blocked in free closing
    free_blocked_deg: float = 0.43   # measured; used until the running baseline exists
    free_blocked_range: tuple = (0.1, 1.2)
    baseline_skip_deg: float = 0.8   # command travel before the baseline window (the lag turns round here)
    baseline_span_deg: float = 3.0
    # force levels, excess [deg] over the baseline (1 deg ~ 4.5 % load at servo P 16)
    touch_deg: float = 0.4           # the free noise stays below this (4 sigma)
    firm_deg: float = 2.0            # firm grip, ~11 % load: the close stops here
    firm_samples: int = 3
    empty_max_deg: float = 0.35      # at the floor: below = nothing there
    sock_min_deg: float = 0.8        # at the floor without a firm grip: above = something soft
    rest_sock_deg: float = 0.92      # at a floor of rest_floor_deg or lower, standing still: measured - commanded.
    rest_floor_deg: float = -8.5     # Empty 0.74, two layers of a sock 1.09, each the same to one encoder tick
                                     # (0.09 deg) in every close (2026-12-24)
    slip_deg: float = 0.5            # felt this much, then nothing at the end: it slid out (guess; free peaks <= 0.2)
    # stiffness
    follow_rigid: float = 0.42       # wood 0.24-0.32 measured
    follow_soft: float = 0.55        # guess (paper cube 0.65 measured)
    # where a 30 mm cube stops the jaws, deg
    cube_deg: tuple = (10.5, 14.2)   # face to face 11.6-12.9 measured
    cube_edge_max_deg: float = 22.0  # across a corner: the 42 mm diagonal
    # trust in the data
    load_per_deg: float = 4.54       # measured load slope, %/deg
    load_min_ratio: float = 0.4      # the load rose at least this fraction of what the excess asks for
    max_gap_s: float = 0.25          # longest hole in the data while something is felt
    min_samples: int = 20
    gap_zero_mm: float = 13.0
    gap_per_deg_mm: float = 1.35


@dataclass
class FeelResult:
    label: str
    confidence: float                # 0..1, from the margins to the thresholds; NOT a calibrated probability
    features: dict = field(default_factory=dict)
    why: str = ""


def _median_filter(x, n=5):
    """Running median: a spike shorter than n/2 samples does not count."""
    pad = np.pad(np.asarray(x, float), n // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, n), axis=1)


def _med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else math.nan


class GripFeel:
    """Collects one close. `model` (feel_train.FeelModel) replaces the thresholds where the data is good."""

    def __init__(self, params: FeelParams | None = None, model=None):
        self.p, self.model = params or FeelParams(), model
        self.reset()

    def reset(self):
        self.rows = []                # t, command, measured, load, current: valid closing samples
        self.bad = 0                  # samples without a usable angle
        self.over = False             # the command went up again and stayed there: the close is finished
        self.low, self.up_since = math.inf, None
        self.base = None
        self.run = 0

    # --- during the close ---------------------------------------------------------------------

    def update(self, t_s, command_deg, measured_deg, load_pct=math.nan, current_a=math.nan) -> None:
        if not all(isinstance(v, (int, float, np.number)) and math.isfinite(v) for v in (t_s, command_deg, measured_deg)):
            self.bad += 1
            return
        if self.over or (self.rows and t_s <= self.rows[-1][0]):
            return
        if command_deg > self.low + 0.1:
            # A new goal starts at the measured angle for one cycle (gripper_controller), so a short rise is skipped.
            self.up_since = t_s if self.up_since is None else self.up_since
            if self.rows[0][1] - self.low < 0.5:              # opening before the close: start over from here
                self.reset()
            else:
                self.over = t_s - self.up_since > 0.25
                return
        self.low, self.up_since = min(self.low, command_deg), None
        self.rows.append((float(t_s), float(command_deg), float(measured_deg),
                          math.nan if load_pct is None else float(load_pct),
                          math.nan if current_a is None else float(current_a)))
        self.run = self.run + 1 if self.excess() >= self.p.firm_deg else 0

    def baseline(self) -> float:
        if self.base is not None:
            return self.base
        p = self.p
        top = self.rows[0][1]
        first, last = top - p.baseline_skip_deg, top - p.baseline_skip_deg - p.baseline_span_deg
        got = [r[2] - r[1] for r in self.rows if last <= r[1] <= first]
        if len(got) < 10:
            return p.free_blocked_deg
        b = float(np.clip(np.median(got), *p.free_blocked_range))
        if self.rows[-1][1] < last:
            self.base = b             # the window is complete
        return b

    def excess(self) -> float:
        """The force signal now: blocked over its free-closing baseline, deg (median of 3 samples)."""
        if not self.rows:
            return math.nan
        return float(np.median([r[2] - r[1] for r in self.rows[-3:]])) - self.baseline()

    @property
    def firm(self) -> bool:
        """Stop closing: the jaws press on something."""
        return self.run >= self.p.firm_samples

    # --- after it -----------------------------------------------------------------------------

    def features(self) -> dict:
        p, n = self.p, len(self.rows)
        f = {"samples": n, "bad_fraction": self.bad / max(1, self.bad + n)}
        if n < p.min_samples:
            return f
        t, cmd, meas, load, cur = np.array(self.rows).T
        base = self.baseline()
        ex = _median_filter(meas - cmd) - base
        above = np.flatnonzero(ex >= p.firm_deg)
        end = int(above[0]) if len(above) else int(np.argmax(ex))
        below = np.flatnonzero(ex[:end + 1] < p.touch_deg)
        on = int(below[-1]) if len(below) else 0
        travel = float(cmd[on] - cmd[end])
        jaw = float(meas[on] - meas[end])
        # load and current, compared with free closing; a constant channel is no telemetry (mock hardware: 0)
        free = (cmd <= cmd[0] - p.baseline_skip_deg) & (np.arange(n) <= on)
        around = slice(max(0, end - 2), end + 4)
        load = np.abs(load)               # + in closing on the real arm, - in the simulated servo
        has_load = np.isfinite(load).sum() > n / 2 and np.nanmax(load) - np.nanmin(load) > 0
        rise = _med(load[around]) - _med(load[free]) if has_load and free.any() else math.nan
        dt = np.diff(t)
        f.update(
            baseline_deg=base, final_command_deg=float(cmd.min()), at_floor=bool(cmd.min() <= p.floor_deg + 0.3),
            peak_deg=float(ex.max()), end_deg=float(np.median(ex[-10:])),
            rest_deg=float(np.median((meas - cmd)[-10:])), firm=bool(len(above)),
            onset_deg=float(meas[on]), stop_deg=float(meas[end]), stop_gap_mm=p.gap_zero_mm + p.gap_per_deg_mm * float(meas[end]),
            yield_deg=jaw, follow=float(np.clip(jaw / travel, 0.0, 1.0)) if travel > 0.3 else 0.0,
            load_rise_pct=float(rise), load_ratio=float(rise / (p.load_per_deg * ex[end])) if ex[end] > 0.2 else math.nan,
            current_rise_ma=1000 * float(_med(cur[around]) - _med(cur[free])) if free.any() else math.nan,
            gap_s=float(dt[max(0, on - 3):].max()),
            work=float(np.sum(np.clip(ex[1:], 0, None) * np.clip(-np.diff(cmd), 0, None))),
        )
        f["load_confirms"] = bool(math.isnan(f["load_ratio"]) or f["load_ratio"] >= p.load_min_ratio)
        f["slipped"] = bool(f["load_confirms"] and f["peak_deg"] >= p.slip_deg and f["end_deg"] < p.empty_max_deg)
        return f

    def result(self) -> FeelResult:
        f = self.features()
        why = self._distrust(f)
        if why:
            return FeelResult(UNSURE, 0.0, f, why)
        if self.model is not None:
            label, conf = self.model.predict(f)
            return FeelResult(label, conf, f, "trained classifier")
        label, conf, why = self._decide(f)
        return FeelResult(label, conf, f, why)

    def _distrust(self, f):
        """Why this curve cannot be judged at all, by either classifier ('' = it can)."""
        p = self.p
        if f["samples"] < p.min_samples:
            return f"only {f['samples']} usable samples"
        if f["bad_fraction"] > 0.5:
            return f"{f['bad_fraction']:.0%} of the samples had no angle"
        if not f["firm"] and not f["at_floor"]:
            return f"the close ended at {f['final_command_deg']:.1f} deg, before the floor and without a firm grip"
        if f["peak_deg"] >= p.sock_min_deg:
            if f["gap_s"] > p.max_gap_s:
                return f"no data for {f['gap_s']:.2f} s while something was felt"
            if f["firm"] and not f["load_confirms"]:
                return "the jaws lag but the load did not rise: frozen reading?"
        return ""

    def _decide(self, f):
        p, stop, follow = self.p, f["stop_deg"], f["follow"]
        if f["slipped"]:
            return UNSURE, 0.0, f"something soft or loose was felt at {stop:.1f} deg and is gone again"
        if not f["firm"]:
            felt = f["end_deg"] if f["load_confirms"] else 0.0
            # Standing still at the floor tells a thin sock from nothing better than the noisy closing curve does.
            resting = f["load_confirms"] and f["final_command_deg"] <= p.rest_floor_deg
            if resting and p.rest_sock_deg <= f["rest_deg"] and felt < p.sock_min_deg:
                return SOCK, 0.6, f"the jaws rest {f['rest_deg']:.2f} deg above the command: thin fabric"
            if felt < p.empty_max_deg:
                # a wide floor leaves room for a sock nobody has touched
                room = p.gap_zero_mm + p.gap_per_deg_mm * p.floor_deg
                c = 0.55 + 0.3 * (1 - max(0.0, felt) / p.empty_max_deg)
                return EMPTY, min(c, 0.85 if room < 8 else 0.6), "no rise down to the floor (a very thin sock feels the same)"
            if felt >= p.sock_min_deg:
                return SOCK, min(0.8, 0.55 + 0.25 * (felt - p.sock_min_deg)), f"a weak rise of {felt:.1f} deg, only at the end"
            return UNSURE, 0.0, f"a rise of {felt:.2f} deg: thin sock or friction"
        if follow <= p.follow_rigid:
            m = 1 - follow / p.follow_rigid
            if p.cube_deg[0] <= stop <= p.cube_deg[1]:
                return CUBE, 0.7 + 0.25 * m, f"the jaws stopped hard at {stop:.1f} deg"
            if p.cube_deg[1] < stop <= p.cube_edge_max_deg:
                return CUBE, 0.55 + 0.1 * m, f"the jaws stopped hard at {stop:.1f} deg: a cube across an edge or off-centre"
            if stop < p.cube_deg[0]:
                return SOCK, 0.6, f"a hard stop at {stop:.1f} deg, too narrow for a cube: folded or thin fabric"
            return UNSURE, 0.0, f"a hard stop at {stop:.1f} deg, wider than a cube"
        if follow >= p.follow_soft:
            return SOCK, 0.6 + 0.35 * min(1.0, (follow - p.follow_soft) / 0.3), \
                f"the jaws pressed {f['yield_deg']:.1f} deg into it before it was firm"
        return UNSURE, 0.0, f"neither hard nor soft (the jaw followed {follow:.0%} of the command)"
