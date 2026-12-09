"""Zero-order Sugeno fuzzy gain scheduler for the servos' P and I (no ROS here).

Inputs, per scheduled joint:
  error  |reference - measured| in deg, low-pass filtered (the raw error rings at the 4-5 Hz
         stick-slip ripple; a scheduler that follows the ripple makes its own oscillation)
  speed  |reference velocity| in deg/s (exogenous: it does not close a loop through the gains)
  reach  horizontal distance shoulder_lift axis -> wrist_flex axis in cm, shared by all joints
         (the shoulder's gravity moment arm: ~1-3 cm folded / LOOK, 12 mid, 17 stretched)

Each input has three trapezoidal membership functions [a, b, c, d] (0 below a, rising to 1 at b,
1 up to c, falling to 0 at d; +-inf for open shoulders). Neighbouring sets cross linearly, so the
memberships of one input add up to 1 everywhere.

A rule: {if: {input: [labels...]}, then: {P: value, I: value}}. Labels of one input are OR'ed (max),
inputs AND'ed (product); an input left out matches anything. Output = sum(w * c) / sum(w): a weighted
mean of the rule constants, so it can never leave the range of the constants in the table. No rule
firing = None (the hardware's parameter gain).

After the rules, per output: a deadband (hold the present value until the rule output moves at least
`deadband` away) and a rate limit (units per second), then the hardware clamps again.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

INF = math.inf


def trapezoid(x: float, abcd) -> float:
    a, b, c, d = (float(v) for v in abcd)
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return 1.0 if b == a else (x - a) / (b - a)
    return 1.0 if d == c else (d - x) / (d - c)


def memberships(x: float, sets: dict) -> dict:
    return {label: trapezoid(x, abcd) for label, abcd in sets.items()}


def parse_mf(sets: dict) -> dict:
    """YAML may hold '-inf' / 'inf' as strings."""
    return {k: [float(v) for v in abcd] for k, abcd in sets.items()}


@dataclass
class Rule:
    when: dict                 # input -> list of labels
    then: dict                 # output -> constant

    def strength(self, mu: dict) -> float:
        w = 1.0
        for inp, labels in self.when.items():
            w *= max(mu[inp][l] for l in labels)
            if w == 0.0:
                break
        return w


@dataclass
class RuleBase:
    inputs: dict               # input -> {label: [a, b, c, d]}
    rules: list

    @staticmethod
    def from_dict(d: dict) -> "RuleBase":
        inputs = {k: parse_mf(v) for k, v in d["inputs"].items()}
        rules = []
        for r in d["rules"]:
            when = {k: (v if isinstance(v, list) else [v]) for k, v in r["if"].items()}
            for k, labels in when.items():
                if k not in inputs or any(l not in inputs[k] for l in labels):
                    raise ValueError(f"rule {r}: unknown input or label {k}: {labels}")
            rules.append(Rule(when, {k: float(v) for k, v in r["then"].items()}))
        return RuleBase(inputs, rules)

    def evaluate(self, x: dict):
        """x: input -> value. -> (outputs {name: value or None}, memberships, rule strengths)."""
        mu = {k: memberships(x[k], sets) for k, sets in self.inputs.items()}
        w = [r.strength(mu) for r in self.rules]
        out = {}
        for name in sorted({o for r in self.rules for o in r.then}):
            num = den = 0.0
            for wi, r in zip(w, self.rules):
                if name in r.then and wi > 0.0:
                    num += wi * r.then[name]
                    den += wi
            out[name] = num / den if den > 1e-9 else None
        return out, mu, w

    def output_range(self, name):
        v = [r.then[name] for r in self.rules if name in r.then]
        return (min(v), max(v)) if v else (None, None)


@dataclass
class Smoother:
    """Deadband then rate limit for one output. None in = None out (and the state is forgotten)."""
    deadband: float
    rate: float                # units per second
    value: float | None = None
    target: float | None = None

    def step(self, raw: float | None, dt: float) -> float | None:
        if raw is None:
            self.value = self.target = None
            return None
        if self.value is None:
            self.value = self.target = raw
            return raw
        if abs(raw - self.target) >= self.deadband:
            self.target = raw
        step = self.rate * max(dt, 0.0)
        self.value += max(-step, min(step, self.target - self.value))
        return self.value


@dataclass
class LowPass:
    tau: float
    value: float | None = None

    def step(self, x: float, dt: float) -> float:
        if self.value is None or not math.isfinite(self.value):
            self.value = x
        else:
            a = 1.0 - math.exp(-max(dt, 0.0) / self.tau) if self.tau > 0 else 1.0
            self.value += a * (x - self.value)
        return self.value


@dataclass
class JointScheduler:
    """Rules, filters and smoothers of one joint."""
    name: str
    rules: RuleBase
    bounds: dict               # output -> (lo, hi): clamped here as well as in the hardware
    deadband: dict
    rate: dict
    error_tau: float = 0.2
    err_filter: LowPass = field(init=False)
    smoothers: dict = field(init=False)

    def __post_init__(self):
        self.err_filter = LowPass(self.error_tau)
        self.smoothers = {o: Smoother(self.deadband.get(o, 0.0), self.rate.get(o, INF)) for o in self.bounds}

    def reset(self):
        self.err_filter.value = None
        for s in self.smoothers.values():
            s.value = s.target = None

    def step(self, error_deg: float, speed_deg_s: float, reach_cm: float, dt: float):
        e = self.err_filter.step(abs(error_deg), dt)
        x = dict(error=e, speed=abs(speed_deg_s), reach=reach_cm)
        raw, mu, w = self.rules.evaluate(x)
        out = {}
        for o, (lo, hi) in self.bounds.items():
            r = raw.get(o)
            if r is not None:
                r = min(hi, max(lo, r))
            v = self.smoothers[o].step(r, dt)
            out[o] = None if v is None else min(hi, max(lo, v))
        return dict(inputs=x, mu=mu, weights=w, raw=raw, out=out)
