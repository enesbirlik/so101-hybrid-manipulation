#!/usr/bin/env python3
"""Fit servo_model.ServoParams per joint to recorded sweeps; report model vs ideal on held-out sweeps.

  fit_servo_model.py --out ~/so101_data/sim/servo_params.json
Train: 0.05 and 0.3 rad/s sweeps of 2026-12-09 (no host friction offset). Test: the 0.1 rad/s sweeps.
"""
import argparse, json, os
import numpy as np
from scipy.optimize import minimize
from servo_model import IDEAL, ServoParams, arm_for, load_sweep, metrics, simulate

D = os.path.expanduser("~/so101_data/gains/20261209/baseline")
SWEEPS = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow"}
GRAVITY = {"shoulder_lift", "elbow_flex"}


def runs(joint, speeds):
    out = []
    for sp in speeds:
        meta, names, t, ref, fb = load_sweep(os.path.join(D, f"sweep_{SWEEPS[joint]}_{sp}.jsonl"))
        j = names.index(joint)
        out.append((ref[:, j], fb[:, j], arm_for(joint, names, fb)))
    return out


def unpack(v, joint, delay):
    kp, vmax, base, k, kin, sag = v
    if joint not in GRAVITY:
        k, sag = 0.0, 0.0
    return ServoParams(kp=abs(kp), vmax=abs(vmax), base=max(0.5, base), k=k, kinetic=min(0.95, abs(kin)),
                       delay=delay, sag=sag)


def cost(v, joint, delay, data):
    p = unpack(v, joint, delay)
    c = 0.0
    for ref, fb, arm in data:
        s = simulate(p, ref, arm, x0=fb[0])
        c += float(np.mean((s - fb) ** 2))
    return np.degrees(np.sqrt(c / len(data)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/so101_data/sim/servo_params.json"))
    a = ap.parse_args()
    result = {}
    for joint in SWEEPS:
        train, test = runs(joint, ["0.05", "0.3"]), runs(joint, ["0.1"])
        best = None
        for delay in (0, 1, 2, 3):
            x0 = [20.0, 3.0, 6.0, 1.0, 0.3, 0.5]
            r = minimize(cost, x0, args=(joint, delay, train), method="Nelder-Mead",
                         options=dict(maxiter=600, xatol=1e-3, fatol=1e-4))
            if best is None or r.fun < best[0]:
                best = (r.fun, delay, r.x)
        p = unpack(best[2], joint, best[1])
        ref, fb, arm = test[0]
        mm = metrics(ref, fb, simulate(p, ref, arm, x0=fb[0]))
        mi = metrics(ref, fb, simulate(IDEAL, ref, arm, x0=fb[0]))
        result[joint] = dict(params={k: round(float(v), 4) for k, v in p.as_dict().items()},
                             train_rms_deg=round(float(best[0]), 3),
                             test_model={k: round(v, 3) for k, v in mm.items()},
                             test_ideal={k: round(v, 3) for k, v in mi.items()})
        print(joint, json.dumps(result[joint]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
