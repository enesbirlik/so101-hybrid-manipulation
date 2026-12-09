#!/usr/bin/env python3
"""Dark, video-ready plots (1920x1080 PNG) of so101_gain_bench.py runs: fixed vs fuzzy gains.

    so101_gain_plots.py DAY_DIR --baseline baseline,baseline2_shadow --fuzzy fuzzy_shoulder [--out DIR]

  1_tracking_error.png   shoulder_lift error (reference - measured) during the 0.05 rad/s sweep
  2_lag_by_speed.png     shoulder_lift mean lag per sweep speed
  3_camera_jitter.png    wrist-camera marker jitter per test
  4_gain_timeline.png    shoulder_lift P chosen by the scheduler over the fuzzy run, per test
Reads only files, moves nothing.
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, PAGE = "#191919", "#0b0b0b"
FIGSIZE = (19.2, 10.8)   # inches at 100 dpi; --size changes it
BARE = False             # --bare: no title / subtitle (a video template draws its own)
INK, INK2 = "#efefef", "#9c9c9c"
GRID, AXIS = "#303030", "#474747"
FIXED, FUZZY = "#338ced", "#e76624"     # categorical slots 1 and 2, dark steps (validated)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 22, "axes.titlesize": 34,
    "legend.frameon": False,
    "legend.fontsize": 22, "lines.linewidth": 2.5,
})


def load(path):
    rows = [json.loads(l) for l in open(path)]
    head, rest = rows[0], rows[1:]
    return head, [r for r in rest if r.get("k") == "s"], [r for r in rest if r.get("k") == "f"]


def summary(d):
    p = os.path.join(d, "summary.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def fig(title, subtitle, labels_right=False):
    f, ax = plt.subplots(figsize=FIGSIZE, dpi=100)
    f.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    if BARE:
        f.subplots_adjust(left=0.13, right=0.80 if labels_right else 0.96, top=0.88, bottom=0.12)
    else:
        f.subplots_adjust(left=0.08, right=0.86, top=0.80, bottom=0.16)
        f.text(0.08, 0.925, title, color=INK, fontsize=36, fontweight="bold")
        f.text(0.08, 0.875, subtitle, color=INK2, fontsize=22)
    ax.set_axisbelow(True)
    return f, ax


def tracking_error(day, base, fuzzy, out):
    f, ax = fig("Shoulder tracking error, 0.05 rad/s sweep", labels_right=True, subtitle=
                "reference − measured, shoulder_lift ±12° at mid reach · fixed P 24 vs fuzzy P (16–32)")
    for tag, col, label in ((base, FIXED, "fixed gains"), (fuzzy, FUZZY, "fuzzy gains")):
        head, s, _ = load(os.path.join(day, tag, "sweep_lift_0.05.jsonl"))
        j = head["names"].index("shoulder_lift")
        t = np.array([r["t"] for r in s])
        e = np.degrees([r["ref"][j] - r["fb"][j] for r in s])
        ax.plot(t - t[0], e, color=col, label=label)
        ax.annotate(label, xy=(t[-1] - t[0], e[-200:].mean()), xytext=(10, 0), textcoords="offset points",
                    color=INK, fontsize=22, va="center")
    ax.axhline(0, color=AXIS, linewidth=1.5)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("error [deg]")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    f.savefig(facecolor=SURFACE, fname=os.path.join(out, "1_tracking_error.png"))
    plt.close(f)


def lag_by_speed(day, bases, fuzzy, out):
    speeds = [0.05, 0.1, 0.3]

    def lag(tag):
        r = {x["speed"]: x["lag_mean"] for x in summary(os.path.join(day, tag))
             if x["test"] == "sweep_lift" and "lag_mean" in x}
        return [r.get(s, math.nan) for s in speeds]
    b = np.nanmean([lag(t) for t in bases], axis=0)
    z = lag(fuzzy)
    f, ax = fig("Shoulder lag in slow moves", f"mean lag on the constant-speed parts, shoulder_lift sweep · "
                f"fixed = mean of {len(bases)} runs")
    x = np.arange(len(speeds))
    w = 0.36
    for k, (vals, col, label) in enumerate(((b, FIXED, "fixed gains"), (z, FUZZY, "fuzzy gains"))):
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=label)
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{v:.2f}°", ha="center", va="bottom",
                    color=INK, fontsize=22)
    ax.set_xticks(x, [f"{s} rad/s" for s in speeds])
    ax.set_ylabel("lag [deg]")
    ax.set_ylim(0, max(np.nanmax(b), np.nanmax(z)) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    f.savefig(facecolor=SURFACE, fname=os.path.join(out, "2_lag_by_speed.png"))
    plt.close(f)


def camera_jitter(day, bases, fuzzy, out):
    tests = [("hold_folded", None, "hold\nfolded"), ("hold_look", None, "hold\nLOOK"),
             ("hold_extended", None, "hold\nstretched"), ("sweep_lift", 0.05, "shoulder sweep\n0.05 rad/s"),
             ("sweep_elbow", 0.05, "elbow sweep\n0.05 rad/s"), ("sweep_pan", 0.05, "pan sweep\n0.05 rad/s\n(not scheduled)")]

    def jit(tag):
        rows = summary(os.path.join(day, tag))
        vals = []
        for t, sp, _ in tests:
            v = [r.get("jitter_px_rms", math.nan) for r in rows if r["test"] == t and (sp is None or r.get("speed") == sp)]
            vals.append(v[0] if v else math.nan)
        return vals
    b = np.nanmean([jit(t) for t in bases], axis=0)
    z = jit(fuzzy)
    f, ax = fig("Wrist-camera jitter", "rms of the ArUco marker track after removing its smooth motion · "
                "what the encoders do not see")
    x = np.arange(len(tests))
    w = 0.36
    for k, (vals, col, label) in enumerate(((b, FIXED, "fixed gains"), (z, FUZZY, "fuzzy gains"))):
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=label)
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    color=INK, fontsize=19)
    ax.set_xticks(x, [t[2] for t in tests], fontsize=20)
    ax.set_ylabel("jitter [px rms, 640×360]")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    f.savefig(facecolor=SURFACE, fname=os.path.join(out, "3_camera_jitter.png"))
    plt.close(f)


def gain_timeline(day, fuzzy, out):
    order = ["hold_folded", "hold_look", "hold_extended", "sweep_lift_0.05", "sweep_lift_0.1", "sweep_lift_0.3"]
    names = ["folded", "LOOK", "stretched", "sweep 0.05", "0.1", "0.3"]
    f, ax = fig("Shoulder P chosen by the fuzzy scheduler", labels_right=True, subtitle="20 Hz, per test of the bench run · "
                "fixed gain for comparison: P 24 · limits P 16–32")
    t0 = 0.0
    for test, label in zip(order, names):
        p = os.path.join(day, fuzzy, test + ".jsonl")
        if not os.path.exists(p):
            continue
        _, _, fz = load(p)
        rows = [(r["v"]["t"], r["v"]["joints"]["shoulder_lift"]["P"]) for r in fz
                if "shoulder_lift" in r["v"].get("joints", {})]
        if not rows:
            continue
        t = np.array([a for a, _ in rows])
        pv = np.array([b for _, b in rows])
        tt = t - t[0] + t0
        ax.step(tt, pv, where="post", color=FUZZY, linewidth=3)
        ax.axvspan(t0, tt[-1], color="#ffffff", alpha=0.03 if order.index(test) % 2 else 0.0)
        k = order.index(test)
        ax.text((t0 + tt[-1]) / 2, 33.9 if (BARE and k % 2) else 33.0, label, ha="center", color=INK2,
                fontsize=18 if BARE else 20)
        t0 = tt[-1] + 2.0
    ax.axhline(24, color=FIXED, linewidth=2.5, linestyle="--")
    ax.text(t0, 24, "  fixed 24", color=INK, va="center", fontsize=22)
    ax.text(t0, 30, "  fuzzy P", color=INK, va="center", fontsize=22)
    ax.set_ylim(15, 35.0)
    ax.set_xlabel("time [s] (tests back to back)")
    ax.set_ylabel("P coefficient")
    f.savefig(facecolor=SURFACE, fname=os.path.join(out, "4_gain_timeline.png"))
    plt.close(f)


def main():
    global FIGSIZE, BARE, SURFACE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("day")
    ap.add_argument("--baseline", default="baseline,baseline2_shadow")
    ap.add_argument("--fuzzy", default="fuzzy_shoulder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", default="1920x1080", help="pixels, e.g. 1000x1020 for the Build Log single panel")
    ap.add_argument("--surface", default=SURFACE, help="background colour")
    ap.add_argument("--bare", action="store_true", help="no title / subtitle")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.lower().split("x"))
    FIGSIZE, BARE, SURFACE = (w / 100, h / 100), a.bare, a.surface
    bases = [x for x in a.baseline.split(",") if x]
    out = a.out or os.path.join(a.day, "plots")
    os.makedirs(out, exist_ok=True)
    tracking_error(a.day, bases[0], a.fuzzy, out)
    lag_by_speed(a.day, bases, a.fuzzy, out)
    camera_jitter(a.day, bases, a.fuzzy, out)
    gain_timeline(a.day, a.fuzzy, out)
    print(out)


if __name__ == "__main__":
    main()
