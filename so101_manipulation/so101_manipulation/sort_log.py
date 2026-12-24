"""JSONL log of a sorting run (one line per attempt, plus run_start / placed_check / run_end) and its summary."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict

RUNS_DIR = os.path.expanduser("~/so101_data/touch_sort/runs")
OUTCOMES = ("sorted", "dry", "miss", "lost_in_lift", "dropped", "contact", "unconfirmed", "unreachable", "intruder",
            "place_failed", "canceled", "error")


def clean(v):
    """JSON without NaN (not valid JSON) and without numpy types."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)) or type(v).__name__ == "ndarray":
        return [clean(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, (str, int)):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return round(f, 4) if math.isfinite(f) else None


class RunLog:
    def __init__(self, directory=RUNS_DIR, **header):
        os.makedirs(directory, exist_ok=True)
        base = os.path.join(directory, time.strftime("%Y%m%d_%H%M%S"))
        self.path, k = base + ".jsonl", 1
        while os.path.exists(self.path):
            k += 1
            self.path = f"{base}_{k}.jsonl"
        self.n, self.t0, self.ended = 0, time.time(), False
        self.write("run_start", **header)

    def write(self, kind, **fields):
        row = {"type": kind, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "t_s": time.time() - self.t0}
        if kind == "attempt":
            self.n += 1
            row["n"] = self.n
        row.update(fields)
        with open(self.path, "a") as f:            # opened per line: a crash loses nothing
            f.write(json.dumps(clean(row)) + "\n")

    def end(self, **fields):
        if not self.ended:
            self.ended = True
            self.write("run_end", **fields)


def read(path):
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass                               # a line cut off by a crash
    return rows


def runs(directory=RUNS_DIR):
    """Paths of the run logs, oldest first (the closing curves next to them are not runs)."""
    names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
    return [os.path.join(directory, n) for n in names if n.endswith(".jsonl") and not n.endswith("_curves.jsonl")]


def summarise(rows) -> dict:
    att = [r for r in rows if r["type"] == "attempt"]
    end = next((r for r in rows if r["type"] == "run_end"), None)
    picks = [r for r in att if r.get("label")]
    confusion = Counter((r.get("class_camera"), r["label"]) for r in picks)
    per = defaultdict(list)
    for r in att:
        per[r["object"]].append(r["outcome"])
    good = [r for r in att if r["outcome"] in ("sorted", "dry")]
    return {"attempts": len(att), "outcomes": dict(Counter(r["outcome"] for r in att)), "objects": dict(per),
            "sorted": len(good), "first_try": sum(1 for o in per.values() if o[0] in ("sorted", "dry")),
            "contradictions": sum(1 for r in att if r.get("contradiction")),
            "confusion": {f"{a} -> {b}": n for (a, b), n in sorted(confusion.items(), key=str)},
            "mean_s": sum(r["duration_s"] for r in good) / len(good) if good else None,
            "intruder_stops": dict(Counter(r["phase"] for r in rows if r["type"] == "intruder_stop")),
            "run_s": rows[-1]["t_s"] if rows else 0.0, "end": None if end is None else end.get("result"),
            "skipped": [] if end is None else end.get("skipped", [])}


def text(rows) -> str:
    s = summarise(rows)
    h = rows[0] if rows else {}
    out = [f"run {h.get('time', '?')}{' MOCK' if h.get('mock') else ''}{' DRY' if h.get('dry') else ''}: "
           f"{s['end'] or 'no run_end (stopped or crashed)'} after {s['run_s']:.0f} s",
           f"{'n':>3} {'object':10} {'camera':6} {'felt':12} {'grasp':12} {'outcome':12} {'zone':5} {'s':>5}  message"]
    for r in rows:
        if r["type"] != "attempt":
            continue
        felt = "-" if not r.get("label_feel") else f"{r['label_feel']} {r.get('confidence') or 0:.2f}"
        out.append(f"{r['n']:>3} {r['object']:10} {r.get('class_camera') or '-':6} {felt + ('!' if r.get('contradiction') else ''):12} "
                   f"{r.get('variant') or '-':12} {r['outcome']:12} {r.get('zone') or '-':5} {r['duration_s']:5.1f}  "
                   f"{(r.get('message') or '')[:90]}")
    out.append(f"{s['sorted']} sorted in {s['attempts']} attempts, {s['first_try']} at the first try; "
               + ", ".join(f"{k} {v}" for k, v in s["outcomes"].items()))
    if s["intruder_stops"]:
        out.append(f"stopped {sum(s['intruder_stops'].values())} times because somebody was at the table: "
                   + ", ".join(f"{k} {v}" for k, v in s["intruder_stops"].items()))
    if s["mean_s"] is not None:
        out.append(f"{s['mean_s']:.1f} s per sorted object")
    if s["confusion"]:
        out.append("camera -> used: " + ", ".join(f"{k}: {v}" for k, v in s["confusion"].items())
                   + f" ({s['contradictions']} overruled by touch)")
    for k in s["skipped"]:
        out.append(f"given up: {k['id']} ({k['why']})")
    return "\n".join(out)
