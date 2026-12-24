#!/usr/bin/env python3
"""Do the thresholds of feel.py hold on the real closes, and does a small trained classifier do better?

    so101_feel_train                 # every session in ~/so101_data/feel -> table, comparison, model.json

One command after so101_feel_collect: replays every recorded close through the threshold classifier, trains a softmax
regression on the same features (numpy, L2) and compares both on closes the classifier has not seen: whole OBJECTS
are left out in turn (a label with one object: its rounds), because ten closes on one sock are not ten socks.
Score per close: right +1, unsure 0, wrong -2. The model is marked usable only if it scores higher AND is not wrong
more often; load_model() returns None otherwise, so the thresholds stay in charge. Mock sessions are skipped."""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from .feel import LABELS, UNSURE, FeelParams, GripFeel

FEEL_DIR = os.path.expanduser("~/so101_data/feel")
MODEL_FILE = os.path.join(FEEL_DIR, "model.json")
KEYS = ("follow", "stop_deg", "yield_deg", "end_deg", "peak_deg", "firm", "work", "load_rise_pct", "current_rise_ma")
SHOWN = ("follow", "onset_deg", "stop_deg", "yield_deg", "end_deg", "peak_deg", "load_ratio", "current_rise_ma", "baseline_deg")
MIN_P = 0.6                          # below this the model says "unsure"
MIN_CLOSES, MIN_GROUPS = 8, 2        # per label, before a model may be used at all


class FeelModel:
    def __init__(self, labels, mean, std, weights):
        self.labels, self.mean, self.std, self.w = list(labels), np.asarray(mean), np.asarray(std), np.asarray(weights)

    @staticmethod
    def vector(f):
        v = np.array([float(f.get(k, math.nan)) for k in KEYS])
        return v

    @classmethod
    def fit(cls, feats, labels, l2=0.05, steps=3000, rate=0.3):
        names = [lb for lb in LABELS if lb in set(labels)]
        X = np.array([cls.vector(f) for f in feats])
        mean = np.nan_to_num(np.nanmean(np.where(np.isfinite(X).any(0), X, 0.0), axis=0))
        std = np.nan_to_num(np.nanstd(np.where(np.isfinite(X).any(0), X, 0.0), axis=0))
        std[std < 1e-6] = 1.0
        Z = np.column_stack([np.nan_to_num((X - mean) / std), np.ones(len(X))])
        Y = np.array([[lb == n for n in names] for lb in labels], float)
        c = (1 / Y.sum(0)) @ Y.T          # every label weighs the same, however many closes it has
        W = np.zeros((Z.shape[1], len(names)))
        for _ in range(steps):
            G = Z.T @ ((cls._softmax(Z @ W) - Y) * c[:, None]) / c.sum()
            G[:-1] += l2 * W[:-1]
            W -= rate * G
        return cls(names, mean, std, W)

    @staticmethod
    def _softmax(s):
        e = np.exp(s - s.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, f):
        z = np.append(np.clip(np.nan_to_num((self.vector(f) - self.mean) / self.std), -5, 5), 1.0)
        p = self._softmax((z @ self.w)[None])[0]
        k = int(p.argmax())
        return (self.labels[k] if p[k] >= MIN_P else UNSURE), float(p[k])

    def to_json(self):
        return dict(keys=list(KEYS), labels=self.labels, mean=self.mean.tolist(), std=self.std.tolist(), weights=self.w.tolist())


def load_model(path=MODEL_FILE):
    """The trained classifier, or None: no file, other features, or it did not beat the thresholds."""
    try:
        with open(os.path.expanduser(path)) as f:
            d = json.load(f)
        if not d["beats_thresholds"] or tuple(d["keys"]) != KEYS:
            return None
        return FeelModel(d["labels"], d["mean"], d["std"], d["weights"])
    except (OSError, ValueError, KeyError):
        return None


def load_closes(root=FEEL_DIR, mock=False):
    """[{label, object, round, session, rows}] of every close_*.npz under `root` (real ones, or the mock ones)."""
    out = []
    for folder, _, files in sorted(os.walk(os.path.expanduser(root))):
        for name in sorted(files):
            if name.startswith("close_") and name.endswith(".npz"):
                d = np.load(os.path.join(folder, name))
                m = json.loads(str(d["meta"]))
                if bool(m.get("mock")) == mock and m["label"] in LABELS:
                    out.append(dict(m, session=os.path.basename(folder), file=os.path.join(folder, name), rows=d["samples"]))
    return out


def replay(rows, params: dict | None = None, model=None):
    feel = GripFeel(FeelParams(**(params or {})), model)
    for r in rows:
        feel.update(*(float(v) for v in r))
    return feel.result()


def score(truth, said):
    return 0 if said == UNSURE else 1 if said == truth else -2


def groups_of(closes):
    """what is left out together: the object, or the round for a label with a single object (empty jaws)"""
    objects = defaultdict(set)
    for c in closes:
        objects[c["label"]].add(c["object"])
    return [f"{c['label']}/{c['object']}" if len(objects[c["label"]]) > 1 else
            f"{c['label']}/{c['object']}/{c['session']}/{c['round']}" for c in closes]


def cross_validate(feats, labels, groups):
    """The model's label for every close, trained without that close's group."""
    said = [UNSURE] * len(labels)
    for g in sorted(set(groups)):
        train = [k for k in range(len(labels)) if groups[k] != g]
        if len({labels[k] for k in train}) < 2:
            continue
        m = FeelModel.fit([feats[k] for k in train], [labels[k] for k in train])
        for k in range(len(labels)):
            if groups[k] == g:
                said[k] = m.predict(feats[k])[0]
    return said


def compare(closes, params=None):
    """-> dict with both classifiers' answers and whether the model may be used."""
    res = [replay(c["rows"], params) for c in closes]
    labels, groups = [c["label"] for c in closes], groups_of(closes)
    # a curve feel.py refuses to judge never reaches the model either
    fit = [k for k, r in enumerate(res) if "follow" in r.features and not GripFeel(FeelParams(**(params or {})))._distrust(r.features)]
    said_t, said_m = [r.label for r in res], [UNSURE] * len(res)
    for k, s in zip(fit, cross_validate([res[k].features for k in fit], [labels[k] for k in fit], [groups[k] for k in fit])):
        said_m[k] = s
    wrong = {n: sum(score(a, b) < 0 for a, b in zip(labels, s)) for n, s in (("thresholds", said_t), ("model", said_m))}
    total = {n: sum(score(a, b) for a, b in zip(labels, s)) for n, s in (("thresholds", said_t), ("model", said_m))}
    short = [lb for lb in LABELS if labels.count(lb) < MIN_CLOSES or len({g for g, x in zip(groups, labels) if x == lb}) < MIN_GROUPS]
    return dict(labels=labels, groups=groups, results=res, fit=fit, thresholds=said_t, model=said_m, wrong=wrong, score=total,
                too_little=short, beats=not short and total["model"] > total["thresholds"] and wrong["model"] <= wrong["thresholds"])


def table(labels, said):
    names = [*LABELS, UNSURE]
    out = ["  true \\ said " + "".join(f"{n:>8}" for n in names)]
    out += [f"  {a:12}" + "".join(f"{sum(x == a and y == b for x, y in zip(labels, said)):8}" for b in names) for a in LABELS if a in labels]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=FEEL_DIR)
    ap.add_argument("--out", default=None, help="model file (default: model.json in --data)")
    ap.add_argument("--mock", action="store_true", help="use the mock sessions instead (to try the command; the model is never marked usable)")
    a = ap.parse_args()
    closes = load_closes(a.data, a.mock)
    if not closes:
        raise SystemExit(f"no {'mock' if a.mock else 'real'} closes in {a.data}: run so101_feel_collect first")
    r = compare(closes)
    print(f"{len(closes)} closes, {len(set(r['groups']))} groups\n\nfeature: median (min .. max)")
    for key in SHOWN:
        row = []
        for lb in LABELS:
            v = [x.features.get(key, math.nan) for x, y in zip(r["results"], r["labels"]) if y == lb]
            v = [x for x in v if math.isfinite(x)]
            row.append(f"{lb} {np.median(v):6.2f} ({min(v):.2f} .. {max(v):.2f})" if v else f"{lb} -")
        print(f"  {key:16} " + "   ".join(row))
    for name in ("thresholds", "model"):
        note = "" if name == "thresholds" else ", objects left out in turn"
        print(f"\n{name}: score {r['score'][name]} of {len(closes)}, wrong {r['wrong'][name]}{note}\n{table(r['labels'], r[name])}")
    for c, x, m in zip(closes, r["results"], r["model"]):
        if x.label != c["label"]:
            print(f"  thresholds missed {os.path.relpath(c['file'], os.path.expanduser(a.data))}: {c['label']} "
                  f"({c['object']}) -> {x.label}: {x.why}")
    usable = r["beats"] and not a.mock
    if r["too_little"]:
        print(f"\ntoo little data for a model: {', '.join(r['too_little'])} (each label needs {MIN_CLOSES} closes in {MIN_GROUPS} groups)")
    if len(r["fit"]) and len({r["labels"][k] for k in r["fit"]}) > 1:
        m = FeelModel.fit([r["results"][k].features for k in r["fit"]], [r["labels"][k] for k in r["fit"]])
        out = os.path.expanduser(a.out or os.path.join(a.data, "model.json"))
        with open(out, "w") as f:
            json.dump(dict(m.to_json(), beats_thresholds=bool(usable), closes=len(closes), mock=a.mock, score=r["score"], wrong=r["wrong"]), f, indent=1)
        print(f"\n{out}: " + ("the model is used from now on" if usable else "kept for reference, the THRESHOLDS stay in use"))


if __name__ == "__main__":
    main()
