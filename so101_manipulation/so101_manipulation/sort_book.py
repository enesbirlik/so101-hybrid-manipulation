"""What the sorting task knows and decides (no ROS): the objects seen on the table, which one is next, which
grasp to try this time, where in a zone it may land, and whose word counts (camera or fingers).

- ObjectTable keeps the /table_objects tracks. A detection counts as SEEN only while its score is good and not
  falling: an occluded sock keeps its last pose with a falling score, which says nothing about the table.
- SortBook keeps the history per object (attempts, drops, what it felt like). Perception may give an object
  a new id after it moved or was hidden, so the history is also found by place (same class, a few cm).
- Every object gets a bounded number of picks and of drops, so a run always ends.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

CUBE, SOCK = "cube", "sock"
LEFT, STILL_THERE, UNKNOWN = "left", "still_there", "unknown"


@dataclass
class Zone:
    kind: str
    xy: np.ndarray          # centre, base_link [m]
    radius: float           # drop points lie within this [m]
    spacing: float          # smallest distance between two objects' centres in it [m]
    pile: bool = False      # full zone: drop on top of what lies there (socks), else refuse (cubes)

    def contains(self, xy, slack=0.02) -> bool:
        return float(np.linalg.norm(np.asarray(xy, float)[:2] - self.xy)) <= self.radius + slack


@dataclass
class Seen:
    """One object as the camera reports it."""
    id: str
    kind: str
    xyz: np.ndarray
    yaw: float
    size: np.ndarray
    score: float
    t: float                                  # receive time, monotonic

    @property
    def xy(self):
        return self.xyz[:2]


class ObjectTable:
    def __init__(self, fresh_score=0.5, fall=0.08, keep_s=20.0):
        self.fresh_score, self.fall, self.keep_s = fresh_score, fall, keep_s
        self.tracks: dict[str, deque] = {}
        self.messages = deque(maxlen=400)     # receive times of whole messages

    def update(self, t, detections):
        """detections: iterable of Seen, all of one message."""
        self.messages.append(t)
        for d in detections:
            self.tracks.setdefault(d.id, deque(maxlen=60)).append(d)
        for k in [k for k, q in self.tracks.items() if t - q[-1].t > self.keep_s]:
            del self.tracks[k]

    def messages_since(self, t0) -> int:
        return sum(1 for t in self.messages if t > t0)

    def good(self, track, since) -> list:
        """Trustworthy observations after `since`: score high enough and not below the recent best."""
        out = []
        for i, d in enumerate(track):
            if d.t <= since or d.score < self.fresh_score:
                continue
            best = max(o.score for o in list(track)[max(0, i - 10):i + 1] if d.t - o.t < 2.0)
            if d.score >= best - self.fall:
                out.append(d)
        return out

    def snapshot(self, since, min_obs=3, max_spread=0.01):
        """{id: Seen} of the objects really seen after `since`, at the median of their observations. An
        object seen but still moving (spread > max_spread) is left out: look a little longer."""
        out = {}
        for k, track in list(self.tracks.items()):
            obs = self.good(track, since)
            if len(obs) < min_obs or not self.messages or obs[-1].t < self.messages[-1] - 1.0:
                continue
            P = np.array([o.xyz for o in obs[-8:]])
            c = np.median(P, axis=0)
            if float(np.max(np.linalg.norm(P[:, :2] - c[:2], axis=1))) > max_spread:
                continue
            last = obs[-1]
            out[k] = Seen(k, last.kind, c, last.yaw, last.size, last.score, last.t)
        return out

    def latest(self, obj_id):
        q = self.tracks.get(obj_id)
        return q[-1] if q else None

    def left_place(self, obj_id, spot, since, hand_xy, now, clear_m=0.12, moved_m=0.04, min_msgs=3) -> str:
        """Has the object left `spot`? Nothing can be said while the hand hides the spot (tags vanish,
        socks keep their old pose), nor without enough camera messages since `since`."""
        spot = np.asarray(spot, float)[:2]
        if hand_xy is None or float(np.linalg.norm(np.asarray(hand_xy, float)[:2] - spot)) < clear_m:
            return UNKNOWN
        if self.messages_since(since) < min_msgs or now - self.messages[-1] > 1.0:
            return UNKNOWN
        track = self.tracks.get(obj_id, ())
        late = [d for d in track if d.t > since]
        good = [d for d in self.good(track, since) if np.linalg.norm(d.xy - spot) < moved_m]
        if len(good) >= min_msgs:
            return STILL_THERE
        # the newest report still puts it there, but with a falling score: hidden, not gone
        if late and late[-1].t >= self.messages[-1] - 1e-6 and np.linalg.norm(late[-1].xy - spot) < moved_m:
            return UNKNOWN
        return LEFT


@dataclass
class History:
    id: str
    kind: str                                  # class by camera when first tried
    xy: np.ndarray
    attempts: int = 0
    drops: int = 0
    used: list = field(default_factory=list)   # names of the grasp variants tried
    felt: str = ""                             # what the fingers said ("" = nothing yet)
    skipped: str = ""                          # why it was given up


class SortBook:
    def __init__(self, zones, max_attempts=3, max_drops=2, match_m=0.04):
        self.zones = {z.kind: z for z in zones}
        self.max_attempts, self.max_drops, self.match_m = max_attempts, max_drops, match_m
        self.items: list[History] = []
        self.placed: list[dict] = []           # {"id", "kind", "xy", "size"}: where this run put things
        self.last = ""                         # id worked on last (a retry stays with it)

    def find(self, obj):
        for h in self.items:
            if h.id == obj.id and h.id:
                return h
        near = [(float(np.linalg.norm(h.xy - obj.xy)), i, h) for i, h in enumerate(self.items) if h.kind == obj.kind]
        near = [n for n in near if n[0] < self.match_m]
        return min(near)[2] if near else None

    def history(self, obj) -> History:
        h = self.find(obj)
        if h is None:
            h = History(obj.id, obj.kind, np.array(obj.xy, float))
            self.items.append(h)
        h.id, h.xy = obj.id, np.array(obj.xy, float)
        return h

    def kind_of(self, obj) -> str:
        """What the object is: as felt, if it has been in the jaws, else what the camera says."""
        for p in self.placed:
            if np.linalg.norm(p["xy"] - obj.xy) < self.match_m:
                return p["kind"]
        h = self.find(obj)
        return h.felt if h is not None and h.felt else obj.kind

    def is_sorted(self, obj) -> bool:
        z = self.zones.get(self.kind_of(obj))
        return z is not None and z.contains(obj.xy)

    def note_place(self, obj_id, kind, xy, size):
        xy = np.array(xy, float)[:2]
        self.placed = [p for p in self.placed if p["id"] != obj_id]
        self.placed.append({"id": obj_id, "kind": kind, "xy": xy, "size": np.array(size, float)})

    def forget_place(self, obj_id):
        self.placed = [p for p in self.placed if p["id"] != obj_id]

    def split(self, snapshot):
        """(to do, sorted, given up) of the objects in a snapshot."""
        todo, done, skipped = [], [], []
        for o in snapshot.values():
            h = self.find(o)
            if self.is_sorted(o):
                done.append(o)
            elif h is not None and (h.skipped or h.attempts >= self.max_attempts or h.drops > self.max_drops):
                h.skipped = h.skipped or (f"{h.attempts} attempts" if h.attempts >= self.max_attempts
                                          else f"dropped {h.drops} times")
                skipped.append(o)
            else:
                todo.append(o)
        return todo, done, skipped

    def next(self, snapshot):
        """The object to pick now, or None: the one being retried first, then the one with most room."""
        todo, _, _ = self.split(snapshot)
        if not todo:
            return None
        for o in todo:
            if o.id == self.last:
                return o

        def room(o):
            d = [float(np.linalg.norm(o.xy - p.xy)) for p in snapshot.values() if p.id != o.id]
            return min(d) if d else 1.0
        return max(todo, key=lambda o: (round(room(o), 2), o.score, o.id))


# --- grasp variants ------------------------------------------------------------------------------------
# (name, closing direction turned by [deg], shift away from the base [m]). The first is the planner's
# choice; a retry takes the next one that has not been tried on this object.

VARIANTS = {
    CUBE: [("best", 0.0, 0.0), ("other faces", 90.0, 0.0), ("5 mm out", 0.0, 0.005), ("5 mm in", 0.0, -0.005)],
    SOCK: [("best", 0.0, 0.0), ("turned 90", 90.0, 0.0), ("12 mm out", 0.0, 0.012), ("turned 45", 45.0, 0.0),
           ("12 mm in", 0.0, -0.012)],
}


def variants_left(kind, used):
    """Variants in the order to try, the ones not yet tried first (then all again: the object may have moved)."""
    vs = VARIANTS.get(kind, VARIANTS[SOCK])
    return [v for v in vs if v[0] not in used] + [v for v in vs if v[0] in used]


def shifted(xy, shift, origin=(0.0388, 0.0)):
    """xy moved by `shift` [m] away from the shoulder_pan axis."""
    xy, o = np.asarray(xy, float)[:2], np.asarray(origin, float)
    u = xy - o
    return xy + u / max(1e-9, float(np.linalg.norm(u))) * shift


def close_yaws(kind, yaw, turn_deg):
    """Closing directions to offer the planner: a cube's two opposite faces (all four for the best grasp), for a
    sock the wanted direction first, then up to 30 deg off it (cloth does not mind)."""
    a = yaw + math.radians(turn_deg)
    if kind == CUBE:
        return [a, a + math.pi]
    return [a + math.radians(d) + k * math.pi for d in (0, 15, -15, 30, -30) for k in (0, 1)]


# --- drop points --------------------------------------------------------------------------------------------

def drop_points(zone: Zone, taken):
    """Points of the zone to put an object down at, best first: free ones (>= spacing from everything in `taken`,
    [xy]) nearest the centre, close to the others so that more fit; for a piling zone the least crowded ones after them. [(xy, free?)]."""
    # the centre and two rings: with spacing <= radius the centre and six round it fit
    pts = [zone.xy.copy()] + [zone.xy + r * np.array([math.cos(a), math.sin(a)]) for r in (zone.radius / 2, zone.radius)
                              for a in np.arange(12) * math.pi / 6]
    T = [np.asarray(t, float)[:2] for t in taken]

    def room(p):
        return min((float(np.linalg.norm(p - t)) for t in T), default=math.inf)
    free = sorted((p for p in pts if room(p) >= zone.spacing), key=lambda p: (round(float(np.linalg.norm(p - zone.xy)), 3), round(room(p), 3)))
    out = [(p, True) for p in free]
    if zone.pile:
        out += [(p, False) for p in sorted((p for p in pts if room(p) < zone.spacing), key=lambda p: -room(p))]
    return out


# --- camera or fingers ---------------------------------------------------------------------------------------

@dataclass
class Verdict:
    held: bool
    kind: str            # cube / sock: which zone it goes to ("" when nothing is held)
    contradiction: bool  # the fingers overruled the camera
    why: str


def judge(camera_kind, feel_label, confidence, grip_held, trust=0.7) -> Verdict:
    """One verdict from the camera's class, the feel of the closing jaws and the standing grip (jaws stopped
    above where empty ones stop, or squeezing current).

    Held: the grip says so and the feel does not confidently say empty; or the feel is confident of an object. The class is the
    fingers' when they are confident, else the camera's."""
    felt = feel_label in (CUBE, SOCK)
    sure = confidence >= trust
    if feel_label == "empty" and sure:
        return Verdict(False, "", False, f"felt empty ({confidence:.2f})")
    if not grip_held and not (felt and sure):
        return Verdict(False, "", False, f"felt {feel_label} ({confidence:.2f}), the standing grip is empty")
    if felt and sure:
        c = feel_label != camera_kind
        return Verdict(True, feel_label, c, f"felt {feel_label} ({confidence:.2f})"
                                            + (f", the camera said {camera_kind}" if c else ""))
    return Verdict(True, camera_kind, False, f"felt {feel_label} ({confidence:.2f}): the camera's {camera_kind} stands")
