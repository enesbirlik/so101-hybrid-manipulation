"""What the sorting task knows and decides (no ROS): the objects seen on the table, which one is next, which
grasp to try this time, where in a zone it may land, and whose word counts (camera or fingers).

- ObjectTable keeps the /table_objects tracks and tells what was seen from what is only remembered.
- SortBook keeps the history per object (attempts, drops, what it felt like). Perception may give an object
  a new id after it moved or was hidden, so the history is also found by place (same class, a few cm).
- Every object gets a bounded number of picks and of drops, so a run always ends.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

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
    t: float                                  # when the image was taken, monotonic
    second: tuple | None = None               # (xy, yaw) of the second-best grasp (socks)

    @property
    def xy(self):
        return self.xyz[:2]


class Intruder:
    """Somebody at the table? By the camera's word (/table_objects/intruder); no word for stale_s counts as yes."""

    def __init__(self, on=True, stale_s=1.0, clear_s=2.0):
        self.on, self.stale_s, self.clear_s = on, stale_s, clear_s
        self.there, self.heard_t, self.raised_t = True, -math.inf, -math.inf

    def hear(self, there, now):
        quiet = now - self.heard_t > self.stale_s
        self.there, self.heard_t = bool(there), now
        if there or quiet:
            self.raised_t = now                    # the last time the table was not known to be clear

    def why(self, now) -> str:
        """Why nothing may move now, or ''."""
        if not self.on:
            return ""
        if now - self.heard_t > self.stale_s:
            return "no word from the camera whether somebody is at the table"
        return "somebody is at the table" if self.there else ""

    def clear(self, now) -> bool:
        """Nobody there, and that for clear_s."""
        return not self.on or (not self.why(now) and now - self.raised_t >= self.clear_s)

    def since(self, t) -> bool:
        """Was anybody (possibly) there after `t`?"""
        return self.on and self.raised_t > t


class ObjectTable:
    """What the camera has said, by the time of its images (Seen.t), not of its messages: a pose can be a second old
    when it arrives, and an object that is hidden, or seen only in part or in a heap with something new, is repeated for
    up to 30 s with the stamp of its last sighting. So "listed" is not "there", and nothing is known about the table after `clock`, the time of the newest image that was looked at."""

    LOST_S = 1.0        # perception drops what it does not see in plain view for this long (TrackParams.lost_s)

    def __init__(self, min_score=0.2, min_images=3):
        self.min_score, self.min_images = min_score, min_images
        self.tracks: dict[str, deque] = {}    # id -> its sightings, one per image
        self.listed: dict[str, float] = {}    # id -> receive time of the last message that had it
        self.last_message = self.clock = -math.inf

    def update(self, t, image_t, detections):
        """One message, received at `t`, about the image taken at `image_t`. detections: iterable of Seen."""
        self.last_message = t
        for d in detections:
            q = self.tracks.setdefault(d.id, deque(maxlen=60))
            if not q or d.t > q[-1].t + 1e-3:
                q.append(d)
            self.listed[d.id] = t
        self.clock = max(self.clock, image_t)
        for k in [k for k, seen in self.listed.items() if t - seen > 5.0]:
            del self.listed[k], self.tracks[k]

    def sightings(self, obj_id, since) -> list:
        return [d for d in self.tracks.get(obj_id, ()) if d.t > since and d.score >= self.min_score]

    def look(self, since, max_spread=0.01):
        """(seen, unsettled, hidden) of the objects in the newest message, each {id: Seen}: seen in enough images
        after `since`, no two of them (the newest 6) further apart than max_spread [m], at their median; seen, but in too
        few images or still moving; only an old pose."""
        seen, unsettled, hidden = {}, {}, {}
        for k, track in list(self.tracks.items()):
            if self.listed[k] < self.last_message:
                continue
            obs = self.sightings(k, since)[-6:]
            if not obs:
                if track[-1].score >= self.min_score or track[-1].t <= since:
                    hidden[k] = track[-1]
                continue
            P = np.array([o.xyz for o in obs])
            c = np.median(P, axis=0)
            apart = np.max(np.linalg.norm(P[:, None, :2] - P[None, :, :2], axis=2))
            settled = len(obs) >= self.min_images and apart <= max_spread
            (seen if settled else unsettled)[k] = replace(obs[-1], xyz=c if settled else obs[-1].xyz)
        return seen, unsettled, hidden

    def still_at(self, obj_id, spot, since, now, max_age_s, moved_m, raised=-math.inf) -> tuple:
        """(True | False | None = cannot tell yet, why): does the object still lie at `spot`, with the hand over it
        since `since`? By an image from after that; when the hand hides the object, by the last one that showed it,
        if that is not older than max_age_s and nobody was at the table after it (`raised`: the last time)."""
        if now - self.last_message > 1.0:
            return None, "the camera has gone quiet"
        if self.listed.get(obj_id, -math.inf) < self.last_message:
            return False, "it is gone"
        last = self.tracks[obj_id][-1]
        # the best grasp of a sock may change places with the second: one of them has to be where it was
        off = min(float(np.linalg.norm(np.asarray(xy)[:2] - np.asarray(spot, float)[:2]))
                  for xy in [last.xy] + ([last.second[0]] if last.second is not None else []))
        if off > moved_m:
            return False, f"it moved {off * 1000:.0f} mm"
        if last.t > since:
            return True, f"seen there {now - last.t:.1f} s ago"
        if raised > last.t:
            return False, "somebody was at the table after it was last seen"
        if self.clock < max(since, last.t + self.LOST_S) + 0.3:
            return None, "no new image yet"
        if now - last.t > max_age_s:                          # listed all the same: the hand hides it
            return False, f"last seen {now - last.t:.0f} s ago"
        return True, f"behind the hand, seen there {now - last.t:.1f} s ago"

    def left_place(self, obj_id, spot, since, now, moved_m=0.04) -> str:
        """Has the object left `spot`? Judged by images taken after `since` (the hand was away from the spot)."""
        if since is None or now - self.last_message > 1.0 or self.clock < since + 0.3:
            return UNKNOWN
        obs = self.sightings(obj_id, since)
        near = [d for d in obs if np.linalg.norm(d.xy - np.asarray(spot, float)[:2]) < moved_m]
        if near:
            return STILL_THERE if len(near) >= self.min_images else UNKNOWN
        if obs:
            return LEFT                                   # seen somewhere else
        # still listed with an old stamp: hidden, or not given up yet
        return UNKNOWN if self.listed.get(obj_id, -1.0) >= self.last_message else LEFT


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
    unsettled: int = 0                         # looks in a row in which it did not lie still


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
        near = [n for n in near if n[0] < self.reach(obj)]
        return min(near)[2] if near else None

    def reach(self, obj) -> float:
        """How far from its place an object may turn up and still be the same one: the grasp point of a sock moves
        about on it, and lies up to half its length from where the jaws let go."""
        return self.match_m + (0.35 * float(np.max(obj.size[:2])) if obj.kind == SOCK else 0.0)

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
            if np.linalg.norm(p["xy"] - obj.xy) < self.reach(obj):
                return p["kind"]
        h = self.find(obj)
        return h.felt if h is not None and h.felt else obj.kind

    def is_sorted(self, obj) -> bool:
        z = self.zones.get(self.kind_of(obj))
        if z is None:
            return False
        ours = any(p["kind"] == z.kind and np.linalg.norm(p["xy"] - obj.xy) < self.reach(obj) for p in self.placed)
        return ours or z.contains(obj.xy)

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
        """The object to pick now, or None: the one being retried first, then what lies in another kind's zone (it is in
        the way there), then the one with most room."""
        todo, _, _ = self.split(snapshot)
        if not todo:
            return None
        for o in todo:
            if o.id == self.last:
                return o

        def room(o):
            d = [float(np.linalg.norm(o.xy - p.xy)) for p in snapshot.values() if p.id != o.id]
            return min(d) if d else 1.0

        def in_the_way(o):
            return any(z.contains(o.xy) for z in self.zones.values() if z.kind != self.kind_of(o))
        return max(todo, key=lambda o: (in_the_way(o), round(room(o), 2), o.score, o.id))


# --- grasp variants ------------------------------------------------------------------------------------
# (name, closing direction turned by [deg], shift away from the base [m]). The first is the planner's
# choice; a retry takes the next one that has not been tried on this object.

VARIANTS = {
    CUBE: [("best", 0.0, 0.0), ("other faces", 90.0, 0.0), ("5 mm out", 0.0, 0.005), ("5 mm in", 0.0, -0.005)],
    SOCK: [("best", 0.0, 0.0), ("second", 0.0, 0.0), ("turned 90", 90.0, 0.0), ("12 mm out", 0.0, 0.012),
           ("turned 45", 45.0, 0.0), ("12 mm in", 0.0, -0.012)],
}


def variants_left(kind, used, second=False):
    """Variants in the order to try, the ones not yet tried first (then all again: the object may have moved).
    second: the camera offers a second-best grasp ("second" starts from that one)."""
    vs = [v for v in VARIANTS.get(kind, VARIANTS[SOCK]) if second or v[0] != "second"]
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


def judge(camera_kind, feel_label, confidence, grip_held, trust=0.55) -> Verdict:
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
