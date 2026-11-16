"""Scripted demo (J key, or main.py --sim): watch the whole progression without volunteers.

  one person stands alone (calm orbit) -> a second enters and sends a ripple -> a thread
  -> three to seven people make a sparse constellation (with a brief camera dropout
  and a track that is lost and re-acquired under a new id, like real tracking)
  -> people leave one by one -> the first person is alone again (calm) -> empty.

Positions are metres from the centre of the floor, mapped through the calibrated
floor quad and its measured size, so the script behaves the same on any floor
size. Samples arrive at camera rate (15 Hz) with a little jitter.
"""
import math
import random


LOOP_S = 104.0

STAGES = [
    (0.0, 4.0, "empty sky"),
    (4.0, 22.0, "one person alone: calm orbit"),
    (22.0, 34.0, "second person enters: ripple, then a thread"),
    (34.0, 44.0, "third person: ripple, triangle"),
    (44.0, 55.0, "fourth person (+ camera dropout on #2)"),
    (55.0, 70.0, "five to seven people (+ #3 lost and re-acquired)"),
    (70.0, 80.0, "leaving one by one"),
    (80.0, 95.0, "alone again: back to the calm orbit"),
    (95.0, LOOP_S, "empty again"),
]


def _path(t, keys):
    if t < keys[0][0] or t > keys[-1][0]:
        return None
    for (t0, x0, y0), (t1, x1, y1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            a = a * a * (3 - 2 * a)
            return x0 + (x1 - x0) * a, y0 + (y1 - y0) * a
    return keys[-1][1], keys[-1][2]


def layout(half_w, half_h):
    """Standing spots: human-scale spacing (metres), squeezed only if the floor is small."""
    sx = min(1.0, half_w / 1.48)
    sy = min(1.0, half_h / 0.83)
    return dict(S1=(0.0, 0.05), S2=(0.9 * sx, 0.1 * sy), S3=(0.4 * sx, -0.55 * sy),
                S4=(-0.8 * sx, 0.45 * sy), S5=(-1.0 * sx, -0.4 * sy),
                S6=(1.1 * sx, -0.55 * sy), S7=(-0.45 * sx, -0.7 * sy))


def script(t, half_w, half_h):
    ex, ey = half_w + 0.6, half_h + 0.6
    L = layout(half_w, half_h)
    people = {
        "S1": [(4, -ex, 0.1), (7.5, *L["S1"]), (95, *L["S1"]), (99, -ex, 0.2)],
        "S2": [(22, ex, 0.1), (25.5, *L["S2"]), (74, *L["S2"]), (77.5, ex, 0.0)],
        "S3": [(34, L["S3"][0], -ey), (37.5, *L["S3"]), (52.0, *L["S3"])],
        "S3b": [(53.4, *L["S3"]), (71.5, *L["S3"]), (74.5, L["S3"][0] + 0.3, -ey)],   # same person, new track id
        "S4": [(44, -ex * 0.6, ey), (47.5, *L["S4"]), (71, *L["S4"]), (74, -ex, L["S4"][1])],
        "S5": [(55, -ex, -0.4), (58.5, *L["S5"]), (70, *L["S5"]), (73, -ex, -0.5)],
        "S6": [(61, ex, -0.5), (64, *L["S6"]), (70, *L["S6"]), (73, ex, -0.6)],
        "S7": [(62, L["S7"][0], -ey), (65, *L["S7"]), (70.5, *L["S7"]), (73.5, L["S7"][0], -ey)],
    }
    out = {}
    for pid, keys in people.items():
        p = _path(t, keys)
        if p is None:
            continue
        if pid == "S2" and 41.0 <= t < 41.3:        # brief camera dropout (same id)
            continue
        x, y = p
        x += 0.02 * math.sin(t * 0.5 + len(pid))    # people never stand perfectly still
        if abs(x) > half_w or abs(y) > half_h:      # off the floor: ignored
            continue
        out[pid] = (x, y)
    return out


def stage_name(t):
    t = t % LOOP_S
    for a, b, name in STAGES:
        if a <= t < b:
            return name
    return ""


def next_stage_time(t):
    tl = t % LOOP_S
    for a, b, name in STAGES:
        if tl < a:
            return t - tl + a
    return t - tl + LOOP_S


class Sim:
    def __init__(self, seed=3, rate_hz=15.0, jitter_m=0.012):
        self.t = 0.0
        self.rate = rate_hz
        self.jitter = jitter_m
        self.rng = random.Random(seed)
        self._next = 0.0
        self._sample = {}

    def skip(self):
        self.t = next_stage_time(self.t + 0.01)
        self._next = 0.0

    def stage(self):
        return stage_name(self.t)

    def step(self, dt, world):
        """Advance and return {id: projector px} for people on the floor."""
        self.t += dt
        if self.t >= self._next:
            self._next = self.t + 1.0 / self.rate
            half_w, half_h, to_px = floor_frame(world)
            loop = int(self.t // LOOP_S)
            pts = script(self.t % LOOP_S, half_w, half_h)
            # each loop uses fresh ids, like a tracker would
            self._sample = {(f"{pid}.{loop}" if loop else pid):
                            to_px(x + self.rng.gauss(0, self.jitter), y + self.rng.gauss(0, self.jitter))
                            for pid, (x, y) in pts.items()}
        return dict(self._sample)


def floor_frame(world):
    """(half width m, half length m, metres-from-centre -> projector px) on the real floor."""
    W, L = world.floor_size

    def to_px(xm, ym):
        p = world.from_floor((xm + W / 2, ym + L / 2))
        return float(p[0]), float(p[1])

    return W / 2, L / 2, to_px
