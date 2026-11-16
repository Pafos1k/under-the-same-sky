"""People, links and the rules that connect them. Independent of visuals,
so every scene shares exactly the same behaviour.

Progression:
  arrival  -> a person's track is stable inside the floor: their orbit blooms and
              ONE soft ripple goes out in their colour (never again for brief
              tracking dropouts or re-acquired tracks)
  ripple   -> when it reaches someone else's orbit, that orbit brightens briefly
  thread   -> two arrived people who stay near each other get a thread, with one
              small pulse each way; more people make a sparse constellation
  calm     -> when the others leave, the last person eases back to a quiet orbit
All distances are metres on the real floor (converted with the measured size).
"""
import math
import random

import numpy as np

import config


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class Person:
    def __init__(self, pid, pos, t, color=0):
        self.id = pid
        self.target = np.array(pos, np.float32)
        self.pos = self.target.copy()
        self.prev = self.pos.copy()
        self.speed = 0.0            # m/s, smoothed
        self.born = t
        self.presence = 0.0         # 0..1 fade in/out
        self.alive = True
        self.missing_t = 0.0        # seconds without a detection (grace before leaving)
        self.arrived = False        # stable inside the floor -> orbit + ripple
        self.arrival_t = None
        self.flash = 0.0            # brief brightening when a pulse arrives
        self.respond = 0.0          # brief brightening when someone's ripple reaches them
        self.energy = 0.0           # smoothed "connectedness" (brightness only, never speed)
        self.seed = random.random() * 1000
        self.links = 0
        self.charge = 0.0           # anticipation while a link is charging
        self.color = color          # index into the accent palette, fixed while tracked
        self.trail = []             # [pos, born, drift] stardust left behind
        self.walked = 0.0
        self.scale = None           # local projector px per metre at this person's feet
        self.size_k = 1.0           # taught ring size here (teach mode), blended between spots

    def age(self, t):
        return t - self.born

    def open_amount(self, t):
        """0..1 how far the orbit has bloomed (starts at arrival)."""
        if not self.arrived:
            return 0.0
        return ease_out((t - self.arrival_t) / config.PEOPLE["bloom_time_s"])


class Pulse:
    """A small comet travelling along a link. forward: a -> b (sent by a)."""
    __slots__ = ("s", "forward")

    def __init__(self, forward):
        self.s = 0.0
        self.forward = forward


class Link:
    def __init__(self, a, b, t):
        self.a, self.b = a, b
        self.state = "charging"      # charging -> active -> dissolving
        self.charge = 0.0
        self.grow = 0.0
        self.fade = 1.0
        self.born = t
        self.pulses = []
        self.next_pulse = math.inf
        self.forward_next = True
        self.frozen = None           # last endpoints, used if a person disappears
        self.out_time = 0.0
        self.seed = random.random() * 1000


class Ripple:
    def __init__(self, src, origin, color, t):
        self.src = src
        self.origin = np.array(origin, np.float32)
        self.color = color
        self.t0 = t
        self.hit = set()


class Spark:
    __slots__ = ("pos", "vel", "life", "max_life", "k", "color")

    def __init__(self, pos, vel, life, k, color=None):
        self.pos = np.array(pos, np.float32)
        self.vel = np.array(vel, np.float32)
        self.life = life
        self.max_life = life
        self.k = k
        self.color = color


def link_key(a, b):
    return (a, b) if str(a) < str(b) else (b, a)


def point_in_quad(p, quad):
    """Convex polygon (any winding, any number of corners)."""
    sign = 0
    n = len(quad)
    for i in range(n):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % n]
        c = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
        if abs(c) < 1e-9:
            continue
        s = 1 if c > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False
    return True


class World:
    def __init__(self):
        self.people = {}
        self.links = {}
        self.sparks = []
        self.memory = []           # [pos, born] lingering stars
        self.ripples = []
        self.ghosts = []           # recently departed: dict(pos, color, t) for re-acquired tracks
        self.triangles = {}        # frozenset(ids) -> time it closed
        self.events = []           # ("arrive"|"ripple_hit"|"link"|"triangle"|"prompt"|"rejoin", data)
        self.prompt = None
        self.prompts_on = config.PROMPTS["enabled"]
        self._prompt_next = config.PROMPTS["first_after_s"]
        self._prompt_order = []
        self.t = 0.0
        self.ppm = 300.0           # projector pixels per metre (average; see local_ppm)
        self.rect = (0, 0, 1280, 720)
        self.quad = None
        self.size_at = None        # optional callable(pos) -> ring size factor (teach mode)
        self.Hf = np.diag([1 / 300.0, 1 / 300.0, 1.0])
        self.Hfi = np.linalg.inv(self.Hf)
        self.floor_size = (1280 / 300.0, 720 / 300.0)

    def set_geometry(self, rect, width_m, length_m=None, quad=None, floor_quad=None):
        """rect: bounding box of the active area (projector px); quad: the visible floor mask
        (TL, TR, BR, BL); floor_quad: the measured rectangle's corners in projector px (may lie
        beyond the screen), else the mask is the measured rectangle. width_m / length_m: its
        real size. Every distance and size uses this floor map, so an angled (keystoned)
        projection still gives round, same-size rings and true distances."""
        self.rect = rect
        self.quad = quad
        x, y, w, h = rect
        fq = floor_quad if floor_quad is not None else (
            quad if quad is not None else [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        fq = np.array(fq, np.float64)
        wpx = 0.5 * (np.linalg.norm(fq[1] - fq[0]) + np.linalg.norm(fq[2] - fq[3]))
        hpx = 0.5 * (np.linalg.norm(fq[3] - fq[0]) + np.linalg.norm(fq[2] - fq[1]))
        W = max(float(width_m), 0.1)
        L = float(length_m) if length_m else W * hpx / max(wpx, 1)
        self.floor_size = (W, L)
        import cv2
        dst = np.float32([[0, 0], [W, 0], [W, L], [0, L]])
        self.Hf = cv2.getPerspectiveTransform(np.float32(fq), dst).astype(np.float64)   # px -> metres
        self.Hfi = np.linalg.inv(self.Hf)                                                # metres -> px
        c = fq.mean(0)
        self.ppm = float(self.local_ppm(c))

    @staticmethod
    def _apply(Hm, p):
        x, y = float(p[0]), float(p[1])
        d = Hm[2, 0] * x + Hm[2, 1] * y + Hm[2, 2]
        return np.array([(Hm[0, 0] * x + Hm[0, 1] * y + Hm[0, 2]) / d,
                         (Hm[1, 0] * x + Hm[1, 1] * y + Hm[1, 2]) / d])

    def to_floor(self, p):
        """projector px -> metres on the real floor"""
        return self._apply(self.Hf, p)

    def from_floor(self, m):
        """metres on the real floor -> projector px"""
        return self._apply(self.Hfi, m)

    def from_floor_many(self, ms):
        """Nx2 floor metres -> list of projector (x, y) floats (vectorised)."""
        m = np.asarray(ms, np.float64)
        Hm = self.Hfi
        d = Hm[2, 0] * m[:, 0] + Hm[2, 1] * m[:, 1] + Hm[2, 2]
        x = (Hm[0, 0] * m[:, 0] + Hm[0, 1] * m[:, 1] + Hm[0, 2]) / d
        y = (Hm[1, 0] * m[:, 0] + Hm[1, 1] * m[:, 1] + Hm[1, 2]) / d
        return list(zip(x.tolist(), y.tolist()))

    def floor_circle(self, center_px, r_m, a0=0.0, a1=math.tau, n=48):
        """A true circle (or arc) on the real floor, as projector points."""
        c = self.to_floor(center_px)
        ang = np.linspace(a0, a1, n)
        return self.from_floor_many(np.stack([c[0] + r_m * np.cos(ang), c[1] + r_m * np.sin(ang)], 1))

    def local_ppm(self, p):
        """projector pixels per real metre around point p (bigger where the projection is denser)"""
        f = self.to_floor(p)
        a = self.from_floor(f)
        bx = self.from_floor(f + (0.1, 0.0))
        by = self.from_floor(f + (0.0, 0.1))
        return math.sqrt(max(np.linalg.norm(bx - a), 1e-6) * max(np.linalg.norm(by - a), 1e-6)) / 0.1

    def dist_m(self, pa, pb):
        return float(np.linalg.norm(self.to_floor(pa) - self.to_floor(pb)))

    def inside(self, pos):  # noqa: E301
        if self.quad is not None:
            return point_in_quad(pos, self.quad)
        x, y, w, h = self.rect
        return x <= pos[0] <= x + w and y <= pos[1] <= y + h

    # -- identity --------------------------------------------------------
    def _free_color(self):
        used = {p.color for p in self.people.values()}
        used |= {g["color"] for g in self.ghosts}
        n = len(config.PEOPLE["accents"])
        for i in range(n):
            if i not in used:
                return i
        used_live = {p.color for p in self.people.values() if p.alive}
        free = [i for i in range(n) if i not in used_live]
        return free[0] if free else random.randrange(n)

    def _rekey(self, old, new):
        """A re-acquired track keeps the same person (colour, orbit, threads)."""
        p = self.people.pop(old)
        p.id = new
        self.people[new] = p
        relinked = {}
        for key, lk in self.links.items():
            if old in key:
                a, b = (new if lk.a == old else lk.a), (new if lk.b == old else lk.b)
                lk.a, lk.b = link_key(a, b)
                relinked[(lk.a, lk.b)] = lk
            else:
                relinked[key] = lk
        self.links = relinked
        self.triangles = {frozenset(new if i == old else i for i in tri): tt for tri, tt in self.triangles.items()}
        for r in self.ripples:
            if r.src == old:
                r.src = new
            if old in r.hit:
                r.hit.add(new)
        if self.prompt and old in self.prompt["key"]:
            a, b = self.prompt["key"]
            self.prompt["key"] = link_key(new if a == old else a, new if b == old else b)
        return p

    def _reacquire(self, pid, pos, inputs):
        """Find who a brand-new track id really is, if anyone."""
        P = config.PEOPLE
        r_m = P["rejoin_radius_m"]
        best, bd = None, r_m
        for oid, p in self.people.items():
            if oid not in inputs:                          # someone not seen this frame
                d = self.dist_m(p.pos, pos)
                if d < bd:
                    best, bd = oid, d
        if best is not None:
            p = self._rekey(best, pid)
            p.alive = True
            self.events.append(("rejoin", pid))
            return p
        for gi, g in enumerate(self.ghosts):              # someone who already faded out
            if self.t - g["t"] < P["rejoin_s"] and self.dist_m(g["pos"], pos) < r_m:
                del self.ghosts[gi]
                for r in self.ripples:                    # their own wave is still theirs
                    if r.src == g["id"]:
                        r.src = pid
                p = Person(pid, pos, self.t, g["color"])
                if g["arrived"]:
                    p.arrived, p.arrival_t = True, self.t - 10.0     # orbit already open, no ripple
                self.people[pid] = p
                self.events.append(("rejoin", pid))
                return p
        return None

    # -- update ----------------------------------------------------------
    def update(self, dt, inputs):
        """inputs: {id: (x, y)} positions (projector px) of people present now."""
        self.t += dt
        t = self.t
        P, L = config.PEOPLE, config.LINKS
        for pid, pos in inputs.items():
            pos = np.array(pos, np.float32)
            p = self.people.get(pid)
            if p is None:
                p = self._reacquire(pid, pos, inputs)
                if p is None:
                    p = self.people[pid] = Person(pid, pos, t, self._free_color())
                    self.events.append(("enter", pid))
            p.target[:] = pos
            p.missing_t = 0.0
            p.alive = True

        follow = 1 - math.exp(-dt / max(P["follow_time_s"], 1e-3))
        for pid, p in list(self.people.items()):
            if pid not in inputs:
                p.missing_t += dt
                if p.missing_t > P["dropout_grace_s"]:
                    p.alive = False
            p.prev[:] = p.pos
            p.pos += (p.target - p.pos) * follow
            step_m = self.dist_m(p.pos, p.prev)
            sc = self.local_ppm(p.pos)
            p.scale = sc if p.scale is None else p.scale + (sc - p.scale) * min(1.0, dt * 6)
            if self.size_at is not None:
                p.size_k += (self.size_at(p.pos) - p.size_k) * min(1.0, dt * 4)
            p.speed += (step_m / max(dt, 1e-4) - p.speed) * min(1.0, dt * 8)
            if p.alive:
                p.presence = min(1.0, p.presence + dt / P["bloom_time_s"])
                if p.missing_t == 0:
                    self._trail(p, step_m)
                if (not p.arrived and p.missing_t == 0 and t - p.born >= P["arrival_stable_s"]
                        and self.inside(p.pos)):
                    self._arrive(p)
            else:
                p.presence -= dt / P["fade_time_s"]
            p.trail = [g for g in p.trail if t - g[1] < P["trail_life_s"]]
            p.flash = max(0.0, p.flash - dt / 0.7)
            p.respond = max(0.0, p.respond - dt / P["respond_s"])
            target = 0.15 * min(p.links, 2)
            p.energy += (target - p.energy) * min(1.0, dt / P["calm_ease_s"])
            if p.presence <= 0 and not p.trail:
                self.ghosts.append(dict(id=pid, pos=p.pos.copy(), color=p.color, t=t, arrived=p.arrived))
                del self.people[pid]
        self.ghosts = [g for g in self.ghosts if t - g["t"] < P["rejoin_s"]]

        self._update_ripples()
        self._update_links(dt, L)
        self._update_triangles()
        self._update_prompt(dt)
        self._update_sparks(dt)

    def _arrive(self, p):
        p.arrived = True
        p.arrival_t = self.t
        self.events.append(("arrive", p.id))
        if config.RIPPLE["enabled"]:
            self.ripples.append(Ripple(p.id, p.pos.copy(), p.color, self.t))

    def _update_ripples(self):
        R = config.RIPPLE
        ring_m = config.PEOPLE["ring_radius_m"]
        keep = []
        for r in self.ripples:
            radius_m = (self.t - r.t0) * R["speed_m_s"]
            if radius_m > R["max_radius_m"]:
                continue
            keep.append(r)
            for pid, p in self.people.items():
                if pid == r.src or pid in r.hit or not p.arrived or not p.alive:
                    continue
                d_m = self.dist_m(p.pos, r.origin) - ring_m
                if radius_m >= d_m:
                    r.hit.add(pid)
                    p.respond = 1.0                 # brighten, never recolour
                    self.events.append(("ripple_hit", pid))
        self.ripples = keep

    def ripple_radius_m(self, r):
        return (self.t - r.t0) * config.RIPPLE["speed_m_s"]

    def _trail(self, p, step_m):
        P = config.PEOPLE
        if P["trail_step_m"] <= 0:
            return
        p.walked += step_m
        while p.walked >= P["trail_step_m"]:
            p.walked -= P["trail_step_m"]
            sc = p.scale or self.ppm
            r = P["ring_radius_m"] * sc * 0.5
            off = np.array([random.uniform(-r, r), random.uniform(-r, r)], np.float32)
            drift = np.array([random.uniform(-1, 1), random.uniform(-1, 1)], np.float32) * 0.04 * sc
            p.trail.append([p.pos + off, self.t, drift])
        if len(p.trail) > 60:
            p.trail = p.trail[-60:]

    # -- links -----------------------------------------------------------
    def _dist_m(self, a, b):
        return self.dist_m(a.pos, b.pos)

    def _update_links(self, dt, L):
        t = self.t
        P = config.PEOPLE
        people = [p for p in self.people.values()
                  if p.alive and p.presence > 0.3 and p.arrived and t - p.arrival_t >= L["after_arrival_s"]]
        ids = {p.id for p in people}
        present = {pid for pid, p in self.people.items() if p.alive}
        counts = {p.id: 0 for p in people}
        active = 0
        for (a, b), lk in self.links.items():
            if lk.state == "active":
                counts[a] = counts.get(a, 0) + 1
                counts[b] = counts.get(b, 0) + 1
                active += 1

        for key, lk in list(self.links.items()):
            a, b = key
            pa, pb = self.people.get(a), self.people.get(b)
            if pa is not None and pb is not None:
                lk.frozen = (pa.pos.copy(), pb.pos.copy())
            if lk.state == "dissolving":
                continue
            gone = a not in present or b not in present
            far = gone or self._dist_m(pa, pb) > (
                L["break_distance_m"] if lk.state == "active" else L["link_distance_m"])
            if lk.state == "active":
                lk.out_time = lk.out_time + dt if far else 0.0
                if gone or lk.out_time > L["break_grace_s"]:
                    if lk.frozen is None:
                        del self.links[key]
                    else:
                        self._dissolve(lk)
                    counts[a] = counts.get(a, 1) - 1
                    counts[b] = counts.get(b, 1) - 1
                    active -= 1
            elif lk.state == "charging" and (far or a not in ids or b not in ids):
                lk.charge -= dt * 2 / L["hold_time_s"]
                if lk.charge <= 0 or gone:
                    del self.links[key]

        cap = L["max_links_per_person"]

        def room(a, b):
            # about two threads each; a newcomer with none may still join someone who has two
            ca, cb = counts[a], counts[b]
            return active < L["max_links"] and ((ca < cap and cb < cap) or (min(ca, cb) == 0 and max(ca, cb) <= cap))

        cands = []
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                pa, pb = people[i], people[j]
                d = self._dist_m(pa, pb)
                if d < L["link_distance_m"]:
                    cands.append((d, pa, pb))
        cands.sort(key=lambda c: c[0])
        for d, pa, pb in cands:
            key = link_key(pa.id, pb.id)
            lk = self.links.get(key)
            if lk is not None and lk.state == "active":
                continue
            if lk is not None and lk.state == "dissolving":
                if lk.fade > 0.35 and room(pa.id, pb.id):
                    lk.state, lk.out_time, lk.fade = "active", 0.0, 1.0
                    active += 1
                    counts[pa.id] += 1
                    counts[pb.id] += 1
                continue
            if lk is None:
                lk = self.links[key] = Link(*key, t)
            if max(pa.speed, pb.speed) < L["pause_speed_m_s"]:
                lk.charge += dt / L["hold_time_s"]
            if lk.charge >= 1.0:
                if room(pa.id, pb.id):
                    lk.state, lk.born, lk.out_time = "active", t, 0.0
                    active += 1
                    counts[pa.id] += 1
                    counts[pb.id] += 1
                    self.events.append(("link", key))
                else:
                    lk.charge = 1.0

        for p in self.people.values():
            p.links = counts.get(p.id, 0)
            p.charge = 0.0
        for lk in self.links.values():
            if lk.state == "charging":
                for pid in (lk.a, lk.b):
                    if pid in self.people and counts.get(pid, 0) < cap:
                        self.people[pid].charge = max(self.people[pid].charge, min(lk.charge, 1.0))

        # animate: grow, one pulse each way, fades
        prompt_key = self.prompt["key"] if self.prompt else None
        for key, lk in list(self.links.items()):
            if lk.state == "active":
                pa, pb = self.people[lk.a], self.people[lk.b]
                was = lk.grow
                lk.grow = min(1.0, lk.grow + dt / L["grow_time_s"])
                if was < 1.0 <= lk.grow:
                    lk.pulses.append(Pulse(True))          # a -> b
                    lk.forward_next = False                 # then b answers
                    lk.next_pulse = t + L["reply_delay_s"]
                elif lk.grow >= 1.0 and t >= lk.next_pulse:
                    lk.pulses.append(Pulse(lk.forward_next))
                    lk.forward_next = not lk.forward_next
                    if key == prompt_key:
                        lk.next_pulse = t + L["prompt_pulse_s"]
                    elif L["pulse_repeat_s"]:
                        lk.next_pulse = t + L["pulse_repeat_s"]
                    else:
                        lk.next_pulse = math.inf             # quiet after the exchange
                length_m = max(self._dist_m(pa, pb), 0.2)
                for pu in list(lk.pulses):
                    pu.s += dt * L["pulse_speed_m_s"] / length_m
                    if pu.s >= 1.0:
                        lk.pulses.remove(pu)
                        (pb if pu.forward else pa).flash = 1.0
            elif lk.state == "dissolving":
                lk.fade -= dt / L["dissolve_time_s"]
                for pu in list(lk.pulses):
                    pu.s += dt * L["pulse_speed_m_s"] / 1.5
                    if pu.s >= 1.0:
                        lk.pulses.remove(pu)
                if lk.fade <= 0:
                    del self.links[key]

    def _dissolve(self, lk):
        lk.state = "dissolving"
        lk.out_time = 0.0
        p0, p1 = lk.frozen
        length = float(np.linalg.norm(p1 - p0))
        n = int(min(40, max(6, length / 20)))
        drift = 0.10 * self.ppm
        cols = []
        for pid in (lk.a, lk.b):
            p = self.people.get(pid)
            cols.append(p.color if p is not None else 0)
        for i in range(n):
            s = (i + random.random()) / n
            pos = p0 + (p1 - p0) * s
            ang = random.random() * math.tau
            v = (math.cos(ang) * drift * random.random(), math.sin(ang) * drift * random.random())
            self.sparks.append(Spark(pos, v, config.LINKS["dissolve_time_s"] * (0.8 + random.random() * 1.4),
                                     0.5 + 0.5 * random.random(), cols[0] if s < 0.5 else cols[1]))
        if config.LINKS["memory_stars"]:
            for _ in range(2):
                self.memory.append([p0 + (p1 - p0) * random.random(), self.t])
            self.memory = self.memory[-40:]

    def _update_triangles(self):
        adj = {}
        for (a, b), lk in self.links.items():
            if lk.state == "active" and lk.grow >= 1.0:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
        now = set()
        for a in adj:
            for b in adj[a]:
                for c in adj[a] & adj.get(b, set()):
                    now.add(frozenset((a, b, c)))
        for tri in now:
            if tri not in self.triangles:
                self.triangles[tri] = self.t
                self.events.append(("triangle", tri))
        for tri in list(self.triangles):
            if tri not in now:
                del self.triangles[tri]

    # -- shared prompts ----------------------------------------------------
    def _update_prompt(self, dt):
        Q = config.PROMPTS
        t = self.t
        pr = self.prompt
        if pr is not None:
            lk = self.links.get(pr["key"])
            alive = lk is not None and lk.state == "active" and self.prompts_on
            if pr["out"] is None and (not alive or t - pr["t0"] > Q["show_s"]):
                pr["out"] = t
            if pr["out"] is not None and t - pr["out"] > Q["fade_s"]:
                self.prompt = None
                self._prompt_next = t + Q["cooldown_s"]
                if lk is not None and lk.next_pulse != math.inf and not config.LINKS["pulse_repeat_s"]:
                    lk.next_pulse = math.inf
            return
        if not self.prompts_on or t < self._prompt_next or not Q["questions"]:
            return
        held = [lk for lk in self.links.values()
                if lk.state == "active" and lk.grow >= 1.0 and t - lk.born >= Q["after_link_s"]]
        if not held or random.random() > Q["chance_per_s"] * dt:
            return
        lk = min(held, key=lambda l: l.born)
        if not self._prompt_order:
            self._prompt_order = list(Q["questions"])
            random.shuffle(self._prompt_order)
        text = self._prompt_order.pop()
        self.prompt = dict(key=(lk.a, lk.b), text=text, t0=t, out=None)
        lk.next_pulse = t + 0.3        # pulses draw attention between the two people
        self.events.append(("prompt", text))

    def prompt_alpha(self):
        pr = self.prompt
        if pr is None:
            return 0.0
        Q = config.PROMPTS
        a = min(1.0, (self.t - pr["t0"]) / Q["fade_s"])
        if pr["out"] is not None:
            a = min(a, max(0.0, 1 - (self.t - pr["out"]) / Q["fade_s"]))
        return ease_in_out(a)

    def _update_sparks(self, dt):
        keep = []
        for s in self.sparks:
            s.life -= dt
            if s.life > 0:
                s.pos += s.vel * dt
                s.vel *= (1 - dt * 0.6)
                keep.append(s)
        self.sparks = keep
        life = config.LINKS["memory_star_life_s"]
        self.memory = [m for m in self.memory if self.t - m[1] < life]

    # -- helpers ---------------------------------------------------------
    def link_endpoints(self, lk):
        pa, pb = self.people.get(lk.a), self.people.get(lk.b)
        if pa is not None and pb is not None:
            return pa.pos, pb.pos
        return lk.frozen
