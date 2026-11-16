"""The three looks. All share the same world rules; only drawing differs.

Under the Sky (1) is the hero scene. Still Water (2) and Temple Light (3)
are deliberately quieter variations.
"""
import math
import random

import cv2
import numpy as np
import pygame

import config
import glow
from world import ease_out, ease_in_out


def fbm(w, h, rng, octaves=5, base=3):
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh = base * 2 ** o + 2
        gw = int(gh * w / max(h, 1)) + 2
        g = rng.random((gh, gw)).astype(np.float32)
        acc += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    acc /= tot
    acc -= acc.min()
    acc /= max(acc.max(), 1e-6)
    return acc


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def to_surface(rgb01):
    a = np.clip(rgb01 * 255, 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(np.ascontiguousarray(a.swapaxes(0, 1))).convert()


def grow_segments(g):
    """Thread grows from both people toward the middle."""
    if g >= 1.0:
        return [(0.0, 1.0)]
    h = 0.5 * ease_in_out(g)
    return [(0.0, h), (1.0 - h, 1.0)]


def lerp(p0, p1, s):
    return (p0[0] + (p1[0] - p0[0]) * s, p0[1] + (p1[1] - p0[1]) * s)


def flicker(t, seed):
    return 0.86 + 0.08 * math.sin(t * 5.3 + seed) + 0.06 * math.sin(t * 11.7 + seed * 1.7)


class StarField:
    """Sparse twinkling points that drift very slowly."""

    def __init__(self, size, density, colors, brightness, rng, drift, radii=(2, 5)):
        w, h = size
        n = int(density * w * h / 1e6)
        self.w, self.h = w, h
        self.pos = rng.random((n, 2)) * (w, h)
        self.k = (rng.random(n) ** 3) * 0.8 + 0.15
        self.phase = rng.random(n) * math.tau
        self.freq = 0.4 + rng.random(n) * 1.4
        self.col = rng.integers(0, len(colors), n)
        big = rng.random(n) > 0.92
        self.sprites = [[glow.glow(radii[1] if b else radii[0], c, sharp=0.35, halo=0.25, whiten=0.7)
                         for c in colors] for b in (False, True)]
        self.big = big
        self.brightness = brightness
        self.drift = np.array(drift, np.float32)

    def draw(self, dst, t, gain=1.0):
        off = self.drift * t
        xs = (self.pos[:, 0] + off[0]) % self.w
        ys = (self.pos[:, 1] + off[1]) % self.h
        tw = 0.72 + 0.28 * np.sin(t * self.freq + self.phase)
        ks = self.k * tw * self.brightness * gain
        for i in range(len(xs)):
            glow.add(dst, self.sprites[int(self.big[i])][self.col[i]], (xs[i], ys[i]), float(ks[i]))


class Scene:
    name = "base"
    title = "Scene"
    margin = 48

    def build(self, size, ppm):
        self.size = size
        self.ppm = ppm

    def background(self, dst, t):
        dst.fill((0, 0, 0))

    def drift_blit(self, dst, bg, t, speed):
        m = self.margin
        ox = m + int(math.sin(t * speed * 0.013) * (m - 2))
        oy = m + int(math.cos(t * speed * 0.009) * (m - 2))
        dst.blit(bg, (0, 0), pygame.Rect(ox, oy, self.size[0], self.size[1]))

    def anticipation(self, p):
        return 0.25 * p.charge


# ---------------------------------------------------------------------------
def mix(a, b, t):
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t), int(a[2] + (b[2] - a[2]) * t))


def accent(p):
    acc = config.PEOPLE["accents"]
    return tuple(acc[p.color % len(acc)])


def star_sprite(radius, color, spikes=0.35):
    """Soft halo star with faint cross flare, cached."""
    key = ("star", radius, color, spikes)
    s = glow._sprites.get(key)
    if s is None:
        r = radius
        y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        d = np.sqrt(x * x + y * y) / r
        win = np.clip(1 - d * d, 0, 1) ** 2
        inten = np.exp(-(d / 0.09) ** 2) + 0.35 * np.exp(-(d / 0.35) ** 2)
        sp = (np.exp(-np.abs(x) / (r * 0.35)) * np.exp(-(y / 1.2) ** 2)
              + np.exp(-np.abs(y) / (r * 0.35)) * np.exp(-(x / 1.2) ** 2))
        inten = (inten + spikes * sp) * win
        inten /= inten.max()
        c = np.array(color, np.float32) / 255
        rgb = inten[..., None] * c + inten[..., None] ** 3 * 0.8 * (1 - c)
        s = glow._sprites[key] = to_surface(rgb)
    return s


def galaxy_sprite(radius, seed=5, color=(170, 175, 255), arms=2):
    key = ("galaxy", radius, seed, color, arms)
    s = glow._sprites.get(key)
    if s is None:
        rng = np.random.default_rng(seed)
        r = radius
        y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32) / r
        ang = rng.uniform(0, math.pi)
        ca, sa = math.cos(ang), math.sin(ang)
        xr, yr = x * ca + y * sa, (-x * sa + y * ca) / 0.62      # tilted disc
        rad = np.sqrt(xr * xr + yr * yr) + 1e-4
        th = np.arctan2(yr, xr)
        armv = ((1 + np.cos(arms * (th - 2.6 * np.log(rad)))) / 2) ** 3
        noise = cv2.GaussianBlur(rng.random(x.shape).astype(np.float32), (0, 0), 1.5) * 0.6 + 0.4
        inten = armv * np.exp(-rad / 0.38) * noise + 1.6 * np.exp(-(rad / 0.09) ** 2)
        inten *= np.clip(1 - rad, 0, 1) ** 1.3 * (rad < 1)
        inten /= inten.max()
        c = np.array(color, np.float32) / 255
        rgb = inten[..., None] * c + inten[..., None] ** 4 * 0.7
        s = glow._sprites[key] = to_surface(rgb)
    return s


class Sky(Scene):
    """A bright, living cosmos. Empty: nebulae, turning galaxies, a sun with planets,
    shooting stars. One person: their ripple goes out and the planets swing over to
    orbit them. Two or more: the decoration eases back so rings and threads lead."""
    name, title = "sky", "Under the Sky"
    RING = (150, 195, 255)
    CORE = (215, 230, 255)
    DEEP = (60, 100, 255)
    WHITE = (235, 242, 255)
    PLANETS = [  # orbit radius m, period s, size m, colour
        (0.42, 11.0, 0.030, (255, 175, 90)),
        (0.66, 17.0, 0.042, (90, 205, 255)),
        (0.92, 25.0, 0.038, (255, 105, 125)),
        (1.20, 34.0, 0.052, (205, 160, 255)),
        (1.50, 47.0, 0.034, (150, 255, 205)),
    ]
    CLUTTER_LEVELS = (1.0, 0.82, 0.66, 0.52, 0.4)

    def build(self, size, ppm):
        super().build(size, ppm)
        S = config.SKY
        w, h = size
        m = self.margin
        W, H = w + 2 * m, h + 2 * m
        rng = np.random.default_rng(7)
        lw, lh = max(W // 3, 8), max(H // 3, 8)
        y, x = np.mgrid[0:lh, 0:lw].astype(np.float32)
        x /= lw
        y /= lh
        # back: deep blue with broad violet / magenta / teal clouds (saturated, for a lit room)
        n1, n2, n3 = fbm(lw, lh, rng, 6, 2), fbm(lw, lh, rng, 5, 3), fbm(lw, lh, rng, 6, 5)
        n6, n7 = fbm(lw, lh, rng, 5, 2), fbm(lw, lh, rng, 5, 3)
        base = np.stack([0.012 + 0.012 * (1 - y), 0.020 + 0.020 * (1 - y), 0.070 + 0.05 * x], -1)
        cloud = smoothstep(0.32, 0.9, n1 * 0.75 + n3 * 0.35)
        mixv = smoothstep(0.3, 0.8, n2)[..., None]
        back = base + cloud[..., None] * (np.array([0.07, 0.10, 0.36]) * (1 - mixv)
                                         + np.array([0.24, 0.08, 0.40]) * mixv)
        magenta = smoothstep(0.62, 0.92, n6)[..., None] * np.array([0.36, 0.06, 0.30])
        teal = smoothstep(0.64, 0.93, n7)[..., None] * np.array([0.03, 0.26, 0.30])
        back = back + magenta + teal
        # front: a sweeping diagonal band with blue-white highlights
        n4, n5 = fbm(lw, lh, rng, 6, 4), fbm(lw, lh, rng, 4, 2)
        v = (x * 0.55 - y * 0.85) + 0.12 + 0.12 * (n5 - 0.5)
        band = np.exp(-(v / 0.24) ** 2)
        wisp = band * smoothstep(0.36, 0.95, n4)
        front = wisp[..., None] * np.array([0.12, 0.20, 0.48]) + (wisp ** 3)[..., None] * np.array(
            [0.40, 0.52, 0.85])
        self._neb_lo = (back.astype(np.float32), front.astype(np.float32), (W, H))
        self._neb_gain = None
        self.make_nebula()
        d = S["drift_px_s"]
        sb = S["star_brightness"]
        self.far = StarField(size, S["star_density"], [(200, 215, 255), (160, 185, 255), (255, 225, 230)],
                             sb * 0.8, rng, (d * 0.5, -d * 0.2), radii=(2, 4))
        self.mid = StarField(size, S["star_density"] * 0.3, [(215, 225, 255), (255, 210, 170), (190, 255, 240)],
                             sb, rng, (d * 1.3, -d * 0.55), radii=(3, 6))
        nb = S["big_stars"]
        self.big_pos = rng.random((nb, 2)) * (w, h)
        self.big_r = rng.integers(0, 3, nb)
        self.big_phase = rng.random(nb) * math.tau
        self.big_k = 0.6 + rng.random(nb) * 0.4
        self.big_drift = np.array((d * 2.2, -d * 0.9), np.float32)
        self.big_sprites = [star_sprite(int(max(10, ppm * f)), (215, 228, 255)) for f in (0.03, 0.042, 0.056)]
        self.mem_sprite = glow.glow(4, (180, 205, 255), sharp=0.35, halo=0.3)
        self.rnd = random.Random(11)
        self.next_shoot = self.rnd.uniform(3, 8)
        self.shoot = None
        self.shoot_head = glow.glow(max(4, int(ppm * 0.012)), self.WHITE, sharp=0.3, halo=0.3, whiten=0.9)
        self.shoot_tail = glow.glow(max(3, int(ppm * 0.008)), self.RING, sharp=0.35, halo=0.2)
        # galaxies (turning slowly) and the sun
        gr = int(max(70, ppm * 0.50))
        self.galaxies = [
            dict(uv=(0.17, 0.24), sprite=galaxy_sprite(gr, 5, (175, 150, 255)), spin=math.tau / 150, ph=0.3, k=0.8),
            dict(uv=(0.83, 0.30), sprite=galaxy_sprite(int(gr * 0.8), 9, (255, 140, 210), 3), spin=-math.tau / 190,
                 ph=1.7, k=0.75),
            dict(uv=(0.68, 0.82), sprite=galaxy_sprite(int(gr * 0.9), 13, (110, 230, 255)), spin=math.tau / 170,
                 ph=4.1, k=0.75),
        ]
        self.sun_core = glow.glow(int(max(20, ppm * 0.16)), (255, 235, 190), sharp=0.25, halo=0.5, whiten=0.9)
        self.sun_corona = glow.glow(int(max(40, ppm * 0.42)), (255, 150, 60), sharp=0.4, halo=0.7, whiten=0.1)
        self.planet_sprites = [glow.glow(int(max(5, ppm * sz * 3.4)), col, sharp=0.32, halo=0.35, whiten=0.5)
                               for _, _, sz, col in self.PLANETS]
        self.orbit_dot = glow.glow(2, (200, 210, 255), sharp=0.5, halo=0.2)
        # state (eased so changes are never abrupt)
        self.world = None
        self.center = None             # where the planets orbit (floor metres)
        self.sun_vis = 1.0
        self.planet_vis = 1.0
        self.orbit_scale = 1.0
        self.clutter = 1.0
        self._last_t = None

    def make_nebula(self):
        g = config.TUNE["nebula"] * config.SKY["nebula_brightness"]
        if self._neb_gain == g:
            return
        back, front, (W, H) = self._neb_lo
        b = cv2.GaussianBlur(cv2.resize(back * g, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 2.0)
        f = cv2.GaussianBlur(cv2.resize(front * g, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 1.5)
        self.neb_back = to_surface(b)
        front_s = to_surface(f)
        self.neb_front = []
        for lv in self.CLUTTER_LEVELS:              # dimmed copies for when people are on the floor
            c = front_s.copy()
            v = int(255 * lv)
            if v < 255:
                c.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
            self.neb_front.append(c)
        self._neb_gain = g

    # -- what is happening on the floor drives the cosmos --------------------
    def _update_state(self, t):
        dt = 0.0 if self._last_t is None else max(0.0, min(0.1, t - self._last_t))
        self._last_t = t
        w = self.world
        people = [p for p in w.people.values() if p.alive and p.arrived] if w else []
        n = len(people)
        W, L = w.floor_size if w else (self.size[0] / self.ppm, self.size[1] / self.ppm)
        home = np.array([W * 0.36, L * 0.5])
        if n == 1:
            target = w.to_floor(people[0].pos)
        elif n == 0:
            target = home
        else:
            target = self.center if self.center is not None else home
        if self.center is None:
            self.center = np.array(target, np.float64)
        ease = lambda cur, tgt, tau: cur + (tgt - cur) * (1 - math.exp(-dt / tau))  # noqa: E731
        self.center = self.center + (np.asarray(target) - self.center) * (1 - math.exp(-dt / 1.6))
        self.sun_vis = ease(self.sun_vis, 1.0 if n == 0 else 0.0, 1.2)       # the person becomes the sun
        self.planet_vis = ease(self.planet_vis, 1.0 if n <= 1 else 0.0, 1.5)
        self.orbit_scale = ease(self.orbit_scale, 0.75 if n == 1 else 1.0, 2.0)
        self.clutter = ease(self.clutter, 1.0 if n == 0 else (0.72 if n == 1 else 0.4), 2.0)
        return n

    def _floor_px(self, m):
        if self.world is None:
            return (float(m[0] * self.ppm), float(m[1] * self.ppm))
        p = self.world.from_floor(m)
        return float(p[0]), float(p[1])

    def _scale_at(self, m):
        return self.world.local_ppm(self.world.from_floor(m)) if self.world else self.ppm

    def background(self, dst, t):
        n = self._update_state(t)
        self.make_nebula()
        sg = config.TUNE["stars"]
        cl = self.clutter
        m = self.margin
        ox = m + int(math.sin(t * 0.011) * (m - 2))
        oy = m + int(math.cos(t * 0.008) * (m - 2))
        dst.blit(self.neb_back, (0, 0), pygame.Rect(ox, oy, self.size[0], self.size[1]))
        lv = min(range(len(self.CLUTTER_LEVELS)), key=lambda i: abs(self.CLUTTER_LEVELS[i] - cl))
        ox = m + int(math.sin(t * 0.017 + 1.3) * (m - 2))
        oy = m + int(math.cos(t * 0.013 + 0.4) * (m - 2))
        dst.blit(self.neb_front[lv], (0, 0), pygame.Rect(ox, oy, self.size[0], self.size[1]),
                 special_flags=pygame.BLEND_RGB_ADD)
        self.far.draw(dst, t, sg * (0.5 + 0.5 * cl))
        self.mid.draw(dst, t, sg * (0.4 + 0.6 * cl))
        self.draw_galaxies(dst, t, cl)
        if n == 0:
            self.shooting_stars(dst, t, sg)
        w, h = self.size
        off = self.big_drift * t
        for i in range(len(self.big_pos)):
            px = (self.big_pos[i, 0] + off[0]) % w
            py = (self.big_pos[i, 1] + off[1]) % h
            k = self.big_k[i] * (0.8 + 0.2 * math.sin(t * 0.7 + self.big_phase[i])) * sg * (0.45 + 0.55 * cl)
            glow.add(dst, self.big_sprites[self.big_r[i]], (px, py), k)
        self.draw_system(dst, t)

    def draw_galaxies(self, dst, t, cl):
        W, L = self.world.floor_size if self.world else (1, 1)
        for g in self.galaxies:
            k = g["k"] * 1.25 * min(1.5, config.TUNE["stars"]) * (0.25 + 0.75 * cl)
            base = glow.scaled(g["sprite"], min(1.0, k))
            if base is None:
                continue
            rot = pygame.transform.rotate(base, math.degrees(g["ph"] + t * g["spin"]))
            if self.world is not None:
                cx, cy = self._floor_px((g["uv"][0] * W, g["uv"][1] * L))
            else:
                cx, cy = g["uv"][0] * self.size[0], g["uv"][1] * self.size[1]
            dst.blit(rot, (int(cx - rot.get_width() / 2), int(cy - rot.get_height() / 2)),
                     special_flags=pygame.BLEND_RGB_ADD)

    def draw_system(self, dst, t):
        """The sun and its planets; with one person on the floor, they orbit that person."""
        c = self.center
        if c is None:
            return
        if self.sun_vis > 0.02:
            cx, cy = self._floor_px(c)
            f = 0.92 + 0.08 * math.sin(t * 1.7) * math.sin(t * 0.6)
            glow.add(dst, self.sun_corona, (cx, cy), 0.75 * self.sun_vis * f)
            glow.add(dst, self.sun_core, (cx, cy), 0.95 * self.sun_vis)
        pv = self.planet_vis
        if pv <= 0.02:
            return
        for i, (r, period, sz, col) in enumerate(self.PLANETS):
            rr = r * self.orbit_scale
            # faint orbit path: a true circle on the floor
            n_dots = int(28 + rr * 30)                 # dotted path of light (adds, never darkens)
            for a in np.linspace(0, math.tau, n_dots, endpoint=False):
                glow.add(dst, self.orbit_dot, self._floor_px(c + (rr * math.cos(a), rr * math.sin(a))),
                         0.28 * pv)
            ang = t * math.tau / period + i * 1.9
            pos = c + (rr * math.cos(ang), rr * math.sin(ang))
            glow.add(dst, self.planet_sprites[i], self._floor_px(pos), 0.9 * pv)

    def shooting_stars(self, dst, t, sg):
        S = config.SKY
        w, h = self.size
        if self.shoot is None and t >= self.next_shoot:
            ang = self.rnd.uniform(0.25, 0.7) * (1 if self.rnd.random() < 0.5 else -1) + (
                0 if self.rnd.random() < 0.5 else math.pi)
            speed = self.ppm * self.rnd.uniform(2.2, 3.2)
            start = (self.rnd.uniform(0.1, 0.9) * w, self.rnd.uniform(0.1, 0.9) * h)
            self.shoot = dict(t0=t, p=start, v=(math.cos(ang) * speed, math.sin(ang) * speed),
                              dur=self.rnd.uniform(0.7, 1.1))
        if self.shoot is not None:
            sh = self.shoot
            a = (t - sh["t0"]) / sh["dur"]
            if a >= 1.0:
                self.shoot = None
                lo, hi = S["shooting_star_every_s"]
                self.next_shoot = t + self.rnd.uniform(lo, hi)
            else:
                env = math.sin(math.pi * a)
                el = t - sh["t0"]
                for j in range(16):
                    tj = el - j * 0.018
                    if tj < 0:
                        break
                    pos = (sh["p"][0] + sh["v"][0] * tj, sh["p"][1] + sh["v"][1] * tj)
                    glow.add(dst, self.shoot_head if j == 0 else self.shoot_tail, pos,
                             0.85 * env * (1 - j / 16) * min(sg, 1.5))

    def memory(self, dst, pos, age, t):
        life = config.LINKS["memory_star_life_s"]
        k = 0.55 * min(1.0, age / 1.5) * (1 - age / life) * (0.8 + 0.2 * math.sin(t * 1.3 + pos[0]))
        glow.add(dst, self.mem_sprite, pos, k * config.TUNE["stars"])

    # -- people ------------------------------------------------------------
    def person(self, fx, p, t):
        P = config.PEOPLE
        ppm = p.scale or self.ppm          # local scale: same real size anywhere on the floor
        RR = P["ring_radius_m"] * p.size_k     # taught size at this spot (1.0 = default)
        R = RR * ppm
        acc = accent(p)
        tint = mix(acc, self.WHITE, 0.18)          # each person's own colour, clearly
        pres = ease_out(p.presence)
        open_ = p.open_amount(t)
        # brightness only: connections, pulses and ripples never change speed or colour
        lift = min(1.6, 1.0 + p.energy + 0.45 * p.flash + 0.5 * p.respond + self.anticipation(p))
        x, y = float(p.pos[0]), float(p.pos[1])
        Bk = P["ring_brightness"] * pres
        # stardust trail (fades on its own, even after the person leaves)
        life = P["trail_life_s"]
        dust = glow.glow(max(3, int(R * 0.06)), mix(acc, self.WHITE, 0.3), sharp=0.4, halo=0.25)
        for pos, born, drift in p.trail:
            a = (t - born) / life
            if 0 <= a < 1:
                el = t - born
                glow.add(fx, dust, (pos[0] + drift[0] * el, pos[1] + drift[1] * el), 0.45 * (1 - a) ** 1.6)
        if pres <= 0.01:
            return
        pool = glow.glow(R * 0.95, mix(acc, self.DEEP, 0.5), sharp=0.32, halo=0.5, whiten=0.45)
        if not p.arrived:
            glow.add(fx, pool, (x, y), 0.22 * pres)      # a faint seed until the track is steady
            return
        glow.add(fx, pool, (x, y), P["pool_brightness"] * pres * min(lift, 1.4))
        # main ring, centred exactly on the tracked foot position, drawn as a true circle on the
        # real floor (so it stays round and the same size where the projection is stretched)
        w = max(1.5, ppm * 0.008)
        wd = self.world
        rm = RR * (0.35 + 0.65 * open_)
        k = min(1.0, 0.9 * Bk * lift)
        if wd is not None:
            pts = wd.floor_circle(p.pos, rm, n=56)
            pygame.draw.lines(fx, glow.mul_color(tint, k * 0.45), True, pts, max(2, int(ppm * 0.014)))
            pygame.draw.aalines(fx, glow.mul_color(mix(tint, self.WHITE, 0.3), k), True, pts)
            if p.respond > 0.02:                          # someone's ripple reached this orbit
                pts2 = wd.floor_circle(p.pos, RR * 1.14, n=56)
                pygame.draw.aalines(fx, glow.mul_color(tint, 0.6 * p.respond * Bk), True, pts2)
        else:
            glow.add(fx, glow.ring(R * (0.35 + 0.65 * open_), w, tint), (x, y), k)
        # two soft arcs revolving slowly (15-20 s per turn), with stars drifting along them
        periods = P["orbit_periods_s"]
        spans = (2.4, 1.7)
        radii = (1.32, 1.62)
        ks = (0.5, 0.36)
        star = glow.glow(max(3, int(R * 0.07)), mix(acc, self.WHITE, 0.6), sharp=0.35, halo=0.25)
        for i in range(min(P["orbit_arcs"], len(periods))):
            om = math.tau / periods[i]
            rr_m = RR * radii[i] * (0.6 + 0.4 * open_)
            a0 = t * om + p.seed + i * math.pi
            span = spans[i] * open_
            ka = ks[i] * Bk * lift
            if wd is not None and span > 0.05:
                pts = wd.floor_circle(p.pos, rr_m, a0, a0 + span, n=max(8, int(span * 14)))
                seg = max(2, len(pts) // 4)
                for j in range(4):                       # fades from tail to bright head
                    part = pts[j * seg: (j + 1) * seg + 1] if j < 3 else pts[3 * seg:]
                    if len(part) >= 2:
                        pygame.draw.aalines(fx, glow.mul_color(acc, ka * (0.35 + 0.65 * (j + 1) / 4)), False, part)
            elif wd is None:
                glow.arc(fx, (x, y), rr_m * ppm, a0, a0 + span, acc, ka, max(1, int(w * 0.6)))
            for j in range(P["arc_stars"]):
                h = (math.sin(p.seed * 2.3 + i * 7.1 + j * 3.7) * 43758.5453) % 1.0
                f = (h + 0.07 * math.sin(t * 0.35 + j * 1.9 + i)) % 1.0
                ang = a0 + span * f
                rj = rr_m + RR * 0.05 * math.sin(t * 0.6 + j * 2.1 + i)
                if wd is not None:
                    c = wd.to_floor(p.pos)
                    sp = wd.from_floor((c[0] + math.cos(ang) * rj, c[1] + math.sin(ang) * rj))
                    spos = (float(sp[0]), float(sp[1]))
                else:
                    spos = (x + math.cos(ang) * rj * ppm, y + math.sin(ang) * rj * ppm)
                glow.add(fx, star, spos, 0.5 * pres * (0.7 + 0.3 * math.sin(t * 1.1 + j * 1.7 + i)))

    # -- threads -----------------------------------------------------------
    def link(self, fx, lk, p0, p1, t, k, cols=None, scales=None):
        ppm = self.ppm
        L = config.LINKS
        sa, sb = scales or (ppm, ppm)
        Ra = config.PEOPLE["ring_radius_m"] * sa
        Rb = config.PEOPLE["ring_radius_m"] * sb
        R = 0.5 * (Ra + Rb)
        ca, cb = cols or (self.RING, self.RING)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        if d < 1.1 * (Ra + Rb):
            return                                   # rings overlap: nothing to draw between them
        ux, uy = dx / d, dy / d
        e0 = (p0[0] + ux * Ra * 1.05, p0[1] + uy * Ra * 1.05)   # from ring edge ...
        e1 = (p1[0] - ux * Rb * 1.05, p1[1] - uy * Rb * 1.05)   # ... to ring edge
        width = max(2, int(L["thread_width_m"] * ppm))
        kk = k * L["thread_brightness"] * (0.9 + 0.1 * math.sin(t * 2.1 + lk.seed))
        ta, tb = mix(ca, self.WHITE, 0.35), mix(cb, self.WHITE, 0.35)
        n = 8
        for s0, s1 in grow_segments(lk.grow if lk.state == "active" else 1.0):
            for i in range(n):
                a = s0 + (s1 - s0) * i / n
                b = s0 + (s1 - s0) * (i + 1) / n
                glow.line(fx, lerp(e0, e1, a), lerp(e0, e1, b), mix(ta, tb, (a + b) / 2), kk, width)
        if lk.state == "active" and lk.grow < 1.0:
            tip = glow.glow(max(4, int(ppm * 0.03)), self.CORE, sharp=0.3, halo=0.3)
            h = 0.5 * ease_in_out(lk.grow)
            glow.add(fx, tip, lerp(e0, e1, h), 0.8 * k)
            glow.add(fx, tip, lerp(e0, e1, 1 - h), 0.8 * k)
        # comets: a -> b in a's colour, then b -> a in b's colour
        length = math.hypot(e1[0] - e0[0], e1[1] - e0[1]) or 1.0
        for pu in lk.pulses:
            col = ca if pu.forward else cb
            s = pu.s if pu.forward else 1 - pu.s
            env = min(1.0, 5 * pu.s, 5 * (1 - pu.s))
            hpos = lerp(e0, e1, s)
            head = glow.glow(max(6, int(ppm * 0.05)), mix(col, self.WHITE, 0.5), sharp=0.25, halo=0.4, whiten=0.8)
            trail = glow.glow(max(3, int(ppm * 0.025)), col, sharp=0.3, halo=0.2)
            glow.add(fx, head, hpos, k * env)
            step = (0.03 * ppm) / length
            for j in range(1, 8):
                sj = s - j * step if pu.forward else s + j * step
                if 0 <= sj <= 1:
                    glow.add(fx, trail, lerp(e0, e1, sj), k * env * (1 - j / 8) * 0.7)
            # small arrowhead pointing where it travels
            fx_, fy_ = (ux, uy) if pu.forward else (-ux, -uy)
            tip = (hpos[0] + fx_ * R * 0.2, hpos[1] + fy_ * R * 0.2)
            for sgn in (1, -1):
                ca_, sa_ = math.cos(2.6 * sgn), math.sin(2.6 * sgn)
                wx, wy = fx_ * ca_ - fy_ * sa_, fx_ * sa_ + fy_ * ca_
                glow.line(fx, tip, (tip[0] + wx * R * 0.22, tip[1] + wy * R * 0.22),
                          mix(col, self.WHITE, 0.6), k * env, 2)

    def spark(self, fx, sp):
        a = sp.life / sp.max_life
        col = config.PEOPLE["accents"][sp.color % len(config.PEOPLE["accents"])] if sp.color is not None \
            else (190, 210, 255)
        glow.add(fx, glow.glow(3, mix(tuple(col), self.WHITE, 0.4), sharp=0.4, halo=0.2), sp.pos,
                 sp.k * min(1.0, a * 1.5) * 0.85)


# ---------------------------------------------------------------------------
class Water(Scene):
    name, title = "water", "Still Water"
    SILVER = (175, 200, 225)
    BRIGHT = (225, 235, 245)

    def build(self, size, ppm):
        super().build(size, ppm)
        w, h = size
        m = self.margin
        W, H = w + 2 * m, h + 2 * m
        rng = np.random.default_rng(11)
        lw, lh = max(W // 3, 8), max(H // 3, 8)
        y, x = np.mgrid[0:lh, 0:lw].astype(np.float32) / (lh, lw)[0]
        n = fbm(lw, lh, rng, 5, 4)
        ridge = (1 - np.abs(2 * n - 1)) ** 8
        n2 = fbm(lw, lh, rng, 4, 2)
        base = np.stack([0.010 + 0.0 * n2, 0.022 + 0.01 * n2, 0.035 + 0.02 * n2], -1)
        rgb = base + ridge[..., None] * np.array([0.03, 0.05, 0.07]) * (0.4 + 0.6 * n2[..., None])
        rgb = cv2.resize(rgb.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.GaussianBlur(rgb, (0, 0), 2.5)
        self.bg = to_surface(rgb)
        self.glints = StarField(size, 50, [(170, 195, 220)], 0.3, rng, (3.0, 0.0), radii=(2, 3))
        self.mem_sprite = glow.glow(4, self.SILVER, sharp=0.35, halo=0.3)

    def background(self, dst, t):
        self.drift_blit(dst, self.bg, t, 4.0)
        self.glints.draw(dst, t)

    def memory(self, dst, pos, age, t):
        life = config.LINKS["memory_star_life_s"]
        glow.add(dst, self.mem_sprite, pos, 0.35 * (1 - age / life) * min(1.0, age))

    def person(self, fx, p, t):
        P = config.PEOPLE
        R = P["ring_radius_m"] * p.size_k * (p.scale or self.ppm)
        pres = ease_out(p.presence)
        boost = 1.0 + 0.2 * min(p.links, 2) + 0.6 * p.flash + self.anticipation(p)
        x, y = p.pos
        w = max(1.5, self.ppm * 0.006)
        glow.add(fx, glow.glow(R * 0.6, self.SILVER, sharp=0.3, halo=0.4, whiten=0.6), (x, y),
                 0.45 * pres * min(boost, 1.4))
        glow.add(fx, glow.ring(R * 0.85, w, self.SILVER, whiten=0.3), (x, y), 0.5 * pres * min(boost, 1.5))
        period = 2.4
        for i in range(3):
            ph = ((t + p.seed) / period + i / 3.0) % 1.0
            rr = R * (0.85 + 2.0 * ph)
            glow.add(fx, glow.ring(rr, w * (1 + ph), self.SILVER, whiten=0.1, quant=3), (x, y),
                     0.45 * pres * (1 - ph) ** 1.6 * P["ring_brightness"])

    def link(self, fx, lk, p0, p1, t, k, cols=None, scales=None):
        ppm = self.ppm
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        segs = grow_segments(lk.grow if lk.state == "active" else 1.0)
        N = max(24, int(length / 10))
        amp = 0.03 * ppm
        wl = 0.45 * ppm
        col = glow.mul_color(self.SILVER, k * 0.9)
        glint = glow.glow(max(5, ppm * 0.05), self.BRIGHT, sharp=0.3, halo=0.3)
        for s0, s1 in segs:
            pts = []
            for i in range(N + 1):
                s = s0 + (s1 - s0) * i / N
                bump = 0.0
                for pu in lk.pulses:
                    ps = pu.s if pu.forward else 1 - pu.s
                    bump += math.exp(-((s - ps) / 0.07) ** 2)
                env = math.sin(math.pi * s)
                off = amp * env * (0.6 + 2.2 * bump) * math.sin(math.tau * (s * length / wl) - t * 2.0)
                bx, by = lerp(p0, p1, s)
                pts.append((bx + nx * off, by + ny * off))
            if len(pts) > 1:
                pygame.draw.aalines(fx, col, False, pts)
        for pu in lk.pulses:
            ps = pu.s if pu.forward else 1 - pu.s
            glow.add(fx, glint, lerp(p0, p1, ps), k * 0.8 * math.sin(math.pi * pu.s))

    def spark(self, fx, sp):
        a = sp.life / sp.max_life
        glow.add(fx, glow.glow(3, self.SILVER, sharp=0.4, halo=0.2), sp.pos, sp.k * a * 0.8)


# ---------------------------------------------------------------------------
class Temple(Scene):
    name, title = "temple", "Temple Light"
    AMBER = (255, 140, 40)
    WARM = (255, 190, 110)
    DEEP = (170, 70, 15)

    def build(self, size, ppm):
        super().build(size, ppm)
        w, h = size
        m = self.margin
        W, H = w + 2 * m, h + 2 * m
        rng = np.random.default_rng(23)
        lw, lh = max(W // 4, 8), max(H // 4, 8)
        y, x = np.mgrid[0:lh, 0:lw].astype(np.float32)
        x, y = x / lw - 0.5, y / lh - 0.5
        r = np.sqrt(x * x + y * y)
        n = fbm(lw, lh, rng, 4, 2)
        warmth = np.exp(-(r / 0.5) ** 2) * (0.6 + 0.4 * n)
        rgb = np.stack([0.012 + 0.030 * warmth, 0.006 + 0.012 * warmth, 0.002 + 0.003 * warmth], -1)
        rgb = cv2.resize(rgb.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        self.bg = to_surface(rgb)
        self.motes = StarField(size, 35, [(255, 170, 90)], 0.22, rng, (0.0, -6.0), radii=(2, 3))
        self.mem_sprite = glow.glow(5, self.AMBER, sharp=0.35, halo=0.3)

    def background(self, dst, t):
        self.drift_blit(dst, self.bg, t, 1.0)
        self.motes.draw(dst, t)

    def memory(self, dst, pos, age, t):
        life = config.LINKS["memory_star_life_s"]
        glow.add(dst, self.mem_sprite, pos, 0.35 * (1 - age / life) * min(1.0, age) * flicker(t, pos[0]))

    def person(self, fx, p, t):
        P = config.PEOPLE
        R = P["ring_radius_m"] * p.size_k * (p.scale or self.ppm)
        pres = ease_out(p.presence)
        open_ = ease_out(p.age(t) / P["bloom_time_s"]) if p.alive else 1.0
        boost = 1.0 + 0.2 * min(p.links, 2) + 0.5 * p.flash + self.anticipation(p)
        x, y = p.pos
        f = flicker(t, p.seed)
        glow.add(fx, glow.glow(R * 1.8 * (0.5 + 0.5 * open_), self.DEEP, sharp=0.45, halo=0.6, whiten=0.0),
                 (x, y), 0.6 * pres * f * min(boost, 1.4) * P["pool_brightness"] / 0.55)
        glow.add(fx, glow.glow(R * 0.7, self.AMBER, sharp=0.3, halo=0.4, whiten=0.35), (x, y),
                 0.6 * pres * f * min(boost, 1.4))
        glow.add(fx, glow.ring(R * 1.2 * (0.6 + 0.4 * open_), max(1.5, self.ppm * 0.005), self.AMBER,
                               whiten=0.1), (x, y), 0.22 * pres * P["ring_brightness"])
        # a quiet circle of small lamps
        lamp = glow.glow(max(3, R * 0.07), self.WARM, sharp=0.35, halo=0.3, whiten=0.5)
        n = 9
        for i in range(n):
            ang = i * math.tau / n + p.seed + t * 0.05
            rr = R * 1.2 * (0.6 + 0.4 * open_)
            glow.add(fx, lamp, (x + math.cos(ang) * rr, y + math.sin(ang) * rr),
                     0.5 * pres * flicker(t * 1.3, p.seed + i * 7.1))

    def link(self, fx, lk, p0, p1, t, k, cols=None, scales=None):
        R = config.PEOPLE["ring_radius_m"] * self.ppm
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy) or 1.0
        pool = glow.glow(R * 0.55, self.DEEP, sharp=0.5, halo=0.5, whiten=0.0)
        step = R * 0.35 / length
        for s0, s1 in grow_segments(lk.grow if lk.state == "active" else 1.0):
            s = s0
            while s <= s1 + 1e-6:
                glow.add(fx, pool, lerp(p0, p1, s), 0.32 * k * flicker(t, s * 9 + lk.seed))
                s += step
            glow.line(fx, lerp(p0, p1, s0), lerp(p0, p1, s1), self.WARM, 0.35 * k, 1)
        lampk = glow.glow(R * 0.6, self.AMBER, sharp=0.35, halo=0.4, whiten=0.4)
        for pu in lk.pulses:
            ps = pu.s if pu.forward else 1 - pu.s
            glow.add(fx, lampk, lerp(p0, p1, ps), 0.7 * k * math.sin(math.pi * pu.s))

    def spark(self, fx, sp):
        a = sp.life / sp.max_life
        pos = (sp.pos[0], sp.pos[1] - (sp.max_life - sp.life) * 0.15 * self.ppm)
        glow.add(fx, glow.glow(3, self.WARM, sharp=0.4, halo=0.2), pos, sp.k * a * 0.8)


SCENES = {"sky": Sky, "water": Water, "temple": Temple}
ORDER = ["sky", "water", "temple"]


# ---------------------------------------------------------------------------
class Renderer:
    def __init__(self, size):
        self.size = size
        self.fx = pygame.Surface(size).convert()
        self.scenes = {}
        self.ppm = None
        self.font = None
        self._text_cache = {}
        self._mask_key = None

    def scene(self, name, ppm):
        if self.ppm != ppm:
            self.scenes.clear()
            self._text_cache.clear()
            self.ppm = ppm
            for other in ORDER:            # build every look up front: instant switching
                if other != name:
                    self.scene(other, ppm)
        sc = self.scenes.get(name)
        if sc is None:
            sc = self.scenes[name] = SCENES[name]()
            sc.build(self.size, ppm)
            self.prewarm(sc)
        return sc

    def prewarm(self, sc):
        """Build the ring sprites a new person needs, so entering never stutters."""
        from world import Person
        acc = config.PEOPLE["accents"]
        for ci in range(len(acc)):
            p = Person("_warm", (self.size[0] / 2, self.size[1] / 2), 0.0, ci)
            p.presence = 1.0
            p.arrived, p.arrival_t = True, 0.0
            t = 0.0
            while t < (2.0 if ci == 0 else 0.3):
                sc.person(self.fx, p, t)
                t += 1 / 60
        self.fx.fill((0, 0, 0))

    def render(self, dst, world, scene_name):
        sc = self.scene(scene_name, world.ppm)
        sc.world = world
        t = world.t
        T = config.TUNE
        sc.background(dst, t)
        for pos, born in world.memory:
            sc.memory(dst, pos, t - born, t)
        fx = self.fx
        fx.fill((0, 0, 0))
        acc = config.PEOPLE["accents"]
        # one soft pulse when a triangle closes
        tri_boost = {}
        for tri, born in world.triangles.items():
            a = (t - born) / 1.8
            if 0 <= a < 1 and all(i in world.people for i in tri):
                env = math.sin(math.pi * a)
                ps = [world.people[i] for i in tri]
                col = [sum(acc[p.color % len(acc)][c] for p in ps) / 3 for c in range(3)]
                pygame.draw.polygon(fx, glow.mul_color(col, 0.16 * env), [(float(p.pos[0]), float(p.pos[1])) for p in ps])
                ids = list(tri)
                for i in range(3):
                    for j in range(i + 1, 3):
                        key = (ids[i], ids[j]) if str(ids[i]) < str(ids[j]) else (ids[j], ids[i])
                        tri_boost[key] = max(tri_boost.get(key, 0), env)
        for key, lk in world.links.items():
            if lk.state == "charging":
                continue
            ends = world.link_endpoints(lk)
            if ends is None:
                continue
            p0, p1 = ends
            pa, pb = world.people.get(lk.a), world.people.get(lk.b)
            if lk.state == "active":
                k = min(pa.presence, pb.presence) if pa and pb else 0.0
            else:
                k = max(0.0, lk.fade) ** 1.5
            k *= 1 + 0.6 * tri_boost.get(key, 0)
            cols = (tuple(acc[pa.color % len(acc)]) if pa else None, tuple(acc[pb.color % len(acc)]) if pb else None)
            if cols[0] is None or cols[1] is None:
                cols = None
            scales = (((pa.scale or world.ppm) * pa.size_k) if pa else world.ppm,
                      ((pb.scale or world.ppm) * pb.size_k) if pb else world.ppm)
            sc.link(fx, lk, p0, p1, t, k, cols=cols, scales=scales)
        for sp in world.sparks:
            sc.spark(fx, sp)
        self.draw_ripples(fx, world)
        for p in world.people.values():
            sc.person(fx, p, t)
        D = config.DISPLAY
        g = T["glow"] * D["bloom_strength"]
        if D["bloom"] and g > 0.01:
            self._frame = getattr(self, "_frame", 0) + 1
            big = getattr(self, "_bloom", None)
            if big is None or self._frame % max(1, D.get("bloom_every", 2)) == 0:
                w, h = self.size
                d = D["bloom_downscale"]
                sw, sh = max(1, w // d), max(1, h // d)
                half = pygame.transform.scale(fx, (w // 2, h // 2))      # fast pre-shrink
                small = pygame.transform.smoothscale(half, (sw, sh))
                tiny = pygame.transform.smoothscale(small, (max(1, sw // 4), max(1, sh // 4)))
                small.blit(pygame.transform.smoothscale(tiny, (sw, sh)), (0, 0),
                           special_flags=pygame.BLEND_RGB_ADD)
                if g > 1.0:                      # extra glow: add the blurred layer twice
                    extra = small.copy()
                    v = int(255 * min(1.0, g - 1.0))
                    extra.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
                    small.blit(extra, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
                elif g < 0.98:
                    v = int(255 * g)
                    small.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
                big = pygame.transform.scale(pygame.transform.smoothscale(small, (w // 2, h // 2)), (w, h))
                self._bloom = big
            dst.blit(big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        dst.blit(fx, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_prompt(dst, world)
        if config.FLOOR["black_outside"]:
            if world.quad is not None:
                self.mask_quad(dst, world.quad)
            else:
                self.mask_outside(dst, world.rect)

    def draw_ripples(self, fx, world):
        """One soft expanding wave per arrival, a true circle on the real floor."""
        RP = config.RIPPLE
        acc = config.PEOPLE["accents"]
        for r in world.ripples:
            rm = world.ripple_radius_m(r)
            a = rm / RP["max_radius_m"]
            k = RP["brightness"] * (1 - a) ** 1.6 * min(1.0, (world.t - r.t0) / 0.3)
            if k <= 0.01 or rm < 0.02:
                continue
            col = mix(tuple(acc[r.color % len(acc)]), (235, 242, 255), 0.3)
            c = world.to_floor(r.origin)
            pts = [tuple(world.from_floor(c + (rm * math.cos(i * math.tau / 72), rm * math.sin(i * math.tau / 72))))
                   for i in range(72)]
            pts = [(float(x), float(y)) for x, y in pts]
            pygame.draw.lines(fx, glow.mul_color(col, k * 0.4), True, pts, max(2, int(0.03 * world.ppm)))
            pygame.draw.aalines(fx, glow.mul_color(col, k), True, pts)

    # -- shared question beside a held thread --------------------------------
    def _text_surface(self, text):
        Q = config.PROMPTS
        px = max(16, int(Q["text_height_m"] * self.ppm))
        key = (text, px)
        s = self._text_cache.get(key)
        if s is None:
            font = None
            for name in ("segoeuilight", "segoeui", "helveticaneue", "arial"):
                try:
                    font = pygame.font.SysFont(name, px)
                    break
                except Exception:  # noqa: BLE001
                    continue
            font = font or pygame.font.Font(None, px)
            words, lines, cur = text.split(), [], ""
            for wd in words:
                if len(cur) + len(wd) + 1 > 26 and cur:
                    lines.append(cur)
                    cur = wd
                else:
                    cur = (cur + " " + wd).strip()
            lines.append(cur)
            imgs = [font.render(ln, True, (205, 218, 245)) for ln in lines]
            W = max(i.get_width() for i in imgs)
            H = sum(i.get_height() for i in imgs)
            s = pygame.Surface((W, H)).convert()
            s.fill((0, 0, 0))
            y = 0
            for im in imgs:
                s.blit(im, ((W - im.get_width()) // 2, y))
                y += im.get_height()
            self._text_cache[key] = s
        return s

    def draw_prompt(self, dst, world):
        pr = world.prompt
        if pr is None:
            return
        lk = world.links.get(pr["key"])
        a = world.prompt_alpha()
        if lk is None or a <= 0.01:
            return
        ends = world.link_endpoints(lk)
        if ends is None:
            return
        p0, p1 = ends
        dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        d = math.hypot(dx, dy) or 1.0
        ang = math.degrees(math.atan2(dy, dx))
        if ang > 90:
            ang -= 180
        elif ang <= -90:
            ang += 180
        qa = int(round(ang / 3.0) * 3)
        key = (pr["text"], qa, "rot")
        rs = self._text_cache.get(key)
        if rs is None:
            rs = pygame.transform.rotozoom(self._text_surface(pr["text"]), -qa, 1.0)
            self._text_cache[key] = rs
        # sit beside the line, on the side facing the middle of the floor
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        nx, ny = -dy / d, dx / d
        x, y, w, h = world.rect
        cx, cy = x + w / 2, y + h / 2
        if (cx - mx) * nx + (cy - my) * ny < 0:
            nx, ny = -nx, -ny
        R = config.PEOPLE["ring_radius_m"] * self.ppm
        off = R + 0.05 * self.ppm + rs.get_height() / 2      # clear of the rings
        glow.add(dst, rs, (mx + nx * off, my + ny * off), 0.7 * a)

    def mask_quad(self, dst, quad):
        key = tuple((int(round(x)), int(round(y))) for x, y in quad)
        if self._mask_key != key:
            m = pygame.Surface(self.size).convert()
            m.fill((0, 0, 0))
            pygame.draw.polygon(m, (255, 0, 255), key)
            m.set_colorkey((255, 0, 255))
            self._mask, self._mask_key = m, key
        dst.blit(self._mask, (0, 0))

    def mask_outside(self, dst, rect):
        x, y, w, h = [int(v) for v in rect]
        W, H = self.size
        for r in ((0, 0, W, y), (0, y + h, W, H - y - h), (0, y, x, h), (x + w, y, W - x - w, h)):
            if r[2] > 0 and r[3] > 0:
                dst.fill((0, 0, 0), r)

    def calibration_overlay(self, dst, pts, active, step):
        """Big numbered crosshairs on black so the camera can see them."""
        if self.font is None:
            self.font = pygame.font.Font(None, max(28, self.size[1] // 18))
        dst.fill((0, 0, 0))
        pygame.draw.lines(dst, (70, 90, 140), True, pts, 2)
        arm = max(30, self.size[1] // 12)
        for i, (x, y) in enumerate(pts):
            col = (255, 230, 60) if i == active else (255, 255, 255)
            x, y = int(x), int(y)
            pygame.draw.circle(dst, col, (x, y), arm // 2, 4)
            pygame.draw.line(dst, col, (x - arm, y), (x + arm, y), 5)
            pygame.draw.line(dst, col, (x, y - arm), (x, y + arm), 5)
            pygame.draw.circle(dst, col, (x, y), 5)
            lab = self.font.render(str(i + 1), True, col)
            cx = max(0, min(self.size[0] - lab.get_width(), x + arm * 0.55))
            cy = max(0, min(self.size[1] - lab.get_height(), y + arm * 0.55))
            dst.blit(lab, (cx, cy))
        msg = "Drag markers (or 1-4 + arrow keys to nudge), Enter to continue" if step == 1 \
            else "Calibration: click markers 1-4 in the camera preview on the laptop"
        lab = self.font.render(msg, True, (90, 110, 150))
        dst.blit(lab, ((self.size[0] - lab.get_width()) // 2, self.size[1] // 2 - lab.get_height() // 2))
