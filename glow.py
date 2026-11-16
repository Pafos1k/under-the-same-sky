"""Procedural light sprites, drawn additively. Everything is cached."""
import math
from collections import OrderedDict

import numpy as np
import pygame

_sprites = {}
_scaled = OrderedDict()
_scaled_bytes = 0
_SCALED_BUDGET = 350 * 1024 * 1024   # bytes of brightness-scaled sprite copies
LEVELS = 24


_dist = {}


def _dist_grid(ext):
    d = _dist.get(ext)
    if d is None:
        y, x = np.mgrid[-ext:ext + 1, -ext:ext + 1].astype(np.float32)
        d = _dist[ext] = np.sqrt(x * x + y * y)
    return d


def _radial(ext, profile, color, whiten):
    """Sprite from a 1-D radial profile via a lookup table (fast)."""
    rs = np.arange(0, ext * 1.5 + 2, 0.25, dtype=np.float32)
    inten = np.clip(profile(rs), 0, None)
    inten /= max(float(inten.max()), 1e-6)
    c = np.array(color, np.float32) / 255.0
    rgb = inten[:, None] * c + (inten[:, None] ** 3) * whiten * (1.0 - c)
    lut = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    idx = np.minimum((_dist_grid(ext) * 4).astype(np.int32), len(lut) - 1)
    arr = lut[idx]
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(arr.swapaxes(0, 1)))
    if pygame.display.get_surface() is not None:
        surf = surf.convert()
    return surf


def glow(radius, color, sharp=0.28, halo=0.35, whiten=0.6):
    """Soft round glow: bright core + wide halo, fades to black at `radius`."""
    radius = max(2, int(radius))
    key = ("g", radius, color, sharp, halo, whiten)
    s = _sprites.get(key)
    if s is None:
        def prof(r):
            d = r / radius
            win = np.clip(1.0 - d * d, 0, 1) ** 2
            return (np.exp(-(d / sharp) ** 2) + halo * np.exp(-(d / 0.55) ** 2)) * win
        s = _sprites[key] = _radial(radius, prof, color, whiten)
    return s


def ring(radius, width, color, whiten=0.45, quant=3):
    """Gaussian ring of light."""
    radius = max(3, int(round(radius / quant) * quant))
    width = max(1.0, round(width * 2) / 2)
    key = ("r", radius, width, color, whiten)
    s = _sprites.get(key)
    if s is None:
        ext = int(radius + width * 4 + 2)

        def prof(r):
            v = np.exp(-((r - radius) / width) ** 2) + 0.18 * np.exp(-((r - radius) / (width * 3.5)) ** 2)
            return v * (r <= ext)
        s = _sprites[key] = _radial(ext, prof, color, whiten)
    return s


def scaled(sprite, k):
    """Sprite with brightness multiplied by k (0..1), quantized and cached."""
    if k >= 0.985:
        return sprite
    q = int(round(k * LEVELS))
    if q <= 0:
        return None
    key = (id(sprite), q)
    s = _scaled.get(key)
    if s is None:
        global _scaled_bytes
        s = sprite.copy()
        v = int(255 * q / LEVELS)
        s.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        _scaled[key] = s
        w, h = s.get_size()
        _scaled_bytes += w * h * 4
        while _scaled_bytes > _SCALED_BUDGET and len(_scaled) > 1:
            _, old = _scaled.popitem(last=False)
            ow, oh = old.get_size()
            _scaled_bytes -= ow * oh * 4
    else:
        _scaled.move_to_end(key)
    return s


def add(dst, sprite, center, k=1.0):
    """Additively blit sprite centered at `center` with brightness k."""
    if k <= 0.01:
        return
    s = scaled(sprite, min(k, 1.0))
    if s is None:
        return
    w, h = s.get_size()
    dst.blit(s, (int(center[0]) - w // 2, int(center[1]) - h // 2),
             special_flags=pygame.BLEND_RGB_ADD)


def mul_color(color, k):
    k = max(0.0, min(1.0, k))
    return (int(color[0] * k), int(color[1] * k), int(color[2] * k))


def line(dst, p0, p1, color, k, width=2):
    """Thin luminous line: dim body + antialiased bright core."""
    if k <= 0.01:
        return
    p0 = (float(p0[0]), float(p0[1]))
    p1 = (float(p1[0]), float(p1[1]))
    if width > 1:
        pygame.draw.line(dst, mul_color(color, k * 0.35), p0, p1, int(width))
    pygame.draw.aaline(dst, mul_color(color, k), p0, p1)


def arc(dst, center, radius, a0, a1, color, k, width=2):
    """Luminous broken orbit: an arc that fades from its tail to a bright head."""
    if k <= 0.01 or a1 <= a0:
        return
    cx, cy = float(center[0]), float(center[1])
    radius, a0, a1 = float(radius), float(a0), float(a1)
    n = max(6, int((a1 - a0) * radius / 6))
    pts = [(cx + math.cos(a0 + (a1 - a0) * i / n) * radius, cy + math.sin(a0 + (a1 - a0) * i / n) * radius)
           for i in range(n + 1)]
    seg = 4
    per = max(1, n // seg)
    for j in range(seg):
        part = pts[j * per: (j + 1) * per + 1] if j < seg - 1 else pts[j * per:]
        if len(part) < 2:
            continue
        kk = k * (0.35 + 0.65 * (j + 1) / seg)
        if width > 1:
            pygame.draw.lines(dst, mul_color(color, kk * 0.4), False, part, int(width))
        pygame.draw.aalines(dst, mul_color(color, kk), False, part)
