"""Headless check of the core moment: rings appear, a thread forms after a
pause, a pulse travels, the thread dissolves on separation, scenes switch
without losing positions. Writes snapshots to ./shots and prints timings.

    python selftest.py            (1280x720)
    python selftest.py 1920 1080  (projector-size timing)
"""
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

import config  # noqa: E402
from scenes import Renderer  # noqa: E402
from world import World  # noqa: E402

W, H = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1280, 720)
pygame.init()
screen = pygame.display.set_mode((W, H))
os.makedirs("shots", exist_ok=True)

inset = config.FLOOR["default_inset"]
rect = (int(W * inset), int(H * inset), int(W * (1 - 2 * inset)), int(H * (1 - 2 * inset)))
world = World()
world.set_geometry(rect, config.FLOOR["width_m"], config.FLOOR["length_m"])
ren = Renderer((W, H))
dt = 1 / 60
ok = True


def norm(u, v):
    return (rect[0] + u * rect[2], rect[1] + v * rect[3])


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


def run(seconds, a, b, scene="sky", snap=None, snap_at=None):
    frames = int(seconds / dt)
    times = []
    for i in range(frames):
        inputs = {}
        if a is not None:
            inputs["A"] = a(i * dt) if callable(a) else a
        if b is not None:
            inputs["B"] = b(i * dt) if callable(b) else b
        world.update(dt, inputs)
        t0 = time.perf_counter()
        ren.render(screen, world, scene)
        times.append(time.perf_counter() - t0)
        if snap and snap_at is not None and i == int(snap_at / dt):
            pygame.image.save(screen, os.path.join("shots", snap))
    return times


def link_state():
    lk = world.links.get(("A", "B"))
    return lk.state if lk else None


far_a, far_b = norm(0.15, 0.55), norm(0.85, 0.45)
split_a, split_b = norm(0.05, 0.55), norm(0.95, 0.45)
near_a, near_b = norm(0.40, 0.52), norm(0.60, 0.48)
ppm = world.ppm
print(f"output {W}x{H}, active {rect[2]}x{rect[3]} px, {ppm:.0f} px/m")

times = run(1.5, far_a, far_b, snap="01_two_rings.png", snap_at=1.4)
check(len(world.people) == 2, "two people appear")
check(link_state() is None, "no link while far apart")

# walk together (A moves over 1s), then pause
def walk(t):
    s = min(1.0, t / 1.0)
    return (far_a[0] + (near_a[0] - far_a[0]) * s, far_a[1] + (near_a[1] - far_a[1]) * s)

times += run(1.0, walk, near_b)
check(link_state() != "active", "no link while still walking")
times += run(0.6, near_a, near_b)
check(link_state() == "charging", "charging after short pause")
times += run(0.9, near_a, near_b, snap="02_thread_growing.png", snap_at=0.75)
check(link_state() == "active", "thread active after ~1s pause")
times += run(1.6, near_a, near_b, snap="03_pulse.png", snap_at=0.35)
lk = world.links[("A", "B")]
check(lk.grow >= 1.0, "thread fully grown")

# scene switching keeps positions and links
pa = world.people["A"].pos.copy()
times += run(0.5, near_a, near_b, scene="water", snap="04_water.png", snap_at=0.4)
times += run(0.5, near_a, near_b, scene="temple", snap="05_temple.png", snap_at=0.4)
check(abs(world.people["A"].pos - pa).max() < 1 and link_state() == "active",
      "scene switch keeps people and thread")

# separate
times += run(1.0, split_a, split_b, snap="06_dissolving.png", snap_at=0.85)
check(link_state() == "dissolving", "thread dissolves when people separate")
times += run(config.LINKS["dissolve_time_s"] + 0.3, split_a, split_b, snap="07_after.png",
             snap_at=config.LINKS["dissolve_time_s"])
check(link_state() is None, "thread gone after dissolve")
check(len(world.memory) > 0, "a few memory stars linger")

# leave
times += run(1.8, None, far_b)
check("A" not in world.people, "person fades out after leaving")

# many people: link cap
import random  # noqa: E402
random.seed(1)
crowd = {f"P{i}": norm(0.3 + 0.4 * random.random(), 0.3 + 0.4 * random.random()) for i in range(8)}
for _ in range(int(6 / dt)):
    world.update(dt, crowd)
    ren.render(screen, world, "sky")
active = sum(1 for l in world.links.values() if l.state == "active")
check(0 < active <= config.LINKS["max_links"], f"crowd of 8 forms {active} links (cap {config.LINKS['max_links']})")
pygame.image.save(screen, os.path.join("shots", "08_crowd.png"))

times.sort()
print(f"render ms: median {1000 * times[len(times) // 2]:.1f}, p95 {1000 * times[int(len(times) * .95)]:.1f}")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
