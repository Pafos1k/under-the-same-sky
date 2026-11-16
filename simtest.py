"""Headless test of the progression, using the scripted demo (sim.py).

    python simtest.py

Runs the whole script on the current floor size and on a larger measured floor,
and checks: calm solo orbit, one ripple per arrival (no re-ripple from camera
dropouts or re-acquired tracks), the ripple brightening the other orbit, threads
only after the ripple with one pulse each way, a sparse constellation, stable
colours, no flicker, a return to the calm solo orbit, nothing drawn outside the
floor mask, people outside the floor ignored, prompts, the calibration
round-trip, the "preview -> type size -> confirm" calibration flow (in a temp
folder), and that the real calibration.json is byte-for-byte unchanged.
"""
import argparse
import hashlib
import math
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

import config  # noqa: E402
import sim  # noqa: E402
from calibration import Calibration, map_points  # noqa: E402
from scenes import Renderer  # noqa: E402
from world import World  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


HERE = os.path.dirname(os.path.abspath(__file__))
REAL_CAL = os.path.join(HERE, config.CALIBRATION_FILE)
cal_hash_before = sha(REAL_CAL)

W, H = 1280, 720
pygame.init()
screen = pygame.display.set_mode((W, H))
os.makedirs(os.path.join(HERE, "shots"), exist_ok=True)
QUAD = [(110, 60), (1170, 40), (1235, 690), (60, 670)]          # a skewed, keystoned floor
xs, ys = [p[0] for p in QUAD], [p[1] for p in QUAD]
RECT = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
inside_mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(inside_mask, [np.int32(QUAD)], 255)
OUTSIDE = cv2.erode(255 - inside_mask, np.ones((5, 5), np.uint8)) > 0


def run_script(width_m, length_m, render=True, snaps=None):
    world = World()
    world.set_geometry(RECT, width_m, length_m, quad=QUAD)
    ren = Renderer((W, H)) if render else None
    s = sim.Sim(seed=1)
    dt = 1 / 60
    log = dict(events=[], colors={}, color_changes=0, dissolves={}, leaks=0, frames=0, samples={},
               ppm=world.ppm, max_links=0, times=[], pulses_sent={})
    prev_state = {}
    while world.t < sim.LOOP_S - 0.5:
        world.update(dt, s.step(dt, world))
        t = world.t
        for ev in world.events:
            log["events"].append((round(t, 2), ev[0], ev[1]))
        world.events.clear()
        for pid, p in world.people.items():
            base = pid.split(".")[0]
            if p.alive:
                c = log["colors"].setdefault(pid, p.color)
                if c != p.color:
                    log["color_changes"] += 1
        for key, lk in world.links.items():
            if lk.state == "dissolving" and prev_state.get(key) == "active":
                log["dissolves"].setdefault(key, []).append(round(t, 2))
            prev_state[key] = lk.state
            log["pulses_sent"][key] = max(log["pulses_sent"].get(key, 0),
                                          len(lk.pulses) + (0 if lk.next_pulse == math.inf else 0))
        for p in world.people.values():
            log["max_links"] = max(log["max_links"], p.links)
        for at in (20.0, 26.2, 33.0, 43.0, 60.8, 69.5, 79.0, 88.0, 94.5, 103.0):
            if abs(t - at) < dt / 2:
                log["samples"][at] = dict(
                    people=sorted(i for i, p in world.people.items() if p.alive),
                    links=sorted(k for k, l in world.links.items() if l.state == "active"),
                    perperson={i: p.links for i, p in world.people.items() if p.alive},
                    energy={i: round(p.energy, 3) for i, p in world.people.items()},
                    ripples=len(world.ripples), triangles=len(world.triangles))
        if render:
            t0 = time.perf_counter()
            ren.render(screen, world, "sky")
            log["times"].append(time.perf_counter() - t0)
            log["frames"] += 1
            if log["frames"] % 20 == 0:
                px = pygame.surfarray.array3d(screen).swapaxes(0, 1)
                if px[OUTSIDE].max() > 0:
                    log["leaks"] += 1
            for at, name in (snaps or {}).items():
                if abs(t - at) < dt / 2:
                    pygame.image.save(screen, os.path.join(HERE, "shots", name + ".png"))
    return log, world


def evaluate(tag, log):
    ev = log["events"]
    S = log["samples"]
    arrivals = [(t, pid) for t, kind, pid in ev if kind == "arrive"]
    rejoins = [(t, pid) for t, kind, pid in ev if kind == "rejoin"]
    hits = [(t, pid) for t, kind, pid in ev if kind == "ripple_hit"]
    links = [(t, key) for t, kind, key in ev if kind == "link"]
    arr = {pid: t for t, pid in arrivals}
    print(f"--- {tag}: {log['ppm']:.0f} px/m ---")
    check(S[20.0]["people"] == ["S1"] and S[20.0]["links"] == [] and S[20.0]["ripples"] == 0,
          f"{tag}: one person alone, calm (no threads, no waves)")
    check(sorted(p for _, p in arrivals) == ["S1", "S2", "S3", "S4", "S5", "S6", "S7"],
          f"{tag}: exactly one arrival ripple per person {[(p, t) for t, p in arrivals]}")
    check(("S3b" not in arr) and any(p == "S3b" for _, p in rejoins),
          f"{tag}: re-acquired track S3b recognised as S3 (no new ripple) {rejoins}")
    check(not any(p == "S2" for _, p in rejoins) and arrivals.count((arr.get("S2"), "S2")) == 1,
          f"{tag}: brief camera dropout on S2 changed nothing")
    s1_hit = [t for t, p in hits if p == "S1" and arr["S2"] <= t <= arr["S2"] + 3]
    check(bool(s1_hit), f"{tag}: S2's ripple reached S1's orbit at t={s1_hit[:1]} (arrived {arr['S2']})")
    l12 = [t for t, k in links if set(k) == {"S1", "S2"}]
    check(bool(l12) and l12[0] >= arr["S2"] + config.LINKS["after_arrival_s"] - 0.05
          and (not s1_hit or l12[0] > s1_hit[0]),
          f"{tag}: S1-S2 thread forms after the ripple (t={l12[:1]})")
    check(log["color_changes"] == 0, f"{tag}: every person kept one colour while tracked")
    c = log["colors"]
    check(c.get("S3") == c.get("S3b"), f"{tag}: S3 kept its colour after re-acquire ({c.get('S3')}, {c.get('S3b')})")
    n5 = S[60.8]
    check(len(n5["people"]) == 5 and len(n5["links"]) >= 4 and all(v >= 1 for v in n5["perperson"].values())
          and len(n5["links"]) <= 7,
          f"{tag}: five people form a sparse constellation ({len(n5['links'])} threads, {n5['perperson']})")
    n7 = S[69.5]
    cols7 = [log["colors"].get(i) for i in n7["people"]]
    check(len(n7["people"]) == 7 and len(n7["links"]) >= 6 and all(v >= 1 for v in n7["perperson"].values())
          and len(set(cols7)) == 7,
          f"{tag}: seven people, all connected, seven different colours ({len(n7['links'])} threads, {cols7})")
    check(log["max_links"] <= config.LINKS["max_links_per_person"] + 1,
          f"{tag}: threads per person stay small (max {log['max_links']})")
    s2_d = [t for k, ts in log["dissolves"].items() if "S2" in k for t in ts if 40.5 <= t <= 43]
    check(not s2_d, f"{tag}: no thread dissolved during S2's dropout")
    flick = sum(1 for ts in log["dissolves"].values() for a, b in zip(ts, ts[1:]) if b - a < 3.0)
    check(flick == 0, f"{tag}: no flicker (threads dissolve once each)")
    calm = S[88.0]
    check(calm["people"] == ["S1"] and calm["links"] == [] and calm["energy"].get("S1", 1) < 0.03,
          f"{tag}: back to a calm solo orbit (energy {calm['energy'].get('S1')})")
    end = S[103.0]
    check(end["people"] == [] and end["links"] == [] and end["ripples"] == 0, f"{tag}: empty at the end")


# 1. current floor size
log_a, _ = run_script(config.FLOOR["width_m"], config.FLOOR["length_m"],
                      snaps={20.0: "prog_1_alone", 26.2: "prog_2_ripple", 33.0: "prog_3_thread",
                             60.8: "prog_4_constellation", 69.5: "prog_4b_seven", 88.0: "prog_5_calm_again",
                             3.0: "prog_0_empty_cosmos", 14.0: "prog_1b_planets_orbit"})
evaluate("current floor", log_a)
check(log_a["leaks"] == 0, f"nothing drawn outside the floor mask ({log_a['frames'] // 20} frames sampled)")
check(all(15 <= p <= 20 for p in config.PEOPLE["orbit_periods_s"]) and config.PEOPLE["orbit_arcs"] == 2,
      f"two arcs, {config.PEOPLE['orbit_periods_s']} s per revolution, independent of links")
check(config.LINKS["pulse_repeat_s"] is None, "one pulse each way, then quiet")

# 2. a bigger measured floor on the same projector: same human-scale behaviour
log_b, wb = run_script(6.0, 3.4, render=False)
evaluate("6.0 x 3.4 m floor", log_b)
check(abs(log_b["ppm"] - log_a["ppm"] * 3.0 / 6.0) / log_a["ppm"] < 0.15,
      f"scale comes from the measured size ({log_a['ppm']:.0f} -> {log_b['ppm']:.0f} px/m)")

# 3. people outside the calibrated floor are ignored
w3 = World()
w3.set_geometry(RECT, 3.0, quad=QUAD)
for _ in range(240):
    w3.update(1 / 60, {"out": (20.0, 20.0)})
check(not w3.people["out"].arrived and not w3.ripples, "someone outside the floor never arrives or ripples")

# 3b. someone fully faded out returns within a few seconds under a new id: same colour, no new ripple
w4 = World()
w4.set_geometry(RECT, 3.0, quad=QUAD)
for _ in range(120):
    w4.update(1 / 60, {"A": (400, 300), "B": (900, 300)})
col_a = w4.people["A"].color
for _ in range(int(2.4 * 60)):
    w4.update(1 / 60, {"B": (900, 300)})
gone = "A" not in w4.people and len(w4.ghosts) == 1
w4.events.clear()
for _ in range(60):
    w4.update(1 / 60, {"A2": (410, 305), "B": (900, 300)})
kinds = [e for e in w4.events if e[1] == "A2"]
check(gone and w4.people["A2"].color == col_a and ("rejoin", "A2") in kinds and ("arrive", "A2") not in kinds
      and all(r.src != "A" for r in w4.ripples),
      f"faded-out person returning as a new track keeps colour, no ripple {kinds}")

# 4. prompts can be switched off
w2 = World()
w2.set_geometry(RECT, 3.0, quad=QUAD)
w2.prompts_on = False
s2 = sim.Sim(seed=2)
while w2.t < 45:
    w2.update(1 / 60, s2.step(1 / 60, w2))
check(w2.prompt is None, "prompts off: no prompt appears")

# 5. calibration round-trip (temporary file)
tmp = os.path.join(tempfile.mkdtemp(), "cal.json")
cal = Calibration(path=tmp)
cal.proj_norm = [[0.1, 0.1], [0.9, 0.12], [0.88, 0.9], [0.12, 0.88]]
cal.cam_pts = [[100, 80], [560, 90], [600, 440], [60, 420]]
cal.cam_size = [640, 480]
cal.save()
Hm = Calibration(path=tmp).homography((1920, 1080), (640, 480))
back = map_points(Hm, cal.cam_pts)
err = max(abs(bx - u * 1920) + abs(by - v * 1080) for (bx, by), (u, v) in zip(back, cal.proj_norm))
check(err < 1.0, f"calibration round-trip error {err:.2f} px")

# 6. U -> preview -> type measured size -> confirm (in a temp copy of the project folder)
work = tempfile.mkdtemp()
shutil.copy(REAL_CAL, os.path.join(work, config.CALIBRATION_FILE))
old_cwd = os.getcwd()
os.chdir(work)
try:
    import main as app_mod

    class FakePose:
        cam_size = (1280, 720)
        status = "tracking"
        infer_ms = 0

        def latest(self):
            return None, [], 0

        def stop(self):
            pass

    args = argparse.Namespace(demo=True, sim=False, camera=None, display=None, fullscreen=False, windowed=True,
                              scene="sky", width_m=None, length_m=None, no_control=True, autoquit=None,
                              snapshot=None)
    app = app_mod.App(args)
    app.pose = FakePose()
    before = sha(config.CALIBRATION_FILE)
    dark = np.full((720, 1280, 3), (170, 180, 190), np.uint8)
    tape = np.int32([[300, 250], [980, 240], [1100, 650], [180, 660]])
    cv2.polylines(dark, [tape], True, (200, 90, 20), 12)              # blue tape (BGR)
    Hc = np.diag([app.size[0] / 1280, app.size[1] / 720, 1.0])         # camera -> projector
    a = dict(best=(Hc, 12, []), dark=dark)

    app.finish_auto(a)
    check(app.entry is not None and sha(config.CALIBRATION_FILE) == before,
          "after U: new floor is a preview, file not touched yet")
    app.key("esc")
    check(app.entry is None and sha(config.CALIBRATION_FILE) == before and app.cal.width_m == 3.0,
          "Esc keeps the previous calibration")

    app.finish_auto(a)
    for k in "6.5":
        app.key(k)
    app.key("enter")
    for k in "3.8":
        app.key(k)
    app.key("enter")
    saved = Calibration(path=config.CALIBRATION_FILE)
    backups = [f for f in os.listdir(".") if f.startswith("calibration_backup_")]
    check(app.entry is None and abs(saved.width_m - 6.5) < 1e-6 and abs(saved.length_m - 3.8) < 1e-6
          and saved.H is not None and len(backups) == 1 and sha(backups[0]) == before,
          f"typed 6.5 x 3.8 m: saved, old file kept as {backups}")
    fq = saved.floor_px(app.size) or saved.proj_px(app.size)
    d01 = app.world.dist_m(fq[0], fq[1])
    d12 = app.world.dist_m(fq[1], fq[2])
    check(abs(d01 - 6.5) < 0.01 and abs(d12 - 3.8) < 0.01,
          f"tape corners measure {d01:.2f} x {d12:.2f} m on the floor map: rings, ripples, links use real metres")
    # 7. teach mode: tracking is off in a known way; a friend stands at spots, we click the truth
    import teach as teachmod
    Wd, Hd = app.size
    ang = math.radians(3)

    def tracked(p):                                   # what a slightly-wrong tracker reports
        x, y = p[0] - Wd / 2, p[1] - Hd / 2
        x, y = 0.95 * (x * math.cos(ang) - y * math.sin(ang)), 0.95 * (x * math.sin(ang) + y * math.cos(ang))
        return (x + Wd / 2 + 60, y + Hd / 2 + 25)

    spots = [(0.2, 0.25), (0.5, 0.2), (0.8, 0.3), (0.25, 0.75), (0.55, 0.55), (0.8, 0.8), (0.45, 0.85)]
    spots = [(u * Wd, v * Hd) for u, v in spots]
    app.key("y")
    check(app.teach.active, "Y starts teach mode")
    app._raw_tracks = {}
    app.pointer("down", *spots[0])
    check(len(app.teach.work) == 0, "teach: clicking with nobody tracked adds nothing")
    app.key("esc")
    check(not app.teach.active and not os.path.exists(teachmod.TEACH_FILE), "teach: Esc cancels, nothing saved")
    app.key("y")
    for i, sp in enumerate(spots):
        app._raw_tracks = {"T9": tracked(sp)}
        app.pointer("down", *sp)
        if i == 4:
            app.key("up")
            app.key("up")                                  # ring a bit bigger at the middle spot
    app.key("enter")
    check(os.path.exists(teachmod.TEACH_FILE) and app.teach.on and len(app.teach.pairs) == 7,
          f"teach: 7 spots saved to teach.json ({app.teach.err_cm} cm left)")
    probe = (0.65 * Wd, 0.4 * Hd)                         # a spot that was never taught
    fixed = app.teach.correct(tracked(probe), app.size)
    err_px = math.hypot(fixed[0] - probe[0], fixed[1] - probe[1])
    check(err_px < 4, f"teach: untaught spot corrected to within {err_px:.1f} px (was "
                      f"{math.hypot(tracked(probe)[0] - probe[0], tracked(probe)[1] - probe[1]):.0f} px off)")
    f_mid = app.teach.size_at(spots[4], app.size)
    f_far = app.teach.size_at(spots[0], app.size)
    check(abs(f_mid - 1.21) < 0.02 and abs(f_far - 1.0) < 0.02,
          f"teach: ring size {f_mid:.2f}x where taught bigger, {f_far:.2f}x elsewhere")
    app.begin_confirm("size")
    app.key("enter")
    app.key("enter")
    check(app.teach.on, "teach: changing only the floor size (G) keeps the taught placement")
    app.finish_auto(a)
    app.key("enter")
    app.key("enter")
    check(not app.teach.on and any(f.startswith("teach_backup_") for f in os.listdir(".")),
          "teach: a new calibration retires the old correction (kept as a backup)")
    pygame.display.quit()
finally:
    os.chdir(old_cwd)

check(sha(REAL_CAL) == cal_hash_before, "your saved calibration.json is unchanged")
ts = sorted(log_a["times"])
print(f"render ms at {W}x{H}: median {1000 * ts[len(ts) // 2]:.1f}, p95 {1000 * ts[int(len(ts) * .95)]:.1f}")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
