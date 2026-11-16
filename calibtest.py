"""End-to-end test of the one-key calibration (U), with a simulated camera.

    python calibtest.py

A fake DroidCam films whatever the app is projecting through a known, rotated and
keystoned view onto a beige floor with blue tape (room light mixed in, sensor noise).
Scenarios:
  1. clean floor                         -> check passes, mapping accurate everywhere
  2. blurry bottom-right + a stray wrong marker -> wrong marker rejected, check still
     passes, the bottom-right target is flagged blurry
  3. camera bumped between fit and check -> check FAILS, previous calibration kept
  4. bottom-right unreadable at all      -> coverage reported weak, larger grid tried
The real calibration.json is never touched (runs in a temp copy of the folder).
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config  # noqa: E402

ok_all = True


def check(cond, msg):
    global ok_all
    print(("PASS " if cond else "FAIL ") + msg)
    ok_all &= bool(cond)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


REAL_CAL = os.path.join(HERE, config.CALIBRATION_FILE)
real_hash = sha(REAL_CAL)
CW, CH = 1280, 720


class FakeCam:
    """Films app.screen through H_true (projector px -> camera px)."""

    def __init__(self, app, H_true, blur_br=0.0, stray=False, kill_br=False):
        self.app, self.H, self.blur_br, self.stray, self.kill_br = app, H_true, blur_br, stray, kill_br
        self.cam_size = (CW, CH)
        self.status = "tracking"
        self.infer_ms = 0
        self.seq = 0
        self.roi = None
        rng = np.random.default_rng(3)
        floor = cv2.GaussianBlur(rng.normal(150, 18, (CH, CW, 3)).astype(np.float32), (0, 0), 1.2)
        W, H = app.size
        tape_proj = np.float32([[-0.02 * W, 0.04 * H], [1.03 * W, 0.04 * H], [1.03 * W, 0.97 * H], [-0.02 * W, 0.97 * H]])
        tape_cam = cv2.perspectiveTransform(tape_proj.reshape(-1, 1, 2), H_true).reshape(-1, 2)
        self.tape_cam = tape_cam
        cv2.polylines(floor, [np.int32(tape_cam)], True, (200, 95, 25), 9)
        self.floor = floor
        self.bump = None

    def latest(self):
        self.seq += 1
        scr = pygame.surfarray.array3d(self.app.screen).swapaxes(0, 1)[:, :, ::-1].astype(np.float32)
        H = self.H if self.bump is None else self.bump @ self.H
        warped = cv2.warpPerspective(scr, H, (CW, CH))
        cam = self.floor * 0.75 + warped * 0.45
        if self.stray:                                     # a marker printed somewhere it shouldn't be
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            m = cv2.aruco.generateImageMarker(d, 3, 70)
            pad = cv2.copyMakeBorder(m, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
            cam[40:40 + pad.shape[0], 40:40 + pad.shape[1]] = pad[:, :, None] * 0.9
        x0, y0 = int(0.6 * CW), int(0.58 * CH)                 # near-right of the camera = floor's bottom-right
        if self.kill_br:
            cam[y0:, x0:] = self.floor[y0:, x0:] * 0.75 + 60
        elif self.blur_br:
            cam[y0:, x0:] = cv2.GaussianBlur(cam[y0:, x0:], (0, 0), self.blur_br)
        cam += np.random.default_rng(self.seq).normal(0, 3, cam.shape)
        return np.clip(cam, 0, 255).astype(np.uint8), [], self.seq

    def stop(self):
        pass


def make_app(workdir):
    os.chdir(workdir)
    import main as app_mod
    args = argparse.Namespace(demo=True, sim=False, camera=None, display=None, fullscreen=False, windowed=True,
                              scene="sky", width_m=None, length_m=None, no_control=True, autoquit=None,
                              snapshot=None)
    return app_mod.App(args)


def true_H(app):
    """Projector -> camera. The projector shines from the far (poster) end, the camera stands at the
    bottom edge: the image appears upside down to the camera, and the far end is foreshortened."""
    W, H = app.size
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[1090, 665], [190, 665], [330, 235], [950, 230]])   # turned 180 deg + perspective
    return cv2.getPerspectiveTransform(src, dst)


def run_u(app, cam, bump_at_verify=False, limit=40):
    app.pose = cam
    app._raw_tracks = {}
    app.key("u")
    clock = pygame.time.Clock()
    t0 = time.time()
    stages = []
    while app.auto is not None and time.time() - t0 < limit:
        st = app.auto["stage"] + (str(app.auto.get("grid", "")) if app.auto["stage"] == "grid" else "")
        if not stages or stages[-1] != st:
            stages.append(st)
        if bump_at_verify and app.auto["stage"] == "verify" and cam.bump is None:
            cam.bump = np.float64([[1, 0, 70], [0, 1, 45], [0, 0, 1]])    # tripod knocked
        app.frame(clock.tick(60) / 1000, time.perf_counter())
    return stages


def mapping_error_cm(app, Ht):
    """How far the saved mapping is from the truth, at the play-area corners and centre (in metres -> cm)."""
    Hc = app.cal.homography(app.size, (CW, CH))       # camera -> projector
    pts = np.float32(app.cal.active_px(app.size))
    pts = np.vstack([pts, pts.mean(0)])
    cam = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Ht).reshape(-1, 2)
    back = cv2.perspectiveTransform(cam.reshape(-1, 1, 2), Hc).reshape(-1, 2)
    return max(app.world.dist_m(a, b) for a, b in zip(pts, back)) * 100


work = tempfile.mkdtemp()
shutil.copy(REAL_CAL, os.path.join(work, config.CALIBRATION_FILE))
old_cwd = os.getcwd()
config.AUTOCAL["settle_s"] = 0.05
config.AUTOCAL["timeout_s"] = 3.0
try:
    app = make_app(work)
    Ht = true_H(app)
    before = sha(config.CALIBRATION_FILE)

    # 1. clean
    print("--- 1. clean floor ---")
    st = run_u(app, FakeCam(app, Ht))
    print("    stages:", st, "| report:", app.auto_report[:1])
    check(app.entry is not None and "PASSED" in app.auto_report[0], "check passed -> preview waiting for the size")
    check(sha(config.CALIBRATION_FILE) == before, "nothing saved before the size is confirmed")
    err = mapping_error_cm(app, Ht)
    check(err < 2.0, f"mapping matches the true camera view within {err:.2f} cm everywhere")
    act = np.float32(app.cal.active_px(app.size))
    check(len(act) >= 4 and act[:, 0].min() >= -1 and act[:, 0].max() <= app.size[0] + 1,
          f"play area = footprint overlapping the tape ({len(act)} corners, clipped to where the light lands)")
    app.key("esc")

    # 2. blurry bottom-right + stray marker
    print("--- 2. blurry bottom-right + a stray wrong marker ---")
    cam2 = FakeCam(app, Ht, blur_br=2.2, stray=True)
    st = run_u(app, cam2)
    dbg = app.auto_debug or {}
    bad_ids = sorted({i for i, _ in dbg.get("bad", [])})
    print("    stages:", st, "| rejected marker ids:", bad_ids)
    for ln in app.auto_report:
        print("     ", ln)
    check(3 in bad_ids, "the stray, wrongly placed marker #3 was rejected by the robust fit")
    check(app.entry is not None, "check still passes with one bad sighting and a soft corner")
    err = mapping_error_cm(app, Ht)
    check(err < 3.0, f"bottom-right stays accurate despite the blur ({err:.2f} cm)")
    br = [r for r in dbg.get("targets", []) if r.get("name") == "bottom-right"]
    check(bool(br) and br[0]["ok"], "bottom-right target found where predicted")
    app.key("esc")

    # 3. camera bumped during the check -> keep old
    print("--- 3. camera bumped between fit and check ---")
    app.cal.load()
    app.update_geometry()
    old_cal = (app.cal.proj_norm, app.cal.cam_pts, app.cal.H)
    st = run_u(app, FakeCam(app, Ht), bump_at_verify=True)
    for ln in app.auto_report:
        print("     ", ln)
    check(app.entry is None and "FAILED" in app.auto_report[0], "check FAILED")
    check(sha(config.CALIBRATION_FILE) == before and (app.cal.proj_norm, app.cal.cam_pts, app.cal.H) == old_cal,
          "previous calibration kept (file and live mapping)")

    # 4. bottom-right unreadable
    print("--- 4. bottom-right corner unreadable ---")
    st = run_u(app, FakeCam(app, Ht, kill_br=True))
    print("    stages:", st)
    for ln in app.auto_report:
        print("     ", ln)
    check("grid1" in st, "weak coverage noticed -> retried with the larger, inset grid")
    check(app.entry is None or "PASSED" in app.auto_report[0],
          "never reports success from marker count alone (either verified, or kept the old calibration)")
    if app.entry is not None:
        app.key("esc")
    check(sha(config.CALIBRATION_FILE) == before, "calibration file unchanged after the failed attempts")

    # 5. low camera at the near end: the far end is strongly foreshortened (like the real setup)
    print("--- 5. low camera, squashed far end ---")
    W, H = app.size
    Hlow = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]),
                                       np.float32([[1150, 700], [130, 700], [440, 330], [840, 330]]))
    st = run_u(app, FakeCam(app, Hlow))
    print("    stages:", st)
    for ln in app.auto_report:
        print("     ", ln)
    passed5 = app.entry is not None
    check(passed5, "check passes once markers are pre-shaped for the camera")
    if passed5:
        err = mapping_error_cm(app, Hlow)
        check(err < 3.0, f"far end accurate too ({err:.2f} cm)")
        app.key("esc")
    pygame.display.quit()
finally:
    os.chdir(old_cwd)

check(sha(REAL_CAL) == real_hash, "your real calibration.json is unchanged")
print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
