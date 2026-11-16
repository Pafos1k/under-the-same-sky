"""Under the Sky -- interactive floor projection.

    python main.py --demo        two keyboard people, no camera needed
    python main.py               live: webcam + YOLO pose tracking

Floor output goes to the projector (second display, borderless fullscreen).
The laptop gets a control window with camera preview, debug markers,
calibration and status. Nothing debug-ish is ever drawn on the floor.
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

import audio  # noqa: E402
import autocal  # noqa: E402
import json  # noqa: E402
import sim as simmod  # noqa: E402
import teach as teachmod  # noqa: E402
import config  # noqa: E402
from calibration import Calibration, map_points  # noqa: E402
from scenes import ORDER, SCENES, Renderer  # noqa: E402
from tracker import PoseThread, Tracker, camera_choices, list_cameras  # noqa: E402
from world import World  # noqa: E402

CTRL = "Under the Sky - control"


# ---------------------------------------------------------------------------
def monitors():
    """[(x, y, w, h, primary)] in physical pixels."""
    out = []
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class MONITORINFO(ctypes.Structure):
                _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                            ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

            def cb(hmon, hdc, rect, data):
                mi = MONITORINFO()
                mi.cbSize = ctypes.sizeof(MONITORINFO)
                ctypes.windll.user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
                r = mi.rcMonitor
                out.append((r.left, r.top, r.right - r.left, r.bottom - r.top, bool(mi.dwFlags & 1)))
                return True

            proc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)(cb)
            ctypes.windll.user32.EnumDisplayMonitors(0, 0, proc, 0)
            out.sort(key=lambda m: (not m[4], m[0]))
        except Exception:  # noqa: BLE001
            out = []
    if not out:
        pygame.display.init()
        x = 0
        for i, (w, h) in enumerate(pygame.display.get_desktop_sizes()):
            out.append((x, 0, w, h, i == 0))
            x += w
    return out


def set_topmost(on):
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = pygame.display.get_wm_info()["window"]
        ctypes.windll.user32.SetWindowPos(hwnd, -1 if on else -2, 0, 0, 0, 0, 0x0001 | 0x0002)
    except Exception:  # noqa: BLE001
        pass


class CtrlKeys:
    """Reliable keyboard for the OpenCV control window on Windows.

    Pygame and OpenCV share one Windows message queue. When pygame dispatches the
    control window's key messages, OpenCV drops them (typing "11.2" arrived as "1").
    So we hook the control window's own message handler and queue every key there,
    in order, no matter which library pumps the queue.
    """
    WM_KEYDOWN, WM_CHAR = 0x0100, 0x0102
    SPECIAL = {0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down", 0x7A: "f"}

    def __init__(self, title):
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.u = ctypes.windll.user32
        LRESULT = ctypes.c_ssize_t
        self.PROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        self.u.SetWindowLongPtrW.restype = ctypes.c_void_p
        self.u.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        self.u.CallWindowProcW.restype = LRESULT
        self.u.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                           wintypes.LPARAM]
        self.title = title
        self.queue = []
        self.hooked = {}            # hwnd -> (old proc, our proc)
        self.ok = False
        self.install()

    def install(self):
        top = self.u.FindWindowW(None, self.title)
        if not top:
            self.ok = False
            return False
        hwnds = [top]
        child = self.u.GetWindow(top, 5)               # GW_CHILD: the image area
        while child:
            hwnds.append(child)
            child = self.u.GetWindow(child, 2)         # GW_HWNDNEXT
        for h in hwnds:
            if h in self.hooked:
                continue
            holder = {}

            def proc(hwnd, msg, wp, lp, holder=holder):
                if msg == self.WM_CHAR:
                    c = int(wp)
                    name = {13: "enter", 8: "backspace", 27: "esc"}.get(c)
                    if name is None and 32 <= c < 127:
                        name = chr(c).lower()
                    if name:
                        self.queue.append(name)
                elif msg == self.WM_KEYDOWN and int(wp) in self.SPECIAL:
                    self.queue.append(self.SPECIAL[int(wp)])
                return self.u.CallWindowProcW(holder["old"], hwnd, msg, wp, lp)

            cb = self.PROC(proc)
            old = self.u.SetWindowLongPtrW(h, -4, self.ct.cast(cb, self.ct.c_void_p))   # GWLP_WNDPROC
            holder["old"] = old
            self.hooked[h] = (old, cb)                 # keep the callback alive
        self.ok = True
        return True

    def poll(self):
        if not self.u.IsWindow(next(iter(self.hooked), 0) or 0):
            self.hooked.clear()
            self.install()                             # window was re-created
        out, self.queue = self.queue, []
        return out


def log(text):
    """Append status messages to session.log (what happened, when) - no camera data."""
    try:
        with open("session.log", "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + str(text) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
class App:
    def __init__(self, args):
        self.args = args
        pygame.init()
        self.mons = monitors()
        self.target = self.pick_monitor(args.display)
        self.fullscreen = (args.fullscreen or (self.target is not None and not self.target[4])) \
            and not args.windowed
        self.scene = args.scene
        self.world = World()
        self.cal = Calibration()
        if args.width_m:
            self.cal.width_m = args.width_m
        if args.length_m:
            self.cal.length_m = args.length_m
        self.cal_step = 0               # 0 off, 1 place markers, 2 click camera
        self.cal_sel = 0                # marker selected for arrow-key nudging
        self.auto = None                # auto-calibration state (U key)
        self.auto_report = []           # last U result, shown in the control window
        self.entry = None               # typing the measured floor size (after U / C, or G)
        self.auto_debug = None
        self.cal_clicks = []
        self.drag = None
        self.help = True
        self.demo = args.demo
        self.demo_vis = {"A": True, "B": True}
        self.spots = {"SA": False, "SB": False}
        self.tracking = not args.demo and not (args.sim and args.camera is None)
        self.sim = simmod.Sim() if args.sim else None
        self._dt = 1 / 60
        self.load_tuning()
        self.sound = audio.Ambience()
        self.teach = teachmod.Teach()
        self._raw_tracks = {}
        self.mouse_floor = None
        self.cam_index = args.camera if args.camera is not None else config.TRACKING["camera"]
        self.cam_choices = None
        self.pose = None
        self.tracker = Tracker()
        self.H = None
        self.last_seq = -1
        self.fps = 0.0
        self.msg = ""
        self.msg_t = 0
        self.ctrl_img = None
        self.ctrl_layout = None
        self.next_ctrl = 0.0
        self.show_control = not args.no_control
        if self.show_control:
            cv2.namedWindow(CTRL, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.setMouseCallback(CTRL, self.on_ctrl_mouse)
            self.size_control_window()
        self.ctrlkeys = None
        if self.show_control and sys.platform == "win32":
            try:
                cv2.imshow(CTRL, np.zeros((40, 40, 3), np.uint8))
                cv2.waitKey(1)
                self.ctrlkeys = CtrlKeys(CTRL)
            except Exception as e:  # noqa: BLE001
                log(f"keyboard hook unavailable ({e}); using OpenCV keys")
                self.ctrlkeys = None
        self.make_window()
        self.reset_demo()
        if self.tracking:
            self.start_camera(self.cam_index)

    # -- windows -----------------------------------------------------------
    def pick_monitor(self, idx):
        if idx is not None:
            if 0 <= idx < len(self.mons):
                return self.mons[idx]
            print(f"display {idx} not found; have {len(self.mons)}")
        others = [m for m in self.mons if not m[4]]
        return others[-1] if others else (self.mons[0] if self.mons else None)

    def make_window(self):
        if self.fullscreen and self.target:
            x, y, w, h, _ = self.target
            os.environ["SDL_VIDEO_WINDOW_POS"] = f"{x},{y}"
            pygame.display.quit()
            pygame.display.init()
            self.screen = pygame.display.set_mode((w, h), pygame.NOFRAME)
            set_topmost(True)
            pygame.mouse.set_visible(False)
        else:
            os.environ["SDL_VIDEO_WINDOW_POS"] = "80,60"
            pygame.display.quit()
            pygame.display.init()
            self.screen = pygame.display.set_mode(config.DISPLAY["windowed_size"])
            pygame.mouse.set_visible(True)
        pygame.display.set_caption("Under the Sky - floor")
        self.size = self.screen.get_size()
        import glow
        glow._sprites.clear()
        glow._scaled.clear()
        glow._scaled_bytes = 0
        self.renderer = Renderer(self.size)
        self.update_geometry()

    def update_geometry(self):
        rect = self.cal.active_rect(self.size)
        self.world.set_geometry(rect, self.cal.width_m, self.cal.length_m, quad=self.cal.active_px(self.size),
                                floor_quad=self.cal.floor_px(self.size))
        self.H = None

    def size_control_window(self):
        """Open the control window big on the laptop screen (it can be resized / maximised)."""
        lap = next((m for m in self.mons if m[4]), self.mons[0] if self.mons else None)
        sw, sh = (lap[2], lap[3]) if lap else (1600, 900)
        k = min(0.85 * sw / 1120, 0.85 * sh / 640)
        try:
            cv2.resizeWindow(CTRL, int(1120 * k), int(640 * k))
        except cv2.error:
            pass

    def say(self, text):
        self.msg, self.msg_t = text, time.time()
        print(text, flush=True)
        log(text)

    # -- people sources ----------------------------------------------------
    def norm_to_px(self, u, v):
        """(u, v) in 0..1 across the calibrated floor shape -> projector px."""
        q = np.float32(self.cal.proj_px(self.size))
        top = q[0] + (q[1] - q[0]) * u
        bot = q[3] + (q[2] - q[3]) * u
        return np.array(top + (bot - top) * v, np.float32)

    # -- live tuning (laptop only) -----------------------------------------
    def load_tuning(self):
        try:
            with open(config.TUNE_FILE) as f:
                for k, v in json.load(f).items():
                    if k in config.TUNE:
                        config.TUNE[k] = float(v)
        except (OSError, ValueError):
            pass

    def tune(self, name, delta):
        v = round(min(3.0, max(0.0, config.TUNE[name] + delta)), 2)
        config.TUNE[name] = v
        try:
            with open(config.TUNE_FILE, "w") as f:
                json.dump(config.TUNE, f, indent=2)
        except OSError:
            pass
        self.say(f"{name} {v:.2f}")

    def reset_demo(self):
        D = config.DEMO
        self.demo_pos = {"A": self.norm_to_px(*D["start_a"]), "B": self.norm_to_px(*D["start_b"])}

    def clamp(self, p):
        x, y, w, h = self.world.rect
        p[0] = min(max(p[0], x), x + w)
        p[1] = min(max(p[1], y), y + h)

    def inputs(self, now):
        out = {}
        if self.sim is not None:
            out.update(self.sim.step(self._dt, self.world))
        if self.demo:
            for k in ("A", "B"):
                if self.demo_vis[k]:
                    out[k] = tuple(self.demo_pos[k])
        for k, on in self.spots.items():
            if on:
                out[k] = tuple(self.norm_to_px(*config.SPOTS["a" if k == "SA" else "b"]))
        if self.tracking and self.pose is not None:
            frame, dets, seq = self.pose.latest()
            if seq != self.last_seq:
                self.last_seq = seq
                H = self.homography()
                pts = map_points(H, [d["foot"] for d in dets]) if H is not None else []
                m = config.TRACKING["edge_margin_m"] * self.world.ppm
                quad = np.float32(self.cal.active_px(self.size)).reshape(-1, 1, 2)
                keep = [p for p in pts
                        if cv2.pointPolygonTest(quad, (float(p[0]), float(p[1])), True) >= -m]
                self.tracker.update(keep, now, self.world.ppm)
            lead = (self.pose.infer_ms / 1000.0 + 0.12) if self.pose else 0.0   # inference + phone stream delay
            raw = self.tracker.present(now, lead)
            self._raw_tracks = raw                                  # uncorrected, for teaching
            out.update({tid: self.teach.correct(p, self.size) for tid, p in raw.items()})
        return out

    def homography(self):
        if self.H is None and self.pose is not None and self.pose.cam_size[0]:
            self.H = self.cal.homography(self.size, self.pose.cam_size)
            self.pose.roi = self.floor_roi(self.H, self.pose.cam_size)
        return self.H

    def floor_from_tape(self, H):
        """Find the blue tape in the current camera frame; its corners (in projector px, even past
        the screen edge) are the real measured rectangle - this corrects the angled projection."""
        frame = self.pose.latest()[0] if self.pose else None
        if frame is None or H is None:
            self.cal.floor_norm = None
            return False
        W, Hh = self.size
        screen = np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]]).reshape(-1, 1, 2)
        proj_in_cam = cv2.perspectiveTransform(screen, np.linalg.inv(H)).reshape(4, 2)
        tape, _ = autocal.detect_tape(frame, proj_in_cam)
        if tape is None:
            self.cal.floor_norm = None
            self.say("tape not found in the camera picture: using the marker corners as the floor")
            return False
        cam_q, proj_q = autocal.order_by_projector(np.float32(tape), H)
        self.cal.floor_norm = [[float(x / W), float(y / Hh)] for x, y in proj_q]
        self.auto_debug = dict(t=time.perf_counter(), markers=[], tape=tape)
        self.say("blue tape found: the floor map follows the real tape (angled projection corrected)")
        return True

    def floor_roi(self, H, cam_size):
        """Camera region to search: the floor plus headroom above it for standing bodies."""
        try:
            q = np.float32(map_points(np.linalg.inv(H), self.cal.active_px(self.size)))
        except np.linalg.LinAlgError:
            return None
        w, h = cam_size
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        qw, qh = x1 - x0, y1 - y0
        x0, x1 = x0 - 0.12 * qw, x1 + 0.12 * qw
        y0, y1 = y0 - max(1.6 * qh, 0.35 * h), y1 + 0.06 * qh
        x0, y0 = int(max(0, x0)), int(max(0, y0))
        x1, y1 = int(min(w, x1)), int(min(h, y1))
        if x1 - x0 < 64 or y1 - y0 < 64:
            return None
        return (x0, y0, x1, y1)

    def on_floor(self, cam_pt):
        """Is this camera point (a foot) inside the calibrated floor?"""
        H = self.homography()
        if H is None:
            return False
        (px, py), = map_points(H, [cam_pt])
        quad = np.float32(self.cal.active_px(self.size)).reshape(-1, 1, 2)
        m = config.TRACKING["edge_margin_m"] * self.world.ppm
        return cv2.pointPolygonTest(quad, (float(px), float(py)), True) >= -m

    def start_camera(self, idx):
        if self.pose is not None:
            self.pose.stop()
        self.cam_index = idx
        self.pose = PoseThread(idx)
        self.pose.start()
        self.tracker = Tracker()
        self.last_seq = -1
        self.H = None

    # -- input -------------------------------------------------------------
    # -- teach mode: click where the ring should be under a standing friend --
    def teach_key(self, k):
        T = self.teach
        if k == "enter":
            self.say(T.finish(self.world, self.size))
        elif k == "esc":
            T.cancel()
            self.say("teach cancelled - previous placement kept")
        elif k == "backspace":
            T.undo()
            self.say(f"removed last spot ({len(T.work)} left)")
        elif k in ("up", "down"):
            f = T.resize_last(1.1 if k == "up" else 1 / 1.1)
            self.say(f"ring size at this spot: {f:.2f}x" if f else "click a spot first")
        elif k == "0":
            T.cancel()
            self.say(T.clear())

    def teach_click(self, x, y):
        raw = self._raw_tracks
        if not raw:
            self.say("no one is tracked on the floor - have your friend stand inside the tape")
            return
        tid, pos = min(raw.items(), key=lambda kv: self.world.dist_m(kv[1], (x, y)))
        d = self.world.dist_m(pos, (x, y))
        if len(raw) > 1:
            self.say(f"{len(raw)} people tracked - for teaching, only your friend should be on the floor")
            return
        self.teach.add(pos, (x, y), self.size)     # any distance: even a badly rotated mapping can be taught
        self.say(f"spot {len(self.teach.work)}: the ring was {100 * d:.0f} cm off here")

    def draw_teach_overlay(self):
        """Setup only: a big cursor crosshair and the taught spots, drawn on the floor."""
        scr = self.screen
        if self.mouse_floor is not None:
            x, y = self.mouse_floor
            arm = max(18, int(0.12 * self.world.ppm))
            pygame.draw.line(scr, (255, 255, 255), (x - arm, y), (x + arm, y), 3)
            pygame.draw.line(scr, (255, 255, 255), (x, y - arm), (x, y + arm), 3)
            pygame.draw.circle(scr, (255, 255, 255), (int(x), int(y)), arm // 3, 2)
        rr = config.PEOPLE["ring_radius_m"]
        for ru, rv, tu, tv, f in self.teach.work:
            raw = (ru * self.size[0], rv * self.size[1])
            true = (tu * self.size[0], tv * self.size[1])
            pygame.draw.aaline(scr, (120, 120, 140), raw, true)
            pts = self.world.floor_circle(true, rr * f, n=40)
            pygame.draw.lines(scr, (255, 230, 60), True, pts, 2)

    # -- confirm a new calibration: type the measured floor size ---------------
    def begin_confirm(self, reason):
        """New floor is shown as a preview; nothing is saved until width + length are confirmed."""
        self.entry = dict(field="width", text="", width=None, reason=reason)
        self.say("Type the measured WIDTH of the floor area in metres (marker 1 to 2), Enter. "
                 "Esc keeps your previous calibration.")

    def entry_key(self, k):
        e = self.entry
        if k == "esc":
            self.entry = None
            self.cal.load()                 # the file on disk was never touched
            self.update_geometry()
            self.tracker = Tracker()
            self.say("kept your previous calibration")
            return
        if k == "backspace":
            e["text"] = e["text"][:-1]
            return
        if k == "enter":
            cur = self.cal.width_m if e["field"] == "width" else self.cal.length_m
            txt = e["text"].strip()
            log(f"size entry ({e['field']}) Enter with '{txt}'")
            if not txt:
                if cur is None:
                    self.say("please type a number in metres")
                    return
                val = cur
            else:
                try:
                    val = float(txt)
                except ValueError:
                    val = -1
                if not 0.3 <= val <= 50:
                    self.say(f"'{txt}' isn't a floor size in metres - try again")
                    e["text"] = ""
                    return
            if e["field"] == "width":
                e["width"], e["field"], e["text"] = val, "length", ""
                self.say("Now the measured LENGTH in metres (marker 2 to 3), Enter.")
            else:
                self.commit_calibration(e["width"], val)
            return
        if len(k) == 1 and (k.isdigit() or k == ".") and len(e["text"]) < 6:
            e["text"] += k
            log(f"size entry ({e['field']}): '{e['text']}'")
        elif k not in ("enter", "backspace", "esc"):
            log(f"size entry ignored key '{k}' (only digits and . are used here)")

    def commit_calibration(self, width_m, length_m):
        backup = None
        if os.path.exists(config.CALIBRATION_FILE):
            backup = time.strftime("calibration_backup_%Y%m%d_%H%M%S.json")
            with open(config.CALIBRATION_FILE, "rb") as src, open(backup, "wb") as dst:
                dst.write(src.read())
        self.cal.width_m, self.cal.length_m = float(width_m), float(length_m)
        self.cal.save()
        if self.teach.M is not None and self.entry is not None and self.entry.get("reason") != "size":
            self.teach.retire("calibration changed")     # new camera mapping: the old correction no longer fits
            log("teach correction retired: calibration changed (teach again with Y)")
        self.entry = None
        self.update_geometry()
        self.tracker = Tracker()
        self.say(f"saved: floor {width_m:.2f} x {length_m:.2f} m, {self.world.ppm:.0f} px/m"
                 + (f" (previous calibration kept as {backup})" if backup else ""))

    def key(self, k):
        if self.entry is not None:
            self.entry_key(k)
            return
        if self.teach.active:
            self.teach_key(k)
            return
        if k == "esc":
            if self.auto:
                self.auto = None
                self.say("auto-calibration cancelled")
                return
            if self.cal_step:
                self.cal_step = 0
                self.cal.load()
                self.update_geometry()
                self.say("calibration cancelled")
            elif time.time() - getattr(self, "_esc_t", 0) < 2.0:
                self.quit("Esc pressed twice")
            else:
                self._esc_t = time.time()
                self.say("press Esc again within 2 s to quit")
            return
        if self.cal_step == 1:
            if k == "enter":
                if self.cal.H is not None:
                    self.cal_step = 0
                    self.update_geometry()
                    self.begin_confirm("markers")
                elif self.pose is None or not self.pose.cam_size[0]:
                    self.cal.cam_pts = None
                    self.cal_step = 0
                    self.update_geometry()
                    self.begin_confirm("markers, no camera")
                else:
                    self.cal_step, self.cal_clicks = 2, []
                    self.say("now click markers 1-4 in the camera preview")
            elif k == "backspace":
                self.cal.reset_markers()
                self.update_geometry()
            elif k in ("1", "2", "3", "4"):
                self.cal_sel = int(k) - 1
            elif k in ("up", "down", "left", "right"):
                dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[k]
                x, y = self.cal.proj_px(self.size)[self.cal_sel]
                self.cal.set_corner(self.cal_sel, x + dx * 3, y + dy * 3, self.size)
                self.update_geometry()
            return
        if self.cal_step == 2:
            if k == "backspace" and self.cal_clicks:
                self.cal_clicks.pop()
            return
        if k in ("1", "2", "3"):
            self.scene = ORDER[int(k) - 1]
            self.say(f"scene: {SCENES[self.scene].title}")
        elif k == "m":
            self.demo = not self.demo
            self.say(f"demo people {'on' if self.demo else 'off'}")
        elif k == "q":
            self.demo_vis["A"] = not self.demo_vis["A"]
        elif k == "p":
            self.demo_vis["B"] = not self.demo_vis["B"]
        elif k == "r":
            self.reset_demo()
        elif k == "z":
            self.spots["SA"] = not self.spots["SA"]
            self.say(f"fixed spot A {'on' if self.spots['SA'] else 'off'}")
        elif k == "x":
            self.spots["SB"] = not self.spots["SB"]
            self.say(f"fixed spot B {'on' if self.spots['SB'] else 'off'}")
        elif k == "t":
            self.tracking = not self.tracking
            if self.tracking and self.pose is None:
                self.start_camera(self.cam_index)
            self.say(f"live tracking {'on' if self.tracking else 'off'}")
        elif k == "k":
            self.tracking = True
            if self.cam_choices is None:
                self.cam_choices = camera_choices()
            ch = self.cam_choices
            cur = next((i for i, c in enumerate(ch) if str(c).lower() == str(self.cam_index).lower()
                        or str(self.cam_index).lower() in str(c).lower()), -1)
            self.start_camera(ch[(cur + 1) % len(ch)])
            self.say(f"switching to camera {self.cam_index}")
        elif k in ("[", "]"):
            self.tune("glow", 0.1 if k == "]" else -0.1)
        elif k in (";", "'"):
            self.tune("stars", 0.1 if k == "'" else -0.1)
        elif k in (",", "."):
            self.tune("nebula", 0.1 if k == "." else -0.1)
        elif k == "l":
            self.world.prompts_on = not self.world.prompts_on
            self.say(f"prompts {'on' if self.world.prompts_on else 'off'}")
        elif k == "v":
            on = self.sound.toggle()
            self.say(f"sound {'on' if on else 'off'}" if self.sound.ok else f"no audio device ({self.sound.err})")
        elif k == "j":
            self.sim = None if self.sim else simmod.Sim()
            self.say("simulated people " + ("on (N = next stage)" if self.sim else "off"))
        elif k == "n" and self.sim is not None:
            self.sim.skip()
            self.say("sim: " + self.sim.stage())
        elif k == "u":
            self.start_auto()
        elif k == "g":
            self.begin_confirm("size")
        elif k == "y":
            if self.pose is None:
                self.tracking = True
                self.start_camera(self.cam_index)
            self.teach.start()
            self.say("TEACH: friend stands still on the floor; put the mouse cursor on their feet and click. "
                     "Repeat at 5-9 spots. Up/Down = ring size there, Enter = save, Esc = cancel")
        elif k == "c":
            self.cal.H = None
            self.cal.floor_norm = None
            self.cal.active_norm = None
            if self.pose is None:
                self.tracking = True
                self.start_camera(self.cam_index)
            self.cal_step, self.cal_sel = 1, 0
            self.say("calibration: drag the 4 markers to the floor corners, then Enter")
        elif k == "h":
            self.help = not self.help
        elif k == "f":
            self.fullscreen = not self.fullscreen
            self.make_window()
            self.reset_demo()
        elif k in ("w", "a", "s", "d", "up", "down", "left", "right"):
            step = 0.08 * self.world.ppm
            who = "A" if k in "wasd" else "B"
            dx, dy = {"w": (0, -1), "s": (0, 1), "a": (-1, 0), "d": (1, 0), "up": (0, -1),
                      "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[k]
            self.demo_pos[who] += (dx * step, dy * step)
            self.clamp(self.demo_pos[who])

    def held_keys(self, dt):
        if not self.demo or self.cal_step:
            return
        ks = pygame.key.get_pressed()
        v = config.DEMO["move_speed_m_s"] * self.world.ppm * dt
        for who, (u, d, l, r) in (("A", (pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d)),
                                  ("B", (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT))):
            dx = ks[r] - ks[l]
            dy = ks[d] - ks[u]
            if dx or dy:
                n = math.hypot(dx, dy)
                self.demo_pos[who] += (dx / n * v, dy / n * v)
                self.clamp(self.demo_pos[who])

    PG_KEYS = {pygame.K_ESCAPE: "esc", pygame.K_RETURN: "enter", pygame.K_KP_ENTER: "enter",
               pygame.K_BACKSPACE: "backspace", pygame.K_F11: "f", pygame.K_UP: "up",
               pygame.K_DOWN: "down", pygame.K_LEFT: "left", pygame.K_RIGHT: "right"}
    HELD = ("w", "a", "s", "d", "up", "down", "left", "right")

    def pointer(self, kind, x, y):
        """Mouse in floor coordinates (from the floor window or the minimap)."""
        if self.teach.active:
            if kind == "down":
                self.teach_click(x, y)
            return
        if self.cal_step == 1:
            pts = self.cal.proj_px(self.size)
            if kind == "down":
                d = [math.hypot(px - x, py - y) for px, py in pts]
                self.drag = ("corner", int(np.argmin(d)))
                self.cal_sel = self.drag[1]
            if kind in ("down", "move") and self.drag and self.drag[0] == "corner":
                self.cal.set_corner(self.drag[1], x, y, self.size)
                self.update_geometry()
        elif self.demo and kind == "down":
            best = min(("A", "B"), key=lambda k: np.hypot(*(self.demo_pos[k] - (x, y))))
            self.drag = ("person", best)
            self.demo_pos[best][:] = (x, y)
        elif kind == "move" and self.drag and self.drag[0] == "person":
            self.demo_pos[self.drag[1]][:] = (x, y)
            self.clamp(self.demo_pos[self.drag[1]])
        if kind == "up":
            self.drag = None

    def pygame_events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.quit("floor window closed")
            elif e.type == pygame.KEYDOWN:
                k = self.PG_KEYS.get(e.key)
                if k is None and e.unicode and e.unicode.isprintable():
                    k = e.unicode.lower()
                # held movement keys are handled continuously in held_keys()
                if k and not (self.demo and not self.cal_step and k in self.HELD):
                    self.key(k)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.pointer("down", *e.pos)
            elif e.type == pygame.MOUSEMOTION:
                self.mouse_floor = e.pos
                if e.buttons[0]:
                    self.pointer("move", *e.pos)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                self.pointer("up", *e.pos)

    # -- control window ----------------------------------------------------
    CV_KEYS = {27: "esc", 13: "enter", 8: "backspace", 2490368: "up", 2621440: "down",
               2424832: "left", 2555904: "right", 7995392: "f"}

    def cv_key(self, k):
        name = self.CV_KEYS.get(k)
        if name is None and 0 <= (k & 0xFF) < 128 and chr(k & 0xFF).isprintable():
            name = chr(k & 0xFF).lower()
        if name:
            self.key(name)

    def on_ctrl_mouse(self, ev, x, y, flags, _):
        lay = self.ctrl_layout
        if lay is None:
            return
        kind = {cv2.EVENT_LBUTTONDOWN: "down", cv2.EVENT_LBUTTONUP: "up"}.get(ev)
        if ev == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            kind = "move"
        if kind is None:
            return
        mx, my, mw, mh = lay["mini"]
        cx, cy, cw, ch, cs = lay["cam"]
        if self.cal_step == 2 and kind == "down" and cx <= x < cx + cw and cy <= y < cy + ch:
            self.cal_clicks.append(((x - cx) / cs, (y - cy) / cs))
            if len(self.cal_clicks) == 4:
                self.cal.cam_pts = [list(map(float, p)) for p in self.cal_clicks]
                self.cal.H = None
                self.cal.cam_size = list(self.pose.cam_size)
                self.cal_step = 0
                self.cal_clicks = []
                self.floor_from_tape(self.cal.homography(self.size, self.pose.cam_size))
                self.update_geometry()
                self.begin_confirm("manual")
            return
        if mx <= x < mx + mw and my <= y < my + mh or (kind != "down" and self.drag):
            fx = (x - mx) / mw * self.size[0]
            fy = (y - my) / mh * self.size[1]
            self.pointer(kind, fx, fy)

    def draw_control(self, now):
        W, Hc = 1120, 640
        img = np.full((Hc, W, 3), 22, np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        # camera preview
        cw, ch = 720, 405
        frame, dets, _ = self.pose.latest() if self.pose else (None, [], 0)
        cam_scale = 1.0
        if frame is not None and self.tracking:
            fh, fw = frame.shape[:2]
            cam_scale = min(cw / fw, ch / fh)
            view = cv2.resize(frame, (int(fw * cam_scale), int(fh * cam_scale)))
            img[10:10 + view.shape[0], 10:10 + view.shape[1]] = view
            sub = img[10:10 + view.shape[0], 10:10 + view.shape[1]]
            for d in dets:
                if not self.on_floor(d["foot"]):
                    continue                  # people off the floor are ignored entirely
                x1, y1, x2, y2 = [int(v * cam_scale) for v in d["box"]]
                cv2.rectangle(sub, (x1, y1), (x2, y2), (90, 90, 90), 1)
                if d["kpts"] is not None:
                    for k in (15, 16):
                        kx, ky = d["kpts"][k]
                        if kx > 0:
                            cv2.circle(sub, (int(kx * cam_scale), int(ky * cam_scale)), 3, (255, 200, 80), -1)
                fx_, fy_ = d["foot"]
                col = (80, 255, 120) if d["kind"] == "ankle" else (0, 180, 255)
                cv2.circle(sub, (int(fx_ * cam_scale), int(fy_ * cam_scale)), 7, col, 2)
            H = self.homography()
            if H is not None:
                Hi = np.linalg.inv(H)
                quad = map_points(Hi, self.cal.proj_px(self.size))
                cv2.polylines(sub, [np.int32([(p[0] * cam_scale, p[1] * cam_scale) for p in quad])],
                              True, (200, 120, 60), 1)
                for tid, pos in self.tracker.present(now).items():
                    (px, py), = map_points(Hi, [pos])
                    cv2.putText(sub, tid, (int(px * cam_scale) + 8, int(py * cam_scale) - 8), font, 0.5,
                                (255, 255, 255), 1)
            dbg = self.auto_debug
            if dbg and now - dbg["t"] < 90:
                def poly(pts, col, th):
                    if pts is not None and len(pts) >= 3:
                        cv2.polylines(sub, [np.int32(np.float32(pts) * cam_scale)], True, col, th)
                poly(dbg.get("footprint"), (255, 80, 255), 2)      # where the projector's light lands
                poly(dbg.get("tape"), (255, 140, 40), 2)           # the blue tape
                poly(dbg.get("active"), (60, 255, 60), 3)          # play area = overlap
                for _, m in dbg.get("good", []):
                    cv2.polylines(sub, [np.int32(m * cam_scale)], True, (60, 220, 60), 1)
                for _, m in dbg.get("bad", []):
                    cv2.polylines(sub, [np.int32(m * cam_scale)], True, (40, 40, 255), 2)
                for m in dbg.get("markers", []):
                    cv2.polylines(sub, [np.int32(m * cam_scale)], True, (60, 255, 60), 2)
                for r in dbg.get("targets", []):
                    px_, py_ = r["cam_pred"]
                    col = (60, 255, 60) if r["ok"] else (40, 40, 255)
                    cv2.drawMarker(sub, (int(px_ * cam_scale), int(py_ * cam_scale)), (255, 255, 255),
                                   cv2.MARKER_CROSS, 16, 1)
                    if r["cam_found"] is not None:
                        fx2, fy2 = r["cam_found"]
                        cv2.circle(sub, (int(fx2 * cam_scale), int(fy2 * cam_scale)), 9, col, 2)
                    label = r.get("name", "") + (" OK" if r["ok"] else " FAIL") + (" blur" if r["blur"] else "")
                    cv2.putText(sub, label, (int(px_ * cam_scale) + 10, int(py_ * cam_scale) - 10), font, 0.5, col, 1)
            for i, (px, py) in enumerate(self.cal_clicks):
                cv2.drawMarker(sub, (int(px * cam_scale), int(py * cam_scale)), (0, 255, 255),
                               cv2.MARKER_CROSS, 18, 2)
                cv2.putText(sub, str(i + 1), (int(px * cam_scale) + 6, int(py * cam_scale) - 6), font, 0.6,
                            (0, 255, 255), 2)
        else:
            cv2.rectangle(img, (10, 10), (10 + cw, 10 + ch), (40, 40, 40), 1)
            label = self.pose.status if (self.pose and self.tracking) else "live tracking off (demo / spots)"
            cv2.putText(img, label, (30, 210), font, 0.6, (160, 160, 160), 1)
        # floor minimap
        mw = 380
        mh = int(mw * self.size[1] / self.size[0])
        mx, my = W - mw - 10, 10
        small = pygame.transform.smoothscale(self.screen, (mw, mh))
        mini = np.ascontiguousarray(pygame.surfarray.array3d(small).swapaxes(0, 1)[:, :, ::-1])
        img[my:my + mh, mx:mx + mw] = mini
        cv2.rectangle(img, (mx - 1, my - 1), (mx + mw, my + mh), (70, 70, 70), 1)
        # status
        y = my + mh + 24
        st = [f"scene {ORDER.index(self.scene) + 1}: {SCENES[self.scene].title}",
              f"fps {self.fps:.0f}   people {len(self.world.people)}   links "
              f"{sum(1 for l in self.world.links.values() if l.state == 'active')}",
              f"demo {'ON' if self.demo else 'off'}   spots A {'ON' if self.spots['SA'] else 'off'}"
              f" / B {'ON' if self.spots['SB'] else 'off'}",
              f"tracking {'ON' if self.tracking else 'off'}  cam {self.cam_index}"
              + (f"  {self.pose.infer_ms:.0f} ms" if self.pose and self.tracking else ""),
              f"calibration: {'saved' if self.cal.calibrated else 'NOT calibrated (default mapping)'}",
              f"floor {self.cal.width_m:.2f} m wide, {self.world.ppm:.0f} px/m",
              ("placement: TEACHING " + str(len(self.teach.work)) + " spots" if self.teach.active else
               f"placement: taught ({len(self.teach.pairs)} spots, ~{self.teach.err_cm} cm)" if self.teach.on
               else "placement: not taught (Y)"),
              f"glow {config.TUNE['glow']:.1f} [ ]   stars {config.TUNE['stars']:.1f} ; '   "
              f"nebula {config.TUNE['nebula']:.1f} , .",
              f"prompts {'ON' if self.world.prompts_on else 'off'} (L)   sound "
              f"{'ON' if self.sound.on else 'off'} (V)",
              ("sim: " + self.sim.stage() + " (J off, N next)") if self.sim else "sim off (J)"]
        for s in st:
            cv2.putText(img, s, (mx, y), font, 0.46, (210, 210, 210), 1)
            y += 21
        if self.entry is not None:
            e = self.entry
            cur = self.cal.width_m if e["field"] == "width" else self.cal.length_m
            label = ("WIDTH  (marker 1 -> 2)" if e["field"] == "width" else "LENGTH (marker 2 -> 3)")
            lines = ["NEW FLOOR - PREVIEW ONLY, NOT SAVED YET" if e["reason"] != "size" else "FLOOR SIZE",
                     f"Measured {label} in metres:  {e['text']}_",
                     f"(Enter with nothing typed keeps {cur:.2f} m)" if cur else "(type a number)",
                     ("width " + f"{e['width']:.2f} m entered" if e["width"] else ""),
                     "Enter = next / save    Esc = keep previous calibration"]
            yy = 10 + ch + 30
            for s in lines:
                if s:
                    cv2.putText(img, s, (10, yy), font, 0.62, (0, 220, 255), 1 if yy > 10 + ch + 40 else 2)
                yy += 27
        elif self.auto:
            st = self.auto["stage"]
            stage = ("looking at the dark floor" if st == "dark" else
                     f"reading marker grid {self.auto['label']} ({len(self.auto['frames'])} frames)" if st == "grid"
                     else "reading the empty floor" if st in ("dark", "white")
                     else "checking: centre + 4 corner targets")
            yy = 10 + ch + 30
            for s in ["AUTO-CALIBRATION: " + stage, "keep people off the floor for a few seconds",
                      "Esc = cancel"]:
                cv2.putText(img, s, (10, yy), font, 0.6, (0, 220, 255), 1)
                yy += 26
        elif self.cal_step:
            lines = (["CALIBRATION 1/2: drag the 4 markers (minimap or floor window)",
                      "to the corners of your floor area - any 4-corner shape.",
                      f"1-4 select marker (now {self.cal_sel + 1}), arrows nudge it",
                      "Enter = next, Backspace = reset, Esc = cancel"] if self.cal_step == 1 else
                     [f"CALIBRATION 2/2: click marker {len(self.cal_clicks) + 1} in the camera view",
                      "in order 1-4. Backspace = undo, Esc = cancel"])
            yy = 10 + ch + 30
            for s in lines:
                cv2.putText(img, s, (10, yy), font, 0.6, (0, 220, 255), 1)
                yy += 26
        elif self.auto_report and time.time() - getattr(self, "_report_t", 0) < 120:
            yy = 10 + ch + 30
            for i, s in enumerate(self.auto_report[:7]):
                col = (60, 255, 60) if "PASSED" in s or s.endswith("cm)") else \
                    (80, 80, 255) if ("FAIL" in s) else (0, 220, 255)
                cv2.putText(img, s[:90], (10, yy), font, 0.55, col, 1)
                yy += 24
        elif self.help:
            keys = ["1/2/3 scene    M demo people    Q / P toggle demo A / B",
                    "A: WASD   B: arrows (or drag in the minimap)    R reset demo",
                    "Z / X fixed spots A / B    T tracking on/off    K next camera",
                    "U auto-calibrate (tape)   C manual   G floor size   F fullscreen   Esc x2 quit",
                    "J simulated people   N next stage   L prompts   V sound   Y teach placement",
                    "Tune for the room:  [ ] glow   ; ' stars   , . nebula"]
            yy = 10 + ch + 30
            for s in keys:
                cv2.putText(img, s, (10, yy), font, 0.52, (150, 170, 200), 1)
                yy += 24
        if self.msg and time.time() - self.msg_t < 4:
            cv2.putText(img, self.msg, (10, Hc - 14), font, 0.55, (120, 255, 160), 1)
        self.ctrl_layout = dict(mini=(mx, my, mw, mh), cam=(10, 10, cw, ch, cam_scale))
        self.ctrl_img = img
        cv2.imshow(CTRL, img)
        k = cv2.waitKeyEx(1)
        if k != -1 and not (self.ctrlkeys is not None and self.ctrlkeys.ok):
            self.cv_key(k)
        try:
            closed = cv2.getWindowProperty(CTRL, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            closed = True
        if closed:                       # closing the laptop window never stops the floor
            print("control window was closed - reopening it (Esc twice or Ctrl+C quits)", flush=True)
            cv2.namedWindow(CTRL, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.setMouseCallback(CTRL, self.on_ctrl_mouse)
            self.size_control_window()

    # -- auto calibration (U) ---------------------------------------------
    # black -> marker grid (A, then larger inset grid B if coverage is weak) -> robust fit
    # -> blue tape vs projector footprint -> verification targets -> keep or replace
    def start_auto(self):
        if self.pose is None:
            self.tracking = True
            self.start_camera(self.cam_index)
        if self._raw_tracks:
            self.say(f"U needs an empty floor: {len(self._raw_tracks)} person(s) tracked - clear the floor, then U")
            return
        self.cal_step = 0
        now = time.perf_counter()
        self.auto = dict(stage="grid", t=now, start=now, seq=None, frames=[], cands=[], corners={},
                         grid=0, report=[], lag=0.0)
        self.auto_debug = None
        self._show_grid(self.auto, 0, now)
        self.say("U: reading the floor - keep it empty for ~20 s")

    def _fresh(self, a, frame, seq, now, need, wait=None):
        """Collect `need` frames that arrived after the projector changed (and the camera caught up)."""
        if now - a["t"] < (config.AUTOCAL["settle_s"] if wait is None else wait):
            a["seq"] = seq
            return False
        if seq != a["seq"] and frame is not None:
            a["seq"] = seq
            a["frames"].append(frame.copy())
        return len(a["frames"]) >= need

    def _next_stage(self, a, stage, now):
        a["stage"], a["t"], a["frames"] = stage, now, []

    def auto_step(self, now):
        A = config.AUTOCAL
        a = self.auto
        frame, _, seq = self.pose.latest() if self.pose else (None, [], -1)
        if frame is None or not self.pose.cam_size[0]:
            self.screen.fill((0, 0, 0))
            a["t"] = now
            if now - a["start"] > 40:
                self.auto = None
                self.say("U: camera not ready (" + (self.pose.status if self.pose else "off") + ")")
            return
        wait_after = max(A["settle_s"], a["lag"] + 1.0)      # the camera feed runs behind the projector
        if a["stage"] == "dark":
            self.screen.fill((0, 0, 0))
            if self._fresh(a, frame, seq, now, 3, wait_after):
                a["dark"] = np.mean(a["frames"], axis=0).astype(np.uint8)
                self._save_calib_frame("dark", a["dark"])
                self._next_stage(a, "white", now)
            return
        if a["stage"] == "white":                          # reference for the check: plain white field
            self.screen.fill((255, 255, 255))
            if self._fresh(a, frame, seq, now, 3, wait_after):
                a["white"] = np.mean(a["frames"], axis=0).astype(np.uint8)
                self._prepare_verify(a, now)
            return
        if a["stage"] == "grid":
            self.screen.blit(a["surf"], (0, 0))
            if now - a["t"] < A["settle_s"]:
                a["seq"] = seq
                return
            if seq != a["seq"]:
                a["seq"] = seq
                c = autocal.detect_candidates(frame, a["grid_corners"])
                if c and not a.get("seen"):                    # proof the camera now shows THIS pattern
                    a["seen"] = True
                    a["lag"] = max(a["lag"], now - a["t"])
                    log(f"U: camera shows grid {a['label']} after {now - a['t']:.1f} s")
                if a.get("seen"):
                    a["cands"] += c
                    a["frames"].append(frame.copy())
            if len(a["frames"]) < A["frames"] and now - a["t"] < A["settle_s"] + A["timeout_s"]:
                return
            self._save_calib_frame(f"grid_{a['label']}", a["frames"][-1] if a["frames"] else None)
            fit = autocal.robust_fit(a["cands"], a["corners"], self.size)
            cov = autocal.coverage(fit["good"], a["corners"], self.size) if fit else None
            a["fit"], a["cov"] = fit, cov
            if fit is not None:
                ids_good = sorted({i for i, _ in fit["good"]})
                ids_bad = sorted({i for i, _ in fit["bad"]})
                log(f"U grid {a['label']}: reliable markers {ids_good}, rejected {ids_bad}, "
                    f"fit error {fit['err']:.1f} px, coverage {cov}")
            if fit is not None and cov["empty"]:
                cov["empty"] = self._floor_names(fit["H"], cov["empty"])
            if fit is not None and cov["ok"]:
                self._next_stage(a, "dark", now)             # fresh empty-floor frame, then the check
            elif self._next_grid(a, fit) is not None:
                nxt = self._next_grid(a, fit)
                why = "no reliable markers" if fit is None else "weak coverage (" + (", ".join(cov["empty"]) or "small spread") + ")"
                how = ("markers pre-shaped to look square to the camera" if nxt == 3
                       else "larger markers kept off the edges")
                self.say(f"U: {why} - trying {how}")
                self._show_grid(a, nxt, now)
            else:
                why = "no reliable markers" if fit is None else "no reliable markers in the " + \
                    (", ".join(cov["empty"]) or "outer area") + " of the floor"
                self.fail_auto(f"{why}. Check the camera sees the whole projection, in focus; "
                               "dim nearby lights if the floor is washed out")
            return
        if a["stage"] == "verify":
            self.screen.blit(a["surf"], (0, 0))
            if not self._fresh(a, frame, seq, now, 3, wait_after):
                if now - a["t"] < wait_after + A["timeout_s"]:
                    return
                if not a["frames"]:
                    self.fail_auto("no camera frames during the check")
                    return
            lit = np.mean(a["frames"], axis=0).astype(np.uint8)
            self._save_calib_frame("verify", lit)
            self._finish_verify(a, lit)

    def _save_calib_frame(self, name, frame):
        """Keep the camera frames U used (empty floor + patterns only) to diagnose calibration."""
        if frame is None or not config.AUTOCAL.get("save_frames", True):
            return
        try:
            os.makedirs("calib_frames", exist_ok=True)
            cv2.imwrite(os.path.join("calib_frames", name + ".jpg"), frame)
        except Exception:  # noqa: BLE001
            pass

    def _floor_names(self, H, image_quadrants):
        """Translate projector-image quadrants into the floor's own names (top = poster side,
        bottom = projector side, left/right as seen from the bottom edge) via the camera view."""
        W, Hh = self.size
        Hi = np.linalg.inv(H)
        fp = cv2.perspectiveTransform(np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]]).reshape(-1, 1, 2), Hi).reshape(4, 2)
        centre = fp.mean(0)
        out = []
        for q in image_quadrants:
            u = 0.25 if q.endswith("left") else 0.75
            v = 0.25 if q.startswith("top") else 0.75
            c = cv2.perspectiveTransform(np.float32([[[u * W, v * Hh]]]), Hi)[0, 0]
            out.append(autocal.name_areas([(0, 0), tuple(c)], centre)[1])
        return out

    def _next_grid(self, a, fit):
        """A -> B (larger, inset) -> adaptive (pre-shaped, once a first fit exists) / C (huge)."""
        tried = a.setdefault("tried", [0])
        usable = fit is not None and len({i for i, _ in fit["good"]}) >= 3
        order = [1, 3, 2] if usable else [1, 2, 3]
        for g in order:
            if g in tried or (g == 3 and not usable):
                continue
            return g
        return None

    def _show_grid(self, a, which, now):
        a.setdefault("tried", [])
        if which not in a["tried"]:
            a["tried"].append(which)
        a["label"] = "ABCD"[which]
        if which == 3:
            a["surf"], a["grid_corners"] = autocal.make_adaptive_grid(a["fit"]["H"], self.size, self.pose.cam_size)
            log(f"U: adaptive grid with {len(a['grid_corners'])} pre-shaped markers")
        else:
            a["surf"], a["grid_corners"] = autocal.make_grid(self.size, **autocal.GRIDS[which])
        a["corners"].update(a["grid_corners"])
        a["grid"] = which
        a.pop("seen", None)
        self._next_stage(a, "grid", now)

    def _prepare_verify(self, a, now):
        H = a["fit"]["H"]
        footprint = cv2.perspectiveTransform(np.float32([[0, 0], [self.size[0], 0], [self.size[0], self.size[1]],
                                                         [0, self.size[1]]]).reshape(-1, 1, 2),
                                             np.linalg.inv(H)).reshape(4, 2)
        tape, _ = autocal.detect_tape(a["dark"], footprint)
        footprint_cam, tape_proj, active = autocal.active_area(H, tape, self.size)
        a.update(tape_cam=tape, footprint_cam=footprint_cam, tape_proj=tape_proj, active=active)
        a["surf"], a["targets"], a["radius"] = autocal.make_targets(active, self.size)
        self.say("U: markers read" + (", blue tape found" if tape is not None else ", tape NOT found (using the full footprint)")
                 + " - checking with targets")
        self._next_stage(a, "verify", now)

    def _cand_world(self, a):
        from world import World
        tw = World()
        act = [tuple(p) for p in a["active"]]
        xs, ys = [p[0] for p in act], [p[1] for p in act]
        rect = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        fq = [tuple(p) for p in a["tape_proj"]] if a.get("tape_proj") is not None else None
        tw.set_geometry(rect, self.cal.width_m, self.cal.length_m, quad=act, floor_quad=fq)
        return tw

    def _finish_verify(self, a, lit):
        H = a["fit"]["H"]
        tw = self._cand_world(a)
        res = autocal.find_targets(a["white"], lit, H, a["targets"], a["radius"], self.size, tw,
                                   config.AUTOCAL["verify_tol_m"])
        Hi = np.linalg.inv(H)
        act_cam = cv2.perspectiveTransform(np.float32(a["active"]).reshape(-1, 1, 2), Hi).reshape(-1, 2)
        names = autocal.name_areas([r["cam_pred"] for r in res], act_cam.mean(0))
        for r, n in zip(res, names):
            r["name"] = n
        a["results"] = res
        try:                                               # annotated copy for diagnosis
            vis = lit.copy()
            cv2.polylines(vis, [np.int32(act_cam)], True, (60, 255, 60), 2)
            if a.get("tape_cam") is not None:
                cv2.polylines(vis, [np.int32(a["tape_cam"])], True, (255, 140, 40), 2)
            cv2.polylines(vis, [np.int32(a["footprint_cam"])], True, (255, 80, 255), 2)
            for r, n in zip(res, names):
                px_, py_ = r["cam_pred"]
                cv2.drawMarker(vis, (int(px_), int(py_)), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
                cv2.putText(vis, n, (int(px_) + 8, int(py_) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                if r["cam_found"] is not None:
                    cv2.circle(vis, (int(r["cam_found"][0]), int(r["cam_found"][1])), 12, (0, 0, 255), 2)
            self._save_calib_frame("verify_annotated", vis)
        except Exception:  # noqa: BLE001
            pass
        self.auto_debug = dict(t=time.perf_counter(), footprint=a["footprint_cam"], tape=a.get("tape_cam"),
                               active=act_cam, good=a["fit"]["good"], bad=a["fit"]["bad"], targets=res,
                               cov=a["cov"])
        lines = []
        for r in res:
            if r["ok"]:
                lines.append(f"{r['name']}: OK ({100 * r['err_m']:.0f} cm)" + (" - BLURRY, check focus/placement" if r["blur"] else ""))
            else:
                lines.append(f"{r['name']}: FAILED - {r['why']}")
        for ln in lines:
            log("U check " + ln)
        self.auto = None
        if all(r["ok"] for r in res):
            self.auto_report = ["CHECK PASSED"] + lines
            self._report_t = time.time()
            self.apply_auto(H, a)
        else:
            bad = ", ".join(r["name"] for r in res if not r["ok"])
            self.auto_report = ["CHECK FAILED - previous calibration kept"] + lines
            self._report_t = time.time()
            self.fail_auto(f"check failed at {bad}. Press U to retry, or C to match the four corners by hand",
                           keep_debug=True)

    def apply_auto(self, H, a):
        """Verified: show the new floor as a preview, then confirm with the measured size."""
        W, Hh = self.size
        tape_proj = a.get("tape_proj")
        self.cal.H = (np.diag([1.0 / W, 1.0 / Hh, 1.0]) @ H).tolist()
        self.cal.cam_size = list(self.pose.cam_size)
        if tape_proj is not None and a.get("tape_cam") is not None:
            cam_q, proj_q = autocal.order_by_projector(np.float32(a["tape_cam"]), H)
            self.cal.proj_norm = [[min(max(x / W, 0.0), 1.0), min(max(y / Hh, 0.0), 1.0)] for x, y in proj_q]
            self.cal.cam_pts = cam_q.tolist()
            self.cal.floor_norm = [[float(x / W), float(y / Hh)] for x, y in proj_q]
        else:
            self.cal.proj_norm = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            self.cal.cam_pts = None
            self.cal.floor_norm = None
        self.cal.active_norm = [[float(x / W), float(y / Hh)] for x, y in a["active"]]
        self.update_geometry()
        self.tracker = Tracker()
        self.say("U: check passed - new floor shown as a preview")
        self.begin_confirm("auto")

    def fail_auto(self, why, keep_debug=False):
        self.auto = None
        if not keep_debug:
            self.auto_report = ["U FAILED - previous calibration kept", why]
            self._report_t = time.time()
        self.cal.load()                          # nothing on disk was touched
        self.update_geometry()
        self.say("U failed: " + why + " (previous calibration kept)")

    def finish_auto(self, a):
        """Accept a fit directly (used by tests): a = dict(best=(H, n, found), dark=frame)."""
        H = a["best"][0]
        fp = cv2.perspectiveTransform(np.float32([[0, 0], [self.size[0], 0], [self.size[0], self.size[1]],
                                                  [0, self.size[1]]]).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(4, 2)
        tape, _ = autocal.detect_tape(a["dark"], fp)
        footprint_cam, tape_proj, active = autocal.active_area(H, tape, self.size)
        self.say("auto-calibrated: tape frame found. Preview." if tape is not None else "auto-calibrated. Preview.")
        self.apply_auto(H, dict(tape_cam=tape, tape_proj=tape_proj, active=active))

    # -- main loop ---------------------------------------------------------
    def quit(self, why):
        print(f"quitting: {why}", flush=True)
        log(f"quitting: {why}")
        self.running = False

    def frame(self, dt, now):
        # The control window's key messages must be read before pygame pumps the shared
        # Windows message queue, or typed keys get lost. Drain them in order, every frame.
        if self.show_control:
            if self.ctrlkeys is not None and self.ctrlkeys.ok:
                for k in self.ctrlkeys.poll():
                    self.key(k)
            else:
                for _ in range(16):
                    k = cv2.waitKeyEx(1)
                    if k == -1:
                        break
                    self.cv_key(k)
        self.pygame_events()
        self.held_keys(dt)
        pygame.mouse.set_visible(bool(self.cal_step == 1 or self.teach.active or not self.fullscreen))
        self._dt = dt
        self.world.size_at = lambda pos: self.teach.size_at(pos, self.size)
        self.world.update(dt, self.inputs(now))
        for ev in self.world.events:
            self.sound.event(ev[0])
        self.world.events.clear()
        if self.auto:
            self.auto_step(now)
        elif self.cal_step:
            pts = self.cal.proj_px(self.size)
            act = self.cal_sel if self.cal_step == 1 else len(self.cal_clicks)
            self.renderer.calibration_overlay(self.screen, pts, act, self.cal_step)
        else:
            self.renderer.render(self.screen, self.world, self.scene)
            if self.teach.active:
                self.draw_teach_overlay()
        pygame.display.flip()
        if self.show_control and now >= self.next_ctrl:
            self.next_ctrl = now + 1 / 20
            self.draw_control(now)

    def report_error(self):
        import traceback
        tb = traceback.format_exc()
        now = time.time()
        if now - getattr(self, "_last_err", 0) > 2.0:      # don't flood the terminal
            self._last_err = now
            print("ERROR (the show keeps running):\n" + tb, flush=True)
            try:
                with open("errors.log", "a") as f:
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + tb + "\n")
            except OSError:
                pass
            self.say("error logged to errors.log - still running")

    def run(self):
        clock = pygame.time.Clock()
        self.running = True
        start = time.perf_counter()
        fps_cfg = config.DISPLAY["fps"]
        while self.running:
            dt = min(clock.tick(fps_cfg) / 1000.0, 0.05)
            now = time.perf_counter()
            self.fps = 0.95 * self.fps + 0.05 * (1 / max(dt, 1e-3))
            try:
                self.frame(dt, now)
            except Exception:  # noqa: BLE001  -- never let one bad frame end the show
                self.report_error()
            if self.args.autoquit and now - start > self.args.autoquit:
                if self.args.snapshot:
                    pygame.image.save(self.screen, self.args.snapshot + "_floor.png")
                    if self.ctrl_img is not None:
                        cv2.imwrite(self.args.snapshot + "_control.png", self.ctrl_img)
                self.running = False
        if self.pose:
            self.pose.stop()
        cv2.destroyAllWindows()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="Under the Sky - interactive floor projection")
    ap.add_argument("--demo", action="store_true", help="keyboard people, camera off")
    ap.add_argument("--sim", action="store_true", help="scripted 0-4 person demo (camera off unless --camera)")
    ap.add_argument("--camera", help='camera name like "droidcam" or OpenCV index like 0 (default from config)')
    ap.add_argument("--display", type=int, help="display index for the floor output")
    ap.add_argument("--fullscreen", action="store_true", help="fullscreen even on a single display")
    ap.add_argument("--windowed", action="store_true", help="force a window")
    ap.add_argument("--scene", choices=ORDER, default=config.DEFAULT_SCENE)
    ap.add_argument("--width-m", type=float, help="physical width of the active area (m)")
    ap.add_argument("--length-m", type=float, help="physical length of the active area (m)")
    ap.add_argument("--no-control", action="store_true", help="no laptop control window")
    ap.add_argument("--list-displays", action="store_true")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--autoquit", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--snapshot", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.list_displays:
        pygame.init()
        for i, (x, y, w, h, p) in enumerate(monitors()):
            print(f"display {i}: {w}x{h} at ({x},{y}){'  primary' if p else ''}")
        return
    if args.list_cameras:
        cams = list_cameras()
        for a, b in cams:
            print(f"{a}: {b}")
        if not cams:
            print("no cameras found")
        return
    App(args).run()


if __name__ == "__main__":
    main()
