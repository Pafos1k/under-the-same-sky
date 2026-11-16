"""Webcam + YOLO pose in a background thread, plus frame-to-frame tracking.

Frames stay in memory only (for the laptop preview). Nothing is recorded.
"""
import sys
import threading
import time

import cv2
import numpy as np

import config

L_ANKLE, R_ANKLE = 15, 16


import re
import shutil
import subprocess

FFMPEG = shutil.which("ffmpeg")
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def dshow_devices():
    """Names of DirectShow video devices (Windows, needs ffmpeg on PATH)."""
    if not FFMPEG or sys.platform != "win32":
        return []
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                             capture_output=True, text=True, timeout=15, creationflags=_NO_WINDOW).stderr
    except Exception:  # noqa: BLE001
        return []
    return re.findall(r'"([^"]+)" \(video\)', out)


class OpenCVCamera:
    def __init__(self, index, size):
        self.cap = None
        self.size = (0, 0)
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
        for be in backends:
            params = [cv2.CAP_PROP_FRAME_WIDTH, size[0], cv2.CAP_PROP_FRAME_HEIGHT, size[1]] if size else []
            cap = cv2.VideoCapture(index, be, params)
            if cap.isOpened():
                ok, f = cap.read()
                if ok:
                    self.cap = cap
                    self.size = (f.shape[1], f.shape[0])
                    return
            cap.release()

    def read(self):
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()


class FFmpegCamera:
    """Reads a DirectShow device by name through ffmpeg (works for DroidCam,
    which OpenCV's DirectShow backend cannot open). Keeps only the newest frame."""

    def __init__(self, name, size):
        self.name = name
        self.size = (0, 0)
        self.proc = None
        self.frame = None
        self.fresh = threading.Event()
        self.alive = False
        for vs in ([f"{size[0]}x{size[1]}"] if size else []) + [None]:
            if self._start(vs):
                break

    def _start(self, vs):
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "info", "-f", "dshow", "-rtbufsize", "64M"]
        if vs:
            cmd += ["-video_size", vs]
        cmd += ["-i", f"video={self.name}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW, bufsize=0)
        except Exception:  # noqa: BLE001
            return False
        size = None
        t0 = time.time()
        while time.time() - t0 < 12:
            line = proc.stderr.readline()
            if not line:
                break
            m = re.search(rb"Video: .*?, (\d{2,5})x(\d{2,5})", line)
            if m and size is None:
                size = (int(m.group(1)), int(m.group(2)))
            if size and b"Stream #0:0 -> #0:0" in line:
                break
            if size and line.strip().startswith(b"Press"):
                break
        if size is None or proc.poll() is not None:
            proc.kill()
            return False
        self.proc, self.size, self.alive = proc, size, True
        threading.Thread(target=self._drain, daemon=True).start()
        threading.Thread(target=self._reader, daemon=True).start()
        return True

    def _drain(self):
        for _ in iter(self.proc.stderr.readline, b""):
            pass

    def _reader(self):
        w, h = self.size
        n = w * h * 3
        while self.alive:
            buf = bytearray()
            while len(buf) < n:
                chunk = self.proc.stdout.read(n - len(buf))
                if not chunk:
                    self.alive = False
                    self.fresh.set()
                    return
                buf += chunk
            self.frame = np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 3)
            self.fresh.set()

    def read(self):
        if not self.fresh.wait(2.0) or self.frame is None:
            return False, None
        self.fresh.clear()
        return self.alive, self.frame

    def release(self):
        self.alive = False
        if self.proc is not None:
            self.proc.kill()


class URLCamera:
    """Network stream, e.g. the DroidCam phone app at http://PHONE_IP:4747/video.
    A thread keeps only the newest frame so network buffering never adds lag."""

    def __init__(self, url):
        self.url = url
        self.size = (0, 0)
        self.frame = None
        self.fresh = threading.Event()
        self.alive = False
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            return
        ok, f = self.cap.read()
        if not ok:
            self.cap.release()
            return
        self.size = (f.shape[1], f.shape[0])
        self.frame, self.alive = f, True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                self.alive = False
                self.fresh.set()
                return
            self.frame = f
            self.fresh.set()

    def read(self):
        if not self.fresh.wait(2.0) or self.frame is None:
            return False, None
        self.fresh.clear()
        return self.alive, self.frame

    def release(self):
        self.alive = False
        if self.cap is not None:
            self.cap.release()


class MJPEGCamera:
    """Reads an HTTP MJPEG stream (the DroidCam phone app) with plain Python.
    Bad data just drops a frame or ends the stream (then the pose thread
    reconnects); it can never crash the app like a native decoder abort can."""

    def __init__(self, url, timeout=5.0):
        import urllib.request
        self.url = url
        self.size = (0, 0)
        self.frame = None
        self.fresh = threading.Event()
        self.alive = False
        try:
            self.resp = urllib.request.urlopen(url, timeout=timeout)
            ctype = self.resp.headers.get("Content-Type", "")
            if "multipart" not in ctype:          # e.g. the "DroidCam is Busy" page
                self.resp.close()
                return
        except Exception:  # noqa: BLE001
            return
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()
        if not self.fresh.wait(timeout) or self.frame is None:
            self.release()
            return
        self.size = (self.frame.shape[1], self.frame.shape[0])

    def _reader(self):
        buf = b""
        try:
            while self.alive:
                # take everything that has arrived (not a fixed amount), so a busy app never
                # falls behind the phone: only the newest complete frame is decoded
                chunk = self.resp.read1(1 << 20) if hasattr(self.resp, "read1") else self.resp.read(65536)
                if not chunk:
                    break
                buf += chunk
                end = buf.rfind(b"\xff\xd9")
                if end < 0:
                    if len(buf) > 8_000_000:
                        buf = b""
                    continue
                start = buf.rfind(b"\xff\xd8", 0, end)
                if start >= 0:
                    img = cv2.imdecode(np.frombuffer(buf[start:end + 2], np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        self.frame = img
                        self.fresh.set()
                buf = buf[end + 2:]
        except Exception:  # noqa: BLE001
            pass
        self.alive = False
        self.fresh.set()

    def read(self):
        if not self.fresh.wait(2.0) or self.frame is None:
            return False, None
        self.fresh.clear()
        return self.alive, self.frame

    def release(self):
        self.alive = False
        try:
            self.resp.close()
        except Exception:  # noqa: BLE001
            pass


def phone_url(spec):
    """'10.6.157.250' or '10.6.157.250:4747' -> DroidCam app MJPEG URL."""
    s = str(spec).strip()
    if s.startswith(("http://", "https://", "rtsp://")):
        return s
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", s):
        return f"http://{s if ':' in s else s + ':4747'}/video"
    return None


def resolve_camera(spec):
    """'0' / 0 -> OpenCV index; any other text -> DirectShow device name (partial match ok)."""
    if isinstance(spec, int) or str(spec).strip().isdigit():
        return int(spec)
    want = str(spec).lower()
    for name in dshow_devices():
        if want in name.lower():
            return name
    return str(spec)


def open_camera(spec, size=None):
    url = phone_url(spec)
    if url:
        cam = MJPEGCamera(url) if url.startswith("http") else URLCamera(url)
        if not cam.size[0] and url.startswith("http"):
            cam.release()
            cam = None
        return cam if cam is not None and cam.size[0] else None
    spec = resolve_camera(spec)
    cam = FFmpegCamera(spec, size) if isinstance(spec, str) else OpenCVCamera(spec, size)
    if cam.size[0] == 0:
        cam.release()
        return None
    return cam


def camera_choices():
    """What the K key cycles through."""
    names = dshow_devices()
    return names if names else [0, 1, 2, 3]


def list_cameras(max_index=4):
    found = []
    for name in dshow_devices():
        found.append((f'"{name}"', "use --camera \"%s\"" % name))
    for i in range(max_index):
        cam = OpenCVCamera(i, None)
        if cam.cap is not None:
            found.append((f"index {i}", f"{cam.size[0]}x{cam.size[1]}"))
        cam.release()
    return found


def feet_from_result(r, cfg):
    """Floor contact points (camera px) for each detected person."""
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    kxy = kcf = None
    if r.keypoints is not None and r.keypoints.xy is not None:
        kxy = r.keypoints.xy.cpu().numpy()
        kcf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
    for i in range(len(boxes)):
        if confs[i] < cfg["person_conf"]:
            continue
        pts = []
        if kxy is not None and kcf is not None:
            for k in (L_ANKLE, R_ANKLE):
                if kcf[i, k] >= cfg["ankle_conf"]:
                    pts.append(kxy[i, k])
        if pts:
            foot, kind = np.mean(pts, axis=0), "ankle"
            y2 = boxes[i][3]
            if y2 > foot[1]:                       # the floor is a little below the ankles
                foot = np.array([foot[0], foot[1] + 0.5 * (y2 - foot[1])])
        elif cfg["use_bbox_fallback"]:
            x1, y1, x2, y2 = boxes[i]
            foot, kind = np.array([(x1 + x2) / 2, y2]), "box"
        else:
            continue
        out.append(dict(foot=(float(foot[0]), float(foot[1])), kind=kind,
                        box=tuple(float(v) for v in boxes[i]), conf=float(confs[i]),
                        kpts=None if kxy is None else kxy[i]))
    return out


class PoseThread(threading.Thread):
    def __init__(self, cam_index):
        super().__init__(daemon=True)
        self.cam_index = cam_index
        self.cfg = config.TRACKING
        self.lock = threading.Lock()
        self.frame = None
        self.dets = []
        self.seq = 0
        self.status = "starting"
        self.infer_ms = 0.0
        self.cam_size = (0, 0)
        self.running = True
        self.roi = None             # (x0, y0, x1, y1) camera px: only look here (the floor + room for bodies)

    def stop(self):
        self.running = False

    def latest(self):
        with self.lock:
            return self.frame, list(self.dets), self.seq

    def _open(self, why="opening"):
        """Open the camera, retrying every 2 s until it works or we're stopped."""
        cfg = self.cfg
        self.status = f"{why} camera {self.cam_index}"
        cap = open_camera(self.cam_index, cfg["camera_size"])
        tries = 1
        while cap is None and self.running:
            hint = " - DroidCam busy? click Deactivate in DroidCam Client" if phone_url(self.cam_index) else ""
            self.status = f"{why}: waiting for camera {self.cam_index} (try {tries}){hint}"
            time.sleep(2.0)
            cap = open_camera(self.cam_index, cfg["camera_size"])
            tries += 1
        return cap

    def run(self):
        cfg = self.cfg
        cap = self._open()
        if cap is None:
            return
        self.cam_size = cap.size
        self.status = "loading pose model (first run downloads it)"
        try:
            from ultralytics import YOLO
            try:
                import torch
                torch.set_num_threads(max(1, int(cfg.get("cpu_threads", 4))))   # leave CPU for the visuals
            except Exception:  # noqa: BLE001
                pass
            model = YOLO(cfg["model"])
        except Exception as e:  # noqa: BLE001
            self.status = f"model failed: {e}"
            cap.release()
            return
        self.status = "tracking"
        kw = dict(imgsz=cfg["imgsz"], conf=cfg["person_conf"], max_det=cfg["max_people"],
                  verbose=False, classes=[0])
        if cfg["device"] is not None:
            kw["device"] = cfg["device"]
        last_ok = time.perf_counter()
        while self.running:
            ok, frame = cap.read()
            if not self.running:
                break
            if not ok:
                if time.perf_counter() - last_ok > 3.0:     # stream dropped (e.g. phone Wi-Fi): reconnect
                    cap.release()
                    cap = self._open("reconnecting")
                    if cap is None:
                        break
                    self.status = "tracking"
                    last_ok = time.perf_counter()
                time.sleep(0.02)
                continue
            last_ok = time.perf_counter()
            t0 = time.perf_counter()
            try:
                roi = self.roi
                if roi is not None:
                    x0, y0, x1, y1 = roi
                    r = model(frame[y0:y1, x0:x1], **kw)[0]
                    dets = feet_from_result(r, cfg)
                    for d in dets:                       # back to full-frame camera pixels
                        d["foot"] = (d["foot"][0] + x0, d["foot"][1] + y0)
                        b = d["box"]
                        d["box"] = (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)
                        if d["kpts"] is not None:
                            d["kpts"] = d["kpts"] + np.float32([x0, y0])
                else:
                    r = model(frame, **kw)[0]
                    dets = feet_from_result(r, cfg)
            except Exception as e:  # noqa: BLE001
                self.status = f"inference error: {e}"
                dets = []
            self.infer_ms = 0.9 * self.infer_ms + 0.1 * (time.perf_counter() - t0) * 1000
            with self.lock:
                self.frame = frame
                self.dets = dets
                self.seq += 1
        if cap is not None:
            cap.release()


class Track:
    def __init__(self, tid, pos, t):
        self.id = tid
        self.pos = np.array(pos, np.float32)
        self.vel = np.zeros(2, np.float32)       # px / s, for predicting where they are now
        self.hits = 1
        self.last = t


class Tracker:
    """Greedy nearest-neighbour association in projector space."""

    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.last_seq = -1

    def update(self, points, t, ppm):
        cfg = config.TRACKING
        gate = cfg["match_distance_m"] * ppm
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, p in enumerate(points):
                d = float(np.hypot(tr.pos[0] - p[0], tr.pos[1] - p[1]))
                if d < gate:
                    pairs.append((d, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        a = cfg["smoothing"]
        for d, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr = self.tracks[ti]
            old = tr.pos.copy()
            tr.pos += (np.array(points[di], np.float32) - tr.pos) * a
            gap = max(t - tr.last, 1e-3)
            tr.vel = 0.5 * tr.vel + 0.5 * (tr.pos - old) / gap
            tr.hits += 1
            tr.last = t
        for di, p in enumerate(points):
            if di not in used_d:
                self.tracks.append(Track(f"T{self.next_id}", p, t))
                self.next_id += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last < cfg["hold_lost_s"]
                       or (tr.hits < cfg["min_hits"] and t - tr.last < 0.3)]

    def present(self, t, lead=0.0):
        """Current positions. lead: camera + inference delay (s); moving people are drawn where
        they are now, not where the camera last saw them."""
        cfg = config.TRACKING
        out = {}
        for tr in self.tracks:
            if tr.hits >= cfg["min_hits"] and t - tr.last < cfg["hold_lost_s"]:
                ahead = min(lead + (t - tr.last), cfg["predict_max_s"]) if cfg["predict"] else 0.0
                p = tr.pos + tr.vel * ahead
                out[tr.id] = (float(p[0]), float(p[1]))
        return out
