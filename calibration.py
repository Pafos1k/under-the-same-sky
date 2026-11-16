"""Four-point floor calibration: projector markers <-> camera clicks."""
import json
import os

import cv2
import numpy as np

import config


class Calibration:
    def __init__(self, path=config.CALIBRATION_FILE):
        self.path = path
        i = config.FLOOR["default_inset"]
        # projector marker positions, normalized 0..1 (TL, TR, BR, BL)
        self.proj_norm = [[i, i], [1 - i, i], [1 - i, 1 - i], [i, 1 - i]]
        self.cam_pts = None            # 4 camera pixel points, same order
        self.cam_size = None
        self.H = None                  # full camera -> projector (normalized) map from auto-calibration
        self.floor_norm = None         # the taped rectangle's true corners (may lie past the screen edge)
        self.active_norm = None        # play area = projector footprint overlapping the tape (polygon)
        self.width_m = config.FLOOR["width_m"]
        self.length_m = config.FLOOR["length_m"]
        self.load()

    # -- persistence -----------------------------------------------------
    def load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                d = json.load(f)
            self.proj_norm = d["proj_norm"]
            self.cam_pts = d.get("cam_pts")
            self.cam_size = d.get("cam_size")
            self.H = d.get("H")
            self.floor_norm = d.get("floor_norm")
            self.active_norm = d.get("active_norm")
            self.width_m = d.get("width_m") or self.width_m
            self.length_m = d.get("length_m", self.length_m)
        except Exception as e:  # noqa: BLE001
            print(f"[calibration] could not read {self.path}: {e}")

    def save(self):
        def plain(v):                     # numpy numbers -> plain Python for JSON
            if v is None:
                return None
            return np.asarray(v, dtype=float).tolist()
        data = dict(proj_norm=plain(self.proj_norm), cam_pts=plain(self.cam_pts),
                    cam_size=None if self.cam_size is None else [int(x) for x in self.cam_size],
                    H=plain(self.H), floor_norm=plain(self.floor_norm), active_norm=plain(self.active_norm), width_m=None if self.width_m is None else float(self.width_m),
                    length_m=None if self.length_m is None else float(self.length_m))
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    @property
    def calibrated(self):
        return self.H is not None or (self.cam_pts is not None and len(self.cam_pts) == 4)

    # -- geometry --------------------------------------------------------
    def proj_px(self, size):
        return [(u * size[0], v * size[1]) for u, v in self.proj_norm]

    def active_rect(self, size):
        pts = np.array(self.proj_px(size))
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

    def set_corner(self, i, x, y, size):
        """Move corner i anywhere (TL, TR, BR, BL order); any 4-corner shape works."""
        u = min(max(x / size[0], 0.0), 1.0)
        v = min(max(y / size[1], 0.0), 1.0)
        self.proj_norm[i] = [u, v]

    def active_px(self, size):
        """The usable play area (polygon): where the projector's light and the tape overlap."""
        if self.active_norm:
            return [(u * size[0], v * size[1]) for u, v in self.active_norm]
        return self.proj_px(size)

    def floor_px(self, size):
        if not self.floor_norm:
            return None
        return [(u * size[0], v * size[1]) for u, v in self.floor_norm]

    def reset_markers(self):
        i = config.FLOOR["default_inset"]
        self.proj_norm = [[i, i], [1 - i, i], [1 - i, 1 - i], [i, 1 - i]]

    def homography(self, size, cam_size):
        """3x3 matrix mapping camera pixels -> projector pixels."""
        if self.H is not None:
            Hn = np.array(self.H, np.float64)
            S = np.eye(3)
            if self.cam_size and cam_size and tuple(self.cam_size) != tuple(cam_size):
                S = np.diag([self.cam_size[0] / cam_size[0], self.cam_size[1] / cam_size[1], 1.0])
            return np.diag([size[0], size[1], 1.0]) @ Hn @ S
        dst = np.float32(self.proj_px(size))
        if self.calibrated:
            src = np.float32(self.cam_pts)
            if self.cam_size and cam_size and tuple(self.cam_size) != tuple(cam_size):
                sx = cam_size[0] / self.cam_size[0]
                sy = cam_size[1] / self.cam_size[1]
                src = src * np.float32([sx, sy])
        else:
            w, h = cam_size if cam_size and cam_size[0] else (1280, 720)
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        return cv2.getPerspectiveTransform(src, dst)


def map_points(H, pts):
    if not pts:
        return []
    a = np.float32(pts).reshape(-1, 1, 2)
    return [tuple(p) for p in cv2.perspectiveTransform(a, H).reshape(-1, 2)]
