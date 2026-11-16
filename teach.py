"""Teach mode (Y key): correct where rings land, using a friend standing on the floor.

Your friend stands still at a spot; you click on the floor exactly where the circle
should be (the mouse cursor is projected, so you can see it on the floor). Each click
pairs "where tracking thinks they are" with "where they really are". After a few spots
spread over the floor, a correction is fitted and every tracked position is corrected.
You can also make the ring bigger/smaller at each spot; sizes blend smoothly between spots.

Saved in teach.json (calibration.json is never touched). Positions are stored as fractions
of the projector image, so the correction survives a change of output resolution.
"""
import json
import os
import time

import cv2
import numpy as np

TEACH_FILE = "teach.json"


def fit(raw, true):
    """3x3 matrix mapping raw -> true (normalized coords). 1 pt: shift, 2: similarity,
    3-5: affine, 6+: perspective (robust to one bad click)."""
    raw = np.float32(raw)
    true = np.float32(true)
    n = len(raw)
    if n == 0:
        return np.eye(3)
    if n == 1:
        M = np.eye(3)
        M[:2, 2] = true[0] - raw[0]
        return M
    if n == 2:
        A, _ = cv2.estimateAffinePartial2D(raw, true)
    elif n < 6:
        A, _ = cv2.estimateAffine2D(raw, true, method=cv2.LMEDS)
    else:
        Hm, _ = cv2.findHomography(raw, true, cv2.RANSAC, 0.02)
        if Hm is not None:
            return Hm.astype(np.float64)
        A, _ = cv2.estimateAffine2D(raw, true, method=cv2.LMEDS)
    if A is None:
        M = np.eye(3)
        M[:2, 2] = (true - raw).mean(0)
        return M
    return np.vstack([A, [0, 0, 1]]).astype(np.float64)


def apply(M, p):
    x, y = float(p[0]), float(p[1])
    d = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    return ((M[0, 0] * x + M[0, 1] * y + M[0, 2]) / d, (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / d)


class Teach:
    def __init__(self, path=TEACH_FILE):
        self.path = path
        self.M = None                  # saved correction (normalized), None = off
        self.sizes = []                # [(u, v, factor)] ring size at taught spots
        self.pairs = []                # saved [(raw_u, raw_v, true_u, true_v, factor)]
        self.err_cm = None
        self.active = False            # teaching right now
        self.work = []                 # pairs being taught (same layout as self.pairs)
        self.load()

    # -- persistence ------------------------------------------------------
    def load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                d = json.load(f)
            self.M = np.array(d["M"], np.float64) if d.get("M") else None
            self.pairs = [tuple(p) for p in d.get("pairs", [])]
            self.sizes = [(p[2], p[3], p[4]) for p in self.pairs]
            self.err_cm = d.get("err_cm")
        except Exception as e:  # noqa: BLE001
            print(f"[teach] could not read {self.path}: {e}")

    def save(self):
        with open(self.path, "w") as f:
            json.dump(dict(M=None if self.M is None else self.M.tolist(), pairs=[list(p) for p in self.pairs],
                           err_cm=self.err_cm, made=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)

    def retire(self, reason):
        """Calibration changed: the old correction no longer applies. Keep it as a backup."""
        if os.path.exists(self.path):
            os.replace(self.path, time.strftime("teach_backup_%Y%m%d_%H%M%S.json"))
        self.M, self.pairs, self.sizes, self.err_cm = None, [], [], None
        return reason

    # -- use --------------------------------------------------------------
    @property
    def on(self):
        return self.M is not None and not self.active

    def correct(self, pos, size):
        """projector px -> corrected projector px."""
        if not self.on:
            return pos
        u, v = apply(self.M, (pos[0] / size[0], pos[1] / size[1]))
        return (u * size[0], v * size[1])

    def size_at(self, pos, size):
        """Ring size factor here, blended from the taught spots (1.0 if none)."""
        pts = self.work if self.active else self.pairs
        if not pts:
            return 1.0
        u, v = pos[0] / size[0], pos[1] / size[1]
        wsum = fsum = 0.0
        for p in pts:
            d2 = (p[2] - u) ** 2 + (p[3] - v) ** 2
            if d2 < 1e-8:
                return p[4]
            w = 1.0 / d2
            wsum += w
            fsum += w * p[4]
        return fsum / wsum

    # -- teaching ---------------------------------------------------------
    def start(self):
        self.active = True
        self.work = []

    def add(self, raw_px, true_px, size):
        self.work.append((raw_px[0] / size[0], raw_px[1] / size[1], true_px[0] / size[0], true_px[1] / size[1], 1.0))

    def resize_last(self, factor):
        if self.work:
            p = self.work[-1]
            f = min(2.5, max(0.4, p[4] * factor))
            self.work[-1] = (p[0], p[1], p[2], p[3], f)
            return f
        return None

    def undo(self):
        if self.work:
            self.work.pop()

    def cancel(self):
        self.active = False
        self.work = []

    def finish(self, world, size):
        """Fit, report the typical error before/after in cm, save. Returns a message."""
        self.active = False
        if not self.work:
            return "teach: no spots taught - nothing changed"
        raw = [(p[0], p[1]) for p in self.work]
        true = [(p[2], p[3]) for p in self.work]
        M = fit(raw, true)

        def px(uv):
            return (uv[0] * size[0], uv[1] * size[1])
        before = [world.dist_m(px(r), px(t)) for r, t in zip(raw, true)]
        after = [world.dist_m(px(apply(M, r)), px(t)) for r, t in zip(raw, true)]
        self.M, self.pairs = M, list(self.work)
        self.sizes = [(p[2], p[3], p[4]) for p in self.pairs]
        self.err_cm = round(100 * float(np.median(after)), 1)
        self.save()
        self.work = []
        return (f"teach saved: {len(self.pairs)} spots, rings were off by ~{100 * np.median(before):.0f} cm, "
                f"now ~{self.err_cm:.0f} cm")

    def clear(self):
        self.retire("cleared")
        return "teach correction cleared (old one kept as teach_backup_*.json)"
