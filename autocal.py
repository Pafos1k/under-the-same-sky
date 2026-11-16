"""Automatic floor calibration.

1. The projector shows black; the camera looks for the taped frame (blue by default).
2. The projector shows a grid of ArUco markers; the camera finds them, which gives
   the exact camera -> projector mapping (no clicking).
3. The tape corners are mapped into projector space and become the active area.
"""
import math

import cv2
import numpy as np
import pygame

import config

ARUCO_DICT = cv2.aruco.DICT_4X4_50


def make_pattern(size, cols=4, rows=3):
    """White surface with a grid of ArUco markers. Returns (surface, {id: 4 corners px})."""
    W, H = size
    img = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    cw, ch = W / cols, H / rows
    s = int(min(cw, ch) * 0.72)
    corners = {}
    mid = 0
    for r in range(rows):
        for c in range(cols):
            x0 = int(c * cw + (cw - s) / 2)
            y0 = int(r * ch + (ch - s) / 2)
            img[y0:y0 + s, x0:x0 + s] = cv2.aruco.generateImageMarker(d, mid, s)
            corners[mid] = np.float32([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]])
            mid += 1
    rgb = np.repeat(img[:, :, None], 3, axis=2)
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1)))
    return surf, corners


def detect_markers(frame, proj_corners):
    """Find projected markers in a camera frame.
    Returns (H cam->proj px or None, number of markers, camera corner list)."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMax = 53
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(d, params)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = (None, 0, [])
    # try plain and contrast-boosted versions (projected markers on a lit floor are faint)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    for g in (gray, clahe.apply(gray)):
        cs, ids, _ = det.detectMarkers(g)
        if ids is None:
            continue
        cam, proj, found = [], [], []
        for c, i in zip(cs, ids.ravel()):
            if int(i) in proj_corners:
                cam.append(c.reshape(4, 2))
                proj.append(proj_corners[int(i)])
                found.append(c.reshape(4, 2))
        if len(found) > best[1] and len(found) >= 2:
            H, inl = cv2.findHomography(np.concatenate(cam), np.concatenate(proj), cv2.RANSAC, 6.0)
            if H is not None:
                best = (H, len(found), found)
    return best


def _quad_from_hull(hull):
    peri = cv2.arcLength(hull, True)
    for f in np.linspace(0.01, 0.12, 23):
        ap = cv2.approxPolyDP(hull, f * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    return None


def detect_tape(frame, proj_area_cam=None):
    """Find the taped quadrilateral. proj_area_cam: projection outline in the camera
    (used to prefer the tape over other blue things in the room)."""
    A = config.AUTOCAL
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(A["tape_hsv_low"]), np.array(A["tape_hsv_high"]))
    h, w = frame.shape[:2]
    if proj_area_cam is not None:
        # only blue that lies on the lit floor (or just around it) can be the tape - never a poster
        region = np.zeros((h, w), np.uint8)
        c = np.float32(proj_area_cam).mean(0)
        grown = (np.float32(proj_area_cam) - c) * 1.18 + c
        cv2.fillPoly(region, [np.int32(grown)], 255)
        on_floor = cv2.bitwise_and(mask, region)
        on_floor = cv2.morphologyEx(on_floor, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        ys, xs = np.nonzero(on_floor)
        if len(xs) > 300:
            # the tape is often broken (dashes, gaps, faint far edge): fit its corners from all pieces
            pts = np.stack([xs, ys], 1).astype(np.float32)
            # corners of a taped rectangle in perspective = extreme points in the 4 diagonal directions
            quad = np.float32([pts[np.argmin(pts[:, 0] + pts[:, 1])], pts[np.argmax(pts[:, 0] - pts[:, 1])],
                               pts[np.argmax(pts[:, 0] + pts[:, 1])], pts[np.argmin(pts[:, 0] - pts[:, 1])]])
            if cv2.isContourConvex(quad.reshape(-1, 1, 2)) and cv2.contourArea(quad) > 0.02 * w * h:
                return quad, on_floor
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in cnts:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < 0.01 * w * h:
            continue
        quad = _quad_from_hull(hull)
        if quad is None:
            continue
        # a taped outline is mostly empty inside; a solid blue object is not
        fill = cv2.contourArea(c) / max(area, 1)
        score = area * (1.0 if fill < 0.6 else 0.3)
        if proj_area_cam is not None:
            inter, _ = cv2.intersectConvexConvex(quad.reshape(-1, 1, 2), proj_area_cam.reshape(-1, 1, 2))
            score *= 0.2 + inter / max(area, 1)
        if score > best_score:
            best, best_score = quad, score
    return best, mask


def order_by_projector(cam_quad, H):
    """Order 4 camera points TL, TR, BR, BL as they appear in projector space."""
    proj = cv2.perspectiveTransform(cam_quad.reshape(-1, 1, 2), H).reshape(4, 2)
    c = proj.mean(0)
    ang = [math.atan2(p[1] - c[1], p[0] - c[0]) for p in proj]
    order = np.argsort(ang)                       # starts at the left, goes clockwise
    start = int(np.argmin([proj[i].sum() for i in order]))  # top-left = smallest x + y
    order = np.roll(order, -start)
    return cam_quad[order], proj[order]


# ===========================================================================
# Robust one-key calibration (U): grid -> robust fit -> coverage -> verify
# ===========================================================================
GRID_A = dict(cols=4, rows=3, inset=0.0, scale=0.72, first_id=0)     # fills the image
GRID_B = dict(cols=3, rows=2, inset=0.08, scale=0.86, first_id=20)   # larger markers, kept off the edges
GRID_C = dict(cols=2, rows=2, inset=0.06, scale=0.9, first_id=44)    # last resort: four very large markers
GRIDS = [GRID_A, GRID_B, GRID_C]


def make_grid(size, cols, rows, inset=0.0, scale=0.72, first_id=0):
    """White surface with numbered ArUco markers. Returns (surface, {id: 4 corners px})."""
    W, H = size
    img = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    x0a, y0a = inset * W, inset * H
    cw, ch = W * (1 - 2 * inset) / cols, H * (1 - 2 * inset) / rows
    s = int(min(cw, ch) * scale)
    corners = {}
    mid = first_id
    for r in range(rows):
        for c in range(cols):
            x0 = int(x0a + c * cw + (cw - s) / 2)
            y0 = int(y0a + r * ch + (ch - s) / 2)
            img[y0:y0 + s, x0:x0 + s] = cv2.aruco.generateImageMarker(d, mid, s)
            corners[mid] = np.float32([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]])
            mid += 1
    rgb = np.repeat(img[:, :, None], 3, axis=2)
    return pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1))), corners


def detect_candidates(frame, proj_corners):
    """Every marker sighting in one camera frame whose id belongs to the projected grid:
    [(id, 4x2 camera corners)]. A duplicate or misread id is kept as a candidate too -
    the robust fit decides which sightings agree with the rest."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMax = 63
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(d, params)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    seen = {}
    eq = clahe.apply(gray)
    big = cv2.resize(eq, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)   # small, far-end markers
    relaxed = cv2.aruco.DetectorParameters()          # also catches soft / foreshortened markers;
    relaxed.adaptiveThreshWinSizeMax = 101               # its occasional misreads are rejected by the robust fit
    relaxed.adaptiveThreshConstant = 3
    relaxed.polygonalApproxAccuracyRate = 0.08
    relaxed.perspectiveRemoveIgnoredMarginPerCell = 0.25
    relaxed.maxErroneousBitsInBorderRate = 0.6
    relaxed.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det_r = cv2.aruco.ArucoDetector(d, relaxed)
    for g, k, dd in ((gray, 1.0, det), (eq, 1.0, det), (big, 0.5, det), (gray, 1.0, det_r)):
        cs, ids, _ = dd.detectMarkers(g)
        if ids is None:
            continue
        for c, i in zip(cs, ids.ravel()):
            i = int(i)
            if i not in proj_corners:
                continue
            c = c.reshape(4, 2).astype(np.float32) * k
            key = (i, int(c[:, 0].mean() // 8), int(c[:, 1].mean() // 8))   # same sighting in both passes
            seen[key] = (i, c)
    return list(seen.values())


def robust_fit(candidates, proj_corners, size):
    """Fit camera -> projector from many marker sightings, rejecting bad ones.
    Returns dict(H, good, bad, err) or None. good/bad: lists of (id, camera corners)."""
    if len(candidates) < 2:
        return None
    cam = np.concatenate([c for _, c in candidates])
    proj = np.concatenate([proj_corners[i] for i, _ in candidates])
    thr = 0.008 * size[0]                                   # ~15 px on a 1920 projector
    H, mask = cv2.findHomography(cam, proj, cv2.RANSAC, thr, maxIters=4000, confidence=0.999)
    if H is None:
        return None
    mask = mask.ravel().astype(bool)
    good, bad = [], []
    for k, (i, c) in enumerate(candidates):
        if mask[4 * k: 4 * k + 4].all():
            good.append((i, c))
        else:
            bad.append((i, c))
    if len(good) < 2:
        return None
    cam_g = np.concatenate([c for _, c in good])
    proj_g = np.concatenate([proj_corners[i] for i, _ in good])
    H2, _ = cv2.findHomography(cam_g, proj_g, 0)             # least squares on the agreeing sightings
    if H2 is not None:
        H = H2
    err = np.linalg.norm(cv2.perspectiveTransform(cam_g.reshape(-1, 1, 2), H).reshape(-1, 2) - proj_g, axis=1)
    return dict(H=H, good=good, bad=bad, err=float(np.median(err)))


def coverage(good, proj_corners, size):
    """Are reliable markers spread over the whole image? (count alone proves nothing)"""
    W, H = size
    centers = np.float32([proj_corners[i].mean(0) / (W, H) for i, _ in good])
    quads = {"top-left": 0, "top-right": 0, "bottom-left": 0, "bottom-right": 0}
    for u, v in centers:
        quads[("top" if v < 0.5 else "bottom") + "-" + ("left" if u < 0.5 else "right")] += 1
    hull = cv2.convexHull(centers.reshape(-1, 1, 2)) if len(centers) >= 3 else None
    area = float(cv2.contourArea(hull)) if hull is not None else 0.0
    empty = [k for k, n in quads.items() if n == 0]
    ok = not empty and area >= config.AUTOCAL["coverage_min_hull"]
    return dict(ok=ok, empty=empty, hull=area, per_quadrant=quads)


def active_area(H, tape_cam, size):
    """Projector footprint vs blue tape: returns (footprint_cam, tape_proj_unclipped, active_proj_polygon).
    The active play area is only where the projector's light and the taped floor overlap."""
    W, Hh = size
    screen = np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]])
    footprint_cam = cv2.perspectiveTransform(screen.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(4, 2)
    if tape_cam is None:
        return footprint_cam, None, screen
    tape_proj = cv2.perspectiveTransform(np.float32(tape_cam).reshape(-1, 1, 2), H).reshape(4, 2)
    hull = cv2.convexHull(tape_proj).reshape(-1, 2)
    area, inter = cv2.intersectConvexConvex(screen.reshape(-1, 1, 2), hull.reshape(-1, 1, 2).astype(np.float32))
    if inter is None or area < 0.05 * W * Hh:
        return footprint_cam, tape_proj, screen
    return footprint_cam, tape_proj, inter.reshape(-1, 2).astype(np.float32)


def make_targets(active_proj, size, inset=0.14):
    """Centre spot + four targets just inside the usable corners: DARK spots on a WHITE field (reads
    well on a lit floor, like the markers). Returns (surface, [(x, y)], radius)."""
    W, H = size
    poly = np.float32(active_proj)
    c = poly.mean(0)
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    pts = [tuple(c)]
    for bx, by in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):       # nearest usable corner to each box corner
        k = int(np.argmin(np.linalg.norm(poly - (bx, by), axis=1)))
        p = poly[k] + (c - poly[k]) * inset
        pts.append((float(p[0]), float(p[1])))
    r = max(12, int(0.055 * H))                       # big enough to see on a lit floor at the far end
    surf = pygame.Surface(size)
    surf.fill((255, 255, 255))
    for x, y in pts:
        pygame.draw.circle(surf, (0, 0, 0), (int(x), int(y)), r)
    return surf, pts, r


def find_targets(dark, lit, H, targets, radius, size, world=None, tol_m=0.06, search_px=None):
    """Measure where each projected target really landed in the camera. dark = plain white field,
    lit = white field with dark spots (the spots show up as the difference).
    Returns [dict(cam_pred, cam_found, err_m, ok, blur, why)] in target order."""
    Hi = np.linalg.inv(H)
    g = cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(np.clip(g, 0, 255), (0, 0), 1.5)
    h, w = g.shape
    out = []
    for (x, y) in targets:
        pred = cv2.perspectiveTransform(np.float32([[[x, y]]]), Hi)[0, 0]
        ring = np.float32([[x + radius * math.cos(a), y + radius * math.sin(a)] for a in np.linspace(0, math.tau, 24)])
        ring_cam = cv2.perspectiveTransform(ring.reshape(-1, 1, 2), Hi).reshape(-1, 2)
        exp_area = max(4.0, float(cv2.contourArea(ring_cam)))
        rad_cam = math.sqrt(exp_area / math.pi)
        sp = search_px or max(30.0, 3.5 * rad_cam)
        res = dict(cam_pred=(float(pred[0]), float(pred[1])), cam_found=None, err_m=None, ok=False, blur=False, why="")
        x0, y0 = int(max(0, pred[0] - sp)), int(max(0, pred[1] - sp))
        x1, y1 = int(min(w, pred[0] + sp)), int(min(h, pred[1] + sp))
        if x1 - x0 < 4 or y1 - y0 < 4:
            res["why"] = "outside the camera view"
            out.append(res)
            continue
        win = g[y0:y1, x0:x1]
        peak = float(win.max())
        if peak < 25:
            res["why"] = "not seen (too dim, or the light lands elsewhere)"
            out.append(res)
            continue
        m = (win >= 0.5 * peak).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        py, px = np.unravel_index(int(np.argmax(win)), win.shape)
        k = lab[py, px]
        ys, xs = np.nonzero(lab == k)
        wts = win[ys, xs]
        cx, cy = float((xs * wts).sum() / wts.sum()) + x0, float((ys * wts).sum() / wts.sum()) + y0
        res["cam_found"] = (cx, cy)
        spread = len(xs) / exp_area
        res["blur"] = spread > 2.6 or peak < 50
        fp = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), H)[0, 0]
        if world is not None:
            err = world.dist_m((x, y), (float(fp[0]), float(fp[1])))
        else:
            err = math.hypot(fp[0] - x, fp[1] - y) / (size[0] / 3.0)
        res["err_m"] = float(err)
        res["ok"] = err <= tol_m
        if not res["ok"]:
            res["why"] = f"{100 * err:.0f} cm from where the mapping predicts"
        elif res["blur"]:
            res["why"] = "lands correctly but looks blurry (focus or placement)"
        out.append(res)
    return out


def name_areas(cam_points, cam_center):
    """Name each point by the floor's own edges. The camera stands at the bottom edge (projector
    side) looking toward the posters (top edge), so near = bottom, far = top, image left = left."""
    names = []
    for i, (x, y) in enumerate(cam_points):
        if i == 0:
            names.append("centre")
            continue
        names.append(("top" if y < cam_center[1] else "bottom") + "-" + ("left" if x < cam_center[0] else "right"))
    return names


def make_adaptive_grid(H, size, cam_size, cols=4, rows=3, first_id=30, inset=0.05, fill=0.78):
    """Markers pre-shaped so they look SQUARE TO THE CAMERA, spread evenly over the whole projector
    image. Positions come from the projector grid (always on-screen, every quadrant covered); only
    each marker's SHAPE comes from the first, partial fit H (camera -> projector), which is accurate
    enough locally. A far-end marker gets drawn very tall so the low camera can read it.
    Returns (surface, {id: 4 projector corners}) - exact, because we drew them."""
    W, Hh = size
    Hi = np.linalg.inv(H)
    canvas = np.full((Hh, W), 255, np.uint8)
    corners = {}
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    m = 240
    x0a, y0a = inset * W, inset * Hh
    cw, ch = W * (1 - 2 * inset) / cols, Hh * (1 - 2 * inset) / rows
    mid = first_id
    for r in range(rows):
        for c in range(cols):
            cell = (x0a + c * cw, y0a + r * ch, x0a + (c + 1) * cw, y0a + (r + 1) * ch)
            p = np.float32([[[(cell[0] + cell[2]) / 2, (cell[1] + cell[3]) / 2]]])
            cc = cv2.perspectiveTransform(p, Hi)[0, 0]
            lo, hi = 2.0, 2000.0                       # camera-pixel side: largest that fits the cell
            best = None
            for _ in range(28):
                sd = (lo + hi) / 2
                sq = np.float32([[cc[0] - sd / 2, cc[1] - sd / 2], [cc[0] + sd / 2, cc[1] - sd / 2],
                                 [cc[0] + sd / 2, cc[1] + sd / 2], [cc[0] - sd / 2, cc[1] + sd / 2]])
                pq = cv2.perspectiveTransform(sq.reshape(-1, 1, 2), H).reshape(4, 2)
                mx = (cell[2] - cell[0]) * (1 - fill) / 2
                my = (cell[3] - cell[1]) * (1 - fill) / 2
                fits = (np.isfinite(pq).all() and (pq[:, 0] >= cell[0] + mx).all() and (pq[:, 0] <= cell[2] - mx).all()
                        and (pq[:, 1] >= cell[1] + my).all() and (pq[:, 1] <= cell[3] - my).all())
                if fits:
                    best, lo = pq, sd
                else:
                    hi = sd
            if best is None:
                continue
            img = cv2.aruco.generateImageMarker(d, mid, m)
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [m, 0], [m, m], [0, m]]), best.astype(np.float32))
            warped = cv2.warpPerspective(img, M, (W, Hh), flags=cv2.INTER_LINEAR, borderValue=255)
            canvas = np.minimum(canvas, warped)
            corners[mid] = best.astype(np.float32)
            mid += 1
    rgb = np.repeat(canvas[:, :, None], 3, axis=2)
    return pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1))), corners
