#!/usr/bin/env python3
"""
Automatic Tomato Sizing from a Stereo Pair
===========================================
YOLOv10 detects every tomato in the frame; stereo depth turns each detection into
a real-world diameter and circumference. No manual clicking.

Pipeline per pair:
  1. Rectify with the session calibration (same maps as stereo_measure.py).
  2. Run YOLO on the RECTIFIED LEFT image, then merge duplicate boxes.
  3. Per box, refine to a circle: GrabCut seeded from the box -> largest contour
     -> minEnclosingCircle. Falls back to a box-inscribed circle if that fails.
  4. Depth: template-match a grid of points inside the mask, take the median
     disparity. A single point is unreliable on a smooth tomato skin.
  5. diameter_mm = 2*r_px * depth / focal ;  circumference = pi * diameter.

Measurement maths is imported from stereo_measure.py rather than reimplemented,
so it stays identical to the version validated at +0.2% on the 28 mm board squares.

GUI:    python tomato_measure_auto.py
Batch:  python tomato_measure_auto.py --batch
Ruler:  python tomato_measure_auto.py --batch --ruler-check

Requires: ultralytics, opencv-contrib-python, numpy, matplotlib
"""

import os
import sys
import csv
import json
import glob
import argparse
import collections
import importlib.util
from datetime import datetime

import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_PATH = os.path.join(SCRIPT_DIR, 'best.pt')

# Detection
DEFAULT_IMGSZ = 1920      # higher than the 640 it trained at; raises mean confidence
# Tuned on this session's 4 pairs. Lowering 0.25 -> 0.10 raised usable
# measurements from 31 to 44 with no visible false positives; the extra rejects
# are caught by the geometry filters below rather than reported.
#   conf 0.25 -> 46 det, 31 usable      conf 0.10 -> 66 det, 44 usable
#   conf 0.15 -> 58 det, 36 usable      conf 0.05 -> 74 det, 49 usable
DEFAULT_CONF = 0.10
DEFAULT_IOU = 0.45        # YOLO's own NMS
DEDUP_IOU = 0.55          # extra pass: merge boxes YOLO kept but that overlap one fruit

# Physical working range of the rig. Everything below follows from it.
#
# In a rectified pair a point at x in the LEFT image sits at x - disparity in the
# RIGHT image, and disparity = focal * baseline / Z. Two consequences:
#   * Searching disparities outside [f*B/Z_MAX, f*B/Z_MIN] can only ever produce a
#     false match. The unconstrained search was finding matches at disparity
#     50-150 px for fruit whose true disparity is ~580 px.
#   * A point with x < disparity maps off the left edge of the right image, so it
#     is seen by one camera only and cannot be triangulated at all. At Z=0.9 m
#     that is the leftmost ~580 px of the frame.
WORK_Z_MIN = 0.50         # m, nearest fruit we expect
WORK_Z_MAX = 1.50         # m, farthest

# Depth sampling inside each tomato
DEPTH_GRID = 5            # sample a GRID x GRID lattice clipped to the mask
DEPTH_MIN_SAMPLES = 3     # fewer good matches than this -> unreliable
DEPTH_SPREAD_WARN = 0.06  # m; IQR above this means the samples disagree

# Mask sanity: a plausible tomato fills this fraction of its box
MASK_AREA_MIN = 0.25
MASK_AREA_MAX = 1.05
# ...and the fitted circle should be close to the box size
MASK_RADIUS_TOL = 1.35

# A box this far from square is probably occluded or two merged fruit
ASPECT_WARN = 0.25
EDGE_MARGIN_PX = 8        # touching the frame edge means the fruit is cut off

CLASS_COLORS = {
    'unripe':     (0, 255, 0),
    'semi-ripe':  (0, 165, 255),
    'fully-ripe': (0, 0, 255),
}


# ============================================================
# Reuse the validated stereo maths from stereo_measure.py
# ============================================================
def _load_stereo_measure():
    path = os.path.join(SCRIPT_DIR, 'stereo_measure.py')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"stereo_measure.py must sit next to this script (expected at {path}).\n"
            f"Its calibration loading and triangulation are reused here so the two "
            f"tools cannot drift apart.")
    spec = importlib.util.spec_from_file_location('stereo_measure', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['stereo_measure'] = mod
    spec.loader.exec_module(mod)
    return mod


SM = _load_stereo_measure()


# ============================================================
# Detection
# ============================================================
def load_model(model_path=MODEL_PATH):
    from ultralytics import YOLO
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return YOLO(model_path)


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def detect_tomatoes(model, image, imgsz=DEFAULT_IMGSZ, conf=DEFAULT_CONF,
                    iou=DEFAULT_IOU, augment=False):
    """Detect, then drop boxes that duplicate a higher-confidence one."""
    res = model.predict(image, imgsz=imgsz, conf=conf, iou=iou,
                        augment=augment, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []

    xyxy = res.boxes.xyxy.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    cnf = res.boxes.conf.cpu().numpy()
    names = res.names

    order = np.argsort(-cnf)
    kept = []
    for i in order:
        box = xyxy[i]
        if any(_iou(box, xyxy[j]) > DEDUP_IOU for j in kept):
            continue
        kept.append(i)

    return [{
        'box': xyxy[i].astype(float),
        'cls_id': int(cls[i]),
        'cls_name': names[int(cls[i])],
        'det_conf': float(cnf[i]),
    } for i in sorted(kept, key=lambda k: (xyxy[k][1], xyxy[k][0]))]


# ============================================================
# Box -> circle
# ============================================================
def refine_circle(image_bgr, box):
    """
    Fit a circle to the tomato inside `box`.

    GrabCut rather than a colour threshold, because roughly half the fruit here is
    unripe green against green foliage, where redness-based masking fails.

    The radius is the fitted ellipse's SEMI-MINOR axis, not minEnclosingCircle.
    A tomato's stem or a sliver of leaf caught in the mask stretches the major
    axis and inflates an enclosing circle, but barely moves the minor axis.
    Benchmarked against 4 hand-measured fruit in this session:
        ellipse minor   3.44% mean abs error   (chosen)
        ellipse mean    5.91%
        equivalent area 7.78%
        enclosing       7.91%  (biased high: +0.7, +9.6, +18.6, +2.7%)

    Returns (cx, cy, radius_px, method, mask_or_None) in full-image coordinates.
    `method` is the estimator used, or 'box' when the segmentation was rejected.
    """
    h, w = image_bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    bw, bh = x1 - x0, y1 - y0

    # Box-inscribed circle: the fallback, and the sanity reference
    fb_cx, fb_cy = x0 + bw / 2.0, y0 + bh / 2.0
    fb_r = max(bw, bh) / 2.0

    if bw < 12 or bh < 12:
        return fb_cx, fb_cy, fb_r, 'box', None

    # Pad so GrabCut sees some background to model
    pad = int(round(0.25 * max(bw, bh)))
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(w, x1 + pad), min(h, y1 + pad)
    roi = image_bgr[py0:py1, px0:px1]
    if roi.size == 0:
        return fb_cx, fb_cy, fb_r, 'box', None

    rect = (x0 - px0, y0 - py0, bw, bh)
    try:
        mask = np.zeros(roi.shape[:2], np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(roi, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        return fb_cx, fb_cy, fb_r, 'box', None

    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fb_cx, fb_cy, fb_r, 'box', None

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    area_ratio = area / float(bw * bh)
    (ecx, ecy), r_enc = cv2.minEnclosingCircle(cnt)

    # Reject an implausible mask rather than silently trusting it
    if not (MASK_AREA_MIN <= area_ratio <= MASK_AREA_MAX) or r_enc > fb_r * MASK_RADIUS_TOL:
        return fb_cx, fb_cy, fb_r, 'box', None

    if len(cnt) >= 5:
        (ex, ey), (major, minor), _ = cv2.fitEllipse(cnt)
        ccx, ccy, cr, method = ex, ey, minor / 2.0, 'ellipse'
    else:
        ccx, ccy, cr, method = ecx, ecy, float(np.sqrt(area / np.pi)), 'equiv-area'

    # A degenerate ellipse (very thin, or collapsed) is worse than the fallback
    if cr < 4 or cr > r_enc * 1.05:
        ccx, ccy, cr, method = ecx, ecy, float(np.sqrt(area / np.pi)), 'equiv-area'

    full_mask = np.zeros((h, w), np.uint8)
    shifted = cnt + np.array([[px0, py0]])
    cv2.drawContours(full_mask, [shifted], -1, 255, -1)

    return ccx + px0, ccy + py0, cr, method, full_mask


# ============================================================
# Depth over a region
# ============================================================
def disparity_limits(calib):
    """Physically possible disparity range, in pixels, for the working distances."""
    fb = calib['focal'] * calib['baseline']
    return fb / WORK_Z_MAX, fb / WORK_Z_MIN     # (min, max)


def stereo_overlap_x(calib):
    """
    Leftmost x in the rectified LEFT image that the RIGHT camera can also see.

    Anything left of this is monocular-only and cannot be triangulated, however
    confident the detector is about it.
    """
    return disparity_limits(calib)[0]


def _match_1d_range(gray0, gray1, px, py, patch_size, disp_lo, disp_hi):
    """
    Template match along the epipolar line, restricted to a disparity window.

    Same approach as stereo_measure._match_template_1d, but the search strip is
    clipped to [disp_lo, disp_hi] instead of starting at zero disparity. That
    window is what stops the matcher settling on a spurious near-zero match.
    """
    half = patch_size // 2
    h, w = gray0.shape
    px, py = int(round(px)), int(round(py))

    y0, y1 = max(0, py - half), min(h, py + half + 1)
    x0, x1 = max(0, px - half), min(w, px + half + 1)
    template = gray0[y0:y1, x0:x1]
    if template.shape[0] < 10 or template.shape[1] < 10:
        return 0, 0.0, 0

    sx0 = max(0, px - int(disp_hi) - half)
    sx1 = min(w, px - int(disp_lo) + half + 1)
    if sx1 - sx0 <= template.shape[1]:
        return 0, 0.0, 0

    strip = gray1[y0:y1, sx0:sx1]
    if strip.shape[0] != template.shape[0]:
        return 0, 0.0, 0

    result = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    match_x = sx0 + max_loc[0] + half
    return px - match_x, float(max_val), match_x


def disparity_at_point(gray0, gray1, px, py, disp_lo, disp_hi):
    """Constrained two-scale match. Returns (disparity, confidence, reliability)."""
    hi = min(disp_hi, px - 1)           # cannot look past the image edge
    if hi <= disp_lo:
        return 0, 0.0, 'bad'            # point is outside the stereo overlap

    d1, c1, _ = _match_1d_range(gray0, gray1, px, py, SM.TEMPLATE_PATCH_SIZE, disp_lo, hi)
    if c1 >= SM.CONF_GOOD:
        return d1, c1, 'good'

    d2, c2, _ = _match_1d_range(gray0, gray1, px, py, SM.TEMPLATE_PATCH_LARGE, disp_lo, hi)
    d, c = (d2, c2) if c2 > c1 else (d1, c1)

    if d <= 0:
        return d, c, 'bad'
    if c >= SM.CONF_GOOD:
        return d, c, 'good'
    if c >= SM.CONF_WARN:
        return d, c, 'marginal'
    return d, c, 'bad'


def depth_for_region(gray0, gray1, cx, cy, radius, calib, mask=None):
    """
    Median depth from a lattice of constrained template matches inside the tomato.

    Returns (depth_m, disparity, n_good, spread_m, reliability).
    """
    disp_lo, disp_hi = disparity_limits(calib)
    r_in = max(3.0, radius * 0.55)       # stay away from the rim, where the
    offs = np.linspace(-r_in, r_in, DEPTH_GRID)  # background leaks into the patch

    samples = []
    for dy in offs:
        for dx in offs:
            if dx * dx + dy * dy > r_in * r_in:
                continue
            px, py = cx + dx, cy + dy
            if not (0 <= px < gray0.shape[1] and 0 <= py < gray0.shape[0]):
                continue
            if mask is not None and mask[int(py), int(px)] == 0:
                continue
            disp, conf, rel = disparity_at_point(gray0, gray1, px, py, disp_lo, disp_hi)
            if rel == 'bad' or disp <= 0:
                continue
            pt = SM.triangulate_point(px, py, disp, calib)
            if pt is None:
                continue
            samples.append((pt[2], disp, conf))

    if len(samples) < DEPTH_MIN_SAMPLES:
        return None, None, len(samples), None, 'bad'

    depths = np.array([s[0] for s in samples])
    disps = np.array([s[1] for s in samples])
    confs = np.array([s[2] for s in samples])

    # Median is the point of sampling a grid: one bad match cannot move it
    depth = float(np.median(depths))
    disparity = float(np.median(disps))
    spread = float(np.percentile(depths, 75) - np.percentile(depths, 25))

    if len(samples) >= DEPTH_GRID and spread <= DEPTH_SPREAD_WARN and confs.mean() >= SM.CONF_GOOD:
        rel = 'good'
    elif spread <= DEPTH_SPREAD_WARN * 2:
        rel = 'marginal'
    else:
        rel = 'bad'

    return depth, disparity, len(samples), spread, rel


# ============================================================
# Measure one pair
# ============================================================
def measure_pair(left_path, right_path, calib, model,
                 imgsz=DEFAULT_IMGSZ, conf=DEFAULT_CONF, progress=None, augment=False):
    rect0, rect1 = SM.rectify_pair(left_path, right_path, calib)
    gray0 = cv2.cvtColor(rect0, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(rect1, cv2.COLOR_BGR2GRAY)

    dets = detect_tomatoes(model, rect0, imgsz=imgsz, conf=conf, augment=augment)
    focal = calib['focal']
    h, w = rect0.shape[:2]
    min_x = stereo_overlap_x(calib)

    results = []
    for i, d in enumerate(dets, start=1):
        if progress:
            progress(i, len(dets))

        x0, y0, x1, y1 = d['box']
        bw, bh = x1 - x0, y1 - y0
        cx, cy, r_px, method, mask = refine_circle(rect0, d['box'])

        # Outside the stereo overlap there is nothing to match against, so do not
        # spend a search on it and do not report a number.
        if cx < min_x:
            results.append({
                'id': i, 'class': d['cls_name'], 'det_conf': round(d['det_conf'], 3),
                'cx_px': round(float(cx), 1), 'cy_px': round(float(cy), 1),
                'radius_px': round(float(r_px), 1),
                'box_w_px': round(float(bw), 1), 'box_h_px': round(float(bh), 1),
                'circle_from': method, 'depth_samples': 0,
                'depth_m': None, 'disparity_px': None, 'depth_spread_m': None,
                'diameter_mm': None, 'circumference_mm': None,
                'reliability': 'no-stereo',
                'flags': 'outside-stereo-overlap',
            })
            continue

        depth, disp, n, spread, drel = depth_for_region(gray0, gray1, cx, cy, r_px, calib, mask)

        flags = []
        if method == 'box':
            flags.append('mask-failed')
        if max(bw, bh) > 0 and abs(bw - bh) / max(bw, bh) > ASPECT_WARN:
            flags.append('non-square-box')
        if x0 <= EDGE_MARGIN_PX or y0 <= EDGE_MARGIN_PX or \
           x1 >= w - EDGE_MARGIN_PX or y1 >= h - EDGE_MARGIN_PX:
            flags.append('edge-clipped')

        row = {
            'id': i,
            'class': d['cls_name'],
            'det_conf': round(d['det_conf'], 3),
            'cx_px': round(float(cx), 1), 'cy_px': round(float(cy), 1),
            'radius_px': round(float(r_px), 1),
            'box_w_px': round(float(bw), 1), 'box_h_px': round(float(bh), 1),
            'circle_from': method,
            'depth_samples': n,
        }

        if depth is None:
            row.update({'depth_m': None, 'disparity_px': None, 'depth_spread_m': None,
                        'diameter_mm': None, 'circumference_mm': None,
                        'reliability': 'bad'})
            flags.append('no-depth')
        else:
            diameter_mm = (2.0 * r_px) * depth / focal * 1000.0
            row.update({
                'depth_m': round(depth, 4),
                'disparity_px': round(disp, 1),
                'depth_spread_m': round(spread, 4),
                'diameter_mm': round(diameter_mm, 1),
                'circumference_mm': round(np.pi * diameter_mm, 1),
                'reliability': drel,
            })
            if flags and drel == 'good':
                row['reliability'] = 'marginal'
            # A box cut by the frame edge has a truncated silhouette, so its
            # diameter is a lower bound, not a measurement - however clean the
            # depth is. Measured at the right edge of this session: fruit coming
            # out at 15 mm because only a sliver of it was inside the frame.
            if 'edge-clipped' in flags:
                row['reliability'] = 'clipped'

        row['flags'] = ','.join(flags)
        results.append(row)

    return rect0, rect1, results


# ============================================================
# Drawing & output
# ============================================================
def annotate(rect0, results, overlap_x=None):
    vis = rect0.copy()
    for r in results:
        colour = CLASS_COLORS.get(r['class'], (255, 255, 255))
        if r['reliability'] == 'bad':
            colour = (128, 128, 128)
        elif r['reliability'] in ('no-stereo', 'clipped'):
            colour = (140, 90, 90)
        cx, cy, rad = int(r['cx_px']), int(r['cy_px']), int(r['radius_px'])
        thickness = 3 if r['reliability'] == 'good' else 2
        cv2.circle(vis, (cx, cy), rad, colour, thickness)
        cv2.drawMarker(vis, (cx, cy), colour, cv2.MARKER_CROSS, 18, 2)

        if r['reliability'] == 'no-stereo':
            label = f"#{r['id']} {r['class']} outside stereo overlap"
        elif r['reliability'] == 'clipped':
            label = f"#{r['id']} {r['class']} clipped, d>={r['diameter_mm']:.0f}mm"
        elif r['diameter_mm'] is None:
            label = f"#{r['id']} {r['class']} no-depth"
        else:
            label = (f"#{r['id']} {r['class']} "
                     f"d={r['diameter_mm']:.0f}mm C={r['circumference_mm']:.0f}mm")
        if r['reliability'] != 'good':
            label += f" [{r['reliability']}]"

        ty = max(18, cy - rad - 10)
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis, (cx - rad, ty - th - bl - 4), (cx - rad + tw, ty), colour, -1)
        cv2.putText(vis, label, (cx - rad, ty - bl - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    good = sum(1 for r in results if r['reliability'] == 'good')
    cv2.putText(vis, f"{len(results)} tomatoes ({good} good)", (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    if overlap_x:
        x = int(overlap_x)
        cv2.line(vis, (x, 0), (x, vis.shape[0]), (140, 90, 90), 2)
        cv2.putText(vis, "<- no stereo overlap", (12, vis.shape[0] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (140, 90, 90), 2)
    return vis


CSV_FIELDS = ['pair', 'id', 'class', 'det_conf', 'cx_px', 'cy_px', 'radius_px',
              'box_w_px', 'box_h_px', 'circle_from', 'depth_samples', 'depth_m',
              'disparity_px', 'depth_spread_m', 'diameter_mm', 'circumference_mm',
              'reliability', 'flags']


def write_outputs(out_prefix, rect0, results, meta, write_image=True, overlap_x=None):
    if write_image:
        cv2.imwrite(f"{out_prefix}_annotated.jpg", annotate(rect0, results, overlap_x))

    with open(f"{out_prefix}_tomatoes.csv", 'w', newline='', encoding='utf-8') as f:
        wri = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        wri.writeheader()
        for r in results:
            wri.writerow({**r, 'pair': meta.get('pair', '')})

    with open(f"{out_prefix}_tomatoes.json", 'w', encoding='utf-8') as f:
        json.dump({**meta, 'tomatoes': results}, f, indent=2)


def summarise(results):
    ok = [r for r in results if r['diameter_mm'] is not None
          and r['reliability'] in ('good', 'marginal')]
    ns = sum(1 for r in results if r['reliability'] == 'no-stereo')
    cl = sum(1 for r in results if r['reliability'] == 'clipped')
    tail = (f" | {ns} outside stereo overlap" if ns else "") +            (f" | {cl} edge-clipped" if cl else "")
    if not ok:
        return f"no reliable measurements{tail}"
    d = np.array([r['diameter_mm'] for r in ok])
    return (f"{len(ok)}/{len(results)} reliable | diameter "
            f"min={d.min():.0f} median={np.median(d):.0f} max={d.max():.0f} mm{tail}")


# ============================================================
# Batch
# ============================================================
def collect_pairs(folder):
    def by_idx(paths):
        out = {}
        for p in paths:
            parts = os.path.basename(p).split('_')
            if len(parts) >= 2:
                out[parts[1]] = p
        return out

    for lc, rc in (('cam1', 'cam2'), ('cam0', 'cam1')):
        left = by_idx(sorted(glob.glob(os.path.join(folder, lc, '*.jpg'))))
        right = by_idx(sorted(glob.glob(os.path.join(folder, rc, '*.jpg'))))
        common = sorted(set(left) & set(right))
        if common:
            return [(left[i], right[i]) for i in common]
    return []


def run_batch(folder, calib, model, imgsz, conf, out_dir=None, augment=False):
    pairs = collect_pairs(folder)
    if not pairs:
        print(f"No cam1/cam2 (or cam0/cam1) pairs found in {folder}")
        return []

    out_dir = out_dir or folder
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    all_rows = []

    print(f"{len(pairs)} pairs | focal={calib['focal']:.1f}px "
          f"baseline={calib['baseline']*1000:.1f}mm\n")

    for left, right in pairs:
        name = os.path.splitext(os.path.basename(left))[0]
        rect0, _, results = measure_pair(left, right, calib, model, imgsz, conf,
                                         augment=augment)
        for r in results:
            r['pair'] = name
        all_rows.extend(results)

        prefix = os.path.join(out_dir, f"auto_{ts}_{name}")
        write_outputs(prefix, rect0, results, {
            'pair': name, 'left': left, 'right': right,
            'stereo_overlap_x': stereo_overlap_x(calib),
            'focal_px': calib['focal'], 'baseline_mm': calib['baseline'] * 1000,
            'imgsz': imgsz, 'conf': conf, 'augment': augment, 'timestamp': ts,
        }, overlap_x=stereo_overlap_x(calib))
        print(f"  {name}: {summarise(results)}")

    combined = os.path.join(out_dir, f"auto_{ts}_ALL.csv")
    with open(combined, 'w', newline='', encoding='utf-8') as f:
        wri = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        wri.writeheader()
        for r in all_rows:
            wri.writerow(r)

    print(f"\nCombined CSV: {combined}")
    # Same filter as summarise(), so the total agrees with the per-pair lines.
    ok = [r for r in all_rows if r['diameter_mm'] is not None
          and r['reliability'] in ('good', 'marginal')]
    counts = collections.Counter(r['reliability'] for r in all_rows)
    if ok:
        d = np.array([r['diameter_mm'] for r in ok])
        print(f"TOTAL {len(ok)}/{len(all_rows)} reliable | diameter "
              f"median={np.median(d):.1f}mm  range {d.min():.0f}-{d.max():.0f}mm")
    print("      " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return all_rows


# ============================================================
# GUI
# ============================================================
def launch_gui(calib_path, model_path, imgsz, conf):
    import tkinter as tk
    from tkinter import filedialog, ttk, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Automatic Tomato Sizing — YOLO + Stereo Depth")
            root.geometry("1500x950")

            self.calib = SM.load_calibration(calib_path)
            self.model = None
            self.model_path = model_path
            self.left_path = self.right_path = None
            self.rect0 = None
            self.results = []

            top = ttk.Frame(root, padding=8)
            top.pack(fill='x')

            ttk.Label(top, text="Automatic Tomato Sizing",
                      font=('Segoe UI', 14, 'bold')).pack(side='left')
            ttk.Label(top,
                      text=f"  focal={self.calib['focal']:.0f}px  "
                           f"baseline={self.calib['baseline']*1000:.1f}mm  "
                           f"[{os.path.basename(calib_path)}]",
                      foreground='#888').pack(side='left')

            row = ttk.Frame(root, padding=(8, 0))
            row.pack(fill='x')
            self.lvar, self.rvar = tk.StringVar(value='—'), tk.StringVar(value='—')
            ttk.Label(row, text="Left:").pack(side='left')
            ttk.Label(row, textvariable=self.lvar, width=34).pack(side='left')
            ttk.Button(row, text="Browse", command=self._browse_left).pack(side='left', padx=(0, 10))
            ttk.Label(row, text="Right:").pack(side='left')
            ttk.Label(row, textvariable=self.rvar, width=34).pack(side='left')
            ttk.Button(row, text="Browse", command=self._browse_right).pack(side='left', padx=(0, 10))

            row2 = ttk.Frame(root, padding=(8, 6))
            row2.pack(fill='x')
            ttk.Label(row2, text="Confidence:").pack(side='left')
            self.conf_var = tk.DoubleVar(value=conf)
            ttk.Spinbox(row2, from_=0.05, to=0.9, increment=0.05, width=6,
                        textvariable=self.conf_var).pack(side='left', padx=(2, 12))
            ttk.Label(row2, text="Image size:").pack(side='left')
            self.imgsz_var = tk.IntVar(value=imgsz)
            ttk.Combobox(row2, values=[640, 1280, 1920, 2560], width=7,
                         textvariable=self.imgsz_var).pack(side='left', padx=(2, 12))
            self.aug_var = tk.BooleanVar(value=False)
            ttk.Button(row2, text="▶  Detect & Measure",
                       command=self._run).pack(side='left', padx=6)
            ttk.Button(row2, text="Save Results", command=self._save).pack(side='left', padx=4)

            self.status = tk.StringVar(value="Select a pair, then Detect & Measure.")
            ttk.Label(root, textvariable=self.status, foreground='#0a0',
                      padding=(10, 2)).pack(fill='x')

            body = ttk.Frame(root)
            body.pack(fill='both', expand=True)

            self.fig = Figure(figsize=(11, 7), facecolor='#1e1e1e')
            self.ax = self.fig.add_subplot(111)
            self.ax.set_facecolor('#1e1e1e')
            self.ax.axis('off')
            self.canvas = FigureCanvasTkAgg(self.fig, master=body)
            self.canvas.get_tk_widget().pack(side='left', fill='both', expand=True)

            cols = ('id', 'class', 'diam', 'circ', 'depth', 'rel')
            self.tree = ttk.Treeview(body, columns=cols, show='headings', height=34)
            for c, t, wd in (('id', '#', 36), ('class', 'Class', 86), ('diam', 'Ø mm', 64),
                             ('circ', 'Circ mm', 72), ('depth', 'Depth m', 68),
                             ('rel', 'Quality', 74)):
                self.tree.heading(c, text=t)
                self.tree.column(c, width=wd, anchor='center')
            self.tree.pack(side='left', fill='y')

            self._prefill()

        def _prefill(self):
            for lc, rc in (('cam1', 'cam2'), ('cam0', 'cam1')):
                l = sorted(glob.glob(os.path.join(SCRIPT_DIR, lc, '*.jpg')))
                r = sorted(glob.glob(os.path.join(SCRIPT_DIR, rc, '*.jpg')))
                if l and r:
                    self.left_path, self.right_path = l[0], r[0]
                    self.lvar.set(os.path.basename(l[0]))
                    self.rvar.set(os.path.basename(r[0]))
                    return

        def _browse_left(self):
            p = filedialog.askopenfilename(title="Select LEFT image (cam1)",
                                           initialdir=os.path.join(SCRIPT_DIR, 'cam1'),
                                           filetypes=[("Images", "*.jpg *.jpeg *.png")])
            if p:
                self.left_path = p
                self.lvar.set(os.path.basename(p))

        def _browse_right(self):
            p = filedialog.askopenfilename(title="Select RIGHT image (cam2)",
                                           initialdir=os.path.join(SCRIPT_DIR, 'cam2'),
                                           filetypes=[("Images", "*.jpg *.jpeg *.png")])
            if p:
                self.right_path = p
                self.rvar.set(os.path.basename(p))

        def _run(self):
            if not self.left_path or not self.right_path:
                messagebox.showwarning("Missing", "Select both the left and right image.")
                return
            try:
                if self.model is None:
                    self.status.set("Loading YOLO model…")
                    self.root.update()
                    self.model = load_model(self.model_path)

                self.status.set("Rectifying and detecting…")
                self.root.update()

                def prog(i, n):
                    self.status.set(f"Measuring tomato {i}/{n}…")
                    self.root.update()

                self.rect0, _, self.results = measure_pair(
                    self.left_path, self.right_path, self.calib, self.model,
                    imgsz=int(self.imgsz_var.get()), conf=float(self.conf_var.get()),
                    progress=prog, augment=bool(self.aug_var.get()))
            except Exception as e:
                messagebox.showerror("Failed", str(e))
                self.status.set("Failed — see the dialog.")
                return

            vis = annotate(self.rect0, self.results, stereo_overlap_x(self.calib))
            self.ax.clear()
            self.ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            self.ax.axis('off')
            self.canvas.draw()

            for it in self.tree.get_children():
                self.tree.delete(it)
            for r in self.results:
                self.tree.insert('', 'end', values=(
                    r['id'], r['class'],
                    '—' if r['diameter_mm'] is None else f"{r['diameter_mm']:.0f}",
                    '—' if r['circumference_mm'] is None else f"{r['circumference_mm']:.0f}",
                    '—' if r['depth_m'] is None else f"{r['depth_m']:.2f}",
                    r['reliability']))

            self.status.set(summarise(self.results) + "  —  Save Results to export.")

        def _save(self):
            if not self.results:
                messagebox.showinfo("Nothing to save", "Run a measurement first.")
                return
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            prefix = os.path.join(SCRIPT_DIR, f"auto_{ts}")
            write_outputs(prefix, self.rect0, self.results, {
                'timestamp': ts, 'left': self.left_path, 'right': self.right_path,
                'calibration': calib_path,
                'focal_px': self.calib['focal'],
                'baseline_mm': self.calib['baseline'] * 1000,
                'imgsz': int(self.imgsz_var.get()), 'conf': float(self.conf_var.get()),
                'augment': bool(self.aug_var.get()),
                'stereo_overlap_x': stereo_overlap_x(self.calib),
                'pair': os.path.splitext(os.path.basename(self.left_path))[0],
            }, overlap_x=stereo_overlap_x(self.calib))
            self.status.set(f"Saved: {os.path.basename(prefix)}_*")
            messagebox.showinfo("Saved", f"Written with prefix:\n{os.path.basename(prefix)}")

    root = tk.Tk()
    App(root)
    root.mainloop()


# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Automatic tomato sizing from a stereo pair.")
    ap.add_argument('--calib', default=None, help="Calibration .npz (default: the October rig).")
    ap.add_argument('--model', default=MODEL_PATH, help="YOLO weights (default: ./best.pt).")
    ap.add_argument('--imgsz', type=int, default=DEFAULT_IMGSZ)
    ap.add_argument('--conf', type=float, default=DEFAULT_CONF)
    # Measured on this session: TTA changed nothing at all (identical detection
    # counts at conf 0.25/0.15/0.10/0.05), so ultralytics appears to ignore
    # `augment` for YOLOv10. Kept only so the flag does not break old commands.
    ap.add_argument('--augment', action='store_true',
                    help="Test-time augmentation. No measured effect on YOLOv10.")
    ap.add_argument('--batch', action='store_true', help="Process every pair in this folder, no GUI.")
    ap.add_argument('--folder', default=SCRIPT_DIR, help="Folder for --batch (default: this one).")
    args = ap.parse_args()

    calib_path = args.calib or SM.CALIBRATION_NPZ
    print(f"Calibration: {os.path.abspath(calib_path)}")
    print(f"Model:       {os.path.abspath(args.model)}")

    if args.batch:
        calib = SM.load_calibration(calib_path)
        model = load_model(args.model)
        run_batch(args.folder, calib, model, args.imgsz, args.conf, augment=args.augment)
    else:
        launch_gui(calib_path, args.model, args.imgsz, args.conf)


if __name__ == '__main__':
    main()
