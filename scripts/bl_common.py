"""Shared helpers for the baseline checks (stages B to E of PLAN.md).

- release_pairs(): the 6,629 calibrated pairs (incl. 5 with truncated frames) minus pairs that lose a frame to the removal list or truncated_frames_extra.csv, with the
  exposure flag and the repeat-shot number joined in.
- Rectifier: rectify a pair with its period file (results/calib/final) and the pair's row correction.
- tool(): the conference sizing tool (tomato_measure_auto.py, which itself loads stereo_measure.py), imported
  unchanged so stage C uses exactly the published method; only its working-distance window is widened, because the
  Dec-Mar rig stood further from the plants than the October rig (0.5-1.5 m there).
"""
import csv
import importlib.util
import os
import sys

import cv2
import numpy as np

_imread = cv2.imread          # keep OpenCV's reader: ultralytics replaces cv2.imread on import

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
CAL = os.path.join(RES, "calib")
OUT = os.path.join(RES, "baselines")
TOOL_DIR = r"E:\Masters AI GTU\Thesis\01_calibration\scripts\calibration_images\session_2026-10-02_16-27-50"
YOLO_WEIGHTS = os.path.join(TOOL_DIR, "best.pt")
SIZE = (2592, 1944)
Z_RANGE = (0.40, 3.00)        # m, fruit distance window for the stereo search (see module docstring)
os.makedirs(OUT, exist_ok=True)


def key(r):
    """Unique pair id. Not the left time alone: the 2-15 Jan repeat shots (s1-s3) are about 0.3 s apart and can
    share the left time to the second (460 of 590 cycles have two distinct left times)."""
    return f"{r['period']}|{os.path.splitext(os.path.basename(r['left_path']))[0]}"


def release_pairs():
    removed = {r["path"] for r in csv.DictReader(open(os.path.join(RES, "person_frames.csv"), encoding="utf-8"))}
    # frames found truncated after the archive scan (5 frames with missing bottom rows, 14 Dec 2026): unusable,
    # like the 283 empty or truncated frames of results/scan_summary.txt, so their pairs are not released
    removed |= {r["path"] for r in csv.DictReader(open(os.path.join(RES, "truncated_frames_extra.csv"),
                                                          encoding="utf-8"))}
    washed = {r["path"]: r["washed_out"] for r in csv.DictReader(open(os.path.join(RES, "exposure_flags.csv"),
                                                                       encoding="utf-8"))}
    shot = {}
    for f in ("pairs.csv",):
        for r in csv.DictReader(open(os.path.join(RES, f), encoding="utf-8")):
            shot[r["left_path"]] = r.get("shot", "1")
    out = []
    for r in csv.DictReader(open(os.path.join(CAL, "pair_calibration.csv"), encoding="utf-8")):
        if r["cam0_path"] in removed or r["cam1_path"] in removed:
            continue
        r["left_path"], r["right_path"] = ((r["cam0_path"], r["cam1_path"]) if r["left_cam"] == "cam0"
                                           else (r["cam1_path"], r["cam0_path"]))
        r["washed_out"] = int(washed.get(r["left_path"], "0") == "1" or washed.get(r["right_path"], "0") == "1")
        r["shot"] = shot.get(r["cam0_path"], "1")
        r["hour"] = int(r["left_time"][11:13])
        r["day"] = int(7 <= r["hour"] < 17)        # rough daylight window; lamps also run 08:00-00:00
        out.append(r)
    out.sort(key=lambda r: r["left_time"])
    return out


class Rectifier:
    """Per-period maps, cached. rectify(r) -> (left, right) rectified BGR with the row correction applied."""

    def __init__(self, keep=3):
        self.cache, self.keep = {}, keep
        xs, ys = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
        self.xs, self.ys = xs, ys

    def calib(self, period):
        if period not in self.cache:
            if len(self.cache) >= self.keep:
                self.cache.pop(next(iter(self.cache)))
            c = dict(np.load(os.path.join(CAL, "final", period + ".npz")))
            c["m1"] = cv2.initUndistortRectifyMap(c["K1"], c["D1"], c["R1"], c["P1"], SIZE, cv2.CV_16SC2)
            c["m2"] = cv2.initUndistortRectifyMap(c["K2"], c["D2"], c["R2"], c["P2"], SIZE, cv2.CV_16SC2)
            assert abs(c["P2"][0, 2] - c["P1"][0, 2]) < 1e-6, "expects unshifted rectified images (doffs in Q)"
            c["tool"] = {"focal": float(c["P1"][0, 0]), "baseline": float(np.linalg.norm(c["T"])),
                         "cx": float(c["P1"][0, 2]), "cy": float(c["P1"][1, 2]),
                         "doffs": float(c.get("disparity_offset_px", 0.0))}
            self.cache[period] = c
        return self.cache[period]

    def row_map(self, r, c):
        a = float(r["row_shift_px"] or 0)
        b = float(r["row_roll_px_per_1000px"] or 0)
        # dy is defined on the LEFT image's x (calib_pairs.py); a right-image pixel at x sits at about
        # x + d0 in the left image, d0 = rectified disparity at 1.5 m (left over: b * (d - d0) / 1000, well under
        # 0.5 px); the rectified disparity is the true one minus the offset doffs
        d0 = c["P1"][0, 0] * np.linalg.norm(c["T"]) / 1.5 - float(c.get("disparity_offset_px", 0.0))
        return self.ys + (a + b * (self.xs + d0 - c["P1"][0, 2]) / 1000).astype(np.float32)

    def rectify(self, r, left=None, right=None):
        c = self.calib(r["period"])
        L = left if left is not None else _imread(r["left_path"])
        R = right if right is not None else _imread(r["right_path"])
        if L is None or R is None:
            return None, None
        a = cv2.remap(L, *c["m1"], cv2.INTER_LINEAR)
        b = cv2.remap(R, *c["m2"], cv2.INTER_LINEAR)
        b = cv2.remap(b, self.xs, self.row_map(r, c), cv2.INTER_LINEAR)
        return a, b


_TOOL = None


def _patch_doffs(m):
    """Teach the sizing tool (which assumes Z = f B / d) the disparity offset of the released calibration:
    Z = f B / (d + doffs), with d measured on the rectified pair. calib['doffs'] = 0 gives the tool's own behaviour.
    Patched here so that the tool file itself (thesis code, also used elsewhere) stays as it is."""
    tri, lim = m.SM.triangulate_point, m.disparity_limits

    def triangulate_point(px, py, disparity, calib):
        return tri(px, py, disparity + calib.get("doffs", 0.0), calib)

    def disparity_limits(calib):
        lo, hi = lim(calib)
        return lo - calib.get("doffs", 0.0), hi - calib.get("doffs", 0.0)

    m.SM.triangulate_point, m.disparity_limits = triangulate_point, disparity_limits


def tool():
    global _TOOL
    if _TOOL is None:
        p = os.path.join(TOOL_DIR, "tomato_measure_auto.py")
        spec = importlib.util.spec_from_file_location("tomato_measure_auto", p)
        m = importlib.util.module_from_spec(spec)
        sys.modules["tomato_measure_auto"] = m
        spec.loader.exec_module(m)
        m.WORK_Z_MIN, m.WORK_Z_MAX = Z_RANGE
        _patch_doffs(m)
        _TOOL = m
    return _TOOL


PLAUSIBLE_MM = (10.0, 100.0)


def plausible(s):
    """A stereo size a tomato can have. Outside 10-100 mm the box is almost always not a fruit (red-brown wall tiles
    and the backdrop are the usual false detections, sized at 100-600 mm because they lie on the wall ~3 m away)."""
    try:
        return PLAUSIBLE_MM[0] <= float(s["diameter_mm"]) <= PLAUSIBLE_MM[1]
    except (TypeError, ValueError):
        return False


_RELEASED = None


def read_csv(name):
    """Rows of results/baselines/<name>; rows whose pair `key` is no longer released (frames added to the removal
    list after the run) are dropped, so every count is over released pairs only."""
    global _RELEASED
    rows = list(csv.DictReader(open(os.path.join(OUT, name), encoding="utf-8")))
    if rows and "key" in rows[0]:
        if _RELEASED is None:
            _RELEASED = {key(r) for r in release_pairs()}
        rows = [r for r in rows if r["key"] in _RELEASED]
    return rows


def write_csv(name, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))   # every column of every row
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
