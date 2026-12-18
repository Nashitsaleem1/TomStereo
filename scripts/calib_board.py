#!/usr/bin/env python3
"""Stage A, step 3: check each period's calibration on the ChArUco board on the wall, and set the metric scale.

The board in the scene has 6 x 9 squares, DICT_4X4_50, 28 mm squares and 19.6 mm markers (the calibration board;
confirmed by Nashit on 8 Dec 2026). Its corners are found in both frames of up to N_PAIRS daytime pairs per period (corner ids make the
left/right correspondence certain, with no help from the calibration). For each period calibration from
calib_periods.py:
  - row offset |dy| of the board corners after rectification (independent of the feature matches used to fit it);
  - the board's squares measured by stereo (median distance between neighbouring triangulated corners);
  - scale factor = 28.00 / measured square: how far the lens model's baseline is from the true scale.
The calibration file is then rescaled (T, P2, Q) by that factor and saved as <period>_<model>_scaled.npz, unless
the period has no board in view; then the lens model's own baseline stays and the file says so.

Writes results/calib/board_corners_<period>.npz (raw detections, reusable) and results/calib/board_check.csv.

Usage: python calib_board.py [model]      (model defaults to best: the lens assignment calib_periods.py chose)
"""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402
from calib_matches import candidate_pairs  # noqa: E402

N_PAIRS, MIN_CORNERS = 24, 6
SQUARES, SQUARE_MM, MARKER_MM = (6, 9), 28.0, 19.6
OUT = os.path.join(C.RES_DIR, "calib")


def detector():
    """Two detectors: tuned marker thresholds (the board is small, at the image edge, often in glare) with marker
    refinement; tried on the full image, then on a 2x upscale if fewer than 20 corners are found."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM / 1000, MARKER_MM / 1000, d)
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 53, 4
    p.minMarkerPerimeterRate, p.polygonalApproxAccuracyRate = 0.005, 0.05
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(board, cp, p)


def detect(det, path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return {}
    corners, ids, _, _ = det.detectBoard(g)
    if ids is None or len(ids) < 20:
        up = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        c2, i2, _, _ = det.detectBoard(up)
        if i2 is not None and (ids is None or len(i2) > len(ids)):
            corners, ids = c2 / 2.0, i2
    if ids is None or len(ids) < MIN_CORNERS:
        return {}
    corners = cv2.cornerSubPix(g, corners.astype(np.float32), (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4))
    return {int(i): c.reshape(2) for i, c in zip(ids.ravel(), corners)}


def collect(per, pairs, det):
    dst = os.path.join(OUT, f"board_corners_{per['period']}.npz")
    if os.path.exists(dst):
        z = np.load(dst)
        return z["ids"], z["c0"], z["c1"], z["pair"], list(z["times"])
    autumn = ("oct_week", "autumn")
    same = (lambda s: s not in autumn) if per["source"] == "dec_mar" else (lambda s: s == per["source"])
    inside = [p for p in pairs if per["starts"] <= p[1] <= per["ends"] and same(p[0])]
    day = [p for p in inside if "09:00" <= p[1][11:16] <= "16:00"] or inside
    if len(day) > N_PAIRS:
        day = [day[i] for i in np.linspace(0, len(day) - 1, N_PAIRS).round().astype(int)]
    ids, c0, c1, pair, times = [], [], [], [], []
    for _, t, a, b in day:
        d0, d1 = detect(det, a), detect(det, b)
        common = sorted(set(d0) & set(d1))
        if len(common) < MIN_CORNERS:
            continue
        ids += common; c0 += [d0[i] for i in common]; c1 += [d1[i] for i in common]
        pair += [len(times)] * len(common); times.append(t)
    np.savez(dst, ids=np.array(ids, int), c0=np.array(c0).reshape(-1, 2), c1=np.array(c1).reshape(-1, 2),
             pair=np.array(pair, int), times=np.array(times), tried=len(day))
    return np.array(ids, int), np.array(c0).reshape(-1, 2), np.array(c1).reshape(-1, 2), np.array(pair, int), times


def row_corrections():
    """Per-pair row correction (a, b) from calib_pairs.py, keyed by left time and period."""
    f = os.path.join(OUT, "pair_rows.csv")
    if not os.path.exists(f):
        return {}
    return {(r["period"], r["left_time"]): (float(r["a_px"]), float(r["b_px_per_1000px"]))
            for r in csv.DictReader(open(f, encoding="utf-8")) if r["a_px"]}


def measure(cal, ids, cL, cR, pair, corr=None):
    """corr: per board pair (a, b) from the feature matches, or None. With it, the board corners give an
    independent check of the row correction, and triangulation uses aligned rows."""
    u0 = cv2.undistortPoints(cL.reshape(-1, 1, 2).astype(np.float64), cal["K1"], cal["D1"], R=cal["R1"], P=cal["P1"])
    u1 = cv2.undistortPoints(cR.reshape(-1, 1, 2).astype(np.float64), cal["K2"], cal["D2"], R=cal["R2"], P=cal["P2"])
    u0, u1 = u0.reshape(-1, 2), u1.reshape(-1, 2)
    if corr is not None:
        ab = np.array([corr[p] if corr[p] is not None else (np.nan, np.nan) for p in pair])
        shift = ab[:, 0] + ab[:, 1] * (u0[:, 0] - cal["P1"][0, 2]) / 1000
        ok = np.isfinite(shift)
        u0, u1, ids, pair = u0[ok], u1[ok], ids[ok], pair[ok]
        u1[:, 1] -= shift[ok]
        if len(u0) == 0:
            return dict(dy_med=np.nan, dy_p90=np.nan, square_mm=np.nan, square_iqr=np.nan, n_sq=0, depth_m=np.nan)
    dy = np.abs(u1[:, 1] - u0[:, 1])
    X = cv2.triangulatePoints(cal["P1"], cal.get("P2_tri", cal["P2"]), u0.T, u1.T)
    X = (X[:3] / X[3]).T
    # Square size from neighbouring corners, measured IN THE BOARD'S PLANE (fitted per pair). The plain 3-D
    # distance also contains each corner's depth noise (a few mm at 2 m from ~0.3 px disparity noise), which
    # lengthens every 28 mm step: it read about 3 % long and so set the baseline about 3 % short. Found 10 Dec
    # 2026 in stage D, where dense stereo and the in-plane distances both gave ~27.2 mm against 28.0. The 3-D
    # value is kept as square_3d_mm.
    ncol = SQUARES[0] - 1
    sq, sq3, depth = [], [], []
    for p in np.unique(pair):
        sel = pair == p
        Xs = X[sel]
        if len(Xs) >= 4:
            q = Xs - Xs.mean(0)
            nrm = np.linalg.svd(q, full_matrices=False)[2][2]
            Xp = Xs - np.outer(q @ nrm, nrm)
        else:
            Xp = Xs
        pts, ptp = dict(zip(ids[sel], Xs)), dict(zip(ids[sel], Xp))
        for i, x in pts.items():
            for j in (i + 1, i + ncol):
                if j in pts and (j != i + 1 or (i + 1) % ncol != 0):
                    sq3.append(np.linalg.norm(pts[j] - x) * 1000)
                    sq.append(np.linalg.norm(ptp[j] - ptp[i]) * 1000)
        depth.append(np.median(Xs[:, 2]))
    return dict(dy_med=float(np.median(dy)), dy_p90=float(np.percentile(dy, 90)),
                square_mm=float(np.median(sq)) if sq else np.nan,
                square_iqr=float(np.subtract(*np.percentile(sq, [75, 25]))) if sq else np.nan,
                square_3d_mm=float(np.median(sq3)) if sq3 else np.nan,
                n_sq=len(sq), depth_m=float(np.median(depth)) if depth else np.nan)


def rescale(cal, k):
    out = dict(cal)
    out["T"] = cal["T"] * k
    P2 = cal["P2"].copy(); P2[0, 3] *= k; out["P2"] = P2
    Q = cal["Q"].copy(); Q[3, 2] /= k; out["Q"] = Q
    return out


def main(args):
    pairs = candidate_pairs()
    det = detector()
    periods = list(csv.DictReader(open(os.path.join(C.RES_DIR, "camera_periods.csv"), encoding="utf-8")))
    chosen = {p["period"]: (args[0] if args else "best") for p in periods}
    rc = row_corrections()
    rows = []
    for per in periods:
        model = chosen.get(per["period"])
        f = os.path.join(OUT, f"{per['period']}_{model}.npz") if model else ""
        if not model or not os.path.exists(f):
            rows.append(dict(period=per["period"], note="no period calibration"))
            continue
        cal = dict(np.load(f))
        ids, c0, c1, pair, times = collect(per, pairs, det)
        L = str(cal["left_cam"])
        cL, cR = (c0, c1) if L == "cam0" else (c1, c0)
        base = dict(period=per["period"], model=model, board_pairs=len(times))
        if len(times) == 0:
            cal["scale"] = np.array("lens model baseline; no board in view in this period")
            np.savez(os.path.join(OUT, f"{per['period']}_{model}_scaled.npz"), **cal)
            rows.append(dict(base, scale_k=1.0, note="no board in view: baseline of the lens model kept"))
            print(f"{per['period']:13s} {model:5s} no board in view", flush=True)
            continue
        corr = {i: rc.get((per["period"], tt)) for i, tt in enumerate(times)}
        raw = measure(cal, ids, cL, cR, pair)
        r = measure(cal, ids, cL, cR, pair, corr)
        k = SQUARE_MM / r["square_mm"] if r["square_mm"] > 0 else np.nan
        cal2 = rescale(cal, k)
        cal2["scale"] = np.array(f"set by the wall board: x{k:.4f} on the lens model baseline")
        np.savez(os.path.join(OUT, f"{per['period']}_{model}_scaled.npz"), **cal2)
        r2 = measure(cal2, ids, cL, cR, pair, corr)
        rows.append(dict(base, corners=len(ids), dy_raw_med=raw["dy_med"], dy_med=r["dy_med"], dy_p90=r["dy_p90"],
                         square_mm=r["square_mm"], square_iqr=r["square_iqr"], square_3d_mm=r["square_3d_mm"],
                         square_after_mm=r2["square_mm"], depth_m=r["depth_m"], scale_k=k,
                         baseline_mm=float(np.linalg.norm(cal2["T"]) * 1000), depth_scaled_m=r2["depth_m"]))
        print(f"{per['period']:13s} {model:5s} pairs {len(times):2d} corners {len(ids):4d}  board |dy| raw "
              f"{raw['dy_med']:6.2f} corrected {r['dy_med']:5.2f} (p90 {r['dy_p90']:5.2f})  square {r['square_mm']:6.2f}"
              f" mm (IQR {r['square_iqr']:.2f})  k {k:.4f}  baseline {np.linalg.norm(cal2['T']) * 1000:6.1f} mm"
              f"  depth {r2['depth_m']:.2f} m", flush=True)
    keys = ["period", "model", "board_pairs", "corners", "dy_raw_med", "dy_med", "dy_p90", "square_mm", "square_iqr", "square_3d_mm",
            "square_after_mm", "depth_m", "scale_k", "baseline_mm", "depth_scaled_m", "note"]
    with open(os.path.join(OUT, "board_check.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
