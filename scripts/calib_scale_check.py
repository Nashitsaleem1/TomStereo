#!/usr/bin/env python3
"""Independent scale check of the Dec-Mar calibration at fruit distance, from the old rig's own board sessions.

On 19 Jan, 6 Mar and 10 Mar 2026 a hand-held ChArUco board (6 x 9, 28 mm squares, 19.6 mm markers, DICT_4X4_50;
00_docs/notes/stereo_calibration_report.md) was photographed with the time-lapse rig itself
(01_calibration/sessions/session_2026-0*). Both cameras were triggered together (same file time stamp), the board
was held at several distances, and none of these images was used anywhere in stage A. So the released period
calibration (results/calib/final/<period>.npz) can be tested at the distances where the fruit are, not only on the
wall board at about 2 m.

Per image pair: board corners in both raw images -> undistort and rectify with the period file -> a row correction
(shift + roll) fitted to the board corners themselves (the per-pair correction of the time-lapse is not known for
these images; this uses the same model) -> triangulate -> square size measured in the board's fitted plane (as in
calib_board.py). A correct scale gives 28.0 mm at every distance; a disparity offset in the calibration shows up as
a square size that changes with distance.

Fit (19 Jan sessions, dec_mar_p8, the only sessions with the board held at fruit distance): good pairs only (square
IQR < 2 mm and a row shift within 45 px of the time-lapse's own -30 px, i.e. the rig as in the time-lapse; the others
are frames where the hand-held board moved between the two exposures). Model, from Z = f B / (d + delta):
    square_measured / 28 = k (1 + delta / d),    k = B_released / B_true,
with the wall board's 28.0 mm at its own disparity as a second constraint. Gives the true baseline and the disparity
offset of the released p8 calibration; calib_finalize.py uses the baseline for all Dec-Mar periods.

Output: results/calib/scale_check_sessions.csv (one row per image pair and candidate period),
results/calib/scale_check_fit.json, and a summary to stdout.
Usage: python calib_scale_check.py
"""
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib_board as CB  # noqa: E402  (detector and constants)
import cv2  # noqa: E402

SESS = r"E:\Masters AI GTU\Thesis\01_calibration\sessions"
# session -> candidate periods (a session that falls at a period boundary is tested with both neighbours)
PLAN = {"session_2026-01-19_14-18-52": ["dec_mar_p8"], "session_2026-01-19_14-24-47": ["dec_mar_p8"],
        "session_2026-03-06_14-40-12": ["dec_mar_p11", "dec_mar_p12"],
        "session_2026-03-06_14-46-18": ["dec_mar_p11", "dec_mar_p12"],
        "session_2026-03-06_15-06-54": ["dec_mar_p11", "dec_mar_p12"],
        "session_2026-03-10_16-51-56": ["dec_mar_p13", "dec_mar_p14"]}
NCOL = CB.SQUARES[0] - 1


def pairs(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, "cam*_*.jpg")):
        m = re.match(r"cam([01])_(\d+)_", os.path.basename(f))
        if m:
            out.setdefault(m.group(2), {})[m.group(1)] = f
    return [(k, v["0"], v["1"]) for k, v in sorted(out.items()) if "0" in v and "1" in v]


def measure(cal, d0, d1):
    common = sorted(set(d0) & set(d1))
    if len(common) < 12:
        return None
    L = np.array([d0[i] for i in common], np.float64).reshape(-1, 1, 2)
    R = np.array([d1[i] for i in common], np.float64).reshape(-1, 1, 2)
    u0 = cv2.undistortPoints(L, cal["K1"], cal["D1"], R=cal["R1"], P=cal["P1"]).reshape(-1, 2)
    u1 = cv2.undistortPoints(R, cal["K2"], cal["D2"], R=cal["R2"], P=cal["P2"]).reshape(-1, 2)
    cx = cal["P1"][0, 2]
    dy = u1[:, 1] - u0[:, 1]
    A = np.c_[np.ones(len(dy)), (u0[:, 0] - cx) / 1000]
    ab = np.linalg.lstsq(A, dy, rcond=None)[0]
    raw_dy = float(np.median(np.abs(dy)))
    u1[:, 1] -= A @ ab
    X = cv2.triangulatePoints(cal["P1"], cal.get("P2_tri", cal["P2"]), u0.T, u1.T)
    X = (X[:3] / X[3]).T
    q = X - X.mean(0)
    nrm = np.linalg.svd(q, full_matrices=False)[2][2]
    Xp = X - np.outer(q @ nrm, nrm)
    pts = dict(zip(common, Xp))
    sq = [np.linalg.norm(pts[j] - pts[i]) * 1000 for i in pts for j in (i + 1, i + NCOL)
          if j in pts and (j != i + 1 or (i + 1) % NCOL != 0)]
    if len(sq) < 8:
        return None
    disp = np.median(u0[:, 0] - u1[:, 0])
    return dict(corners=len(common), depth_m=float(np.median(X[:, 2])), disparity_px=float(disp),
                square_mm=float(np.median(sq)), square_iqr=float(np.subtract(*np.percentile(sq, [75, 25]))),
                row_shift_px=float(ab[0]), raw_dy_px=raw_dy,
                tilt_deg=float(np.degrees(np.arccos(abs(nrm[2])))))


def base_cal(per):
    """The period calibration BEFORE the disparity offset: <period>_best.npz scaled by the wall board alone
    (board_check.csv scale_k), i.e. the pre-14-Dec release. The fit must use this, not final/, which already
    contains the result of the fit."""
    k = {r["period"]: float(r["scale_k"]) for r in csv.DictReader(open(os.path.join(CB.OUT, "board_check.csv"),
                                                                       encoding="utf-8")) if r.get("square_mm")}
    if per not in k:
        return None
    cal = CB.rescale(dict(np.load(os.path.join(CB.OUT, per + "_best.npz"), allow_pickle=True)), k[per])
    cal["P2_tri"] = cal["P2"]
    return cal


def main():
    det = CB.detector()
    rows = []
    for sess, cands in PLAN.items():
        folder = os.path.join(SESS, sess)
        if not os.path.isdir(folder):
            continue
        for idx, f0, f1 in pairs(folder):
            d0, d1 = CB.detect(det, f0), CB.detect(det, f1)
            for per in cands:
                for which, cal in (("before_offset", base_cal(per)),
                                   ("final", dict(np.load(os.path.join(CB.OUT, "final", per + ".npz"),
                                                          allow_pickle=True)))):
                    if cal is None:
                        continue
                    left, right = (d0, d1) if str(cal.get("left_cam", "cam0")) == "cam0" else (d1, d0)
                    m = measure(cal, left, right)
                    if m:
                        rows.append(dict(session=sess, index=idx, period=per, calibration=which,
                                         baseline_mm=round(float(np.linalg.norm(cal["T"])) * 1000, 1),
                                         **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))
    out = os.path.join(CB.OUT, "scale_check_sessions.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")
    for sess, cands in PLAN.items():
        for per in cands:
          for which in ("before_offset", "final"):
            r = [x for x in rows if x["session"] == sess and x["period"] == per and x["calibration"] == which
                 and x["square_iqr"] < 2.0 and abs(x["row_shift_px"] + 30) < 45]
            if not r:
                continue
            dep = np.array([x["depth_m"] for x in r])
            sq = np.array([x["square_mm"] for x in r])
            print(f"{sess} {per} [{which}, good pairs]: {len(r)} pairs, depth {dep.min():.2f}-{dep.max():.2f} m (median {np.median(dep):.2f}), "
                  f"square median {np.median(sq):.2f} mm (range {sq.min():.2f}-{sq.max():.2f}), "
                  f"row residual before shift {np.median([x['raw_dy_px'] for x in r]):.1f} px")
            if len(r) >= 3:
                k = np.polyfit(dep, sq, 1)
                print(f"    square = {k[1]:.2f} + {k[0]:.2f} * depth_m  (28.0 everywhere if the scale is right)")


def fit():
    """Fit k and delta on the 19 Jan hand-held pairs (see module docstring). Writes scale_check_fit.json."""
    import json
    from scipy.optimize import least_squares
    rows = [r for r in csv.DictReader(open(os.path.join(CB.OUT, "scale_check_sessions.csv"), encoding="utf-8"))
            if r["period"] == "dec_mar_p8" and r["session"].startswith("session_2026-01-19")
            and r["calibration"] == "before_offset"]
    good = [r for r in rows if float(r["square_iqr"]) < 2.0 and abs(float(r["row_shift_px"]) + 30) < 45]
    d = np.array([float(r["disparity_px"]) for r in good])
    q = np.array([float(r["square_mm"]) for r in good])
    b_rel = float(good[0]["baseline_mm"])
    # wall board in the same period: its median disparity, from the board corners used by calib_board.py
    z = np.load(os.path.join(CB.OUT, "board_corners_dec_mar_p8.npz"))
    cal = base_cal("dec_mar_p8")
    u0 = cv2.undistortPoints(z["c0"].reshape(-1, 1, 2).astype(np.float64), cal["K1"], cal["D1"], R=cal["R1"], P=cal["P1"])
    u1 = cv2.undistortPoints(z["c1"].reshape(-1, 1, 2).astype(np.float64), cal["K2"], cal["D2"], R=cal["R2"], P=cal["P2"])
    db = float(np.median(u0.reshape(-1, 2)[:, 0] - u1.reshape(-1, 2)[:, 0]))

    def res(p):
        k, dl = p
        return list(q / 28 - k * (1 + dl / d)) + [(1 - k * (1 + dl / db)) * np.sqrt(len(d))]
    f = least_squares(res, [1, 0], loss="soft_l1", f_scale=0.02)
    r = np.array(res(f.x))
    cov = np.linalg.inv(f.jac.T @ f.jac) * np.sum(r ** 2) / (len(d) - 1)
    se = np.sqrt(np.diag(cov))
    k, dl = f.x
    # joint uncertainty of a size at the fruit distance (1.14 m, dec_mar median): true/measured = 1 / (k (1 + dl/df)),
    # with df the disparity of 1.14 m in the board-only calibration
    f_px = float(cal["P1"][0, 0]); b_true = b_rel / float(k) / 1000
    df = f_px * b_true / 1.14 - float(dl)
    g = np.array([1 + dl / df, k / df])
    fruit_se = float(np.sqrt(g @ cov @ g) / (k * (1 + dl / df)) * 100)
    corr = float(cov[0, 1] / (se[0] * se[1]))
    ls = least_squares(res, [1, 0]).x                       # plain least squares
    nn = int(np.argmax(d)); dk, qk = np.delete(d, nn), np.delete(q, nn)   # without the nearest pair
    lo = least_squares(lambda p: list(qk / 28 - p[0] * (1 + p[1] / dk)) + [(1 - p[0] * (1 + p[1] / db)) * np.sqrt(len(dk))],
                       [1, 0], loss="soft_l1", f_scale=0.02).x
    rob = {n: dict(baseline_mm=round(b_rel / float(x[0]), 1), offset_px=round(float(x[1]), 1),
                   size_change_at_fruit_pct=round(float((k * (1 + dl / df)) / (x[0] * (1 + x[1] / df)) - 1) * 100, 2))
           for n, x in (("plain_least_squares", ls), ("without_nearest_pair", lo))}
    out = dict(n_pairs=len(good), depth_range_m=[float(min(float(x["depth_m"]) for x in good)),
                                                 float(max(float(x["depth_m"]) for x in good))],
               released_baseline_mm=b_rel, wall_board_disparity_px=round(db, 1), k=round(float(k), 4),
               k_se=round(float(se[0]), 4), disparity_offset_px=round(float(dl), 1),
               disparity_offset_se_px=round(float(se[1]), 1),
               true_baseline_mm=round(b_rel / float(k), 1),
               true_baseline_se_mm=round(b_rel / float(k) ** 2 * float(se[0]), 1),
               k_offset_correlation=round(corr, 2), size_se_at_1p14_m_pct=round(fruit_se, 2), robustness=rob,
               note="Hand measurement 19 Jan 2026: ~0.19 m (00_docs/notes/stereo_calibration_report.md); "
                    "old v9 calibration: ~188 mm.")
    json.dump(out, open(os.path.join(CB.OUT, "scale_check_fit.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    if sys.argv[1:] != ["fit"]:
        main()
    fit()
