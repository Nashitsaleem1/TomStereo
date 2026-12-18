#!/usr/bin/env python3
"""Stage A, step 4: row correction for every stereo pair.

Within a camera period the right camera slowly tilts up and down relative to the left (tens of pixels over days;
the same over the whole image, so a small change in pitch, not a lens error). One calibration per period therefore
cannot keep the rows aligned. For every pair, SIFT matches (ratio 0.75, RANSAC fundamental check at 2 px, which
uses no calibration) are rectified with the period's calibration and a robust line is fitted to the row offset:

    dy(x) = y_right - y_left = a + b * (x_left - cx) / 1000      (pixels, rectified coordinates)

a is the vertical shift and b a small roll. Shifting the rectified right image up by dy(x) aligns the rows.
The residual after the correction (median and 90th percentile of |dy - fit|) is the row accuracy of that pair.

Reads results/calib/<period>_<MODEL>.npz (calib_periods.py) and writes results/calib/pair_rows.csv with
source, period, left_time, left_cam, n_matches, a_px, b_px_per_1000px, resid_med, resid_p90, raw_med
(|dy| before correction). Pairs with fewer than 20 matches get empty values (no row check possible, e.g. dark
frames). Resumable; runs in N_WORKERS processes.

Usage: python calib_pairs.py [MODEL]       (MODEL defaults to best, the lens assignment chosen per period)
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

N_WORKERS = 6
OUT = os.path.join(C.RES_DIR, "calib")
FIELDS = ["source", "period", "left_time", "left_cam", "n_matches", "a_px", "b_px_per_1000px", "resid_med",
          "resid_p90", "raw_med", "cam0_path", "cam1_path"]
_sift = _bf = None
_cal = {}


def all_pairs():
    """Every pair of the three sessions with both frames intact (all shots), minus the removed frames."""
    removed = {r["path"] for r in csv.DictReader(open(os.path.join(C.RES_DIR, "person_frames.csv"), encoding="utf-8"))}
    out = []
    for name in ("pairs.csv", "autumn_pairs.csv"):
        for r in csv.DictReader(open(os.path.join(C.RES_DIR, name), encoding="utf-8")):
            if r["left_intact"] != "1" or r["right_intact"] != "1":
                continue
            if r["left_path"] in removed or r["right_path"] in removed:
                continue
            out.append((r["source"], r["left_time"], r["left_path"], r["right_path"]))   # cam0, cam1 paths
    return out


def period_of(source, t, periods):
    group = "dec_mar" if source not in ("oct_week", "autumn") else source
    for p in periods:
        if p["source"] == group and p["starts"] <= t <= p["ends"]:
            return p["period"]
    # between two periods (a frame in the gap a move detector leaves): the period that starts last before t
    before = [p for p in periods if p["source"] == group and p["starts"] <= t]
    return before[-1]["period"] if before else None


def calib(period, model):
    key = (period, model)
    if key not in _cal:
        _cal[key] = dict(np.load(os.path.join(OUT, f"{period}_{model}.npz")))
    return _cal[key]


def work(job):
    global _sift, _bf
    if _sift is None:
        _sift, _bf = cv2.SIFT_create(nfeatures=8000), cv2.BFMatcher()
    source, t, p0, p1, period, model = job
    row = dict(source=source, period=period, left_time=t, cam0_path=p0, cam1_path=p1)
    c = calib(period, model)
    L = str(c["left_cam"])
    row["left_cam"] = L
    a = cv2.imread(p0 if L == "cam0" else p1, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(p1 if L == "cam0" else p0, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return row
    ka, da = _sift.detectAndCompute(a, None)
    kb, db = _sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        row["n_matches"] = 0
        return row
    good = [m for m, n in _bf.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        row["n_matches"] = len(good)
        return row
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 2.0, 0.999)
    if mask is None or mask.sum() < 20:
        row["n_matches"] = 0 if mask is None else int(mask.sum())
        return row
    keep = mask.ravel().astype(bool)
    ra = cv2.undistortPoints(pa[keep].reshape(-1, 1, 2).astype(np.float64), c["K1"], c["D1"], R=c["R1"], P=c["P1"])
    rb = cv2.undistortPoints(pb[keep].reshape(-1, 1, 2).astype(np.float64), c["K2"], c["D2"], R=c["R2"], P=c["P2"])
    ra, rb = ra.reshape(-1, 2), rb.reshape(-1, 2)
    dy = rb[:, 1] - ra[:, 1]
    x = (ra[:, 0] - c["P1"][0, 2]) / 1000
    A = np.c_[np.ones(len(x)), x]
    w = np.ones(len(x))
    for _ in range(8):   # iteratively reweighted least squares, L1-like
        coef = np.linalg.lstsq(A * w[:, None], dy * w, rcond=None)[0]
        res = dy - A @ coef
        w = 1 / np.sqrt(np.maximum(np.abs(res), 0.5))
    res = np.abs(dy - A @ coef)
    row.update(n_matches=len(dy), a_px=round(float(coef[0]), 3), b_px_per_1000px=round(float(coef[1]), 3),
               resid_med=round(float(np.median(res)), 3), resid_p90=round(float(np.percentile(res, 90)), 3),
               raw_med=round(float(np.median(np.abs(dy))), 3))
    return row


def main(args):
    model = args[0] if args else "best"
    periods = list(csv.DictReader(open(os.path.join(C.RES_DIR, "camera_periods.csv"), encoding="utf-8")))
    dst = os.path.join(OUT, "pair_rows.csv")
    done = set()
    if os.path.exists(dst):
        done = {r["cam0_path"] for r in csv.DictReader(open(dst, encoding="utf-8"))}
    jobs = []
    for s, t, p0, p1 in all_pairs():
        if p0 in done:
            continue
        per = period_of(s, t, periods)
        if per and os.path.exists(os.path.join(OUT, f"{per}_{model}.npz")):
            jobs.append((s, t, p0, p1, per, model))
    print(f"{len(jobs)} pairs to do ({len(done)} done)", flush=True)
    new = not os.path.exists(dst)
    with open(dst, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(N_WORKERS) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.map(work, jobs, chunksize=4)):
            w.writerow(row)
            if i % 200 == 0:
                fh.flush()
                print(f"{i}/{len(jobs)}", flush=True)
    print("done", dst)


if __name__ == "__main__":
    main(sys.argv[1:])
