#!/usr/bin/env python3
"""Stage A, step 1: collect left/right feature matches per camera period (input to calib_periods.py).

For every camera period in results/camera_periods.csv, up to N_PAIRS daytime pairs spread over the period are taken
(both frames intact; not on the removal list; not washed out). SIFT features are matched between the cam0 and cam1
frame of each pair (ratio test 0.75, then a RANSAC fundamental-matrix check at 2 px, which assumes nothing about the
calibration). Raw pixel coordinates are stored, by physical camera, so any calibration can be tested on them later.

Writes results/calib/matches_<period>.npz with p0 (cam0 points), p1 (cam1 points), pair (index of the pair each
match comes from) and the list of pair times. Resumable: periods already written are skipped.

Usage: python calib_matches.py
"""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

N_PAIRS = 10
OUT = os.path.join(C.RES_DIR, "calib")


def candidate_pairs():
    """All usable pairs of all three sessions, as (source, time, cam0 path, cam1 path)."""
    removed = {r["path"] for r in csv.DictReader(open(os.path.join(C.RES_DIR, "person_frames.csv"), encoding="utf-8"))}
    washed = {r["path"] for r in csv.DictReader(open(os.path.join(C.RES_DIR, "exposure_flags.csv"), encoding="utf-8"))
              if r["washed_out"] == "1"}
    out = []
    for name in ("pairs.csv", "autumn_pairs.csv"):
        for r in csv.DictReader(open(os.path.join(C.RES_DIR, name), encoding="utf-8")):
            if r.get("shot", "1") != "1" or r["left_intact"] != "1" or r["right_intact"] != "1":
                continue
            if r["left_path"] in removed or r["right_path"] in removed or r["left_path"] in washed:
                continue
            # the pair tables put cam0 in the left_* columns for all sessions; keep physical camera names here
            out.append((r["source"], r["left_time"], r["left_path"], r["right_path"]))
    return out


def periods():
    return list(csv.DictReader(open(os.path.join(C.RES_DIR, "camera_periods.csv"), encoding="utf-8")))


def pick(pairs, per):
    autumn_sources = ("oct_week", "autumn")
    same = (lambda s: s not in autumn_sources) if per["source"] == "dec_mar" else (lambda s: s == per["source"])
    inside = [p for p in pairs if per["starts"] <= p[1] <= per["ends"] and same(p[0])]
    day = [p for p in inside if "10:00" <= p[1][11:16] <= "15:30"] or inside
    if len(day) <= N_PAIRS:
        return day
    idx = np.linspace(0, len(day) - 1, N_PAIRS).round().astype(int)
    return [day[i] for i in idx]


def match(path0, path1, sift, bf):
    a = cv2.imread(path0, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return None
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 30:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 2.0, 0.999)
    if mask is None:
        return None
    keep = mask.ravel().astype(bool)
    return pa[keep], pb[keep]


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = candidate_pairs()
    sift, bf = cv2.SIFT_create(nfeatures=8000), cv2.BFMatcher()
    for per in periods():
        dst = os.path.join(OUT, f"matches_{per['period']}.npz")
        if os.path.exists(dst):
            continue
        chosen = pick(pairs, per)
        p0, p1, idx, times = [], [], [], []
        for k, (_, t, a, b) in enumerate(chosen):
            m = match(a, b, sift, bf)
            if m is None:
                continue
            p0.append(m[0]); p1.append(m[1]); idx.append(np.full(len(m[0]), len(times))); times.append(t)
        if not times:
            print(f"{per['period']:14s} no usable matches ({len(chosen)} pairs tried)", flush=True)
            np.savez(dst, p0=np.zeros((0, 2)), p1=np.zeros((0, 2)), pair=np.zeros(0), times=np.array([]))
            continue
        np.savez(dst, p0=np.concatenate(p0), p1=np.concatenate(p1), pair=np.concatenate(idx), times=np.array(times))
        print(f"{per['period']:14s} {len(times)} pairs, {sum(len(x) for x in p0)} matches", flush=True)


if __name__ == "__main__":
    main()
