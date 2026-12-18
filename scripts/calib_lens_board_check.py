#!/usr/bin/env python3
"""Reprojection error of the 21 Oct 2026 lens models on the wall-board corners of the nine Dec-Mar board periods.

For each daytime board pair and camera: the raw corners (results/calib/board_corners_<period>.npz) and the board's known
28 mm grid give the board pose (cv2.solvePnP with the period file's K and D, then refined), and the corners are
projected back. A lens model that fits the camera badly leaves a large error. The board fills only a small part of the
left image edge, so this tests the model there and not over the whole image.
Writes results/calib/lens_board_check.csv and prints a summary.
"""
import csv, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.normpath(os.path.join(HERE, "..", "results", "calib"))
NCOL = 5                                           # inner corners per row of the 6 x 9 board
rows = []
for p in [f"dec_mar_p{i}" for i in (8, 10, 11, 12, 13, 14, 15, 16, 17)]:
    z = np.load(os.path.join(CAL, f"board_corners_{p}.npz"))
    c = np.load(os.path.join(CAL, "final", f"{p}.npz"))
    for k in range(len(z["times"])):
        m = z["pair"] == k
        ids = z["ids"][m]
        if len(ids) < 8 or len(set(ids // NCOL)) < 2 or len(set(ids % NCOL)) < 2:
            continue
        obj = np.stack([(ids % NCOL) * 28.0, (ids // NCOL) * 28.0, np.zeros(len(ids))], 1).astype(np.float64)
        for cam, K, D, pts in (("left", c["K1"], c["D1"], z["c0"][m]), ("right", c["K2"], c["D2"], z["c1"][m])):
            pts = pts.astype(np.float64).reshape(-1, 1, 2)
            ok, r, t = cv2.solvePnP(obj, pts, K, D, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            r, t = cv2.solvePnPRefineLM(obj, pts, K, D, r, t)
            q, _ = cv2.projectPoints(obj, r, t, K, D)
            e = np.linalg.norm(q.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
            rows.append(dict(period=p, time=z["times"][k], camera=cam, corners=len(ids), rms_px=float(np.sqrt(np.mean(e ** 2))),
                             max_px=float(e.max()), x_min=float(pts[:, 0, 0].min()), x_max=float(pts[:, 0, 0].max()),
                             distance_m=float(np.linalg.norm(t) / 1000)))
with open(os.path.join(CAL, "lens_board_check.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for cam in ("left", "right"):
    v = [r for r in rows if r["camera"] == cam]
    e = np.array([r["rms_px"] for r in v])
    per = {}
    for r in v:
        per.setdefault(r["period"], []).append(r["rms_px"])
    print(cam, len(v), "images, median RMS %.2f px, 90%% %.2f, max %.2f" % (np.median(e), np.percentile(e, 90), e.max()),
          "period medians", {k: round(float(np.median(x)), 2) for k, x in per.items()},
          "x %.0f-%.0f" % (min(r["x_min"] for r in v), max(r["x_max"] for r in v)))
