#!/usr/bin/env python3
"""Stage A, step 2: one stereo calibration per camera period, from feature matches, with a held-out row check.

The lens models (intrinsics and distortion of each physical camera) are kept from existing calibrations; only the
pose of the right camera relative to the left (rotation R, direction of the translation t) is estimated again for
each camera period, because the rig was bumped between periods. Three lens assignments are tried per period:
  v9    : old-rig calibration 01_calibration/params/stereo_params_final_v9.npz (K1 on the left, K2 on the right)
  octA  : 21 Oct 2026 calibration (session_2026-10-21_15-32-16/stereo_calibration.npz): its left unit (K1) on the
          left, as on 21 Oct
  octB  : the same two lens models the other way round (K2 on the left), for when the units were remounted swapped
The two cameras are the same model with a fixed focus, and USB device names (cam0/cam1) are not tied to a unit, so
which unit sits on the left is decided from the data, as is which name is the left image (sign of the disparity).

Per period and lens assignment:
  1. matches from calib_matches.py are split by pair into a fit half (even pairs) and a test half (odd pairs);
  2. the pose comes from the fit half by robust least squares on the Sampson epipolar distance (soft L1, 1 px),
     with one extra pitch angle per pair for the slow tilt, started from the essential matrix (MAGSAC), the
     reference poses and the previous period's pose;
  3. rectification (stereoRectify, alpha 0) with |T| = the reference baseline (scale is set by the board, step 3);
  4. on the test half: |dy| after rectification (raw), and after removing each pair's own median row shift
     ("shifted"), which is what remains once calib_pairs.py corrects every pair (the rig tilts slowly in pitch).
Each fit also starts from the previous period's pose. The assignment with the lowest 90th percentile of the
"shifted" residual (and positive disparity for over 90 % of matches) is kept as results/calib/<period>_best.npz.

Writes results/calib/period_fit.csv and results/calib/<period>_<model>.npz and <period>_best.npz (OpenCV keys
K1 D1 K2 D2 R T R1 R2 P1 P2 Q image_size, plus left_cam, lens_model).

Usage: python calib_periods.py
"""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

CAL = r"E:\Masters AI GTU\Thesis\01_calibration"
V9 = os.path.join(CAL, "params", "stereo_params_final_v9.npz")
OCT = os.path.join(CAL, "scripts", "calibration_images", "session_2026-10-21_15-32-16", "stereo_calibration.npz")
SIZE = (2592, 1944)
# Periods whose own fit fails, and the period whose pose they use instead (per-pair row correction does the rest).
# dec_mar_p2 (29 Dec 2025, 13:04-14:22, 6 pairs): the rig was being adjusted; offsets jump 60-130 px within
# minutes, so no single pose fits. With dec_mar_p1's pose and a per-pair shift the rows agree to 2-4 px.
OVERRIDE = {"dec_mar_p2": "dec_mar_p1"}
OUT = os.path.join(C.RES_DIR, "calib")


def lens_options():
    v, o = np.load(V9), np.load(OCT)
    B = float(np.linalg.norm(o["T"]))
    return {
        "v9": ((v["K1"], v["D1"]), (v["K2"], v["D2"]), float(np.linalg.norm(v["T"]))),
        "octA": ((o["K1"], o["D1"]), (o["K2"], o["D2"]), B),
        "octB": ((o["K2"], o["D2"]), (o["K1"], o["D1"]), B),
    }


def reference_poses():
    out = []
    for f in (V9, OCT):
        z = np.load(f)
        out += [(z["R"], z["T"]), (z["R"].T, -z["R"].T @ z["T"])]
    return out


def rectify(KL, DL, KR, DR, R, T):
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, DL, KR, DR, SIZE, R, T, alpha=0)
    return R1, R2, P1, P2, Q


def row_test(pL, pR, pair, KL, DL, KR, DR, R1, R2, P1, P2):
    a = cv2.undistortPoints(pL.reshape(-1, 1, 2).astype(np.float64), KL, DL, R=R1, P=P1).reshape(-1, 2)
    b = cv2.undistortPoints(pR.reshape(-1, 1, 2).astype(np.float64), KR, DR, R=R2, P=P2).reshape(-1, 2)
    dy = b[:, 1] - a[:, 1]
    shifted = np.concatenate([np.abs(dy[pair == k] - np.median(dy[pair == k])) for k in np.unique(pair)])
    return dict(n=len(dy), raw_med=float(np.median(np.abs(dy))), shifted_med=float(np.median(shifted)),
                shifted_p90=float(np.percentile(shifted, 90)), pos=float(np.mean(a[:, 0] - b[:, 0] > 0)))


def pose_E(R, a, b):
    t = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return tx @ R


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def sampson_px(params, nL, nR, f, pair, npair):
    """Sampson epipolar distance in pixels. params: rotation vector (3), t as two angles (2), then one pitch angle per
    pair: the right camera's slow tilt about its x axis, which moves its image up or down (the drift seen in the
    data). The period pose is R; pair k uses rot_x(theta_k) @ R."""
    R = cv2.Rodrigues(params[:3])[0]
    out = np.empty(len(nL))
    x1 = np.c_[nL, np.ones(len(nL))]
    x2 = np.c_[nR, np.ones(len(nR))]
    for k in range(npair):
        s = pair == k
        E = pose_E(rot_x(params[5 + k]) @ R, params[3], params[4])
        Ex1, Etx2 = x1[s] @ E.T, x2[s] @ E
        num = np.sum(x2[s] * Ex1, axis=1)
        den = np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2) + 1e-12
        out[s] = f * num / den
    return out


def to_params(R, t):
    t = t.ravel() / np.linalg.norm(t)
    return np.r_[cv2.Rodrigues(R)[0].ravel(), np.arctan2(t[1], t[0]), np.arcsin(np.clip(t[2], -1, 1))]


def from_params(p):
    a, b = p[3], p[4]
    return cv2.Rodrigues(p[:3])[0], np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])


def fit_pose(pL, pR, KL, DL, KR, DR, inits, pair):
    """Robust least squares on the Sampson distance (soft L1, 1 px) with one pitch angle per pair, from several
    starting poses: the essential matrix (MAGSAC) and the reference / previous poses. The pitch angles are then
    centred (their median goes into R), so R is the period's typical pose. The start with the lowest median residual
    wins."""
    from scipy.optimize import least_squares
    nL = cv2.undistortPoints(pL.reshape(-1, 1, 2).astype(np.float64), KL, DL).reshape(-1, 2)
    nR = cv2.undistortPoints(pR.reshape(-1, 1, 2).astype(np.float64), KR, DR).reshape(-1, 2)
    f = KL[0, 0]
    _, pair = np.unique(pair, return_inverse=True)
    npair = pair.max() + 1
    starts = list(inits)
    E, mask = cv2.findEssentialMat(nL, nR, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.9999, threshold=1.0 / f)
    if E is not None and E.shape == (3, 3):
        _, R, t, _ = cv2.recoverPose(E, nL, nR, np.eye(3), mask=mask)
        starts.append((R, t))
    best = None
    for R0, t0 in starts:
        x0 = np.r_[to_params(R0, t0), np.zeros(npair)]
        r = least_squares(sampson_px, x0, args=(nL, nR, f, pair, npair), loss="soft_l1", f_scale=1.0)
        med = float(np.median(np.abs(r.fun)))
        if best is None or med < best[0]:
            best = (med, r.x)
    x = best[1]
    R, t = from_params(x)
    R = rot_x(float(np.median(x[5:]))) @ R
    if t[0] > 0:          # the right camera sits at -x in the left camera's frame (T_x < 0 in OpenCV)
        t = -t
    return R, t, best[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    periods = list(csv.DictReader(open(os.path.join(C.RES_DIR, "camera_periods.csv"), encoding="utf-8")))
    lenses, inits = lens_options(), reference_poses()
    prev = {}          # (session group, lens assignment) -> pose chosen in the previous period, used as a start
    rows = []
    for per in periods:
        f = os.path.join(OUT, f"matches_{per['period']}.npz")
        if not os.path.exists(f) or per["period"] in OVERRIDE:
            continue
        m = np.load(f)
        if len(m["p0"]) == 0:
            rows.append(dict(period=per["period"], note="no matches"))
            continue
        # left image: the one that sees each point further right (positive disparity x_left - x_right)
        L = "cam0" if np.median(m["p0"][:, 0] - m["p1"][:, 0]) > 0 else "cam1"
        pL, pR = (m["p0"], m["p1"]) if L == "cam0" else (m["p1"], m["p0"])
        fit, test = m["pair"] % 2 == 0, m["pair"] % 2 == 1
        note = ""
        if test.sum() < 50:            # one pair only: test on the fit half, and say so
            test, note = fit, "tested on the fitted pair (single pair)"
        best = None
        for name, ((KL, DL), (KR, DR), B) in lenses.items():
            group = (per["source"], name)
            R, t, fit_med = fit_pose(pL[fit], pR[fit], KL, DL, KR, DR, inits + ([prev[group]] if group in prev else []),
                                     m["pair"][fit])
            T = (t * B).reshape(3, 1)
            R1, R2, P1, P2, Q = rectify(KL, DL, KR, DR, R, T)
            r = row_test(pL[test], pR[test], m["pair"][test], KL, DL, KR, DR, R1, R2, P1, P2)
            rows.append(dict(period=per["period"], source=per["source"], starts=per["starts"], ends=per["ends"],
                             model=name, left=L, pairs=len(m["times"]), matches=len(pL), fit_med=fit_med, note=note,
                             **r))
            cal = dict(K1=KL, D1=DL, K2=KR, D2=DR, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                       image_size=np.array(SIZE), left_cam=np.array(L), lens_model=np.array(name),
                       scale=np.array("reference baseline; set by the wall board in calib_board.py"))
            np.savez(os.path.join(OUT, f"{per['period']}_{name}.npz"), **cal)
            if r["pos"] > 0.9:
                prev[group] = (R, T)
            # choose on the 90th percentile: a fit stuck in a wrong pose shows there first
            score = r["shifted_p90"] if r["pos"] > 0.9 else np.inf
            if best is None or score < best[0]:
                best = (score, name, cal)
        np.savez(os.path.join(OUT, f"{per['period']}_best.npz"), **best[2])
        rows[-1 - (len(lenses) - 1) + list(lenses).index(best[1])]["chosen"] = 1
    for per, use in OVERRIDE.items():
        src = os.path.join(OUT, f"{use}_best.npz")
        if os.path.exists(src):
            z = dict(np.load(src))
            z["note"] = np.array(f"pose of {use}; own fit failed (rig being adjusted)")
            np.savez(os.path.join(OUT, f"{per}_best.npz"), **z)
            rows.append(dict(period=per, model=str(z["lens_model"]), chosen=1, note=f"uses the pose of {use}"))
    keys = ["period", "source", "starts", "ends", "model", "chosen", "left", "pairs", "matches", "fit_med", "n",
            "raw_med", "shifted_med", "shifted_p90", "pos", "note"]
    with open(os.path.join(OUT, "period_fit.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        if "shifted_med" in r:
            print(f"{r['period']:13s} {r['model']:5s}{'*' if r.get('chosen') else ' '} left {r['left']} n={r['n']:5d}"
                  f"  raw {r['raw_med']:7.2f}  after shift {r['shifted_med']:5.2f} (p90 {r['shifted_p90']:5.2f})"
                  f"  pos {r['pos']:.2f} {r['note']}")
        else:
            print(r["period"], r.get("model", ""), r.get("note", ""))


if __name__ == "__main__":
    main()
