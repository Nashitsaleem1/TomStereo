#!/usr/bin/env python3
"""Stage A, step 5: final calibration per camera period and per-pair row correction (the files for the release).

Scale (metric size of the translation T) per period:
  board     : Dec-Mar periods with the wall board in view (16 Jan to 26 Mar): set by its 28 mm squares
              (calib_board.py; results/calib/board_check.csv). The wall board is the 28 mm / 19.6 mm board (confirmed 8 Dec).
  neighbour : dec_mar_p9 (30 min between two board periods): the mean factor of the periods before and after.
  board median : Dec-Mar periods before the board was put up (26 Dec to 16 Jan): the median factor of the board
              periods; uncertainty = half the range of the board periods' baselines.
  oct21     : October week and autumn: the 156.5 mm baseline of the 21 Oct 2026 calibration (its board check was
              +1.79 % at 0.8 m). Checked only for 26 Oct to 9 Nov (same lens sides as on 21 Oct). Assumed for the
              October week (the rig moved between the October sessions) and from 9 Nov (the cameras were
              remounted; the lens units swap sides, see calib_periods.py).

Disparity offset (Dec-Mar, added 14 Dec 2026). The pose fit (calib_periods.py) leaves a small yaw error that acts as
a constant disparity offset delta (true disparity = rectified x_left - x_right + delta). The wall board at about 2 m
alone cannot see it: the board scale then absorbs it into a too-short baseline, which is right at 2 m and wrong
nearer. calib_scale_check.py measured it on the old rig's own hand-held board images (19 Jan 2026, 0.27-0.85 m):
true baseline 188.8 +/- 2.8 mm (hand measurement ~190 mm), delta ~50 px in dec_mar_p8. So for Dec-Mar:
  board+baseline : board periods: |T| = the true baseline (scale_check_fit.json), and delta chosen so that the wall
                   board's squares measure 28.0 mm in the board plane with that baseline;
  median offset  : periods without the board: the same baseline and the median of delta/f over the board periods,
                   times the period's own rectified focal length f = P1[0,0] (dec_mar_p9: mean delta/f of its two
                   neighbours, times f); uncertainty = the spread of the board periods' delta/f. The offset comes from
                   an angular or principal-point error, so in pixels it scales with f (2,629 to 3,017 px in p1-p7
                   against 2,506 to 2,554 px in the board periods). Until 15 Dec 2026 the pixel value was copied
                   unscaled.
delta is stored as a disparity offset (the "doffs" of the Middlebury 2014 files), not built into the images: P2 keeps
P2[0,2] = P1[0,2], so the rectified images are unchanged and lose no columns of the stereo overlap. On a rectified
pair, d = x_left - x_right and Z = f B / (d + delta). Q is built for that (Q[3,3] = delta / B), so
cv2.reprojectImageTo3D(disparity, Q) is metric. For cv2.triangulatePoints use P2_tri (P2 with
P2_tri[0,2] = P1[0,2] + delta) on points mapped with P2. Key disparity_offset_px records delta; every file has P2_tri
(equal to P2 where delta = 0). (A first version of 14 Dec shifted P2[0,2] by -delta instead, which cut delta columns
off the left of the rectified right image; replaced the same day.)
The October week and autumn keep the 21 Oct baseline with delta = 0: no board or hand-held check exists there.

Row correction per pair (calib_pairs.py measures a shift a and roll b from the pair's own feature matches):
  measured     : at least 50 matches and median residual <= 2 px;
  interpolated : otherwise (mostly dark frames), linear in time between the nearest measured pairs of the period;
  none         : no measured pair in the period.

Writes:
  results/calib/final/<period>.npz      OpenCV keys (K1 D1 K2 D2 R T R1 R2 P1 P2 Q image_size) for the LEFT camera
                                        as K1, plus left_cam, lens_model, scale_source, scale_factor, baseline_mm
  results/calib/pair_calibration.csv    one row per pair: which file, which camera is left, row shift and roll,
                                        how they were obtained, and the residual
  results/calib/table3_calibration.csv  one row per period (Table 3 of the paper)

Usage: python calib_finalize.py
"""
import csv
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402
from calib_board import rescale  # noqa: E402

OUT = os.path.join(C.RES_DIR, "calib")
FINAL = os.path.join(OUT, "final")
MIN_MATCHES, MAX_RESID = 50, 2.0


def ts(t):
    return datetime.strptime(t, "%Y-%m-%d %H:%M:%S").timestamp()


def set_offset(cal, base_m, delta):
    """Return cal with |T| = base_m and the disparity offset delta written into Q and P2_tri (images unchanged)."""
    out = rescale(cal, base_m / float(np.linalg.norm(cal["T"])))
    P1, P2 = out["P1"].copy(), out["P2"].copy()
    P2[0, 2] = P1[0, 2]
    f, tx = P1[0, 0], P2[0, 3] / P2[0, 0]
    Q = np.zeros((4, 4))
    Q[0, 0] = Q[1, 1] = 1
    Q[0, 3], Q[1, 3], Q[2, 3] = -P1[0, 2], -P1[1, 2], f
    Q[3, 2] = -1.0 / tx
    Q[3, 3] = -float(delta) / tx        # W = (d + delta) / B
    P2t = P2.copy()
    P2t[0, 2] = P1[0, 2] + delta        # predicts x_right = x_left - (f B / Z - delta)
    out.update(P2=P2, P2_tri=P2t, Q=Q, disparity_offset_px=np.array(float(delta)))
    return out


def board_delta(p, cal, base_m):
    """delta for which the wall-board squares (in-plane, as calib_board.measure) have median 28.0 mm at |T| = base_m."""
    import cv2
    from calib_board import row_corrections, SQUARES, SQUARE_MM
    z = np.load(os.path.join(OUT, f"board_corners_{p}.npz"))
    rc = row_corrections()
    times = list(z["times"])
    ab = np.array([rc.get((p, times[i]), (np.nan, np.nan)) for i in z["pair"]], float)
    u0 = cv2.undistortPoints(z["c0"].reshape(-1, 1, 2).astype(np.float64), cal["K1"], cal["D1"], R=cal["R1"],
                             P=cal["P1"]).reshape(-1, 2)
    u1 = cv2.undistortPoints(z["c1"].reshape(-1, 1, 2).astype(np.float64), cal["K2"], cal["D2"], R=cal["R2"],
                             P=cal["P2"]).reshape(-1, 2)
    f, cx, cy = cal["P1"][0, 0], cal["P1"][0, 2], cal["P1"][1, 2]
    ok = np.isfinite(ab[:, 0])
    d = (u0[:, 0] - u1[:, 0])[ok]
    x, y, ids, pair = u0[ok, 0], u0[ok, 1], z["ids"][ok], z["pair"][ok]
    ncol = SQUARES[0] - 1

    def square(delta):
        Z = f * base_m / (d + delta)
        X = np.c_[(x - cx) * Z / f, (y - cy) * Z / f, Z]
        sq = []
        for q in np.unique(pair):
            s_ = pair == q
            Xs = X[s_]
            if len(Xs) < 4:
                continue
            c = Xs - Xs.mean(0)
            n = np.linalg.svd(c, full_matrices=False)[2][2]
            pts = dict(zip(ids[s_], Xs - np.outer(c @ n, n)))
            sq += [np.linalg.norm(pts[j] - pts[i]) * 1000 for i in pts for j in (i + 1, i + ncol)
                   if j in pts and (j != i + 1 or (i + 1) % ncol != 0)]
        return float(np.median(sq))
    lo, hi = -100.0, 300.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if square(mid) > SQUARE_MM else (lo, mid)
    return (lo + hi) / 2, float(np.median(d))


def main():
    os.makedirs(FINAL, exist_ok=True)
    periods = list(csv.DictReader(open(os.path.join(C.RES_DIR, "camera_periods.csv"), encoding="utf-8")))
    board = {r["period"]: r for r in csv.DictReader(open(os.path.join(OUT, "board_check.csv"), encoding="utf-8"))
             if r.get("square_mm")}
    fitrows = list(csv.DictReader(open(os.path.join(OUT, "period_fit.csv"), encoding="utf-8")))
    chosen = {r["period"]: r for r in fitrows if r.get("chosen") == "1"}
    ks = {p: float(r["scale_k"]) for p, r in board.items()}
    k_med = float(np.median(list(ks.values())))
    bases = [float(r["baseline_mm"]) for r in board.values()]

    names = [p["period"] for p in periods]
    table = []
    dec = []
    import json
    fitj = json.load(open(os.path.join(OUT, "scale_check_fit.json")))
    B_TRUE = fitj["true_baseline_mm"] / 1000
    for per in periods:
        p = per["period"]
        cal = dict(np.load(os.path.join(OUT, f"{p}_best.npz")))
        if p in ks:
            k, src, unc = ks[p], "board", f"board squares IQR {float(board[p]['square_iqr']):.1f} mm"
        elif per["source"] == "dec_mar":
            i = names.index(p)
            nb = [ks[n] for n in (names[i - 1], names[i + 1] if i + 1 < len(names) else None) if n in ks]
            if len(nb) == 2:
                k, src, unc = float(np.mean(nb)), "neighbour", "between two board periods"
            else:
                k, src = k_med, "board median"
                unc = f"baseline {min(bases):.0f} to {max(bases):.0f} mm in board periods (+/-{(max(bases) - min(bases)) / 2 / np.median(bases) * 100:.0f} %)"
        else:
            k, src = 1.0, "oct21"
            if per["starts"] < "2026-10-21":
                unc = "assumed: 21 Oct baseline, but the rig moved between the October sessions; not checked"
            elif per["starts"] < "2026-11-09 15:00":
                unc = ("assumed: 21 Oct baseline; same lens sides as the 21 Oct check (+1.79 % at 0.8 m), "
                       "but not checked within the period")
            else:
                unc = "assumed: cameras remounted 9 Nov, not checked"
        fin = rescale(cal, k)
        if per["source"] == "dec_mar":
            fin = dict(fin, _k=k, _src=src)
            dec.append((p, fin))
            continue
        fin["disparity_offset_px"] = np.array(0.0)
        fin["P2_tri"] = fin["P2"].copy()
        base_mm = float(np.linalg.norm(fin["T"]) * 1000)
        fin.update(scale_source=np.array(src), scale_factor=np.array(k), baseline_mm=np.array(base_mm),
                   scale_note=np.array(unc), period=np.array(p), starts=np.array(per["starts"]),
                   ends=np.array(per["ends"]))
        np.savez(os.path.join(FINAL, f"{p}.npz"), **fin)
        fr = chosen.get(p, {})
        b = board.get(p, {})
        table.append(dict(period=p, starts=per["starts"], ends=per["ends"], left_cam=str(cal["left_cam"]),
                          lens=str(cal["lens_model"]), held_out_row_px=fr.get("shifted_med", ""),
                          held_out_row_p90=fr.get("shifted_p90", ""), board_pairs=b.get("board_pairs", 0),
                          board_row_px=b.get("dy_med", ""), board_square_before_scale_mm=b.get("square_mm", ""),
                          scale_source=src, baseline_mm=round(base_mm, 1), disparity_offset_px=0.0, scale_note=unc,
                          note=fr.get("note", "") or str(cal.get("note", ""))))

    # Dec-Mar: true baseline + disparity offset (see module docstring)
    deltas = {}
    for p, fin in dec:
        if fin["_src"] == "board":
            deltas[p], _ = board_delta(p, fin, B_TRUE)
    focal = {p: float(np.load(os.path.join(OUT, f"{p}_best.npz"))["P1"][0, 0]) for p, _ in dec}
    ratio = {p: deltas[p] / focal[p] for p in deltas}          # delta / f of the board periods
    r_med, r_lo, r_hi = float(np.median(list(ratio.values()))), min(ratio.values()), max(ratio.values())
    for p, fin in dec:
        i = names.index(p)
        src0 = fin.pop("_src"); k = fin.pop("_k")
        if p in deltas:
            delta, src = deltas[p], "board+baseline"
            unc = f"baseline {B_TRUE * 1000:.1f} mm (19 Jan hand-held board, +/-{fitj['true_baseline_se_mm']} mm); offset from the wall board"
        elif src0 == "neighbour":
            nb = [ratio[n] for n in (names[i - 1], names[i + 1]) if n in ratio]
            delta, src = float(np.mean(nb)) * focal[p], "neighbour"
            unc = "offset: mean offset/f of the two neighbouring board periods, times f"
        else:
            delta, src = r_med * focal[p], "median offset"
            unc = (f"offset: median offset/f of the board periods, times f "
                   f"({r_lo * focal[p]:.0f} to {r_hi * focal[p]:.0f} px); no board in view")
        per = next(q for q in periods if q["period"] == p)
        cal = dict(np.load(os.path.join(OUT, f"{p}_best.npz")))
        out = set_offset(cal, B_TRUE, delta)
        out.update(scale_source=np.array(src), scale_factor=np.array(B_TRUE / float(np.linalg.norm(cal["T"]))),
                   baseline_mm=np.array(B_TRUE * 1000), scale_note=np.array(unc), period=np.array(p),
                   starts=np.array(per["starts"]), ends=np.array(per["ends"]))
        np.savez(os.path.join(FINAL, f"{p}.npz"), **out)
        fr = chosen.get(p, {})
        b = board.get(p, {})
        table.append(dict(period=p, starts=per["starts"], ends=per["ends"], left_cam=str(cal["left_cam"]),
                          lens=str(cal["lens_model"]), held_out_row_px=fr.get("shifted_med", ""),
                          held_out_row_p90=fr.get("shifted_p90", ""), board_pairs=b.get("board_pairs", 0),
                          board_row_px=b.get("dy_med", ""), board_square_before_scale_mm=b.get("square_mm", ""),
                          scale_source=src, baseline_mm=round(B_TRUE * 1000, 1),
                          disparity_offset_px=round(delta, 1), scale_note=unc,
                          note=fr.get("note", "") or str(cal.get("note", ""))))
    table.sort(key=lambda t: names.index(t["period"]))

    # per-pair rows
    rows = list(csv.DictReader(open(os.path.join(OUT, "pair_rows.csv"), encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["period"], []).append(r)
    out = []
    for p, rs in by.items():
        rs.sort(key=lambda r: r["left_time"])
        good = [r for r in rs if r["a_px"] and int(r["n_matches"] or 0) >= MIN_MATCHES and float(r["resid_med"]) <= MAX_RESID]
        gt = np.array([ts(r["left_time"]) for r in good])
        ga = np.array([float(r["a_px"]) for r in good])
        gb = np.array([float(r["b_px_per_1000px"]) for r in good])
        for r in rs:
            o = dict(period=p, left_time=r["left_time"], source=r["source"], left_cam=r["left_cam"],
                     calib_file=f"calibration/{p}.npz", cam0_path=r["cam0_path"], cam1_path=r["cam1_path"],
                     n_matches=r["n_matches"] or 0)
            if r in good:
                o.update(row_shift_px=r["a_px"], row_roll_px_per_1000px=r["b_px_per_1000px"], row_source="measured",
                         row_resid_med=r["resid_med"], row_resid_p90=r["resid_p90"])
            elif len(good):
                t = ts(r["left_time"])
                o.update(row_shift_px=round(float(np.interp(t, gt, ga)), 3),
                         row_roll_px_per_1000px=round(float(np.interp(t, gt, gb)), 3), row_source="interpolated",
                         row_resid_med="", row_resid_p90="")
            else:
                o.update(row_shift_px="", row_roll_px_per_1000px="", row_source="none", row_resid_med="",
                         row_resid_p90="")
            out.append(o)
    out.sort(key=lambda o: (o["source"] in ("oct_week", "autumn"), o["left_time"]))
    keys = ["source", "period", "left_time", "left_cam", "calib_file", "row_shift_px", "row_roll_px_per_1000px",
            "row_source", "n_matches", "row_resid_med", "row_resid_p90", "cam0_path", "cam1_path"]
    with open(os.path.join(OUT, "pair_calibration.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(OUT, "table3_calibration.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    from collections import Counter
    print(Counter(o["row_source"] for o in out), len(out), "pairs")
    for t in table:
        print(f"{t['period']:13s} {t['left_cam']} {t['lens']:4s} row {t['held_out_row_px']:>5s} board-row "
              f"{t['board_row_px'] or '-':>6s}  {t['scale_source']:14s} baseline {t['baseline_mm']:6.1f} mm  "
              f"offset {t['disparity_offset_px']:6.1f} px  {t['scale_note']}")


if __name__ == "__main__":
    main()
