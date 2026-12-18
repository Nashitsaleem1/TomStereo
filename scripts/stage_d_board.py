#!/usr/bin/env python3
"""Stage D: stereo matchers scored on the ChArUco board on the wall (known geometry, never used to fit them).

Reference: the board corners found independently in both raw images (corner ids give the correspondence), mapped
through the period calibration and the pair's row correction. Their disparity d_ref = u_left - u_right is the
reference; the corners' known spacing (28 mm) checks the metric scale.

Pairs: the daytime board pairs of stage A (results/calib/board_corners_<period>.npz) plus up to N_NIGHT pairs per
period taken after dark (19:00-05:00, lamps on until midnight) in which the board is found.

Per method and pair:
  - end-point error at the corners |d - d_ref| (full-resolution px), and the share above 1 and 3 px;
  - square size from the method's depth at the corners (median of neighbouring-corner distances, target 28 mm);
  - flatness: RMS distance (mm) of the method's 3-D points inside the board to their best-fit plane;
  - valid share inside the board (SGBM leaves holes; the learned models fill every pixel).

Writes results/baselines/board_stereo.csv (per method and pair) and board_stereo_summary.csv.
"""
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402
import bl_models as BM  # noqa: E402
import calib_board as CB  # noqa: E402

N_NIGHT = 6
SQ = 28.0
NCOL = CB.SQUARES[0] - 1


def ref_points(c, r, cL, cR):
    """Raw corner pixels -> rectified, row-corrected left/right points (full resolution)."""
    u0 = cv2.undistortPoints(cL.reshape(-1, 1, 2).astype(np.float64), c["K1"], c["D1"], R=c["R1"], P=c["P1"])
    u1 = cv2.undistortPoints(cR.reshape(-1, 1, 2).astype(np.float64), c["K2"], c["D2"], R=c["R2"], P=c["P2"])
    u0, u1 = u0.reshape(-1, 2), u1.reshape(-1, 2)
    a, b = float(r["row_shift_px"] or 0), float(r["row_roll_px_per_1000px"] or 0)
    u1[:, 1] -= a + b * (u0[:, 0] - c["P1"][0, 2]) / 1000
    return u0, u1


def board_pairs(pairs):
    """[(pair row, ids, cL, cR, 'day'|'night')] for every board period."""
    by_key = {f"{r['period']}|{r['left_time']}": r for r in pairs if r["shot"] == "1"}   # board pairs: no repeat shots
    det = CB.detector()
    out = []
    for f in sorted(os.listdir(B.CAL)):
        if not (f.startswith("board_corners_") and f.endswith(".npz")):
            continue
        per = f[len("board_corners_"):-4]
        z = np.load(os.path.join(B.CAL, f))
        if len(z["ids"]) == 0:
            continue
        for i, t in enumerate(z["times"]):
            r = by_key.get(f"{per}|{t}")
            sel = z["pair"] == i
            if r is not None and sel.sum() >= CB.MIN_CORNERS:
                out.append((r, z["ids"][sel], z["c0"][sel], z["c1"][sel], "day"))
        # night: evenly spaced dark pairs of this period, keep those where the board is found
        night = [r for r in pairs if r["period"] == per and (r["hour"] >= 19 or r["hour"] < 5)]
        found = 0
        for j in np.linspace(0, len(night) - 1, min(len(night), 30)).round().astype(int) if night else []:
            r = night[j]
            d0, d1 = CB.detect(det, r["left_path"]), CB.detect(det, r["right_path"])
            common = sorted(set(d0) & set(d1))
            if len(common) >= 12:
                out.append((r, np.array(common), np.array([d0[k] for k in common]),
                            np.array([d1[k] for k in common]), "night"))
                found += 1
                if found >= N_NIGHT:
                    break
        print(per, "night board pairs:", found, flush=True)
    return out


class Reference:
    """The corner disparities themselves: what the reference gives for square size (no dense map)."""
    name = "Reference (board corners)"

    def disparity(self, L, R):
        return None, 1.0


def score(disp, s, c, u0, d_ref, ids, Lshape):
    f, Bm, cx, cy = c["P1"][0, 0], np.linalg.norm(c["T"]), c["P1"][0, 2], c["P1"][1, 2]
    doffs = float(c.get("disparity_offset_px", 0.0))   # Z = f B / (d + doffs), d measured on the rectified pair
    d = d_ref.copy() if disp is None else BM.sample(disp, s, u0[:, 0], u0[:, 1])
    ok = np.isfinite(d) & (d > 0)
    err = np.abs(d - d_ref)
    res = dict(n_corners=len(d), corner_valid=float(ok.mean()),
               epe_px=float(np.nanmedian(err[ok])) if ok.any() else np.nan,
               epe_mean_px=float(np.nanmean(err[ok])) if ok.any() else np.nan,
               bad1=float((err[ok] > 1).mean()) if ok.any() else np.nan,
               bad3=float((err[ok] > 3).mean()) if ok.any() else np.nan)
    # square size at the corners
    Z = f * Bm / np.where(ok, d + doffs, np.nan)
    P = np.stack([(u0[:, 0] - cx) * Z / f, (u0[:, 1] - cy) * Z / f, Z], 1)
    # square size in the board's fitted plane (as stage A sets the scale) and as plain 3-D distance
    fin = np.all(np.isfinite(P), 1)
    Pp = P.copy()
    if fin.sum() >= 4:
        q = P[fin] - P[fin].mean(0)
        nrm = np.linalg.svd(q, full_matrices=False)[2][2]
        Pp[fin] = P[fin] - np.outer(q @ nrm, nrm)
    pts, ptp = dict(zip(ids.tolist(), P)), dict(zip(ids.tolist(), Pp))
    sq, sq3 = [], []
    for i, x in pts.items():
        for j in (i + 1, i + NCOL):
            if j in pts and (j != i + 1 or (i + 1) % NCOL != 0):
                v3, vp = np.linalg.norm(pts[j] - x) * 1000, np.linalg.norm(ptp[j] - ptp[i]) * 1000
                if np.isfinite(v3):
                    sq3.append(v3); sq.append(vp)
    res["square_mm"] = float(np.median(sq)) if sq else np.nan
    res["square_3d_mm"] = float(np.median(sq3)) if sq3 else np.nan
    res["depth_m"] = float(np.nanmedian(Z))
    if disp is None:
        return res
    # flatness inside the corners' hull (shrunk 10 % towards its centre)
    hull = cv2.convexHull(u0.astype(np.float32)).reshape(-1, 2)
    hull = (hull - hull.mean(0)) * 0.9 + hull.mean(0)
    gh, gw = disp.shape
    mask = np.zeros((gh, gw), np.uint8)
    cv2.fillPoly(mask, [np.round(hull * s).astype(np.int32)], 1)
    vv, uu = np.nonzero(mask)
    dd = disp[vv, uu]
    good = np.isfinite(dd) & (dd > 0)
    res["board_valid"] = float(good.mean()) if len(dd) else np.nan
    if good.sum() > 50:
        u, v, dd = uu[good] / s, vv[good] / s, dd[good]
        Zp = f * Bm / (dd + doffs)
        Q = np.stack([(u - cx) * Zp / f, (v - cy) * Zp / f, Zp], 1)
        q0 = Q - np.median(Q, 0)
        _, _, vt = np.linalg.svd(q0[np.random.default_rng(0).choice(len(q0), min(len(q0), 20000), False)],
                                 full_matrices=False)
        dist = np.abs(q0 @ vt[2]) * 1000
        res["flat_rms_mm"] = float(np.sqrt(np.mean(np.minimum(dist, 100) ** 2)))
        res["flat_med_mm"] = float(np.median(dist))
        res["flat_out10"] = float((dist > 10).mean())
    return res


def main():
    pairs = B.release_pairs()
    cache = os.path.join(B.OUT, "board_pairs.json")
    if os.path.exists(cache):
        by_key = {B.key(r): r for r in pairs}
        bp = [(by_key[e["key"]], np.array(e["ids"]), np.array(e["cL"]), np.array(e["cR"]), e["when"])
              for e in json.load(open(cache, encoding="utf-8"))]
    else:
        bp = board_pairs(pairs)
        json.dump([dict(key=B.key(r), ids=i.tolist(), cL=np.asarray(a).tolist(), cR=np.asarray(b).tolist(), when=w)
                   for r, i, a, b, w in bp], open(cache, "w", encoding="utf-8"))
    print(len(bp), "board pairs", flush=True)
    rect = B.Rectifier()
    loaded = []
    for r, ids, cL, cR, when in bp:
        c = rect.calib(r["period"])
        u0, u1 = ref_points(c, r, cL, cR)
        L, R = rect.rectify(r)
        if L is None:
            continue
        enc = [cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 98])[1] for x in (L, R)]   # RAM is short
        loaded.append((r, ids, u0, u0[:, 0] - u1[:, 0], np.abs(u0[:, 1] - u1[:, 1]), when, *enc))
    methods = [Reference, lambda: BM.SGBM(1.0), lambda: BM.SGBM(0.5), lambda: BM.SGBM(0.25),
               lambda: BM.RAFT(0.5), lambda: BM.RAFT(0.25),
               lambda: BM.FoundationStereo(0.25, "11-33-40"), lambda: BM.FoundationStereo(0.25, "23-51-11")]
    part = os.path.join(B.OUT, "board_stereo_partial.csv")
    rows = list(csv.DictReader(open(part, encoding="utf-8"))) if os.path.exists(part) else []
    for r_ in rows:
        for k_, v_ in r_.items():
            try:
                r_[k_] = float(v_) if k_ not in ("method", "period", "left_time", "when") and v_ != "" else v_
            except ValueError:
                pass
    have = {r_["method"] for r_ in rows}
    for mk in methods:
        m = mk()
        if m.name in have:
            del m
            continue
        t0 = time.time()
        for r, ids, u0, d_ref, dy, when, eL, eR in loaded:
            L, R = cv2.imdecode(eL, cv2.IMREAD_COLOR), cv2.imdecode(eR, cv2.IMREAD_COLOR)
            disp, s = m.disparity(L, R)
            c = rect.calib(r["period"])
            res = score(disp, s, c, u0, d_ref, ids, L.shape)
            rows.append(dict(method=m.name, period=r["period"], left_time=r["left_time"], when=when,
                             ref_dy_med_px=round(float(np.median(dy)), 3), **{k: (round(v, 4) if isinstance(v, float)
                                                                               else v) for k, v in res.items()}))
        print(m.name, f"{(time.time()-t0)/len(loaded):.2f} s/pair", flush=True)
        B.write_csv("board_stereo_partial.csv", rows)
        del m
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    B.write_csv("board_stereo.csv", rows)
    summ = []
    names = list(dict.fromkeys(r["method"] for r in rows))
    for nm in names:
        for when in ("day", "night", "all"):
            sel = [r for r in rows if r["method"] == nm and (when == "all" or r["when"] == when)]
            if not sel:
                continue
            g = lambda k: np.array([r[k] for r in sel if r.get(k) is not None], float)
            summ.append(dict(method=nm, when=when, pairs=len(sel), epe_px=round(np.nanmedian(g("epe_px")), 3),
                             bad1_pct=round(100 * np.nanmean(g("bad1")), 1),
                             bad3_pct=round(100 * np.nanmean(g("bad3")), 1),
                             square_mm=round(np.nanmedian(g("square_mm")), 2),
                             square_err_pct=round(100 * np.nanmedian(np.abs(g("square_mm") - SQ) / SQ), 2),
                             square_3d_mm=round(np.nanmedian(g("square_3d_mm")), 2),
                             flat_rms_mm=round(np.nanmedian(g("flat_rms_mm")), 2),
                             board_valid_pct=round(100 * np.nanmean(g("board_valid")), 1)))
    B.write_csv("board_stereo_summary.csv", summ)
    for s_ in summ:
        print(s_)


if __name__ == "__main__":
    main()
