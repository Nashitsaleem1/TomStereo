#!/usr/bin/env python3
"""Extra checks quoted in Methods, Technical Validation and Usage Notes. Reads the built tables in release/TomStereo
(metadata, model_outputs, calibration) and results/; needs no images. Writes results/validation_extras.json.

clock       step of the dec_mar capture clock on 2 Jan 2026 (gap between consecutive frames, nightly grey drop)
lag         blocks of dec_mar pairs with a long left-right lag
coverage    pairs with a left box / a good size of 10-100 mm, per group of periods; depth groups in autumn
fully_ripe  daily median and share of daytime left images with a fully ripe box
row_error   residual about the fitted row line; leave-one-out error of interpolated row shifts
visible     wall-board reference corners that fall outside the rectified right image; errors in dec_mar_p14
drift       within-period change of the wall-board disparity (corner effect + pair effect, 125 day pairs)
yaw         hand-held board fit with an offset that varies over the image as for a yaw error; effect on sizes
handheld    hand-held squares of 19 Jan: spread and number of pairs
pose        relative pitch and yaw of the fitted poses
joins, removed, bad_rule   facts about the released CSV files
"""
import csv, json, os, sys
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib_board as CB  # noqa: E402
import calib_scale_check as SC  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REL, RES = os.path.join(ROOT, "release", "TomStereo"), os.path.join(ROOT, "results")
P = pd.read_csv(os.path.join(REL, "metadata", "pairs.csv"), parse_dates=["left_time", "right_time"])
S = pd.read_csv(os.path.join(REL, "model_outputs", "sizes.csv"))
D = pd.read_csv(os.path.join(REL, "model_outputs", "detections.csv"))
BOARD = [f"dec_mar_p{i}" for i in (8, 10, 11, 12, 13, 14, 15, 16, 17)]
EARLY = [f"dec_mar_p{i}" for i in range(1, 8)]
out = {}
r3 = lambda v: round(float(v), 3)


def final(p):
    return dict(np.load(os.path.join(RES, "calib", "final", p + ".npz"), allow_pickle=True))


def rect(c, L, R):
    u0 = cv2.undistortPoints(np.asarray(L, np.float64).reshape(-1, 1, 2), c["K1"], c["D1"], R=c["R1"], P=c["P1"])
    u1 = cv2.undistortPoints(np.asarray(R, np.float64).reshape(-1, 1, 2), c["K2"], c["D2"], R=c["R2"], P=c["P2"])
    return u0.reshape(-1, 2), u1.reshape(-1, 2)


def clock():
    e = pd.read_csv(os.path.join(RES, "exposure_flags.csv"), parse_dates=["time"])
    m = P[(P.session == "dec_mar") & (P.shot == 1)].sort_values("left_time")
    t = m.left_time.reset_index(drop=True)
    i = t[t <= "2026-01-02 14:05"].index[-1]
    jump = t[i + 1] - t[i]
    n_before = int(((P.session == "dec_mar") & (P.left_time <= t[i])).sum())
    old = P[(P.session == "dec_mar") & (P.left_time <= t[i])].left_time
    night = lambda s: (s.dt.hour < 7) | (s.dt.hour >= 17)
    changed = int((night(old) != night(old + pd.Timedelta(minutes=91))).sum())
    # nightly drop: largest fall of the grey level between consecutive frames of one camera, 20:30 to 00:45
    def drops(cam, a, b, src=None):
        x = e[(e.camera == cam) & (e.time >= a) & (e.time <= b)].sort_values("time")
        res = []
        for day in pd.date_range(a, b, freq="D"):
            w = x[(x.time >= day + pd.Timedelta(hours=20, minutes=30)) & (x.time <= day + pd.Timedelta(hours=24, minutes=45))]
            if len(w) < 5:
                continue
            g = w.mean_grey.to_numpy(); k = int(np.argmin(np.diff(g)))
            res.append((str(w.time.iloc[k])[5:16], str(w.time.iloc[k + 1])[5:16], round(float(g[k + 1] - g[k]), 1)))
        return res
    out["clock"] = dict(last_before=str(t[i]), next=str(t[i + 1]), gap_min=r3(jump.total_seconds() / 60),
                        pairs_before=n_before, night_flags_changed_by_91_min=changed,
                        drop_before=drops("cam0", "2025-12-26", "2026-01-01"),
                        drop_after=drops("cam0", "2026-01-02", "2026-02-04"),
                        drop_autumn=drops("cam0", "2026-10-26", "2026-11-24"))


def lag():
    d = P[P.session == "dec_mar"].sort_values("left_time")
    L = d[d.lag_s >= 69]
    win = d[(d.left_time >= L.left_time.min()) & (d.left_time <= L.left_time.max())]
    out["lag"] = dict(n_69_70=len(L), first=str(L.left_time.min()), last=str(L.left_time.max()), in_window=len(win),
                      n_16_to_68=int(((d.lag_s > 15) & (d.lag_s < 69)).sum()),
                      range_16_to_68=[int(d[(d.lag_s > 15) & (d.lag_s < 69)].lag_s.min()), int(d[(d.lag_s > 15) & (d.lag_s < 69)].lag_s.max())])


def coverage():
    g = S[(S.reliability == "good") & S.diameter_mm.between(10, 100)]
    e = S[S.period.isin(EARLY)]
    a = g[g.period.str.startswith("autumn")]
    near = a[a.depth_m < 0.6]
    out["coverage"] = dict(pairs=len(P), pairs_with_left_box=int(S.key.nunique()), pairs_with_good_size=int(g.key.nunique()),
        first_good=str(S[S.reliability == "good"].left_time.min()), early_pairs=int(P.period.isin(EARLY).sum()),
        early_repeat=int((P.period.isin(EARLY) & (P.shot > 1)).sum()), early_last=str(P[P.period == "dec_mar_p7"].left_time.max()),
        early_boxes=e.reliability.value_counts().to_dict(), good_by_session=g.period.str.rsplit("_p", n=1).str[0].value_counts().to_dict(),
        autumn_near=len(near), autumn_near_by_period=near.period.value_counts().to_dict(), autumn_near_median=r3(near.depth_m.median()),
        autumn_p1_near_median=r3(near[near.period == "autumn_p1"].depth_m.median()),
        autumn_far_median=r3(a[a.depth_m >= 0.6].depth_m.median()), pairs_dec_mar_from_2jan=int(((P.session == "dec_mar") & (P.left_time >= "2026-01-02")).sum()),
        oct_pairs_last_two_days=int(((P.session == "oct_week") & (P.left_time >= "2026-10-12")).sum()))


def fully_ripe():
    q = P[(P.shot == 1) & (P.washed_out == 0) & (P.session == "dec_mar") & P.left_time.dt.hour.between(9, 16)]
    f = D[(D.cam == "L") & (D.conf >= 0.25) & (D.cls == "fully-ripe")].groupby("key").size()
    n = q.pair_id.map(f).fillna(0)
    med = n.groupby(q.left_time.dt.date).median()
    def share(a, b):
        m = (q.left_time >= a) & (q.left_time < b)
        return dict(images=int(m.sum()), with_box=int((n[m] > 0).sum()), pct=round(100 * float((n[m] > 0).mean()), 1))
    out["fully_ripe"] = dict(days_above_0_before_march={str(k): v for k, v in med.items() if v > 0 and str(k) < "2026-03-01"},
                             march_min=float(med[[str(k) >= "2026-03-05" for k in med.index]].min()),
                             jan30_feb25=share("2026-01-30", "2026-02-26"), jan25_feb25=share("2026-01-25", "2026-02-26"),
                             mar=share("2026-03-05", "2026-03-27"))


def row_error():
    c = pd.read_csv(os.path.join(RES, "calib", "pair_calibration.csv"), parse_dates=["left_time"])
    key = set(zip(P.period, P.left_time, P.shot))
    c["shot"] = c.cam0_path.str.extract(r"_s(\d)\.jpg$")[0].fillna(1).astype(int)
    c = c[[k in key for k in zip(c.period, c.left_time, c.shot)]]
    m = c[c.row_source == "measured"]
    v = m.row_resid_med.astype(float)
    err = []
    for _, g in m[m.shot == 1].sort_values("left_time").groupby("period"):
        t = g.left_time.astype("int64").to_numpy() / 1e9; a = g.row_shift_px.astype(float).to_numpy()
        if len(a) < 3:
            continue
        i = np.arange(1, len(a) - 1)
        w = np.where(t[i + 1] > t[i - 1], (t[i] - t[i - 1]) / np.maximum(t[i + 1] - t[i - 1], 1e-9), 0.5)
        err += list(np.abs(a[i] - (a[i - 1] + w * (a[i + 1] - a[i - 1]))))
    err = np.array(err)
    runs = []
    for _, g in c[c.shot == 1].sort_values("left_time").groupby("period"):
        k = 0
        for s in list(g.row_source) + ["measured"]:
            if s == "interpolated":
                k += 1
            else:
                if k: runs.append(k)
                k = 0
    out["row_error"] = dict(measured=len(m), resid_median=r3(v.median()), q25=r3(v.quantile(.25)), q75=r3(v.quantile(.75)), max=r3(v.max()),
                            loo_pairs=len(err), loo_median=r3(np.median(err)), loo_p95=r3(np.percentile(err, 95)), loo_above_2px=int((err > 2).sum()),
                            longest_interpolated_run=max(runs))


def board():
    """Reference corners of the 173 board pairs: visibility in the right image and within-period drift."""
    prow = P.set_index("pair_id")
    recs, pr = json.load(open(os.path.join(RES, "baselines", "board_pairs.json"))), []
    cor = []
    for k, r in enumerate(recs):
        p = prow.loc[r["key"]]; c = final(p.period)
        u0, u1 = rect(c, r["cL"], r["cR"])
        for i, a, b in zip(r["ids"], u0, u1):
            cor.append((k, p.period, r["when"], str(p.left_time), i, a[0], b[0], a[0] - b[0], b[0] - c["P1"][0, 2], float(c["disparity_offset_px"])))
    q = pd.DataFrame(cor, columns="pair period when time id xl xr d xrc off".split())
    hid = q.xr < 0
    bs = pd.read_csv(os.path.join(RES, "baselines", "board_stereo.csv"))
    p14 = bs[(bs.period == "dec_mar_p14") & ~bs.method.str.startswith("Reference")].groupby("method").epe_px.median()
    sg = bs[bs.method.str.startswith("SGBM")].groupby("method").corner_valid.mean()
    full = q.assign(h=hid).groupby("period").h.sum()
    out["visible"] = dict(corners=len(q), outside=int(hid.sum()), pct=round(100 * float(hid.mean()), 1), pairs_affected=int(q[hid].pair.nunique()),
                          periods_all_visible=[p for p in full.index if full[p] == 0], p14_pairs=int(q[q.period == "dec_mar_p14"].pair.nunique()),
                          p14_epe={k: r3(v) for k, v in p14.items()}, sgbm_corner_valid={k: r3(v) for k, v in sg.items()})
    dr = {}
    for per, g in q[q.when == "day"].groupby("period"):
        ids, ps = sorted(g.id.unique()), sorted(g.pair.unique())
        A = np.zeros((len(g), len(ids) + len(ps)))
        A[np.arange(len(g)), [ids.index(i) for i in g.id]] = 1
        A[np.arange(len(g)), [len(ids) + ps.index(i) for i in g.pair]] = 1
        x = np.linalg.lstsq(A, g.d.to_numpy(), rcond=None)[0]
        e = x[len(ids):] - np.median(x[len(ids):])
        res = g.d.to_numpy() - A @ x
        tm = [g[g.pair == i].time.iloc[0] for i in ps]
        c = final(per); f = c["P1"][0, 0]; tot = f * float(c["baseline_mm"]) / 1000 / 1.14
        dr[per] = dict(pairs=len(ps), span_px=r3(e.max() - e.min()), sd_resid=r3(res.std()), size_pct_at_1p14=r3(100 * (e.max() - e.min()) / tot),
                       at_max=tm[int(e.argmax())], at_min=tm[int(e.argmin())])
    out["drift"] = dr
    out["board_xr_minus_cx_by_period"] = {k: r3(v) for k, v in q.groupby("period").xrc.median().items()}


def square(u0, u1, ids, f, cx, cy, B, off):
    """Median in-plane square (mm) from rectified, row-corrected corners; off is a scalar or one offset per corner."""
    Z = f * B / (u0[:, 0] - u1[:, 0] + off)
    X = np.stack([(u0[:, 0] - cx) * Z / f, (u0[:, 1] - cy) * Z / f, Z], 1)
    q = X - X.mean(0); n = np.linalg.svd(q, full_matrices=False)[2][2]
    X = X - np.outer(q @ n, n); pt = dict(zip([int(i) for i in ids], X))
    s = [np.linalg.norm(pt[j] - pt[i]) * 1000 for i in pt for j in (i + 1, i + SC.NCOL) if j in pt and (j != i + 1 or (i + 1) % SC.NCOL)]
    return float(np.median(s)), float(np.subtract(*np.percentile(s, [75, 25])))


def yaw():
    """Offset model for a yaw error eps of the right camera: off(x) = off0 (1 + ((x_R - cx)/f)^2)."""
    c8 = final("dec_mar_p8"); f, cx, cy = c8["P1"][0, 0], c8["P1"][0, 2], c8["P1"][1, 2]
    ses = pd.read_csv(os.path.join(RES, "calib", "scale_check_sessions.csv"), dtype={"index": str})
    k = ses[(ses.period == "dec_mar_p8") & (ses.calibration == "before_offset") & (ses.square_iqr < 2) & ((ses.row_shift_px + 30).abs() < 45)]
    det = CB.detector(); H = []; rms = {"left": [], "right": []}
    for s, i in zip(k.session, k["index"]):
        fs = {a: (b, d) for a, b, d in SC.pairs(os.path.join(SC.SESS, s))}
        key = [a for a in fs if int(a) == int(i)][0]
        d0, d1 = CB.detect(det, fs[key][0]), CB.detect(det, fs[key][1])
        ids = sorted(set(d0) & set(d1)); L = np.array([d0[j] for j in ids], float); R = np.array([d1[j] for j in ids], float)
        for cam, K, Di, pts in (("left", c8["K1"], c8["D1"], L), ("right", c8["K2"], c8["D2"], R)):
            obj = np.stack([(np.array(ids) % SC.NCOL) * 28., (np.array(ids) // SC.NCOL) * 28., np.zeros(len(ids))], 1)
            _, rv, tv = cv2.solvePnP(obj, pts.reshape(-1, 1, 2), K, Di, flags=cv2.SOLVEPNP_IPPE)
            rv, tv = cv2.solvePnPRefineLM(obj, pts.reshape(-1, 1, 2), K, Di, rv, tv)
            e = cv2.projectPoints(obj, rv, tv, K, Di)[0].reshape(-1, 2) - pts
            rms[cam].append(float(np.sqrt((e ** 2).sum(1).mean())))
        u0, u1 = rect(c8, L, R)
        A = np.c_[np.ones(len(ids)), (u0[:, 0] - cx) / 1000]; u1[:, 1] -= A @ np.linalg.lstsq(A, u1[:, 1] - u0[:, 1], rcond=None)[0]
        H.append((u0, u1, ids))
    prow = P[P["shot"] == 1].set_index(["period", P[P["shot"] == 1].left_time.astype(str)])
    def wall(per):
        z = np.load(os.path.join(RES, "calib", f"board_corners_{per}.npz")); c = final(per); W = []
        for i, t in enumerate(z["times"]):
            m = z["pair"] == i
            if m.sum() < CB.MIN_CORNERS or (per, str(t)) not in prow.index: continue
            r = prow.loc[(per, str(t))]; u0, u1 = rect(c, z["c0"][m], z["c1"][m])
            u1[:, 1] -= r.row_shift_px + r.row_roll_px_per_1000px * (u0[:, 0] - c["P1"][0, 2]) / 1000
            W.append((u0, u1, z["ids"][m]))
        return c, W
    def shape(u1, f_, cx_, model):
        return 1 + ((u1[:, 0] - cx_) / f_) ** 2 if model == "yaw" else np.ones(len(u1))
    def med(c, W, B, off, model):
        f_, cx_, cy_ = c["P1"][0, 0], c["P1"][0, 2], c["P1"][1, 2]
        return float(np.median([square(a, b, i, f_, cx_, cy_, B, off * shape(b, f_, cx_, model))[0] for a, b, i in W]))
    c8w, W8 = wall("dec_mar_p8"); R = {}
    for model in ("constant", "yaw"):
        def res(p):
            B, off = p[0] / 1000, p[1]
            h = [square(a, b, i, f, cx, cy, B, off * shape(b, f, cx, model))[0] / 28 - 1 for a, b, i in H]
            return h + [(med(c8w, W8, B, off, model) / 28 - 1) * np.sqrt(len(H))]
        s = least_squares(res, [188.0, 50.0], x_scale=[1, 1], diff_step=1e-4, loss="soft_l1", f_scale=0.02)
        R[model] = dict(baseline_mm=r3(s.x[0]), offset0_px=r3(s.x[1]), cost=round(float(s.cost), 5))
    g = S[(S.reliability == "good") & S.diameter_mm.between(10, 100)]
    eff, ratio = {}, {}
    for per in BOARD:
        c, W = wall(per); f_, cx_ = c["P1"][0, 0], c["P1"][0, 2]
        chk = brentq(lambda o: med(c, W, float(c["baseline_mm"]) / 1000, o, "constant") - 28, 10, 120)
        By = R["yaw"]["baseline_mm"] / 1000
        o = brentq(lambda o: med(c, W, By, o, "yaw") - 28, 10, 120)
        h = g[g.period == per]; xr = (h.x0 + h.x1) / 2 - h.disparity_px
        z0 = f_ * float(c["baseline_mm"]) / 1000 / (h.disparity_px + float(c["disparity_offset_px"]))
        z1 = f_ * By / (h.disparity_px + o * (1 + ((xr - cx_) / f_) ** 2))
        eff[per] = dict(refit_constant=r3(chk), released=float(c["disparity_offset_px"]), size_change_pct=r3(100 * float((z1 / z0 - 1).median())),
                        fruit_xr_minus_cx=r3((xr - cx_).median()))
        xb = np.concatenate([b[:, 0] for _, b, _ in W]) - cx_
        ratio[per] = r3((1 + ((xr - cx_) / f_) ** 2).median() / np.median(1 + (xb / f_) ** 2))
    out["yaw"] = dict(fit=R, per_period=eff, offset_ratio_fruit_to_board=ratio)
    fin = ses[(ses.period == "dec_mar_p8") & (ses.calibration == "final") & (ses.square_iqr < 2) & ((ses.row_shift_px + 30).abs() < 45)]
    allp = ses[(ses.period == "dec_mar_p8") & (ses.calibration == "final")]
    out["handheld"] = dict(photographed=sum(len(SC.pairs(os.path.join(SC.SESS, s))) for s in ("session_2026-01-19_14-18-52", "session_2026-01-19_14-24-47")),
        measured=len(allp), iqr_below_2=int((allp.square_iqr < 2).sum()), kept=len(fin), min=r3(fin.square_mm.min()), max=r3(fin.square_mm.max()),
        sd=r3(fin.square_mm.std()), session_medians={k: r3(v) for k, v in fin.groupby("session").square_mm.median().items()},
        flat_board_rms_px={k: r3(np.median(v)) for k, v in rms.items()})


def pose():
    res = {}
    for p in [f"dec_mar_p{i}" for i in range(1, 18)]:
        v = np.degrees(cv2.Rodrigues(final(p)["R"])[0].ravel()); res[p] = dict(pitch=r3(v[0]), yaw=r3(v[1]), roll=r3(v[2]))
    out["pose"] = res
    s = P[P.period == "dec_mar_p8"]; d = s[s.left_time.dt.date.astype(str) == "2026-01-19"]
    out["p8_row_shift"] = dict(median=r3(s.row_shift_px.median()), jan19_median=r3(d.row_shift_px.median()),
        by_day={str(k): r3(v) for k, v in s.groupby(s.left_time.dt.date).row_shift_px.median().items()})


def files():
    r = pd.read_csv(os.path.join(REL, "metadata", "removed_frames.csv"))
    out["removed"] = dict(rows=len(r), exact_repeats=int(r.duplicated().sum()), dates=[str(r[r.duplicated()].time.min()), str(r[r.duplicated()].time.max())])
    c = S[S.reliability == "clipped"]
    out["bad_rule"] = dict(clipped=len(c), clipped_spread_above_0p12=int((c.depth_spread_m > 0.12).sum()), clipped_without_diameter=int(c.diameter_mm.isna().sum()))
    T = pd.read_csv(os.path.join(REL, "model_outputs", "tracks.csv")); L = D[D.cam == "L"]
    out["joins"] = dict(size_track=len(S.merge(T, on=["key", "det"])), size_det=len(S.merge(L, on=["key", "det"])), rows=len(S))
    e = pd.read_csv(os.path.join(RES, "exposure_flags.csv"))
    w = e[e.washed_out == 1]; pf = set(pd.read_csv(os.path.join(RES, "person_frames.csv")).path)
    out["washed"] = dict(total=len(w), released=int(w.in_release.sum()), removed=int(w.path.isin(pf).sum()),
                         released_by={k: int(v) for k, v in w[w.in_release == 1].source.replace({s: "dec_mar" for s in w.source.unique() if s not in ("oct_week", "autumn")}).value_counts().items()})
    s = pd.read_csv(os.path.join(RES, "person_scan2.csv"))
    out["screen2"] = dict(any_box=int(((s.yolo_n > 0) | (s.face_n > 0)).sum()), yolo_015=int((s.yolo_max >= 0.15).sum()), face=int((s.face_n > 0).sum()),
                          reviewed=int(((s.yolo_max >= 0.15) | (s.face_n > 0)).sum()))


for fn in (clock, lag, coverage, fully_ripe, row_error, board, pose, files, yaw):
    fn()
json.dump(out, open(os.path.join(RES, "validation_extras.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
