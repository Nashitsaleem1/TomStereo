#!/usr/bin/env python3
"""Stage E: fruit size from the left image alone, compared with the stereo size of stage C.

Sample: in every period, up to N_PER_PERIOD pairs evenly spread in time among pairs with at least one fruit whose
stereo size is reliable ('good'), split between day and night. For every such fruit:
  - stereo (reference): diameter from stage C;
  - fixed distance: Z = the period's median stereo fruit depth (what a single camera at a known distance gives);
  - Depth Anything V2 metric (indoor, ViT-L): median predicted depth inside the inner disk the stereo lattice uses;
  - Depth Pro, with its own focal-length guess, and rescaled to the calibrated focal length;
  - FoundationStereo ViT-L (learned stereo, 1/4 size), as a second stereo opinion.
Diameter = 2 r Z / f with the same radius r for all, so only the depth differs.
Also reported: each monocular model after scaling every image by its median ratio to stereo ("scale-aligned"),
which separates the global scale error from the fruit-to-fruit error.

Writes results/baselines/mono_fruit.csv and mono_summary.csv.
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402
import bl_models as BM  # noqa: E402

N_PER_PERIOD = 30


def inner_median(depth, cx, cy, r):
    h, w = depth.shape
    ri = max(3.0, 0.55 * r)
    y, x = np.ogrid[:h, :w]
    x0, x1, y0, y1 = int(max(0, cx - ri)), int(min(w, cx + ri + 1)), int(max(0, cy - ri)), int(min(h, cy + ri + 1))
    sub = depth[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= ri * ri
    v = sub[m]
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if len(v) else np.nan


def main():
    sizes = [s for s in B.read_csv("sizes.csv") if s["reliability"] == "good"]
    meta = {B.key(r): r for r in B.release_pairs()}
    zper = defaultdict(list)
    for s in sizes:
        zper[s["period"]].append(float(s["depth_m"]))
    zfix = {p: float(np.median(v)) for p, v in zper.items()}
    by_key = defaultdict(list)
    for s in sizes:
        by_key[s["key"]].append(s)
    chosen = []
    for p in sorted(zfix):
        for day in (1, 0):
            ks = sorted((k for k in by_key if meta[k]["period"] == p and meta[k]["day"] == day),
                        key=lambda k: meta[k]["left_time"])
            n = min(len(ks), N_PER_PERIOD // 2)
            if n:
                chosen += [ks[i] for i in np.linspace(0, len(ks) - 1, n).round().astype(int)]
    chosen = list(dict.fromkeys(chosen))
    print(len(chosen), "pairs,", sum(len(by_key[k]) for k in chosen), "fruit", flush=True)

    rect = B.Rectifier()
    imgs = {}
    import cv2
    for k in chosen:
        L, R = rect.rectify(meta[k])
        imgs[k] = [cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 98])[1] for x in (L, R)]
    rows = {(s["key"], s["det"]): dict(key=s["key"], det=s["det"], period=s["period"], left_time=s["left_time"],
                                       day=meta[s["key"]]["day"], cls=s["cls"], radius_px=float(s["radius_px"]),
                                       focal_px=float(s["focal_px"]), stereo_depth_m=float(s["depth_m"]),
                                       stereo_mm=float(s["diameter_mm"]), fixed_depth_m=zfix[s["period"]])
            for k in chosen for s in by_key[k]}

    def run(name, fn):
        t0 = time.time()
        for k in chosen:
            L = cv2.imdecode(imgs[k][0], cv2.IMREAD_COLOR)
            R = cv2.imdecode(imgs[k][1], cv2.IMREAD_COLOR)
            f = rect.calib(meta[k]["period"])["tool"]["focal"]
            maps = fn(L, R, f)
            for s in by_key[k]:
                row = rows[(s["key"], s["det"])]
                for nm, d in maps.items():
                    row[nm + "_depth_m"] = inner_median(d, float(s["cx_px"]), float(s["cy_px"]),
                                                        float(s["radius_px"]))
        print(name, f"{(time.time()-t0)/len(chosen):.2f} s/pair", flush=True)

    import torch
    m = BM.DepthAnythingV2()
    run("dav2", lambda L, R, f: {"dav2": m.depth(L, f)})
    del m; torch.cuda.empty_cache()
    m = BM.DepthPro()

    def pro(L, R, f):
        d, d_f, f_pred = m.depth(L, f)
        return {"pro_own_f": d, "pro_true_f": d_f}
    run("depth pro", pro)
    del m; torch.cuda.empty_cache()
    m = BM.FoundationStereo(0.25, "23-51-11")

    def fs2(L, R, f):      # disparity, converted to depth with the pair's own f and baseline further down
        disp, s = m.disparity(L, R)
        return {"fs_disp": cv2.resize(disp, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)}
    run("foundationstereo", fs2)
    del m; torch.cuda.empty_cache()

    out = []
    for row in rows.values():
        c = rect.calib(row["period"])["tool"]
        dsp = row.pop("fs_disp_depth_m", np.nan)       # inner-disk median of the disparity map
        dsp = dsp + c["doffs"]                         # true disparity = rectified disparity + offset
        row["fs_depth_m"] = c["focal"] * c["baseline"] / dsp if np.isfinite(dsp) and dsp > 0 else np.nan
        for nm in ("fixed", "dav2", "pro_own_f", "pro_true_f", "fs"):
            z = row.get(nm + "_depth_m", np.nan)
            row[nm + "_mm"] = 2 * row["radius_px"] * z / row["focal_px"] * 1000 if np.isfinite(z) else np.nan
        out.append(row)
    # scale-aligned monocular: per image, divide by the median ratio to stereo
    for nm in ("dav2", "pro_true_f"):
        per = defaultdict(list)
        for row in out:
            if np.isfinite(row[nm + "_mm"]):
                per[row["key"]].append(row[nm + "_mm"] / row["stereo_mm"])
        for row in out:
            k = np.median(per[row["key"]]) if per[row["key"]] else np.nan
            row[nm + "_aligned_mm"] = row[nm + "_mm"] / k
    for row in out:
        for k_, v in list(row.items()):
            if isinstance(v, float):
                row[k_] = round(v, 4)
    B.write_csv("mono_fruit.csv", out)

    summarise()


def summarise():
    out = [r for r in B.read_csv("mono_fruit.csv") if B.plausible({"diameter_mm": r["stereo_mm"]})]
    for r in out:
        for k_, v in r.items():
            if k_.endswith("_mm") or k_.endswith("_m"):
                r[k_] = float(v) if v not in ("", "nan") else np.nan
        r["day"] = int(r["day"])
    # fixed distance and per-image scale alignment from plausible fruit only
    zper = defaultdict(list)
    for s in B.read_csv("sizes.csv"):
        if s["reliability"] == "good" and B.plausible(s):
            zper[s["period"]].append(float(s["depth_m"]))
    for r in out:
        r["fixed_depth_m"] = float(np.median(zper[r["period"]]))
        r["fixed_mm"] = 2 * float(r["radius_px"]) * r["fixed_depth_m"] / float(r["focal_px"]) * 1000
    for nm in ("dav2", "pro_true_f"):
        per = defaultdict(list)
        for r in out:
            if np.isfinite(r[nm + "_mm"]):
                per[r["key"]].append(r[nm + "_mm"] / r["stereo_mm"])
        for r in out:
            r[nm + "_aligned_mm"] = r[nm + "_mm"] / np.median(per[r["key"]]) if per[r["key"]] else np.nan
    B.write_csv("mono_fruit_plausible.csv", out)
    names = [("fixed", "Fixed distance (period median)"), ("dav2", "Depth Anything V2 metric"),
             ("pro_own_f", "Depth Pro (own focal length)"), ("pro_true_f", "Depth Pro (calibrated focal length)"),
             ("dav2_aligned", "Depth Anything V2 (scaled to stereo per image)"),
             ("pro_true_f_aligned", "Depth Pro (scaled to stereo per image)"),
             ("fs", "FoundationStereo ViT-L (learned stereo)")]
    summ = []
    for nm, label in names:
        for when in ("all", "day", "night"):
            sel = [r for r in out if when == "all" or r["day"] == (1 if when == "day" else 0)]
            est = np.array([r[nm + "_mm"] for r in sel], float)
            ref = np.array([r["stereo_mm"] for r in sel], float)
            ok = np.isfinite(est)
            if ok.sum() < 5:
                continue
            e = (est[ok] - ref[ok]) / ref[ok] * 100
            from scipy.stats import spearmanr
            summ.append(dict(method=label, when=when, fruit=int(ok.sum()), images=len({r["key"] for r in sel}),
                             median_abs_err_pct=round(float(np.median(np.abs(e))), 1),
                             bias_pct=round(float(np.median(e)), 1),
                             within_10pct=round(float(np.mean(np.abs(e) <= 10)) * 100, 1),
                             spearman=round(float(spearmanr(est[ok], ref[ok]).statistic), 3)))
    B.write_csv("mono_summary.csv", summ)
    for s in summ:
        print(s)



if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summarise()
    else:
        main()
