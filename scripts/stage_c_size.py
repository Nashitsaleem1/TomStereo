#!/usr/bin/env python3
"""Stage C, step 1: stereo size of every fruit the detector found in the left image (stage B boxes).

Per box, exactly the conference tool's steps (tomato_measure_auto.measure_pair minus the detection, which stage B
already did on the same rectified image): GrabCut + ellipse fit -> radius (the published tool's axis, which in
practice is the ellipse's larger axis), constrained template matching on a lattice inside the fruit -> median depth,
diameter = 2 r Z / f. Same flags and reliability labels as the tool. Differences, all recorded in the paper:
  - rectification uses the period calibration plus the pair's row correction (results/calib/final);
  - the stereo search window is 0.40-3.00 m (bl_common.Z_RANGE), not 0.5-1.5 m, because the Dec-Mar rig stood
    further away;
  - OpenCV's random generator is seeded (0) before every GrabCut, so reruns give identical numbers.

Writes results/baselines/sizes.csv. Runs on 6 processes; resumable by pair.
"""
import csv
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402

import cv2  # noqa: E402

FIELDS = ["key", "period", "left_time", "det", "cls", "conf", "x0", "y0", "x1", "y1", "cx_px", "cy_px",
          "radius_px", "circle_from", "depth_samples", "depth_m", "disparity_px", "depth_spread_m",
          "diameter_mm", "reliability", "flags", "focal_px", "baseline_mm"]
_R = None


def init():
    global _R
    _R = B.Rectifier(keep=2)
    B.tool()


def work(job):
    r, dets = job
    tm = B.tool()
    L, R = _R.rectify(r)
    if L is None:
        return r, []
    c = _R.calib(r["period"])["tool"]
    g0, g1 = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    h, w = L.shape[:2]
    min_x = tm.stereo_overlap_x(c)
    out = []
    for d in dets:
        box = [float(d[k]) for k in ("x0", "y0", "x1", "y1")]
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        cv2.setRNGSeed(0)
        cx, cy, r_px, method, mask = tm.refine_circle(L, box)
        row = dict(d, cx_px=round(cx, 1), cy_px=round(cy, 1), radius_px=round(r_px, 1), circle_from=method,
                   focal_px=round(c["focal"], 1), baseline_mm=round(c["baseline"] * 1000, 2))
        flags = []
        if cx < min_x:
            row.update(depth_samples=0, reliability="no-stereo", flags="outside-stereo-overlap")
            out.append(row)
            continue
        depth, disp, n, spread, rel = tm.depth_for_region(g0, g1, cx, cy, r_px, c, mask)
        if method == "box":
            flags.append("mask-failed")
        if max(bw, bh) > 0 and abs(bw - bh) / max(bw, bh) > tm.ASPECT_WARN:
            flags.append("non-square-box")
        m = tm.EDGE_MARGIN_PX
        if x0 <= m or y0 <= m or x1 >= w - m or y1 >= h - m:
            flags.append("edge-clipped")
        row["depth_samples"] = n
        if depth is None:
            row["reliability"] = "bad"
            flags.append("no-depth")
        else:
            row.update(depth_m=round(depth, 4), disparity_px=round(disp, 1), depth_spread_m=round(spread, 4),
                       diameter_mm=round(2.0 * r_px * depth / c["focal"] * 1000.0, 1), reliability=rel)
            if flags and rel == "good":
                row["reliability"] = "marginal"
            if "edge-clipped" in flags:
                row["reliability"] = "clipped"
        row["flags"] = ",".join(flags)
        out.append(row)
    return r, out


def main():
    pairs = {B.key(r): r for r in B.release_pairs()}
    dets = defaultdict(list)
    for d in csv.DictReader(open(os.path.join(B.OUT, "detections.csv"), encoding="utf-8")):
        if d["cam"] == "L":
            dets[d["key"]].append({k: d[k] for k in ("key", "period", "left_time", "det", "cls", "conf",
                                                       "x0", "y0", "x1", "y1")})
    dst = os.path.join(B.OUT, "sizes.csv")
    done_f = os.path.join(B.OUT, "sizes_done.txt")
    done = set(open(done_f, encoding="utf-8").read().split("\n")) if os.path.exists(done_f) else set()
    jobs = [(pairs[k], v) for k, v in dets.items() if k in pairs and k not in done]
    jobs.sort(key=lambda j: j[0]["left_time"])
    if os.environ.get("LIMIT"):
        jobs = jobs[::max(1, len(jobs) // int(os.environ["LIMIT"]))][:int(os.environ["LIMIT"])]
    print(f"{len(jobs)} pairs with fruit to measure", flush=True)
    new = not os.path.exists(dst)
    f, fd = open(dst, "a", newline="", encoding="utf-8"), open(done_f, "a", encoding="utf-8")
    wr = csv.DictWriter(f, FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    t0 = time.time()
    with Pool(6, initializer=init) as pool:
        for i, (r, rows) in enumerate(pool.imap(work, jobs, chunksize=4), 1):
            wr.writerows(rows)
            fd.write(B.key(r) + "\n")
            if i % 200 == 0:
                f.flush(); fd.flush()
                el = time.time() - t0
                print(f"{i}/{len(jobs)}  eta {(len(jobs)-i)*el/i/60:.0f} min", flush=True)
    f.close(); fd.close()
    print("done", f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
