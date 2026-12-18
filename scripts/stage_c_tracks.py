#!/usr/bin/env python3
"""Stage C, step 2: link the same fruit across frames within a camera period, then growth curves and checks.

Linking (no labels used): frames of a period in time order; each new frame's left-image fruit are matched to the
open tracks by the Hungarian method on centre distance divided by the fruit's radius (gate GATE). A track stays
open for MAX_GAP_H hours without a match, so it survives dark frames and missed detections. The camera moved only
slowly within a period (stage A), so positions change little between frames 30 min apart.

Outputs (results/baselines/):
  tracks.csv        one row per detection: key, det, track
  track_summary.csv one row per track: period, frames, first/last time, days, first time seen per ripeness class,
                    daily-median diameter at start and end (good stereo measurements only)
  growth_daily.csv  per track and day: median diameter, depth, n measurements, majority class
  checks.csv        label-free checks: left/right count agreement, repeat-shot spread, frame-to-frame count
                    change, ripeness going backwards along tracks
"""
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402

GATE = 0.8          # centre distance / radius
MAX_GAP_H = 36.0
RIPE = {"unripe": 0, "semi-ripe": 1, "fully-ripe": 2}
GOOD = ("good", "marginal")


def hours(t):
    import datetime as dt
    return dt.datetime.strptime(t, "%Y-%m-%d %H:%M:%S").timestamp() / 3600


def link(sizes):
    frames = defaultdict(list)
    for s in sizes:
        frames[s["key"]].append(s)
    tid, assign = 0, {}
    by_period = defaultdict(list)
    for k, v in frames.items():
        by_period[v[0]["period"]].append((v[0]["left_time"] + k, v))
    for p, fl in by_period.items():
        fl.sort()
        tracks = []            # dict(id, x, y, r, last_h)
        for t, dets in fl:
            h = hours(t[:19])
            live = [k for k in tracks if h - k["last_h"] <= MAX_GAP_H]
            if live and dets:
                C = np.full((len(dets), len(live)), 1e6)
                for i, d in enumerate(dets):
                    for j, k in enumerate(live):
                        r = max(8.0, 0.5 * (float(d["radius_px"]) + k["r"]))
                        c = np.hypot(float(d["cx_px"]) - k["x"], float(d["cy_px"]) - k["y"]) / r
                        if c <= GATE:
                            C[i, j] = c
                ri, ci = linear_sum_assignment(C)
                pairs = [(i, j) for i, j in zip(ri, ci) if C[i, j] < 1e6]
            else:
                pairs = []
            used = {i for i, _ in pairs}
            for i, j in pairs:
                d, k = dets[i], live[j]
                k.update(x=float(d["cx_px"]), y=float(d["cy_px"]), r=float(d["radius_px"]), last_h=h)
                assign[(d["key"], d["det"])] = k["id"]
            for i, d in enumerate(dets):
                if i not in used:
                    tid += 1
                    tracks.append(dict(id=tid, x=float(d["cx_px"]), y=float(d["cy_px"]), r=float(d["radius_px"]),
                                       last_h=h))
                    assign[(d["key"], d["det"])] = tid
    return assign


def main():
    sizes = B.read_csv("sizes.csv")
    assign = link(sizes)
    for s in sizes:
        s["track"] = assign[(s["key"], s["det"])]
    B.write_csv("tracks.csv", [dict(key=s["key"], det=s["det"], track=s["track"]) for s in sizes])

    per_track = defaultdict(list)
    for s in sizes:
        per_track[s["track"]].append(s)
    summ, daily = [], []
    back, steps = 0, 0
    for t, v in per_track.items():
        v.sort(key=lambda s: s["left_time"])
        days = defaultdict(list)
        for s in v:
            days[s["left_time"][:10]].append(s)
        drows = []
        for day, ss in sorted(days.items()):
            g = [float(s["diameter_mm"]) for s in ss if s["reliability"] in GOOD and B.plausible(s) and s["diameter_mm"]]
            z = [float(s["depth_m"]) for s in ss if s["reliability"] in GOOD and B.plausible(s) and s["depth_m"]]
            cls = Counter(s["cls"] for s in ss).most_common(1)[0][0]
            drows.append(dict(track=t, period=v[0]["period"], day=day, n=len(ss), n_good=len(g),
                              diameter_mm=round(float(np.median(g)), 1) if g else "",
                              depth_m=round(float(np.median(z)), 3) if z else "", cls=cls))
        daily += drows
        seq = [RIPE[d["cls"]] for d in drows]
        for a, b in zip(seq, seq[1:]):
            steps += 1
            back += b < a
        first = {}
        for s in v:
            first.setdefault(s["cls"], s["left_time"])
        dg = [d for d in drows if d["diameter_mm"] != ""]
        summ.append(dict(track=t, period=v[0]["period"], frames=len(v), first=v[0]["left_time"],
                         last=v[-1]["left_time"], days=len(drows),
                         span_days=round((hours(v[-1]["left_time"]) - hours(v[0]["left_time"])) / 24, 2),
                         first_unripe=first.get("unripe", ""), first_semi=first.get("semi-ripe", ""),
                         first_ripe=first.get("fully-ripe", ""), good_days=len(dg),
                         d_start_mm=dg[0]["diameter_mm"] if dg else "", d_end_mm=dg[-1]["diameter_mm"] if dg else ""))
    B.write_csv("track_summary.csv", summ)
    B.write_csv("growth_daily.csv", daily)

    # ---- label-free checks
    pd = {r["key"]: r for r in B.read_csv("pairs_done.csv") if r["ok"] == "1"}
    meta = {B.key(r): r for r in B.release_pairs()}
    checks = []
    nl = np.array([int(r["n_left"]) for r in pd.values()])
    nr = np.array([int(r["n_right"]) for r in pd.values()])
    checks.append(dict(check="left vs right count: pairs", value=len(nl)))
    checks.append(dict(check="left vs right count: share equal", value=round(float((nl == nr).mean()), 3)))
    checks.append(dict(check="left vs right count: share within 1", value=round(float((abs(nl - nr) <= 1).mean()), 3)))
    checks.append(dict(check="left vs right count: mean |diff|", value=round(float(np.abs(nl - nr).mean()), 3)))
    checks.append(dict(check="fruit per left image: mean", value=round(float(nl.mean()), 2)))
    # repeat shots: pairs within 1 minute (2-15 Jan bursts; two bursts of 2 Jan are only 86 s apart)
    rows = sorted((meta[k]["left_time"], k) for k in pd if k in meta and meta[k]["shot"] in ("1", "2", "3")
                  and "2026-01-02" <= meta[k]["left_time"][:10] <= "2026-01-15")
    groups, cur = [], []
    for t, k in rows:
        if cur and hours(t) - hours(cur[-1][0]) > 1 / 60:
            groups.append(cur); cur = []
        cur.append((t, k))
    if cur:
        groups.append(cur)
    groups = [g for g in groups if len(g) >= 2]
    rng = [max(int(pd[k]["n_left"]) for _, k in g) - min(int(pd[k]["n_left"]) for _, k in g) for g in groups
           if max(int(pd[k]["n_left"]) for _, k in g) > 0]
    checks.append(dict(check="repeat shots (2-15 Jan): cycles of 2-3 shots", value=len(groups)))
    checks.append(dict(check="repeat shots: cycles with at least one fruit box", value=len(rng)))
    checks.append(dict(check="repeat shots: of those, share with identical counts in every shot",
                       value=round(float(np.mean([x == 0 for x in rng])), 3) if rng else ""))
    # size spread across repeat shots, per track (good measurements)
    key_track = defaultdict(dict)
    for s in sizes:
        if s["reliability"] in GOOD and B.plausible(s) and s["diameter_mm"]:
            key_track[s["key"]][s["track"]] = float(s["diameter_mm"])
    cvs = []
    for g in groups:
        tr = defaultdict(list)
        for _, k in g:
            for t, dmm in key_track.get(k, {}).items():
                tr[t].append(dmm)
        for v in tr.values():
            if len(v) >= 2:
                cvs.append(np.std(v, ddof=1) / np.mean(v))
    checks.append(dict(check="repeat shots: fruit measured in 2+ shots", value=len(cvs)))
    checks.append(dict(check="repeat shots: median CV of diameter (%)",
                       value=round(100 * float(np.median(cvs)), 2) if cvs else ""))
    # frame-to-frame count change within a period (consecutive pairs <= 40 min apart, shot 1 only)
    seq = sorted((meta[k]["period"], meta[k]["left_time"], int(pd[k]["n_left"])) for k in pd
                 if k in meta and meta[k]["shot"] == "1")
    dif = [abs(c2 - c1) for (p1, t1, c1), (p2, t2, c2) in zip(seq, seq[1:])
           if p1 == p2 and hours(t2) - hours(t1) <= 40 / 60]
    checks.append(dict(check="consecutive frames (<=40 min): share with same count",
                       value=round(float(np.mean([d == 0 for d in dif])), 3)))
    # left/right: does a well-measured left fruit have a right-camera box where stereo says it should be?
    right = defaultdict(list)
    for d in B.read_csv("detections.csv"):
        if d["cam"] == "R":
            right[d["key"]].append(([float(d[k]) for k in ("x0", "y0", "x1", "y1")], d["cls"]))

    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / u if u > 0 else 0

    n_good, n_hit, n_same = 0, 0, 0
    for s in sizes:
        if s["reliability"] != "good" or not B.plausible(s):
            continue
        dsp = float(s["disparity_px"])
        box = [float(s["x0"]) - dsp, float(s["y0"]), float(s["x1"]) - dsp, float(s["y1"])]
        best = max(((iou(box, b), c) for b, c in right.get(s["key"], [])), default=(0, None))
        n_good += 1
        if best[0] >= 0.5:
            n_hit += 1
            n_same += best[1] == s["cls"]
    gm = [s for s in sizes if s["reliability"] in GOOD]
    checks.append(dict(check="good/marginal stereo sizes outside 10-100 mm (not fruit; excluded)",
                       value=f"{sum(not B.plausible(s) for s in gm)} of {len(gm)}"))
    checks.append(dict(check="left fruit with good, plausible stereo size: count", value=n_good))
    checks.append(dict(check="  of those, right-camera box at the stereo position (IoU >= 0.5): share",
                       value=round(n_hit / n_good, 3) if n_good else ""))
    checks.append(dict(check="  of the matched, same ripeness class in both cameras: share",
                       value=round(n_same / n_hit, 3) if n_hit else ""))
    checks.append(dict(check="ripeness along tracks: day-to-day steps", value=steps))
    checks.append(dict(check="ripeness along tracks: share going backwards",
                       value=round(back / steps, 3) if steps else ""))
    long = [s for s in summ if s["good_days"] >= 5]
    checks.append(dict(check="tracks with >=5 days of good sizes", value=len(long)))
    # the count checks again, counting only boxes with confidence >= 0.25 (the threshold of Fig. 7)
    c25 = defaultdict(lambda: [0, 0])
    for d in B.read_csv("detections.csv"):
        if float(d["conf"]) >= 0.25:
            c25[d["key"]][0 if d["cam"] == "L" else 1] += 1
    l25 = np.array([c25[k][0] for k in pd]); r25 = np.array([c25[k][1] for k in pd])
    checks.append(dict(check="[conf>=0.25] left vs right count: share equal", value=round(float((l25 == r25).mean()), 3)))
    checks.append(dict(check="[conf>=0.25] left vs right count: share within 1",
                       value=round(float((abs(l25 - r25) <= 1).mean()), 3)))
    rg = [max(c25[k][0] for _, k in g) - min(c25[k][0] for _, k in g) for g in groups
          if max(c25[k][0] for _, k in g) > 0]
    checks.append(dict(check="[conf>=0.25] repeat shots: cycles with a fruit box", value=len(rg)))
    checks.append(dict(check="[conf>=0.25] repeat shots: share with identical counts",
                       value=round(float(np.mean([x == 0 for x in rg])), 3) if rg else ""))
    checks.append(dict(check="[conf>=0.25] repeat shots: share with counts within 1",
                       value=round(float(np.mean([x <= 1 for x in rg])), 3) if rg else ""))
    seq25 = sorted((meta[k]["period"], meta[k]["left_time"], c25[k][0]) for k in pd
                   if k in meta and meta[k]["shot"] == "1")
    dif25 = [abs(c2 - c1) for (p1, t1, c1), (p2, t2, c2) in zip(seq25, seq25[1:])
             if p1 == p2 and hours(t2) - hours(t1) <= 40 / 60]
    checks.append(dict(check="[conf>=0.25] consecutive frames: share with same count",
                       value=round(float(np.mean([d == 0 for d in dif25])), 3)))
    checks.append(dict(check="[conf>=0.25] consecutive frames: share within 1",
                       value=round(float(np.mean([d <= 1 for d in dif25])), 3)))
    B.write_csv("checks.csv", checks)
    for c in checks:
        print(c["check"], "=", c["value"])


if __name__ == "__main__":
    main()
