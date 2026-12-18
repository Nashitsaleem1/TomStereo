#!/usr/bin/env python3
"""Pick candidate frames for the paper's figures and write them for the figure picker page.

Asked for on 7 Dec 2026: figures should show good light and many tomatoes, and Nashit chooses them, with brightness
and contrast adjustable. This script only proposes; the choice is made in figure_picker/index.html.

For every day with usable pairs (Dec-Mar and the autumn 2026 sessions) it looks at shot-1 pairs while the LEDs are
on (08:00-23:59) and keeps, per time window (09-12, 12-16, 16-20, 20-24), the pair whose left frame is best exposed.
Each kept pair gets:
  - exposure: mean grey and share of blown-out pixels (left frame, quarter size)
  - colour cast: mean blue minus mean red (the blue cast of early January shows up here)
  - sharpness: variance of the Laplacian (quarter size)
  - fruit: YOLO boxes at conf >= 0.25 on the left frame (merged_baseline, the conference model; a rough count, not
    ground truth)
The score ranks by fruit first, then exposure. Dec-Mar has far fewer fruit than autumn 2026, so each period has
its own quota (QUOTA; at most PER_DAY pairs per day). The chosen pairs are written as 1296 x 972 JPEG previews of
both cameras into figure_picker/img/, with their data in figure_picker/candidates.js. Scores are cached in
results/figure_candidate_scores.json; delete it to rescore.

Usage: python make_figure_candidates.py
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

WEIGHTS = r"E:\Masters AI GTU\1st\Deep learning\project\MyProject\tomato-yolov10\runs\detect\runs\detect\merged_baseline\weights\best.pt"
IMGSZ, CONF = 1920, 0.25
WINDOWS = [("09:00", "11:59"), ("12:00", "15:59"), ("16:00", "19:59"), ("20:00", "23:59")]
PER_DAY = 2
QUOTA = {"dec_mar": 50, "autumn": 40}
CACHE = os.path.join(C.RES_DIR, "figure_candidate_scores.json")
PREVIEW_W, PREVIEW_H = 1296, 972
OUT = os.path.normpath(os.path.join(C.RES_DIR, "..", "figure_picker"))


def load_pairs():
    rows = []
    for name in ("pairs.csv", "autumn_pairs.csv"):
        for p in csv.DictReader(open(os.path.join(C.RES_DIR, name), encoding="utf-8")):
            if p["left_intact"] == "1" and p["right_intact"] == "1" and p.get("shot", "1") == "1":
                rows.append(p)
    return rows


def exposure(path):
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return dict(mean_grey=float(g.mean()), clipped=float((g >= 250).mean()),
                cast=float(im[..., 0].mean() - im[..., 2].mean()),
                sharp=float(cv2.Laplacian(g, cv2.CV_64F).var()))


def exposure_cost(e):
    # distance from mid-grey, 1 % blown-out pixels = 20 grey levels, strong blue cast penalised
    return abs(e["mean_grey"] - 128) + 2000 * e["clipped"] + max(0.0, e["cast"] - 15)


def period(p):
    return "dec_mar" if p["left_time"] < "2026-06" else "autumn"


def score_all():
    pairs = load_pairs()
    by_day = {}
    for p in pairs:
        by_day.setdefault(p["left_time"][:10], []).append(p)

    picked = []
    for day in sorted(by_day):
        for lo, hi in WINDOWS:
            inwin = [p for p in by_day[day] if lo <= p["left_time"][11:16] <= hi]
            if not inwin:
                continue
            # look at up to 6 evenly spaced pairs in the window, keep the best exposed
            idx = np.linspace(0, len(inwin) - 1, min(6, len(inwin))).round().astype(int)
            best = None
            for i in sorted(set(idx.tolist())):
                e = exposure(inwin[i]["left_path"])
                if best is None or exposure_cost(e) < exposure_cost(best[1]):
                    best = (inwin[i], e)
            picked.append(best)
    print(f"{len(by_day)} days, {len(picked)} window picks; running YOLO")

    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    scored = []
    for p, e in picked:
        r = model.predict(p["left_path"], imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        h, w = r.orig_shape
        boxes = [dict(x=round(float(b[0]) / w, 4), y=round(float(b[1]) / h, 4),
                      w=round(float(b[2] - b[0]) / w, 4), h=round(float(b[3] - b[1]) / h, 4),
                      cls=r.names[int(c)], conf=round(float(s), 2))
                 for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        score = 10 * len(boxes) - exposure_cost(e) / 10
        scored.append((score, p, e, boxes))
    return scored


def main():
    if os.path.exists(CACHE):
        scored = [tuple(s) for s in json.load(open(CACHE, encoding="utf-8"))]
    else:
        scored = score_all()
        json.dump(scored, open(CACHE, "w", encoding="utf-8"))

    scored.sort(key=lambda s: -s[0])
    chosen, per_day, per_period = [], {}, {}
    for s in scored:
        d, g = s[1]["left_time"][:10], period(s[1])
        if per_day.get(d, 0) < PER_DAY and per_period.get(g, 0) < QUOTA[g]:
            chosen.append(s)
            per_day[d] = per_day.get(d, 0) + 1
            per_period[g] = per_period.get(g, 0) + 1
    chosen.sort(key=lambda s: s[1]["left_time"])
    old = os.path.join(OUT, "img")
    if os.path.isdir(old):
        for f in os.listdir(old):
            os.remove(os.path.join(old, f))

    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    items = []
    for score, p, e, boxes in chosen:
        cid = p["left_time"].replace("-", "").replace(":", "").replace(" ", "_")
        for side in ("left", "right"):
            im = cv2.imread(p[f"{side}_path"])
            im = cv2.resize(im, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(OUT, "img", f"{cid}_{side[0].upper()}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        items.append(dict(id=cid, source=p["source"], left_time=p["left_time"], right_time=p["right_time"],
                          left_path=p["left_path"], right_path=p["right_path"],
                          fruit=len(boxes), boxes=boxes, score=round(score, 1),
                          mean_grey=round(e["mean_grey"], 1), clipped=round(e["clipped"], 4),
                          cast=round(e["cast"], 1), sharp=round(e["sharp"], 1)))
    with open(os.path.join(OUT, "candidates.js"), "w", encoding="utf-8") as fh:
        fh.write("// written by scripts/make_figure_candidates.py; do not edit by hand\n")
        fh.write("const CANDIDATES = " + json.dumps(items, indent=1) + ";\n")
    for g in QUOTA:
        f = sorted((i["fruit"] for i in items if period(i) == g), reverse=True)
        print(f"{g}: {len(f)} candidates, YOLO fruit {f}")


if __name__ == "__main__":
    main()
