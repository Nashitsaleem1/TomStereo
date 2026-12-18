#!/usr/bin/env python3
"""Choose the frames for human labelling: one daytime stereo pair every STEP days, and count fruit on them with YOLO.

From the meeting of 19 Nov 2026 (Yusuf Hoca): mark the tomatoes about every five days (count, size, colour).
For each target day (every STEP days from the first day) take the nearest day with data within +-2 days, then the
usable shot-1 pair between 11:00 and 14:59 whose left frame has mean grey closest to mid-scale (avoids the
over-exposed and dark frames). YOLO (merged_baseline, the conference model) counts fruit on both frames, as a rough
size of the labelling job; it is not ground truth.

Outputs: results/label_sample.csv, and a contact sheet of the left frames (path printed) for checking by eye,
for example for people in view.
"""
import csv
import datetime as dt
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

STEP = 5
WEIGHTS = r"E:\Masters AI GTU\1st\Deep learning\project\MyProject\tomato-yolov10\runs\detect\runs\detect\merged_baseline\weights\best.pt"
IMGSZ, CONF = 1920, 0.10
NAMES = None


def grey(path):
    im = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return float(im.mean()), float((im >= 250).mean())


def main(sheet_dir):
    pairs = [p for p in csv.DictReader(open(os.path.join(C.RES_DIR, "pairs.csv"), encoding="utf-8"))
             if p["left_intact"] == "1" and p["right_intact"] == "1" and p["shot"] == "1"
             and "11:00" <= p["left_time"][11:16] <= "14:59"]
    by_day = {}
    for p in pairs:
        by_day.setdefault(p["left_time"][:10], []).append(p)
    days = sorted(by_day)
    first, last = dt.date.fromisoformat(days[0]), dt.date.fromisoformat(days[-1])
    chosen, t = [], first
    while t <= last:
        near = [d for d in days if abs((dt.date.fromisoformat(d) - t).days) <= 2 and d not in chosen]
        if near:
            chosen.append(min(near, key=lambda d: abs((dt.date.fromisoformat(d) - t).days)))
        t += dt.timedelta(days=STEP)

    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    rows, thumbs = [], []
    for d in chosen:
        scored = []
        for p in by_day[d]:
            m, clip = grey(p["left_path"])
            scored.append((abs(m - 128) + 2000 * clip, m, clip, p))   # 1 % blown-out pixels costs 20 grey levels
        _, m, clip, p = min(scored, key=lambda s: s[0])
        counts = {}
        for side in ("left", "right"):
            r = model.predict(p[f"{side}_path"], imgsz=IMGSZ, conf=CONF, verbose=False)[0]
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            counts[side] = (int((conf >= 0.10).sum()), int((conf >= 0.25).sum()),
                            {r.names[c]: int(((cls == c) & (conf >= 0.25)).sum()) for c in set(cls.tolist())})
        rows.append(dict(day=d, left_time=p["left_time"], left_path=p["left_path"], right_path=p["right_path"],
                         mean_grey=round(m, 1), clipped=round(clip, 4),
                         left_c010=counts["left"][0], left_c025=counts["left"][1],
                         right_c010=counts["right"][0], right_c025=counts["right"][1],
                         left_classes_c025=counts["left"][2]))
        im = cv2.resize(cv2.imread(p["left_path"]), (432, 324))
        cv2.putText(im, f"{d}  {p['left_time'][11:16]}  n={counts['left'][1]}", (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        thumbs.append(im)
        print(rows[-1]["day"], rows[-1]["left_time"][11:16], "left", counts["left"][:2], "right", counts["right"][:2],
              counts["left"][2])

    with open(os.path.join(C.RES_DIR, "label_sample.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    while len(thumbs) % 5:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i + 5]) for i in range(0, len(thumbs), 5)])
    out = os.path.join(sheet_dir, "label_sample_sheet.jpg")
    cv2.imwrite(out, sheet)
    n10 = sum(r["left_c010"] + r["right_c010"] for r in rows)
    n25 = sum(r["left_c025"] + r["right_c025"] for r in rows)
    print(f"{len(rows)} days, {2 * len(rows)} images; YOLO boxes on both cameras: {n25} at conf 0.25, {n10} at 0.10")
    print("sheet:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RES_DIR)
