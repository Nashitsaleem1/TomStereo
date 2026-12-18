#!/usr/bin/env python3
"""Figure: one stereo pair, and one day of the left camera. No processing except resize.

(a, b) Left and right frames of one pair (14 Mar 2026, 13:59; the right camera fires about 9 s later).
(c) The left camera through the same day, the usable shot-1 frame nearest each target time. Shows lamp-lit
    night frames, an over-exposed morning frame and daylight frames as they are in the archive.
Frames come from results/pairs.csv (scripts/scan_archive.py), usable pairs only.
Output: figures/fig_day.pdf (+ _preview.png), and the source file of every panel to stdout.
"""
import csv
import datetime as dt
import os
import sys

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

DAY = "2026-03-14"
PAIR_TIME = "13:59"
TIMES = ["03:00", "09:00", "12:00", "16:00", "19:00", "22:00"]
GAP = 0.05  # inches


def nearest(pairs, hhmm):
    t = dt.datetime.fromisoformat(f"{DAY} {hhmm}:00")
    return min(pairs, key=lambda p: abs((dt.datetime.fromisoformat(p["left_time"]) - t).total_seconds()))


def show(fig, rect, path, text):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    ax = fig.add_axes(rect)
    ax.imshow(im, interpolation="bilinear", aspect="auto")
    ax.axis("off")
    ax.text(0.02, 0.96, text, transform=ax.transAxes, ha="left", va="top", fontsize=6.8,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    print(text, "|", path)


def main():
    C.style()
    import bl_common as B                              # released pairs only (no frame removed for privacy/exposure)
    rel = {os.path.basename(r["left_path"]) for r in B.release_pairs()}
    pairs = [p for p in csv.DictReader(open(os.path.join(C.RES_DIR, "pairs.csv"), encoding="utf-8"))
             if os.path.basename(p["left_path"]) in rel]
    pairs = [p for p in pairs
             if p["left_time"].startswith(DAY) and p["left_intact"] == "1" and p["right_intact"] == "1"
             and p["shot"] == "1"]
    W = C.FULL_W
    a = 2592 / 1944
    w1 = (W - GAP) / 2
    h1 = w1 / a
    n = len(TIMES)
    w2 = (W - GAP * (n - 1)) / n
    h2 = w2 / a
    H = h1 + 1.5 * GAP + h2
    fig = plt.figure(figsize=(W, H))

    p = nearest(pairs, PAIR_TIME)
    lag = int(p["lag_s"])
    show(fig, [0, (H - h1) / H, w1 / W, h1 / H], p["left_path"], f"(a)  Left camera, {p['left_time'][11:16]}")
    show(fig, [(w1 + GAP) / W, (H - h1) / H, w1 / W, h1 / H], p["right_path"],
         f"(b)  Right camera, {lag} s later")
    for i, hhmm in enumerate(TIMES):
        q = nearest(pairs, hhmm)
        show(fig, [i * (w2 + GAP) / W, 0, w2 / W, h2 / H], q["left_path"],
             ("(c)  " if i == 0 else "") + q["left_time"][11:16])
    C.save(fig, "fig_day")


if __name__ == "__main__":
    main()
