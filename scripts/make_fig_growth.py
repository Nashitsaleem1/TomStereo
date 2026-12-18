#!/usr/bin/env python3
"""Figure: one truss over January and February 2026, left camera (cam0). Crop and resize only.

(a) A full left-camera frame with the crop box, so the reader sees where the truss is.
(b) The truss on each day the author marked good in results/growth_picks.json (copied on 2026-11-08 from
    Confrance/results/growth_picks.json, made with Confrance/scripts/pick_growth_frames.py), up to the end
    of February. The March picks show a different part of the plants after the view shifted, so they are left out.
Output: figures/fig_growth.pdf (+ _preview.png), and the source file of every panel to stdout.
"""
import csv
import datetime as dt
import json
import os
import sys

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

CAM0 = os.path.join(C.TL, "cam0")
LAST_DAY = "2026-02-28"
CONTEXT_DAY = "2026-01-28"   # full frame shown in (a)
PER_ROW = 5
GAP = 0.04                   # inches
BOX = "#F0E442"


def load(name, crop=None):
    im = cv2.imread(os.path.join(CAM0, name))
    assert im is not None, name
    if crop:
        x0, y0, x1, y1 = crop
        im = im[y0:y1, x0:x1]
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def label(ax, text, size=6.8):
    ax.text(0.03, 0.96, text, transform=ax.transAxes, ha="left", va="top", fontsize=size,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))


def main():
    C.style()
    with open(os.path.join(C.RES_DIR, "growth_picks.json"), encoding="utf-8") as f:
        picks = {d: a for d, a in json.load(f)["answers"].items() if a["good"] and d <= LAST_DAY}
    # never show a frame that is not in the release (removed for privacy/exposure, results/person_frames.csv)
    removed = {os.path.basename(r["path"]) for r in csv.DictReader(open(os.path.join(C.RES_DIR, "person_frames.csv"),
                                                                       encoding="utf-8"))}
    dropped = [d for d, a in picks.items() if os.path.basename(a["file"]).replace("_s1", "") in removed
               or os.path.basename(a["file"]) in removed]
    for d in dropped:
        print("left out (removed from the release):", picks.pop(d)["file"])
    days = sorted(picks)
    crop = picks[days[0]]["crop"]
    assert all(picks[d]["crop"] == crop for d in days), "all panels must share one crop"

    full = load(picks[CONTEXT_DAY]["file"])
    fa = full.shape[1] / full.shape[0]
    ca = (crop[2] - crop[0]) / (crop[3] - crop[1])
    rows = (len(days) + PER_ROW - 1) // PER_ROW
    # solve the panel height so (a) and the grid fill the width at the same total height
    # (a) width = fa * H ; grid width = PER_ROW * ca * h + gaps, with H = rows * h + (rows - 1) * GAP
    h = (C.FULL_W - 2 * GAP - (PER_ROW - 1) * GAP - fa * (rows - 1) * GAP) / (fa * rows + PER_ROW * ca)
    H = rows * h + (rows - 1) * GAP
    W = C.FULL_W
    fig = plt.figure(figsize=(W, H))

    wa = fa * H
    ax = fig.add_axes([0, 0, wa / W, 1])
    ax.imshow(full, interpolation="bilinear", aspect="auto")
    ax.add_patch(mpatches.Rectangle((crop[0], crop[1]), crop[2] - crop[0], crop[3] - crop[1],
                                    fill=False, ec=BOX, lw=1.2))
    ax.axis("off")
    label(ax, "(a)  " + dt.date.fromisoformat(CONTEXT_DAY).strftime("%d %b %Y"))
    print("(a)", picks[CONTEXT_DAY]["file"])

    x_start = wa + 2 * GAP
    w = ca * h
    for i, d in enumerate(days):
        r, c = divmod(i, PER_ROW)
        ax = fig.add_axes([(x_start + c * (w + GAP)) / W, 1 - ((r + 1) * h + r * GAP) / H, w / W, h / H])
        ax.imshow(load(picks[d]["file"], crop), interpolation="bilinear", aspect="auto")
        ax.axis("off")
        label(ax, ("(b)  " if i == 0 else "") + dt.date.fromisoformat(d).strftime("%d %b"), 6.3)
        print("(b)", d, picks[d]["file"], crop)
    C.save(fig, "fig_growth")


if __name__ == "__main__":
    main()
