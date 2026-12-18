#!/usr/bin/env python3
"""Calibration figure: row alignment and baseline per camera period (all 24 periods).

Input: results/calib/table3_calibration.csv (scripts/calib_finalize.py).
(a) Vertical offset between matching points after rectification and the per-pair row correction, on the test half of
    the pairs (the pose is fitted on the other half; each test pair's own row shift and roll are removed first):
    median (dot) and 90th percentile (end of line); open square = a period tested on its single fitted pair;
    diamonds = the wall-board corners (not used in the pose fit).
(b) Disparity offset per period (calib_finalize.py): Dec-Mar periods with the wall board (filled; baseline fixed at the
    188.8 mm of calib_scale_check.py), periods that take delta/f from those periods (open), and the October week and
    autumn, where no offset could be estimated (grey cross at 0).
Output: figures/fig_calib.pdf (+ _preview.png).
"""
import csv
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

SESS = [("dec_mar", "26 Dec 2025 – 26 Mar 2026"), ("oct_week", "Oct week"), ("autumn", "26 Oct – 25 Nov")]


def f(v):
    return float(v) if v not in ("", None) else None


def main():
    C.style()
    rows = list(csv.DictReader(open(os.path.join(C.RES_DIR, "calib", "table3_calibration.csv"), encoding="utf-8")))
    x = list(range(len(rows)))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(C.FULL_W, 3.6), sharex=True,
                                 gridspec_kw=dict(hspace=0.12, left=0.085, right=0.99, top=0.9, bottom=0.12))
    for i, r in enumerate(rows):
        med, p90 = f(r["held_out_row_px"]), f(r["held_out_row_p90"])
        if med is not None:
            a1.plot([i, i], [med, p90], color=C.BLUE, lw=1.0, solid_capstyle="round")
            single = "single pair" in r.get("note", "")
            a1.plot(i, med, "s" if single else "o", ms=4.2, mfc="white" if single else C.BLUE, mec=C.BLUE,
                    mew=0.9 if single else 0.6, zorder=3)
        b = f(r["board_row_px"])
        if b is not None:
            a1.plot(i + 0.28, b, "D", ms=3.8, color=C.VERMILLION, mec="white", mew=0.5, zorder=3)
    a1.plot([], [], "o-", color=C.BLUE, ms=4, label="Test-half matches: median (dot) to 90th percentile")
    a1.plot([], [], "D", color=C.VERMILLION, ms=3.8, ls="none", label="Wall-board corners: median")
    a1.set_ylabel("Row offset after\ncorrection (px)")
    a1.set_ylim(0, 10.5)
    a1.legend(loc="upper left", frameon=False, ncol=1, borderaxespad=0.1)

    for i, r in enumerate(rows):
        off, src = f(r["disparity_offset_px"]), r["scale_source"]
        if src == "board+baseline":
            a2.plot(i, off, "o", ms=4.6, color=C.BLUE, mec="white", mew=0.6)
        elif src in ("median offset", "neighbour"):
            a2.plot(i, off, "o", ms=4.4, mfc="white", mec=C.BLUE, mew=1.0)
        else:
            a2.plot(i, 0, "x", ms=4.4, color=C.MUTED, mew=1.0)
    a2.plot([], [], "o", ms=4.6, color=C.BLUE, label="From the wall board")
    a2.plot([], [], "o", ms=4.4, mfc="white", mec=C.BLUE, label="Transferred from board periods")
    a2.plot([], [], "x", ms=4.4, color=C.MUTED, label="Not estimated (0)")
    a2.set_ylabel("Disparity offset (px)")
    a2.set_ylim(-22, 75)
    a2.set_yticks([0, 20, 40, 60])
    lg = a2.legend(loc="lower left", frameon=True, ncol=3, borderaxespad=0.1, framealpha=1, edgecolor="none",
                   fontsize=6.8)
    lg.set_zorder(10)

    for ax, lab in ((a1, "a"), (a2, "b")):
        ax.text(-0.075, 1.0, lab, transform=ax.transAxes, fontweight="bold", fontsize=9, va="top", ha="left")
    for ax in (a1, a2):
        ax.yaxis.grid(True, color=C.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a2.set_xticks(x)
    a2.set_xticklabels([r["period"].rsplit("_p", 1)[1] for r in rows])
    a2.set_xlabel("Camera period")
    a2.set_xlim(-0.7, len(rows) - 0.3)
    starts = {}
    for i, r in enumerate(rows):
        starts.setdefault(r["period"].rsplit("_p", 1)[0], []).append(i)
    for s, lab in SESS:
        ii = starts[s]
        a1.text((ii[0] + ii[-1]) / 2, 1.04, lab, transform=a1.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.2, color=C.INK)
        if ii[0] > 0:
            for ax in (a1, a2):
                ax.axvline(ii[0] - 0.5, color=C.MUTED, lw=0.6)
    C.save(fig, "fig_calib")


if __name__ == "__main__":
    main()
