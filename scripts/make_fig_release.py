#!/usr/bin/env python3
"""Fig. 1 of the paper: released stereo pairs per day in all three sessions, with camera periods and capture phases.

Input: results/release_per_day.csv (scripts/release_summary.py), results/camera_periods.csv, results/pairs.csv
(phases, via make_fig_coverage.phases). Panel widths are proportional to each session's calendar span.
Dotted lines mark the start of a new camera period (the rig was bumped or remounted; results/camera_periods.csv).
Output: figures/fig_release.pdf (+ _preview.png).
"""
import csv
import datetime as dt
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402
from make_fig_coverage import phases  # noqa: E402

D = dt.date.fromisoformat
SPANS = [("dec_mar", D("2025-12-26"), D("2026-03-26"), "26 Dec 2025 – 26 Mar 2026"),
         ("oct_week", D("2026-10-06"), D("2026-10-13"), "6–13 Oct 2026"),
         ("autumn", D("2026-10-26"), D("2026-11-25"), "26 Oct – 25 Nov 2026")]


def main():
    C.style()
    rows = list(csv.DictReader(open(os.path.join(C.RES_DIR, "release_per_day.csv"), encoding="utf-8")))
    per = list(csv.DictReader(open(os.path.join(C.RES_DIR, "camera_periods.csv"), encoding="utf-8")))
    widths = [(b - a).days + 1.6 for _, a, b, _ in SPANS]
    fig = plt.figure(figsize=(C.FULL_W, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=widths, left=0.075, right=0.995, bottom=0.14, top=0.8, wspace=0.06)
    ymax = 165
    for i, (s, a, b, title) in enumerate(SPANS):
        ax = fig.add_subplot(gs[0, i])
        sr = [r for r in rows if r["session"] == s]
        x = [mdates.date2num(D(r["date"])) for r in sr]
        y = [int(r["pairs"]) for r in sr]
        ax.bar(x, y, width=0.82, color=C.BLUE, edgecolor="white", linewidth=0.25)
        for p in per:
            if p["source"] == s and p["period"] != s + "_p1":
                t = mdates.datestr2num(p["starts"])
                ax.axvline(t, color=C.MUTED, lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
        ax.set_xlim(mdates.date2num(a) - 0.8, mdates.date2num(b) + 0.8)
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, 50, 100, 150])
        ax.yaxis.grid(True, color=C.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_ylabel("Released stereo pairs per day")
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b"))
            for a2, b2, lab in [(D("2026-02-05"), D("2026-02-18"), "no data"), (D("2026-02-26"), D("2026-03-05"),
                                                                                  "no\ndata")]:
                ax.text(mdates.date2num(a2 + (b2 - a2) / 2) + 0.5, 4, lab, fontsize=6.3, color=C.MUTED,
                        ha="center", va="bottom", linespacing=1.0)
        else:
            ax.tick_params(axis="y", labelleft=False)
            ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15] if s == "autumn" else [9]))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(
                lambda v, _: (lambda d: f"{d.day} {d:%b}")(mdates.num2date(v))))
        n = sum(y)
        ax.text(0.0 if i else 0.0, -0.2, "", transform=ax.transAxes)
        lab = title if s != "oct_week" else "Oct\nweek"
        ax.text(0.02 if i == 0 else 0.5 if s == "oct_week" else 0.03, 1.0 if i else 0.99,
                f"{lab}\n{n:,} pairs", transform=ax.transAxes, ha="center" if s == "oct_week" else "left",
                va="bottom" if i else "top", fontsize=6.8, color=C.INK, linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.6) if i == 0 else None, zorder=5)
        if i == 0:
            top = ax.inset_axes([0, 1.02, 1, 0.13], sharex=ax)
            top.axis("off")
            top.set_ylim(0, 1)
            yy = 0.25
            top.text(mdates.date2num(a) - 1.0, yy + 0.3, "Pairs per\n30 min", fontsize=6.3, color=C.MUTED,
                     ha="right", va="center", linespacing=1.0)
            for p0, p1, lab in phases():
                lab = lab.split()[0]
                p0 = max(mdates.date2num(p0), mdates.date2num(a))
                p1 = mdates.date2num(p1)
                top.plot([p0 + 0.2, p1 - 0.2], [yy, yy], color=C.MUTED, lw=0.7)
                for e in (p0 + 0.2, p1 - 0.2):
                    top.plot([e, e], [yy - 0.15, yy + 0.15], color=C.MUTED, lw=0.7)
                top.text((p0 + p1) / 2, yy + 0.22, lab, fontsize=6.3, color=C.INK, ha="center", va="bottom")
    C.save(fig, "fig_release")


if __name__ == "__main__":
    main()
