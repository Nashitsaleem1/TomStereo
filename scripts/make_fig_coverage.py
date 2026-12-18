#!/usr/bin/env python3
"""Figure: stereo pairs per day over the whole capture, 19 Dec 2025 to 26 Mar 2026.

Input: results/coverage_per_day.csv and results/pairs.csv (scripts/scan_archive.py).
Bars: pairs with both frames usable, and pairs where one frame is empty or truncated, stacked.
Above the plot: the capture phases, with dates taken from pairs.csv (printed to stdout).
The y-axis is capped; a bar above the cap is cut and labelled with its value (19 Dec, rapid test captures).
Output: figures/fig_coverage.pdf (+ _preview.png).
"""
import csv
import datetime as dt
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

CAP = 160
D = dt.date.fromisoformat


def phases():
    """One row of (start, end, label) from the pair times, so the brackets follow the data.

    Pairs per 30-min cycle: 3-shot bursts 2-15 Jan; from 6 Mar a second capture loop ran beside the first
    (gaps alternate 12 and 18 min, each loop has its own counter), so 2 per 30 min.
    """
    rows = list(csv.DictReader(open(os.path.join(C.RES_DIR, "pairs.csv"), encoding="utf-8")))
    t = lambda r: dt.datetime.fromisoformat(r["left_time"])
    first = min(t(r) for r in rows)
    last = max(t(r) for r in rows)
    main0 = min(t(r) for r in rows if r["source"] == "main")
    burst_end = max(t(r) for r in rows if r["shot"] == "2")
    loop2 = dt.datetime(2026, 3, 6)
    out = [(first, main0, "1 per 30 min"), (main0, burst_end, "3 per 30 min"), (burst_end, loop2, "1 per 30 min"),
           (loop2, last, "2 per 30 min")]
    for a, b, lab in out:
        print(f"{lab:<24} {a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M}")
    return out


def main():
    C.style()
    rows = list(csv.DictReader(open(os.path.join(C.RES_DIR, "coverage_per_day.csv"), encoding="utf-8")))
    days = [D(r["date"]) for r in rows]
    good = [int(r["intact"]) for r in rows]
    bad = [int(r["damaged"]) for r in rows]

    fig = plt.figure(figsize=(C.FULL_W, 2.2))
    ax = fig.add_axes([0.115, 0.145, 0.875, 0.7])
    x = mdates.date2num(days)
    kw = dict(width=0.82, edgecolor="white", linewidth=0.25)
    ax.bar(x, [min(g, CAP) for g in good], color=C.BLUE, label="Both frames usable", **kw)
    ax.bar(x, [min(b, max(CAP - g, 0)) for g, b in zip(good, bad)], bottom=[min(g, CAP) for g in good],
           color=C.VERMILLION, label="One frame empty or truncated", **kw)
    for d, g, b in zip(x, good, bad):
        if g + b > CAP:
            ax.text(d + 0.9, CAP - 4, f"{g + b}", fontsize=6.5, color=C.MUTED, ha="left", va="top")
            ax.plot([d - 0.6, d + 0.6], [CAP - 7, CAP - 3], color="white", lw=1.6, solid_capstyle="butt")

    for a, b, lab in [(D("2026-02-05"), D("2026-02-18"), "13-day\ngap"), (D("2026-02-26"), D("2026-03-05"), "7-day\ngap")]:
        ax.text(mdates.date2num(a + (b - a) / 2) + 0.5, 6, lab, fontsize=6.5, color=C.MUTED, ha="center", va="bottom",
                linespacing=1.1)

    ax.set_xlim(mdates.date2num(days[0]) - 0.8, mdates.date2num(days[-1]) + 0.8)
    ax.set_ylim(0, CAP)
    ax.set_yticks([0, 50, 100, 150])
    ax.yaxis.grid(True, color=C.GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("Stereo pairs per day")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b %Y"))
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.985), frameon=False, handlelength=1.0, handleheight=0.8,
              borderaxespad=0.2)

    # capture phases above the plot
    top = ax.inset_axes([0, 1.03, 1, 0.16], sharex=ax)
    top.axis("off")
    top.set_ylim(0, 1)
    x0 = ax.get_xlim()[0]
    y = 0.3
    top.text(x0 - 1.0, y + 0.1, "Pairs per cycle", fontsize=6.8, color=C.MUTED, ha="right", va="center")
    for a, b, lab in phases():
        a, b = mdates.date2num(a), mdates.date2num(b)
        top.plot([a + 0.2, b - 0.2], [y, y], color=C.MUTED, lw=0.7)
        for e in (a + 0.2, b - 0.2):
            top.plot([e, e], [y - 0.15, y + 0.15], color=C.MUTED, lw=0.7)
        top.text((a + b) / 2, y + 0.22, lab, fontsize=6.8, color=C.INK, ha="center", va="bottom")
    C.save(fig, "fig_coverage")


if __name__ == "__main__":
    main()
