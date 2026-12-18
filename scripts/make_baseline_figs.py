#!/usr/bin/env python3
"""Figures 6-8 and the baseline tables from results/baselines/*.csv.

Fig. 7  fruit counted by the detector per left image (daily median of daytime frames), per ripeness class
Fig. 8  growth curves: daily median stereo diameter of linked fruit with >= 5 days of reliable sizes
Fig. 9  single-view and fixed-distance sizes against the stereo size
Writes results/baselines/BASELINES.md with Table 4 (board) and Table 5 (single view) as Markdown.
"""
import csv
import datetime as dt
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402
import fig_common as C  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CONF = 0.25
CLS = [("unripe", "Unripe", "#009E73"), ("semi-ripe", "Semi-ripe", "#E69F00"), ("fully-ripe", "Fully ripe", "#D55E00")]
SESSIONS = [("26 Dec 2025 – 26 Mar 2026", lambda p: p.startswith("dec_mar")),
            ("6 Oct – 25 Nov 2026", lambda p: not p.startswith("dec_mar"))]


def day(t):
    return dt.datetime.strptime(t[:10], "%Y-%m-%d")


def axes_clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=C.GRID, lw=0.5)
    ax.set_axisbelow(True)


def fig6():
    meta = {B.key(r): r for r in B.release_pairs()}
    frames = {r["key"]: r for r in B.read_csv("pairs_done.csv") if r["ok"] == "1"}
    cnt = defaultdict(lambda: defaultdict(int))
    for d in B.read_csv("detections.csv"):
        if d["cam"] == "L" and float(d["conf"]) >= CONF:
            cnt[d["key"]][d["cls"]] += 1
    daily = defaultdict(lambda: defaultdict(list))
    for k in frames:
        r = meta.get(k)
        if r is None or not (9 <= r["hour"] <= 16) or r["washed_out"]:
            continue
        sess = 0 if r["period"].startswith("dec_mar") else 1
        for c, _, _ in CLS:
            daily[(sess, day(r["left_time"]))][c].append(cnt[k][c])
    C.style()
    fig, axs = plt.subplots(1, 2, figsize=(C.FULL_W, 2.4), gridspec_kw=dict(width_ratios=[3, 1.3]), sharey=True)
    for i, (ax, (title, _)) in enumerate(zip(axs, SESSIONS)):
        days = sorted(d for s, d in daily if s == i)
        for c, lab, col in CLS:
            y = [np.median(daily[(i, d)][c]) for d in days]
            xs, ys = [], []                       # break the line where days are missing (> 2 days)
            for j, d in enumerate(days):
                if j and (d - days[j - 1]).days > 2:
                    xs.append(d); ys.append(np.nan)
                xs.append(d); ys.append(y[j])
            ax.plot(xs, ys, color=col, lw=1.2, marker="o", ms=2.5, label=lab)
        ax.set_title(title, fontsize=8, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{mdates.num2date(v).day} {mdates.num2date(v):%b}"))
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
        axes_clean(ax)
    axs[0].set_ylabel("Detector boxes per left image\n(daily median, 09:00–16:59)")
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    C.save(fig, "fig7_counts")
    plt.close(fig)


def fig7():
    g = B.read_csv("growth_daily.csv")
    summ = {r["track"]: r for r in B.read_csv("track_summary.csv")}
    keep = {t for t, r in summ.items() if int(r["good_days"]) >= 5}
    per = defaultdict(list)
    for r in g:
        if r["track"] in keep and r["diameter_mm"]:          # growth_daily already uses plausible sizes only
            per[r["track"]].append((day(r["day"]), float(r["diameter_mm"])))
    C.style()
    fig, axs = plt.subplots(1, 2, figsize=(C.FULL_W, 2.4), gridspec_kw=dict(width_ratios=[3, 1.3]), sharey=True)
    n = [0, 0]
    for t, v in per.items():
        i = 0 if summ[t]["period"].startswith("dec_mar") else 1
        v.sort()
        axs[i].plot([a for a, _ in v], [b for _, b in v], color=C.BLUE, lw=0.8, alpha=0.6, marker="o", ms=1.8)
        n[i] += 1
    for ax, (title, _), k in zip(axs, SESSIONS, n):
        ax.set_title(f"{title}: {k} tracks", fontsize=8, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{mdates.num2date(v).day} {mdates.num2date(v):%b}"))
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
        axes_clean(ax)
    axs[0].set_ylabel("Stereo diameter (mm)\n(daily median per track)")
    fig.tight_layout()
    C.save(fig, "fig8_growth")
    plt.close(fig)


def fig8():
    rows = B.read_csv("mono_fruit_plausible.csv")
    panels = [("fixed_mm", "Fixed distance"), ("dav2_mm", "Depth Anything V2"),
              ("pro_true_f_mm", "Depth Pro (true f)"), ("fs_mm", "FoundationStereo")]
    C.style()
    fig, axs = plt.subplots(1, 4, figsize=(C.FULL_W, 2.1), sharex=True, sharey=True)
    lim = (0, 100)          # stereo sizes are limited to 10-100 mm; points above the top are clipped to it
    for ax, (k, title) in zip(axs, panels):
        for dflag, col, lab in (("1", C.BLUE, "Day"), ("0", C.VERMILLION, "Night")):
            sel = [r for r in rows if r["day"] == dflag and r[k] not in ("", "nan")]
            ax.scatter([float(r["stereo_mm"]) for r in sel], [min(float(r[k]), 99.0) for r in sel], s=5, color=col, lw=0,
                       alpha=0.7, label=lab)
        ax.plot(lim, lim, color=C.MUTED, lw=0.6, ls="--")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_xlabel("Stereo diameter (mm)")
        axes_clean(ax)
    axs[0].set_ylabel("Diameter (mm)")
    axs[0].legend(frameon=False, loc="upper left", markerscale=2)
    fig.tight_layout()
    C.save(fig, "fig9_single_view")
    plt.close(fig)


def md_table(rows, cols):
    out = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r[k]) for _, k in cols) + " |")
    return "\n".join(out)


def tables():
    parts = []
    b = B.read_csv("board_stereo_summary.csv")
    parts.append("## Table 4: stereo matching on the wall board\n\n" + md_table(b, [
        ("Method", "method"), ("Light", "when"), ("Pairs", "pairs"), ("EPE (px, median)", "epe_px"),
        (">1 px (%)", "bad1_pct"), (">3 px (%)", "bad3_pct"), ("Square (mm, true 28)", "square_mm"),
        ("Square error (%)", "square_err_pct"), ("Flatness RMS (mm)", "flat_rms_mm"),
        ("Valid on board (%)", "board_valid_pct")]))
    m = B.read_csv("mono_summary.csv")
    parts.append("## Table 5: fruit size from one camera against stereo\n\n" + md_table(m, [
        ("Method", "method"), ("Light", "when"), ("Fruit", "fruit"), ("Images", "images"),
        ("Median abs. error (%)", "median_abs_err_pct"), ("Median bias (%)", "bias_pct"),
        ("Within 10 % (%)", "within_10pct"), ("Spearman", "spearman")]))
    c = B.read_csv("checks.csv")
    parts.append("## Label-free checks of detection, sizing and linking\n\n" + md_table(c, [("Check", "check"),
                                                                                             ("Value", "value")]))
    open(os.path.join(B.OUT, "tables.md"), "w", encoding="utf-8").write("\n\n".join(parts) + "\n")
    print("wrote tables.md")


if __name__ == "__main__":
    which = sys.argv[1:] or ["6", "7", "8", "t"]
    for w in which:
        {"6": fig6, "7": fig7, "8": fig8, "t": tables}[w]()
