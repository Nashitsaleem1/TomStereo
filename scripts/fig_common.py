"""Shared style for the data-paper figures (Scientific Data: up to 180 mm wide, so 7.0 in for full width)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.normpath(os.path.join(HERE, "..", "figures"))
RES_DIR = os.path.normpath(os.path.join(HERE, "..", "results"))
FULL_W = 7.0   # inches
TL = r"E:\Masters AI GTU\Project\Nashit Work\upload_img_to_drive\images"

# Okabe-Ito; checked with the dataviz validate_palette.js (light mode, all checks pass)
BLUE = "#0072B2"
VERMILLION = "#D55E00"
INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e3e3e3"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 0,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf = os.path.join(FIG_DIR, name + ".pdf")
    fig.savefig(pdf)
    fig.savefig(os.path.join(FIG_DIR, name + "_preview.png"), dpi=200)
    print("wrote", pdf)
