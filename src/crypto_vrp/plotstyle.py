"""Shared matplotlib style for paper figures.

Call apply() at the top of any experiment that saves a figure so figures stay
visually consistent across the paper.
"""

import matplotlib

PALETTE = {
    "btc": "#d98c21",
    "eth": "#2469b3",
    "implied": "#c23b22",
    "realised": "#1b7a5a",
    "vrp": "#6a51a3",
    "neutral": "#666666",
    "ref": "#999999",
}


def apply():
    matplotlib.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
        "errorbar.capsize": 2,
    })
