"""Step 3 (pre-registration): eyeball DVOL vs realised vol before any regression.

Two-panel figure per currency:
  top   - DVOL[t] (implied) and the forward realised vol it is trying to forecast
  bottom- the ex-post VRP = DVOL - RV_fwd, with its mean line

Saves to paper/figures/ so the .gitignore figure exception keeps them tracked.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from crypto_vrp import plotstyle

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
P = plotstyle.PALETTE


def plot(cur):
    df = pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % cur),
                     index_col=0, parse_dates=True)
    f = df.dropna(subset=["dvol", "rv_fwd"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   height_ratios=[2, 1])
    ax1.plot(f.index, f["dvol"], color=P["implied"], label="DVOL (implied, 30d)")
    ax1.plot(f.index, f["rv_fwd"], color=P["realised"], lw=1.2,
             label="realised vol, [t, t+30]")
    ax1.set_ylabel("annualised vol (pts)")
    ax1.set_title("%s: implied vs subsequent realised volatility" % cur.upper())
    ax1.legend(loc="upper right")

    ax2.fill_between(f.index, f["vrp"], 0, where=f["vrp"] >= 0,
                     color=P["vrp"], alpha=0.5, linewidth=0)
    ax2.fill_between(f.index, f["vrp"], 0, where=f["vrp"] < 0,
                     color=P["implied"], alpha=0.5, linewidth=0)
    ax2.axhline(f["vrp"].mean(), color=P["neutral"], ls="--", lw=1,
                label="mean = %.1f" % f["vrp"].mean())
    ax2.axhline(0, color=P["ref"], lw=0.8)
    ax2.set_ylabel("VRP (pts)")
    ax2.set_xlabel("date")
    ax2.legend(loc="upper right")

    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "implied_vs_realised_%s.png" % cur)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    plotstyle.apply()
    for cur in ("btc", "eth"):
        plot(cur)


if __name__ == "__main__":
    main()
