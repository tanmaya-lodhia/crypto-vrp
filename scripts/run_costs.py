"""Does the short-variance premium survive transaction costs?

Sweeps an entry cost (vol points) over the short-variance strategy and reports,
per currency, the full- and late-sample mean/Sharpe at each cost plus the
breakeven cost where the average premium hits zero. The decision question:
does BTC's harvestable premium survive a realistic spread, and how much further
does ETH (already marginal) deteriorate?

Measured live ATM round-trip spreads (measure_spread.py): BTC ~0.8, ETH ~2.0
vol pts. The entry haircut is one side of that, but a full strip / thin early
book widens it, so we sweep 0 -> 4 vol pts and mark the measured anchor.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from crypto_vrp import plotstyle, strategy

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
P = plotstyle.PALETTE
COSTS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
ANCHOR = {"btc": 0.8, "eth": 2.0}  # measured ATM round-trip, vol pts


def load_panel(cur):
    return pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % cur),
                       index_col=0, parse_dates=True)


def report(cur):
    panel = load_panel(cur)
    print("=" * 72)
    print("%s short-variance after entry cost (vol pts)" % cur.upper())
    print("  cost  full_mean full_Sh   late_mean late_Sh  late_Sh_CI")
    curve = []
    for c in COSTS:
        s = strategy.after_cost_stats(panel, c)
        curve.append((c, s["full_sharpe"], s["late_sharpe"]))
        print("  %4.1f   %+.4f   %+.2f     %+.4f   %+.2f   [%+.2f, %+.2f]"
              % (c, s["full_mean"], s["full_sharpe"], s["late_mean"],
                 s["late_sharpe"], s["late_sharpe_lo"], s["late_sharpe_hi"]))
    be_full = strategy.breakeven_cost(panel, "full")
    be_late = strategy.breakeven_cost(panel, "late")
    print("  breakeven entry cost (mean P&L = 0):  full=%.1f  late=%.1f vol pts"
          % (be_full, be_late))
    print("  measured ATM round-trip spread anchor: %.1f vol pts" % ANCHOR[cur])
    return cur, curve, be_late


def plot(curves):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for cur, curve, _ in curves:
        c, _full, late = zip(*curve)
        ax.plot(c, late, color=P[cur], marker="o", ms=4, label="%s late-sample Sharpe" % cur.upper())
        ax.axvline(ANCHOR[cur], color=P[cur], ls=":", lw=1, alpha=0.7)
    ax.axhline(0, color=P["ref"], lw=0.8)
    ax.set_xlabel("entry cost (vol points)")
    ax.set_ylabel("late-sample annualised Sharpe")
    ax.set_title("Short-variance Sharpe vs entry cost (dotted = measured ATM spread)")
    ax.legend()
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "cost_sensitivity.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    plotstyle.apply()
    curves = [report(cur) for cur in ("btc", "eth")]
    plot(curves)


if __name__ == "__main__":
    main()
