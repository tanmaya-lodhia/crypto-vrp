"""Step 5: short-variance strategy — Sharpe and worst tail drawdown together,
and the premium conditioned on spot drawdown state (harvestable vs crash comp).

Variance-swap version (option chain not required). Reports per currency and
saves a cumulative-P&L figure with the worst drawdown marked.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from crypto_vrp import data, plotstyle, strategy

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
PAIRS = {"btc": "BTCUSDT", "eth": "ETHUSDT"}
P = plotstyle.PALETTE


def load_panel(cur):
    return pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % cur),
                       index_col=0, parse_dates=True)


def report(cur, sym):
    panel = load_panel(cur)
    res = strategy.short_variance(panel)
    v, s = res["variance"], res["vol"]
    print("=" * 64)
    print("%s short-variance (non-overlapping monthly, n=%d)" % (cur.upper(), v["n"]))
    print("  VARIANCE swap  (DVOL^2 - RV^2, ann. variance units):")
    print("    mean=%+.4f  Sharpe=%+.2f  hit=%.0f%%  worst month=%.4f  maxDD=%.4f"
          % (v["mean"], v["sharpe_ann"], 100 * v["hit_rate"],
             v["worst_period"], v["worst_drawdown"]))
    print("  VOL swap       (DVOL - RV, vol points):")
    print("    mean=%+.2f  Sharpe=%+.2f  hit=%.0f%%  worst month=%.2f  maxDD=%.2f"
          % (s["mean"], s["sharpe_ann"], 100 * s["hit_rate"],
             s["worst_period"], s["worst_drawdown"]))

    # Condition on spot drawdown state at entry
    close = data.load_klines(sym)["close"]
    dd = strategy.spot_drawdown(close)
    cond = strategy.condition_on_drawdown(panel, dd, threshold=-0.20)
    print("  Conditioned on spot drawdown at entry (<= -20%%):")
    for label in ("normal", "in_drawdown"):
        c = cond[label]
        print("    %-12s n=%2d  mean(var)=%+.4f  mean(vol)=%+.2f  Sharpe(var)=%+.2f"
              % (label, c["n"], c["mean_var"], c["mean_vol"], c["sharpe_var"]))
    return cur, v


def plot_cum(panels):
    fig, ax = plt.subplots(figsize=(10, 5))
    for cur, v in panels:
        cum = v["cum"]
        ax.plot(cum.index, cum.values, color=P[cur], label="%s cum. P&L" % cur.upper())
        dd_end = (cum - cum.cummax()).idxmin()
        ax.scatter([dd_end], [cum.loc[dd_end]], color=P["implied"], zorder=5, s=30)
    ax.axhline(0, color=P["ref"], lw=0.8)
    ax.set_title("Short-variance cumulative P&L (red dot = worst drawdown trough)")
    ax.set_ylabel("cumulative P&L (ann. variance units)")
    ax.set_xlabel("entry date")
    ax.legend(loc="upper left")
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "short_variance_pnl.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    plotstyle.apply()
    panels = [report(cur, sym) for cur, sym in PAIRS.items()]
    plot_cum(panels)


if __name__ == "__main__":
    main()
