"""Crash decomposition and subsample stability for the short-variance premium.

Replaces the broken drawdown-from-ATH conditioner (which labelled most of crypto
history "in drawdown") with:
  1. in-window crash split  - did a <=-10% spot day land during the holding month?
  2. entry-time DVOL regime  - is the carry concentrated in expensive-vol entries?
  3. subsample stability     - 2021-22 (boom/crash) vs 2023-26 (calmer), Sharpe CIs

The crash-compensation signature: premium positive in no-crash windows, given
back in crash windows; and a Sharpe that does not survive into the late sample.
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
    g = strategy.monthly_grid(panel)
    close = data.load_klines(sym)["close"]

    print("=" * 70)
    print("%s  (non-overlapping monthly, n=%d)" % (cur.upper(), len(g)))

    crash, _ = strategy.window_crash_indicator(g.index, close)
    cs = strategy.split_by_mask(panel, crash)
    print("  1. In-window crash split (a <=-10%% spot day during the held month):")
    print("     %-10s n=%2d  mean(var)=%+.4f  mean(vol)=%+.2f  Sharpe=%+.2f  hit=%.0f%%"
          % ("no crash", cs["false"]["n"], cs["false"]["mean_var"],
             cs["false"]["mean_vol"], cs["false"]["sharpe_var"], 100 * cs["false"]["hit"]))
    print("     %-10s n=%2d  mean(var)=%+.4f  mean(vol)=%+.2f  Sharpe=%+.2f  hit=%.0f%%"
          % ("crash", cs["true"]["n"], cs["true"]["mean_var"],
             cs["true"]["mean_vol"], cs["true"]["sharpe_var"], 100 * cs["true"]["hit"]))

    vr = strategy.vol_regime_split(panel)
    print("  2. Entry-time DVOL regime (tercile):")
    for lab in ("low", "mid", "high"):
        r = vr[lab]
        print("     %-5s DVOL~%5.1f  n=%2d  mean(var)=%+.4f  mean(vol)=%+.2f  Sharpe=%+.2f"
              % (lab, r["mean_dvol"], r["n"], r["mean_var"], r["mean_vol"], r["sharpe_var"]))

    ss = strategy.subsample(panel)
    print("  3. Subsample stability (cutoff 2023-01-01), Sharpe 95%% bootstrap CI:")
    for lab in ("early", "late"):
        s = ss[lab]
        print("     %-6s n=%2d  mean=%+.4f  Sharpe=%+.2f [%.2f, %.2f]  worst=%.4f  hit=%.0f%%"
              % (lab, s["n"], s["mean"], s["sharpe_ann"], s["sharpe_lo"],
                 s["sharpe_hi"], s["worst_period"], 100 * s["hit"]))
    return cur, cs


def plot_crash_decomp(panels):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [c.upper() for c, _ in panels]
    x = range(len(labels))
    nocrash = [cs["false"]["mean_var"] for _, cs in panels]
    crash = [cs["true"]["mean_var"] for _, cs in panels]
    ax.bar([i - 0.2 for i in x], nocrash, 0.4, color=P["realised"], label="no-crash month")
    ax.bar([i + 0.2 for i in x], crash, 0.4, color=P["implied"], label="crash month")
    ax.axhline(0, color=P["ref"], lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean short-variance P&L (ann. var units)")
    ax.set_title("Crash months: ETH gives the premium back, BTC largely holds it")
    ax.legend()
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "crash_decomposition.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    plotstyle.apply()
    panels = [report(cur, sym) for cur, sym in PAIRS.items()]
    plot_crash_decomp(panels)


if __name__ == "__main__":
    main()
