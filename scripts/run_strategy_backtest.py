"""Backtest the *deployable* strategy: regime timing (clean) + modelled condor.

Two things the paper did not test:
  1. Regime timing -- going FLAT when DVOL is not elevated. Tested cleanly here
     with a POINT-IN-TIME rolling top-tercile threshold (only past data, no
     look-ahead, the same rule signal.py uses live), so it is not an in-sample
     threshold cheat. Applied to the existing variance-swap and delta-hedged
     straddle monthly P&L; no new option pricing, no modelling caveat.
  2. The defined-risk iron condor. This needs strike-resolved option prices that
     do not exist for free historically, so it is *modelled* (Black-Scholes off
     DVOL with a put-skew assumption). Suggestive, not a clean backtest; we also
     show the result's sensitivity to the skew assumption.

BTC only (the deployable asset). Deployed Sharpe counts FLAT months as zero P&L
(capital sits idle), which is the honest figure; we also report the conditional
Sharpe over traded months.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crypto_vrp import data, options, plotstyle, rv, strategy

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
P = plotstyle.PALETTE
SYM, CUR = "BTCUSDT", "btc"
LOOKBACK, Q = 504, 0.66       # point-in-time top-tercile regime threshold
HORIZON = 30


def deployed_stats(pnl, mask):
    """Stats treating FLAT (masked-out) months as zero P&L -- the deployed view."""
    deployed = pnl.where(mask, 0.0)
    sd = deployed.std(ddof=1)
    sharpe = (deployed.mean() / sd) * np.sqrt(12) if sd > 0 else np.nan
    traded = pnl[mask]
    sdc = traded.std(ddof=1)
    sharpe_c = (traded.mean() / sdc) * np.sqrt(12) if len(traded) > 1 and sdc > 0 else np.nan
    cum = deployed.cumsum()
    dd = (cum - cum.cummax()).min()
    return {
        "n_traded": int(mask.sum()), "n_total": int(len(pnl)),
        "mean": float(deployed.mean()), "sharpe": sharpe,
        "sharpe_traded": sharpe_c, "maxdd": float(dd),
        "worst": float(traded.min()) if len(traded) else np.nan,
        "cum": cum,
    }


def build():
    panel = pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % CUR),
                        index_col=0, parse_dates=True)
    g = strategy.monthly_grid(panel)
    close = data.load_klines(SYM)["close"]
    daily = close.resample("1D").last().dropna()

    # point-in-time regime threshold + carry, sampled at entries
    thresh = panel["dvol"].rolling(LOOKBACK, min_periods=120).quantile(Q)
    trail_rv = rv.realised_vol_trailing(rv.hourly_log_returns(data.load_klines(SYM)), 30)
    elevated = (g["dvol"] >= thresh.reindex(g.index)).fillna(False)
    carry_ok = (g["dvol"] > trail_rv.reindex(g.index, method="ffill")).fillna(False)
    gate = elevated & carry_ok

    # P&L series on the monthly grid
    var_pnl = ((g["dvol"] ** 2 - g["rv_fwd"] ** 2) / 1e4).rename("var")
    strad, cond = {}, {}
    for t in g.index:
        win = daily[(daily.index >= t) & (daily.index <= t + pd.Timedelta(days=HORIZON))]
        if len(win) < HORIZON * 0.8:
            continue
        sigma = g.loc[t, "dvol"] / 100.0
        strad[t] = options.hedged_short_straddle_pnl(win.values, sigma, HORIZON, tc_bps=5.0)
        cond[t] = options.iron_condor_pnl(win.values, sigma, HORIZON, skew=0.10)[0]
    strad = pd.Series(strad).reindex(g.index)
    cond = pd.Series(cond).reindex(g.index)
    return g, gate, {"variance swap": var_pnl, "straddle": strad, "iron condor": cond}


def main():
    plotstyle.apply()
    g, gate, pnls = build()
    allon = pd.Series(True, index=g.index)

    print("BTC, n=%d months, %d flagged elevated+carry (%.0f%% in market)"
          % (len(g), int(gate.sum()), 100 * gate.mean()))
    print("%-14s %-10s %6s %7s %7s %8s %8s" %
          ("strategy", "filter", "ntrade", "Sharpe", "Sh(tr)", "maxDD", "worst"))
    print("-" * 70)
    curves = {}
    for name, pnl in pnls.items():
        for label, mask in [("always-on", allon), ("regime", gate)]:
            s = deployed_stats(pnl, mask)
            print("%-14s %-10s %6d %7.2f %7.2f %8.3f %8.3f" %
                  (name, label, s["n_traded"], s["sharpe"], s["sharpe_traded"],
                   s["maxdd"], s["worst"]))
            curves[(name, label)] = s["cum"]

    # skew sensitivity for the modelled condor (gated)
    print("\nModelled-condor skew sensitivity (regime-gated):")
    daily = data.load_klines(SYM)["close"].resample("1D").last().dropna()
    for sk in (0.0, 0.10, 0.20):
        pnl = {}
        for t in g.index:
            win = daily[(daily.index >= t) & (daily.index <= t + pd.Timedelta(days=HORIZON))]
            if len(win) >= HORIZON * 0.8:
                pnl[t] = options.iron_condor_pnl(win.values, g.loc[t, "dvol"] / 100.0,
                                                 HORIZON, skew=sk)[0]
        s = deployed_stats(pd.Series(pnl).reindex(g.index), gate)
        print("  skew=%.2f  Sharpe=%.2f  mean=%+.4f  maxDD=%.3f" %
              (sk, s["sharpe"], s["mean"], s["maxdd"]))

    plot(curves)


def plot(curves):
    fig, ax = plt.subplots(figsize=(10, 5))
    style = {"always-on": "--", "regime": "-"}
    col = {"variance swap": P["ref"], "straddle": P["btc"], "iron condor": P["realised"]}
    for (name, label), cum in curves.items():
        if name == "straddle":
            continue  # keep the chart to two structures for clarity
        ax.plot(cum.index, cum.values, style[label], color=col[name],
                label="%s, %s" % (name, label))
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_title("Regime timing vs always-on (BTC, FLAT months = 0 P&L)")
    ax.set_ylabel("cumulative P&L")
    ax.legend(loc="upper left", fontsize=8)
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "regime_timing_backtest.png")
    fig.savefig(out)
    plt.close(fig)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
