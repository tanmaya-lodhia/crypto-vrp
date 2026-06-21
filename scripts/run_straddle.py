"""Delta-hedged short-straddle robustness layer.

Backtests a short 1-month ATM straddle entered each month (non-overlapping),
priced at DVOL[t] and delta-hedged daily along the realized spot path, with a
spot transaction cost per rehedge. This is the realistic, path-dependent
analogue of the variance-swap premium and the only test left that can dent BTC's
(entry-cost-only) upper-bound margin.

Reports full/late-sample Sharpe with bootstrap CI and the no-crash/crash split,
at daily hedging and a couple of hedge-cost levels, for BTC and ETH.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crypto_vrp import data, options, plotstyle, strategy

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
PAIRS = {"btc": "BTCUSDT", "eth": "ETHUSDT"}
P = plotstyle.PALETTE
HEDGE_STEP_H = 24      # daily rehedging from hourly bars
HORIZON = 30
HALF_SPREAD = {"btc": 0.004, "eth": 0.010}  # measured ATM half-spread, vol frac


def backtest(cur, sym, tc_bps, iv_haircut=0.0):
    panel = pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % cur),
                        index_col=0, parse_dates=True)
    g = strategy.monthly_grid(panel)
    close = data.load_klines(sym)["close"]
    daily = close.resample("1D").last().dropna()

    out = {}
    for t in g.index:
        sigma = panel.loc[t, "dvol"] / 100.0
        if not np.isfinite(sigma):
            continue
        window = daily[(daily.index >= t) & (daily.index <= t + pd.Timedelta(days=HORIZON))]
        if len(window) < HORIZON * 0.8:
            continue
        pnl = options.hedged_short_straddle_pnl(window.values, sigma,
                                                horizon_days=HORIZON, tc_bps=tc_bps,
                                                iv_haircut=iv_haircut)
        out[t] = pnl
    return pd.Series(out, name="straddle_pnl").sort_index()


def stats(pnl, cutoff="2023-01-01"):
    def s(x):
        x = x.dropna()
        sd = x.std(ddof=1)
        return (x.mean() / sd) * np.sqrt(12) if sd > 0 else np.nan
    late = pnl[pnl.index >= cutoff]
    lo, hi = strategy.sharpe_bootstrap_ci(late)
    return {
        "n": int(pnl.notna().sum()), "mean": float(pnl.mean()), "sharpe": s(pnl),
        "hit": float((pnl > 0).mean()), "worst": float(pnl.min()),
        "late_n": int(late.notna().sum()), "late_sharpe": s(late),
        "late_lo": lo, "late_hi": hi,
    }


def report(cur, sym):
    print("=" * 72)
    print("%s delta-hedged short straddle (daily hedge, non-overlapping monthly)" % cur.upper())
    close = data.load_klines(sym)["close"]
    panel = pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % cur),
                        index_col=0, parse_dates=True)
    g = strategy.monthly_grid(panel)
    crash, _ = strategy.window_crash_indicator(g.index, close)

    series0 = None
    for tc in (0.0, 5.0, 10.0):
        pnl = backtest(cur, sym, tc)
        st = stats(pnl)
        print("  hedge-only  tc=%4.1fbp  mean=%+.4f  Sharpe=%+.2f  hit=%.0f%%  worst=%.3f | "
              "late Sharpe=%+.2f [%+.2f,%+.2f]"
              % (tc, st["mean"], st["sharpe"], 100 * st["hit"], st["worst"],
                 st["late_sharpe"], st["late_lo"], st["late_hi"]))
    # both frictions: 5bp hedge + measured option half-spread on entry
    series0 = backtest(cur, sym, 5.0, iv_haircut=HALF_SPREAD[cur])
    st = stats(series0)
    print("  BOTH (5bp + %.1f volpt entry spread)  mean=%+.4f  Sharpe=%+.2f  hit=%.0f%% | "
          "late Sharpe=%+.2f [%+.2f,%+.2f]"
          % (HALF_SPREAD[cur] * 100, st["mean"], st["sharpe"], 100 * st["hit"],
             st["late_sharpe"], st["late_lo"], st["late_hi"]))
    # crash split at 5bp
    c = crash.reindex(series0.index)
    for lab, sel in [("no crash", c == False), ("crash", c == True)]:  # noqa: E712
        x = series0[sel].dropna()
        sd = x.std(ddof=1)
        sh = (x.mean() / sd) * np.sqrt(12) if sd > 0 else float("nan")
        print("    %-9s n=%2d  mean=%+.4f  Sharpe=%+.2f  hit=%.0f%%"
              % (lab, len(x), x.mean(), sh, 100 * (x > 0).mean()))
    return cur, series0


def plot(series):
    fig, ax = plt.subplots(figsize=(10, 5))
    for cur, pnl in series:
        ax.plot(pnl.index, pnl.cumsum().values, color=P[cur],
                label="%s cum. P&L (5bp hedge)" % cur.upper())
    ax.axhline(0, color=P["ref"], lw=0.8)
    ax.set_title("Delta-hedged short-straddle cumulative P&L (per unit spot)")
    ax.set_ylabel("cumulative P&L / spot")
    ax.set_xlabel("entry date")
    ax.legend(loc="upper left")
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "straddle_pnl.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    plotstyle.apply()
    series = [report(cur, sym) for cur, sym in PAIRS.items()]
    plot(series)


if __name__ == "__main__":
    main()
