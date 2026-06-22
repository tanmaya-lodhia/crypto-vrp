"""Realised-vol estimator robustness: does the result survive 5-minute RV?

The main analysis builds realised volatility from hourly returns. Hourly
sampling is coarser than the 5-minute sampling common in the equity realised-vol
literature and could bias the realised leg (too few intraday points understates
the variance of the estimator, and microstructure noise at very high frequency
overstates it). This script rebuilds the forward 30-day realised vol from
5-minute bars, re-runs the Mincer-Zarnowitz regression, and recomputes the
average premium and the short-variance Sharpe, side by side with the hourly
baseline. The central claims should be invariant to the choice.
"""

import os

import pandas as pd

from crypto_vrp import data, regression, rv, strategy

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
PAIRS = {"btc": "BTCUSDT", "eth": "ETHUSDT"}
PPY_5M = 365 * 24 * 12      # 5-minute periods per year
BPD_5M = 24 * 12            # 5-minute bars per day


def build_panel(cur, sym, interval):
    dvol = data.load_dvol(cur)
    klines = data.load_klines(sym, interval=interval)
    ret = rv.hourly_log_returns(klines)  # log close diff; works at any bar size
    if interval == "5m":
        rv_fwd = rv.realised_vol_forward(ret, 30, periods_per_year=PPY_5M, bars_per_day=BPD_5M)
    else:
        rv_fwd = rv.realised_vol_forward(ret, 30)
    return pd.concat([dvol, rv_fwd], axis=1).dropna()


def summarise(panel):
    mz = regression.mincer_zarnowitz(panel["dvol"], panel["rv_fwd"])
    prem = (panel["dvol"] - panel["rv_fwd"]).mean()
    sv = strategy.short_variance(panel)
    return {
        "alpha": mz["alpha"], "beta": mz["beta"], "se_beta": mz["se_beta"],
        "p_joint": mz["joint_p"], "premium_volpts": prem,
        "sharpe": sv["variance"]["sharpe_ann"], "worst": sv["variance"]["worst_period"],
    }


def main():
    print("%-4s %-3s | %-7s %-7s %-7s %-7s | %-9s %-7s %-7s"
          % ("cur", "rv", "alpha", "beta", "se_b", "p_join", "prem(vp)", "Sharpe", "worst"))
    print("-" * 78)
    for cur, sym in PAIRS.items():
        for interval in ("1h", "5m"):
            s = summarise(build_panel(cur, sym, interval))
            print("%-4s %-3s | %+7.2f %7.3f %7.3f %7.3f | %+9.2f %7.2f %7.3f"
                  % (cur.upper(), interval, s["alpha"], s["beta"], s["se_beta"],
                     s["p_joint"], s["premium_volpts"], s["sharpe"], s["worst"]))


if __name__ == "__main__":
    main()
