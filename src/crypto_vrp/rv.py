"""Realised volatility from intraday spot returns.

DVOL[t] is a 30-day forward-looking implied-vol index, so the matching realised
quantity is the volatility actually realised over the next 30 days, [t, t+30].
We build it from hourly log returns and annualise so it is in the same units as
DVOL (annualised vol points).

Convention
----------
- Hourly log returns r_i = ln(close_i / close_{i-1}).
- Realised variance over a window = sum of r_i^2 (zero-mean, standard for RV).
- Annualise: multiply mean squared return by HOURS_PER_YEAR; sqrt -> vol; x100.
"""

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365  # 8760


def hourly_log_returns(klines):
    """Series of hourly log returns from a kline frame (see data.load_klines)."""
    return np.log(klines["close"]).diff().dropna().rename("ret")


def realised_vol_forward(returns, horizon_days=30, min_coverage=0.8,
                         periods_per_year=HOURS_PER_YEAR, bars_per_day=24):
    """Annualised realised vol over the *forward* window [t, t+horizon_days].

    Indexed by UTC date t. For each calendar day with a return observation we
    take all returns in (t, t+horizon] and annualise. Days whose window has less
    than `min_coverage` of the expected bars are dropped (NaN) so thin/incomplete
    windows do not contaminate the estimate.

    Defaults assume hourly bars (24 per day, 8760 per year). For the realised-vol
    robustness check the function also accepts finer sampling, e.g. 5-minute bars
    with `periods_per_year = 365*24*12` and `bars_per_day = 24*12`.
    """
    r2 = (returns ** 2)
    # daily index of available days
    days = pd.Series(returns.index.normalize().unique()).sort_values()
    expected = horizon_days * bars_per_day
    out = {}
    r2_idx = r2.index.values
    r2_val = r2.values
    for t in days:
        lo = np.datetime64(t)
        hi = np.datetime64(t + pd.Timedelta(days=horizon_days))
        mask = (r2_idx > lo) & (r2_idx <= hi)
        n = int(mask.sum())
        if n < min_coverage * expected:
            continue
        mean_sq = r2_val[mask].mean()
        out[t] = 100.0 * np.sqrt(mean_sq * periods_per_year)
    return pd.Series(out, name="rv_fwd").sort_index()


def realised_vol_trailing(returns, window_days=30, min_coverage=0.8):
    """Annualised realised vol over the *trailing* window (t-window, t].

    Used for plotting a contemporaneous realised line against DVOL and for the
    short-vol strategy's ex-post P&L; not for the forecasting regression.
    """
    r2 = (returns ** 2)
    days = pd.Series(returns.index.normalize().unique()).sort_values()
    expected = window_days * 24
    out = {}
    idx = r2.index.values
    val = r2.values
    for t in days:
        hi = np.datetime64(t)
        lo = np.datetime64(t - pd.Timedelta(days=window_days))
        mask = (idx > lo) & (idx <= hi)
        n = int(mask.sum())
        if n < min_coverage * expected:
            continue
        out[t] = 100.0 * np.sqrt(val[mask].mean() * HOURS_PER_YEAR)
    return pd.Series(out, name="rv_trail").sort_index()
