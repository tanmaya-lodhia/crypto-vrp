"""Short-variance strategy: harvest the premium, measure the tail.

Variance-swap version. Each month the trader sells variance at the implied
strike DVOL[t]^2 and pays the realised RV[t,t+30]^2, so the short-variance P&L is

    pnl_var[t] = DVOL[t]^2 - RV[t,t+30]^2        (variance points)

We also report the vol-swap analogue (DVOL - RV), which is less tail-dominated.
Positions are taken on a **non-overlapping monthly** grid so the P&L series is
independent across periods (inference-clean) and Sharpe annualises by sqrt(12).

The pre-registered decision rule: a positive mean is only "harvestable" if its
Sharpe survives alongside its worst tail drawdown. Both are returned together,
and we condition the premium on the spot drawdown state at entry to separate a
genuine premium from crash compensation.
"""

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12  # non-overlapping monthly


def monthly_grid(panel, step_days=30):
    """Non-overlapping entries: every `step_days`-th row with a full window."""
    f = panel.dropna(subset=["dvol", "rv_fwd"])
    return f.iloc[::step_days]


def _stats(pnl):
    pnl = pnl.dropna()
    mu, sd = pnl.mean(), pnl.std(ddof=1)
    sharpe = (mu / sd) * np.sqrt(PERIODS_PER_YEAR) if sd > 0 else np.nan
    cum = pnl.cumsum()
    drawdown = cum - cum.cummax()
    return {
        "n": int(len(pnl)),
        "mean": mu,
        "std": sd,
        "sharpe_ann": sharpe,
        "hit_rate": float((pnl > 0).mean()),
        "worst_period": float(pnl.min()),
        "worst_drawdown": float(drawdown.min()),
        "total": float(cum.iloc[-1]) if len(cum) else np.nan,
        "cum": cum,
        "pnl": pnl,
    }


def short_variance(panel, step_days=30):
    """Short-variance and short-vol P&L stats on a non-overlapping grid."""
    g = monthly_grid(panel, step_days)
    var_pnl = (g["dvol"] ** 2 - g["rv_fwd"] ** 2) / 1e4  # vol-pts^2 -> (frac vol)^2 *... keep scale tidy
    vol_pnl = g["dvol"] - g["rv_fwd"]
    return {
        "variance": _stats(var_pnl.rename("pnl_var")),
        "vol": _stats(vol_pnl.rename("pnl_vol")),
        "entries": g.index,
    }


def spot_drawdown(klines_close):
    """Drawdown of spot from its running peak, daily, in [-1, 0]."""
    daily = klines_close.resample("1D").last().dropna()
    peak = daily.cummax()
    return (daily / peak - 1.0).rename("spot_dd")


def condition_on_drawdown(panel, spot_dd, step_days=30, threshold=-0.20):
    """Split short-variance P&L by spot drawdown state at entry.

    Returns stats for entries made in a deep drawdown (<= threshold) vs the rest.
    If the premium is much smaller or negative when entering in a drawdown, the
    average premium is crash compensation rather than a clean harvest.
    """
    g = monthly_grid(panel, step_days)
    dd = spot_dd.reindex(g.index, method="ffill")
    pnl = (g["dvol"] ** 2 - g["rv_fwd"] ** 2) / 1e4
    pnl_vol = g["dvol"] - g["rv_fwd"]
    in_dd = dd <= threshold
    out = {}
    for label, mask in [("in_drawdown", in_dd), ("normal", ~in_dd)]:
        out[label] = {
            "n": int(mask.sum()),
            "mean_var": float(pnl[mask].mean()),
            "mean_vol": float(pnl_vol[mask].mean()),
            "sharpe_var": _stats(pnl[mask])["sharpe_ann"],
        }
    return out
