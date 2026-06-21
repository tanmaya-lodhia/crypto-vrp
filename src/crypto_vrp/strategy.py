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


# ---------------------------------------------------------------------------
# Better crash conditioner: split each position by what actually happened in its
# holding window, not by a persistent state at entry. drawdown-from-ATH labels
# most of crypto history "in drawdown" and so cannot isolate crash episodes.
# ---------------------------------------------------------------------------

def window_crash_indicator(entry_dates, klines_close, horizon_days=30,
                           daily_drop=-0.10):
    """For each entry t, did a daily spot move <= `daily_drop` land in (t, t+h]?

    A True flags a position whose holding window actually contained a crash day.
    The premium being concentrated in the False (no-crash) windows, and given
    back in the True ones, is the signature of crash-risk compensation.
    """
    daily = klines_close.resample("1D").last().dropna()
    ret = np.log(daily).diff()
    flags, worst = {}, {}
    rv = ret.values
    idx = ret.index.values
    for t in entry_dates:
        lo = np.datetime64(t)
        hi = np.datetime64(t + pd.Timedelta(days=horizon_days))
        w = rv[(idx > lo) & (idx <= hi)]
        if w.size == 0:
            continue
        flags[t] = bool(w.min() <= daily_drop)
        worst[t] = float(w.min())
    return pd.Series(flags, name="crash"), pd.Series(worst, name="worst_day")


def split_by_mask(panel, mask, step_days=30):
    """Short-variance and short-vol stats for entries where mask is True / False."""
    g = monthly_grid(panel, step_days)
    pnl_var = (g["dvol"] ** 2 - g["rv_fwd"] ** 2) / 1e4
    pnl_vol = g["dvol"] - g["rv_fwd"]
    m = mask.reindex(g.index)
    out = {}
    for label, sel in [("true", m == True), ("false", m == False)]:  # noqa: E712
        out[label] = {
            "n": int(sel.sum()),
            "mean_var": float(pnl_var[sel].mean()),
            "mean_vol": float(pnl_vol[sel].mean()),
            "sharpe_var": _stats(pnl_var[sel])["sharpe_ann"],
            "hit": float((pnl_var[sel] > 0).mean()),
        }
    return out


def vol_regime_split(panel, step_days=30, n_bins=3):
    """Split positions by entry-time DVOL tercile (cheap vs expensive implied).

    Tests whether the premium is earned by selling *expensive* implied vol — i.e.
    is the carry bigger when DVOL is high, or is high DVOL just correctly pricing
    the crash that follows?
    """
    g = monthly_grid(panel, step_days)
    pnl_var = (g["dvol"] ** 2 - g["rv_fwd"] ** 2) / 1e4
    pnl_vol = g["dvol"] - g["rv_fwd"]
    bins = pd.qcut(g["dvol"], n_bins, labels=["low", "mid", "high"])
    out = {}
    for label in ("low", "mid", "high"):
        sel = bins == label
        out[label] = {
            "n": int(sel.sum()),
            "mean_dvol": float(g["dvol"][sel].mean()),
            "mean_var": float(pnl_var[sel].mean()),
            "mean_vol": float(pnl_vol[sel].mean()),
            "sharpe_var": _stats(pnl_var[sel])["sharpe_ann"],
        }
    return out


def sharpe_bootstrap_ci(pnl, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the annualised Sharpe of an iid P&L series."""
    pnl = np.asarray(pnl.dropna())
    rng = np.random.default_rng(seed)
    n = len(pnl)
    s = np.empty(n_boot)
    for i in range(n_boot):
        b = pnl[rng.integers(0, n, n)]
        sd = b.std(ddof=1)
        s[i] = (b.mean() / sd) * np.sqrt(PERIODS_PER_YEAR) if sd > 0 else np.nan
    lo, hi = np.nanpercentile(s, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Transaction costs. A short variance / straddle position held to expiry crosses
# the option bid-ask once, on entry: you sell implied at the bid, DVOL - c vol
# points, and settle at realised at maturity (no exit trade). Measured live ATM
# round-trip spreads are ~0.8 (BTC) / ~1.5-2.0 (ETH) vol pts; a full strip and
# the thinner 2021-22 book make the effective c larger, so we sweep a range.
# ---------------------------------------------------------------------------

def after_cost_pnl(panel, cost_volpts, step_days=30):
    """Short-var and short-vol P&L after an entry haircut of `cost_volpts`."""
    g = monthly_grid(panel, step_days)
    sell_iv = (g["dvol"] - cost_volpts).clip(lower=0)
    pnl_var = (sell_iv ** 2 - g["rv_fwd"] ** 2) / 1e4
    pnl_vol = sell_iv - g["rv_fwd"]
    return pnl_var.rename("pnl_var"), pnl_vol.rename("pnl_vol")


def after_cost_stats(panel, cost_volpts, step_days=30, cutoff="2023-01-01"):
    """Full- and late-sample short-variance stats at a given entry cost."""
    pnl_var, pnl_vol = after_cost_pnl(panel, cost_volpts, step_days)
    full = _stats(pnl_var)
    late = _stats(pnl_var[pnl_var.index >= cutoff])
    lo, hi = sharpe_bootstrap_ci(pnl_var[pnl_var.index >= cutoff])
    return {
        "cost": cost_volpts,
        "mean_vol": float(pnl_vol.mean()),
        "full_mean": full["mean"], "full_sharpe": full["sharpe_ann"],
        "late_mean": late["mean"], "late_sharpe": late["sharpe_ann"],
        "late_sharpe_lo": lo, "late_sharpe_hi": hi,
        "worst": full["worst_period"],
    }


def breakeven_cost(panel, sample="full", step_days=30, cutoff="2023-01-01"):
    """Entry cost (vol pts) at which mean short-variance P&L hits zero.

    Solved on the chosen sample; this is the spread a seller could pay before the
    average premium is gone. Compare it to the measured ~0.8/2.0 vol-pt spreads.
    """
    g = monthly_grid(panel, step_days)
    if sample == "late":
        g = g[g.index >= cutoff]
    dvol, rv = g["dvol"].values, g["rv_fwd"].values

    def mean_var(c):
        return ((np.clip(dvol - c, 0, None) ** 2 - rv ** 2) / 1e4).mean()

    lo, hi = 0.0, float(dvol.max())
    if mean_var(lo) <= 0:
        return 0.0
    for _ in range(60):  # bisection
        mid = 0.5 * (lo + hi)
        if mean_var(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def subsample(panel, cutoff="2023-01-01", step_days=30):
    """Short-variance stats on the early vs late subsample (regime stability)."""
    g = monthly_grid(panel, step_days)
    pnl_var = (g["dvol"] ** 2 - g["rv_fwd"] ** 2) / 1e4
    out = {}
    for label, sel in [("early", g.index < cutoff), ("late", g.index >= cutoff)]:
        st = _stats(pnl_var[sel])
        lo, hi = sharpe_bootstrap_ci(pnl_var[sel])
        out[label] = {
            "n": st["n"], "mean": st["mean"], "sharpe_ann": st["sharpe_ann"],
            "sharpe_lo": lo, "sharpe_hi": hi,
            "worst_period": st["worst_period"], "hit": st["hit_rate"],
        }
    return out
