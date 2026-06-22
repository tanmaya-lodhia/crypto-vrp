"""Short-variance grid, conditioners, costs and bootstrap CI."""

import numpy as np
import pandas as pd
import pytest

from crypto_vrp import strategy


def make_panel(n=120, start="2021-01-01", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D")
    dvol = pd.Series(60 + 10 * rng.standard_normal(n), index=idx)
    rv_fwd = (dvol - 8 + 4 * rng.standard_normal(n)).clip(lower=1)  # premium ~ +8
    return pd.DataFrame({"dvol": dvol, "rv_fwd": rv_fwd})


class TestMonthlyGrid:
    def test_non_overlapping_spacing(self):
        g = strategy.monthly_grid(make_panel(120), step_days=30)
        assert len(g) == 4  # rows 0, 30, 60, 90
        gaps = np.diff(g.index.values).astype("timedelta64[D]").astype(int)
        assert set(gaps) == {30}


class TestWindowCrashIndicator:
    def test_flags_in_window_drop(self):
        idx = pd.date_range("2021-01-01", periods=40, freq="D")
        close = pd.Series(100.0, index=idx)
        close.iloc[5:] = 85.0  # ~ -16% log move on day 5, inside the 30d window
        flag, worst = strategy.window_crash_indicator(
            [pd.Timestamp("2021-01-01")], close, horizon_days=30, daily_drop=-0.10)
        assert bool(flag.iloc[0]) is True
        assert worst.iloc[0] == pytest.approx(np.log(0.85), abs=1e-6)

    def test_no_flag_when_calm(self):
        idx = pd.date_range("2021-01-01", periods=40, freq="D")
        close = pd.Series(np.linspace(100, 103, 40), index=idx)  # gentle drift
        flag, _ = strategy.window_crash_indicator(
            [pd.Timestamp("2021-01-01")], close, daily_drop=-0.10)
        assert bool(flag.iloc[0]) is False


class TestCosts:
    def test_higher_cost_lowers_mean(self):
        panel = make_panel()
        m0 = strategy.after_cost_pnl(panel, 0.0)[0].mean()
        m2 = strategy.after_cost_pnl(panel, 2.0)[0].mean()
        assert m2 < m0

    def test_breakeven_zeroes_mean_pnl(self):
        panel = make_panel()
        c = strategy.breakeven_cost(panel, sample="full")
        mean_at_be = strategy.after_cost_pnl(panel, c)[0].mean()
        assert mean_at_be == pytest.approx(0.0, abs=1e-6)
        assert c > 0


class TestBootstrapCI:
    def test_ci_brackets_point_estimate(self):
        rng = np.random.default_rng(3)
        pnl = pd.Series(0.1 + rng.standard_normal(200) * 0.3)
        point = pnl.mean() / pnl.std(ddof=1) * np.sqrt(strategy.PERIODS_PER_YEAR)
        lo, hi = strategy.sharpe_bootstrap_ci(pnl, n_boot=2000, seed=0)
        assert lo < hi
        assert lo < point < hi


class TestSubsample:
    def test_counts_partition_sample(self):
        panel = make_panel(180)
        g = strategy.monthly_grid(panel)
        ss = strategy.subsample(panel, cutoff="2021-04-01")
        assert ss["early"]["n"] + ss["late"]["n"] == len(g)
