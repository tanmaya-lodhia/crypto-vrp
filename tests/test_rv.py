"""Realised-vol construction: exact recovery on a constant-vol synthetic series."""

import numpy as np
import pandas as pd
import pytest

from crypto_vrp import rv


def constant_return_series(c, days=40, start="2021-01-01"):
    idx = pd.date_range(start, periods=24 * days, freq="h")
    return pd.Series(c, index=idx, name="ret")


class TestHourlyLogReturns:
    def test_matches_manual_diff(self):
        idx = pd.date_range("2021-01-01", periods=4, freq="h")
        klines = pd.DataFrame({"close": [100.0, 101.0, 99.0, 100.0]}, index=idx)
        out = rv.hourly_log_returns(klines)
        assert out.iloc[0] == pytest.approx(np.log(101 / 100))
        assert len(out) == 3  # first diff dropped


class TestForwardRV:
    def test_constant_returns_recover_annualised_vol(self):
        c = 0.002
        ret = constant_return_series(c)
        out = rv.realised_vol_forward(ret, horizon_days=30)
        # every hourly squared return = c^2 -> RV = 100 * |c| * sqrt(8760)
        expected = 100.0 * abs(c) * np.sqrt(rv.HOURS_PER_YEAR)
        assert out.iloc[0] == pytest.approx(expected, rel=1e-9)

    def test_thin_window_dropped(self):
        # only 10 days of data: no day has a full 30-day forward window
        ret = constant_return_series(0.002, days=10)
        out = rv.realised_vol_forward(ret, horizon_days=30)
        assert out.empty

    def test_forward_window_is_strictly_ahead(self):
        # a one-off spike strictly before t must not enter t's forward window
        ret = constant_return_series(0.001, days=40)
        ret.iloc[0] = 0.5  # huge return in the first hour, on day 0
        out = rv.realised_vol_forward(ret, horizon_days=30)
        # day-0 entry t is normalised midnight; the spike at the same midnight
        # hour is excluded by the strict (t, t+h] lower bound, so day 0 matches
        # the clean constant level.
        clean = 100.0 * 0.001 * np.sqrt(rv.HOURS_PER_YEAR)
        assert out.iloc[0] == pytest.approx(clean, rel=1e-6)


class TestTrailingRV:
    def test_trailing_matches_forward_level_when_constant(self):
        ret = constant_return_series(0.002, days=40)
        fwd = rv.realised_vol_forward(ret, horizon_days=30)
        trail = rv.realised_vol_trailing(ret, window_days=30)
        assert trail.iloc[-1] == pytest.approx(fwd.iloc[0], rel=1e-9)
