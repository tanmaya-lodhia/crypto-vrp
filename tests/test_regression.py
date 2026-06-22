"""Mincer-Zarnowitz regression: coefficient recovery and the overlap correction."""

import numpy as np
import pandas as pd
import pytest

from crypto_vrp import regression


def ar1(phi, n, rng):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


class TestMincerZarnowitz:
    def test_recovers_known_coefficients(self):
        rng = np.random.default_rng(0)
        n = 2000
        iv = pd.Series(50 + 10 * rng.standard_normal(n))
        rv = 5.0 + 0.7 * iv + rng.standard_normal(n)  # a=5, b=0.7
        out = regression.mincer_zarnowitz(iv, rv, nw_lags=0)
        assert out["beta"] == pytest.approx(0.7, abs=0.03)
        assert out["alpha"] == pytest.approx(5.0, abs=1.0)
        assert out["n"] == n

    def test_unbiased_forecast_not_rejected(self):
        rng = np.random.default_rng(1)
        iv = pd.Series(50 + 10 * rng.standard_normal(3000))
        rv = iv + rng.standard_normal(3000)  # a=0, b=1 exactly
        out = regression.mincer_zarnowitz(iv, rv, nw_lags=0)
        assert out["beta"] == pytest.approx(1.0, abs=0.03)
        assert out["p_beta_eq_1"] > 0.05  # should not reject truth

    def test_default_lag_is_horizon(self):
        iv = pd.Series(np.linspace(30, 80, 200))
        rv = 0.6 * iv + 1.0
        out = regression.mincer_zarnowitz(iv, rv, horizon=30)
        assert out["nw_lags"] == 30

    def test_newey_west_se_exceeds_ols_under_autocorrelation(self):
        # The whole point of the overlap correction. HAC corrects serial
        # correlation in the score x_t * e_t, which requires *both* the
        # regressor and the error to be persistent -- exactly the case here,
        # where DVOL is highly autocorrelated and the 30d-overlap errors are
        # too. (A white regressor would leave the score uncorrelated and HAC
        # would coincide with OLS, regardless of the error's own memory.)
        rng = np.random.default_rng(2)
        n = 1000
        iv = pd.Series(50 + 10 * ar1(0.9, n, rng))   # persistent regressor
        err = ar1(0.8, n, rng) * 3.0                 # persistent (overlapping) error
        rv = 0.7 * iv + err
        out = regression.mincer_zarnowitz(iv, rv, nw_lags=30)
        assert out["se_beta"] > out["ols_se_beta"]
