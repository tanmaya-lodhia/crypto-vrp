"""Mincer-Zarnowitz forecast-efficiency regression with overlap-robust SEs.

    RV[t, t+h] = a + b * IV[t] + e[t]

If implied vol is an unbiased forecast of realised vol, a = 0 and b = 1. A
systematic premium shows up as a < 0 and/or b < 1 (implied sits above realised).

Because RV[t, t+h] uses an h-day forward window sampled daily, consecutive
errors overlap by ~h days and are strongly autocorrelated. OLS SEs are badly
understated, so we report Newey-West (Bartlett) SEs with a lag set to the
overlap horizon -- the same dependence-aware discipline used for the day-cluster
bootstraps elsewhere in the portfolio.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def mincer_zarnowitz(iv, rv, nw_lags=None, horizon=30):
    """Regress realised on implied vol; return coefficients and robust tests.

    Parameters
    ----------
    iv, rv : pd.Series aligned on date (implied DVOL[t], realised RV[t,t+h]).
    nw_lags : Newey-West lag; defaults to horizon (overlap length).
    """
    df = pd.concat([iv.rename("iv"), rv.rename("rv")], axis=1).dropna()
    X = sm.add_constant(df["iv"].values)
    y = df["rv"].values
    if nw_lags is None:
        nw_lags = horizon

    ols = sm.OLS(y, X).fit()
    nw = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})

    a, b = nw.params
    se_a, se_b = nw.bse
    # H0: b = 1 (unbiasedness on the slope), using the robust SE
    t_b1 = (b - 1.0) / se_b
    # joint H0: a = 0 and b = 1
    R = np.array([[1.0, 0.0], [0.0, 1.0]])
    q = np.array([0.0, 1.0])
    wald = nw.wald_test((R, q), scalar=True)

    return {
        "n": int(df.shape[0]),
        "alpha": a, "se_alpha": se_a,
        "beta": b, "se_beta": se_b,
        "t_beta_eq_1": t_b1,
        "p_beta_eq_1": 2 * stats.norm.sf(abs(t_b1)),
        "joint_F": float(np.asarray(wald.statistic).ravel()[0]),
        "joint_p": float(np.asarray(wald.pvalue).ravel()[0]),
        "r2": ols.rsquared,
        "nw_lags": nw_lags,
        "ols_se_beta": ols.bse[1],
    }
