"""Step 4: Mincer-Zarnowitz regression RV[t,t+30] ~ DVOL[t], overlap-robust.

Reports for BTC and ETH:
  - alpha, beta with Newey-West(30) SEs
  - test of unbiasedness beta = 1 and the joint (alpha=0, beta=1)
  - mean VRP in vol points and variance points
  - the same on non-overlapping monthly samples as an inference cross-check
"""

import os

import numpy as np
import pandas as pd

from crypto_vrp.regression import mincer_zarnowitz

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def load(cur):
    return pd.read_csv(os.path.join(RESULTS, "panel_%s.csv" % cur),
                       index_col=0, parse_dates=True)


def report(cur):
    df = load(cur).dropna(subset=["dvol", "rv_fwd"])
    print("=" * 64)
    print("%s   n=%d   %s to %s" % (cur.upper(), len(df),
                                    df.index.min().date(), df.index.max().date()))

    r = mincer_zarnowitz(df["dvol"], df["rv_fwd"], horizon=30)
    print("  MZ (daily, Newey-West %d lags):" % r["nw_lags"])
    print("    alpha = %+.2f  (se %.2f)" % (r["alpha"], r["se_alpha"]))
    print("    beta  = %+.3f  (se %.3f)   [OLS se %.3f]"
          % (r["beta"], r["se_beta"], r["ols_se_beta"]))
    print("    H0 beta=1:   t=%+.2f  p=%.3f" % (r["t_beta_eq_1"], r["p_beta_eq_1"]))
    print("    H0 a=0,b=1:  F=%.2f  p=%.3f" % (r["joint_F"], r["joint_p"]))
    print("    R^2 = %.3f" % r["r2"])

    print("  Premium (ex-post averages):")
    print("    mean VRP        = %+.2f vol pts" % df["vrp"].mean())
    print("    mean VRP (var)  = %+.0f var pts  (DVOL^2 - RV^2)" % df["vrp_var"].mean())
    print("    share VRP > 0   = %.1f%%" % (100 * (df["vrp"] > 0).mean()))

    # Non-overlapping monthly cross-check: sample one obs per ~30 days
    monthly = df.iloc[::30]
    rm = mincer_zarnowitz(monthly["dvol"], monthly["rv_fwd"], nw_lags=1, horizon=30)
    print("  MZ (non-overlapping ~monthly, n=%d):" % rm["n"])
    print("    alpha = %+.2f (se %.2f)   beta = %+.3f (se %.3f)   beta=1 p=%.3f"
          % (rm["alpha"], rm["se_alpha"], rm["beta"], rm["se_beta"], rm["p_beta_eq_1"]))


def main():
    for cur in ("btc", "eth"):
        report(cur)


if __name__ == "__main__":
    main()
