"""Build the merged daily VRP panel for BTC and ETH and save to results/.

For each currency:
  dvol      : implied vol index, DVOL[t]            (annualised vol points)
  rv_fwd    : realised vol over [t, t+30]           (annualised vol points)
  rv_trail  : realised vol over (t-30, t]           (contemporaneous, for plots)
  vrp       : DVOL[t] - rv_fwd[t]                    (vol-point premium, ex-post)
  vrp_var   : DVOL[t]^2 - rv_fwd[t]^2               (variance premium)

The forward RV is only defined where a full 30-day future window exists, so the
panel naturally stops ~30 days before today.
"""

import os

import pandas as pd

from crypto_vrp import data, rv

PAIRS = {"btc": "BTCUSDT", "eth": "ETHUSDT"}
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def build(currency, symbol, horizon=30):
    dvol = data.load_dvol(currency)
    rets = rv.hourly_log_returns(data.load_klines(symbol))
    rv_fwd = rv.realised_vol_forward(rets, horizon_days=horizon)
    rv_trail = rv.realised_vol_trailing(rets, window_days=horizon)

    df = pd.concat([dvol, rv_fwd, rv_trail], axis=1)
    df["vrp"] = df["dvol"] - df["rv_fwd"]
    df["vrp_var"] = df["dvol"] ** 2 - df["rv_fwd"] ** 2
    return df


def main():
    os.makedirs(OUT, exist_ok=True)
    for cur, sym in PAIRS.items():
        df = build(cur, sym)
        path = os.path.join(OUT, "panel_%s.csv" % cur)
        df.to_csv(path)
        full = df.dropna(subset=["dvol", "rv_fwd"])
        print("%s: %d rows, %s to %s | full(dvol&rv_fwd)=%d"
              % (cur.upper(), len(df), df.index.min().date(),
                 df.index.max().date(), len(full)))
        print("   mean DVOL=%.1f  mean RV_fwd=%.1f  mean VRP=%.2f vol pts"
              % (full["dvol"].mean(), full["rv_fwd"].mean(), full["vrp"].mean()))


if __name__ == "__main__":
    main()
