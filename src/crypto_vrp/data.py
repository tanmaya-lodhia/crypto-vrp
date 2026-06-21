"""Loaders for the local DVOL and Binance-kline CSVs.

All series are returned indexed by UTC calendar date so DVOL (daily) and the
spot-derived realised vol line up on a common axis.
"""

import os

import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")

# DVOL (implied) is quoted in annualised vol points, e.g. 37.0 == 37 % / yr.
# We express realised vol in the same units so the two are directly comparable.


def load_dvol(currency):
    """Daily DVOL close, indexed by UTC date. currency in {'btc','eth'}."""
    path = os.path.join(DATA, "dvol_%s.csv" % currency.lower())
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()
    return df.set_index("date")["close"].rename("dvol").sort_index()


def load_klines(symbol, interval="1h"):
    """Hourly spot bars, indexed by UTC bar-open timestamp."""
    path = os.path.join(DATA, "klines_%s_%s.csv" % (symbol.lower(), interval))
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True).dt.tz_localize(None)
    return df.set_index("ts")[["open", "high", "low", "close", "volume"]].sort_index()
