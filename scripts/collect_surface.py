"""Daily snapshot of the live Deribit option surface, to seed a future
cross-section study of the variance risk premium beyond BTC/ETH.

Deribit publishes the DVOL implied-vol index only for BTC and ETH, and exposes
the option surface for the liquid alts (SOL, XRP, AVAX, TRX -- margined in USDC)
live only: expired instruments drop off, so there is no free historical implied
vol to backtest. The fix is to start saving it now. Run this once a day (cron /
Task Scheduler) and after a few months there is a proprietary alt-coin surface
history that nobody else bothered to collect -- the same free-data unlock spot
trades were for the impact study.

Each run writes two things under data/ (git-ignored):
  - surface_snapshots/surface_<UTC>.csv : one row per live option instrument
    (mark_iv, prices, OI, volume, underlying price) -- the raw surface.
  - surface_summary.csv (appended)      : one row per underlying per run with a
    ~30-day ATM implied-vol level and the ATM bid-ask spread (vol points), the
    inputs a DVOL-style index and a cost estimate need later.

Public API, no auth. Designed to fail soft: a network hiccup skips that
underlying rather than aborting the run.
"""

import os
import re
import csv
import json
import time
import urllib.request
from datetime import datetime, timezone

BASE = "https://www.deribit.com/api/v2/public/"
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
SNAP_DIR = os.path.join(OUT, "surface_snapshots")
SUMMARY = os.path.join(OUT, "surface_summary.csv")

# Underlyings to collect, and the Deribit `currency` they are reachable under.
# Alts are USDC-margined; BTC/ETH are kept as controls under their own currency.
UNDERLYINGS = {
    "SOL": "USDC", "XRP": "USDC", "AVAX": "USDC", "TRX": "USDC",
    "BTC": "BTC", "ETH": "ETH",
}
# Strikes are integers for dollar-plus assets and use Deribit's 'd' as the
# decimal point for sub-dollar ones (XRP 1d15 = 1.15, TRX 0d3 = 0.3).
NAME = re.compile(r"^([A-Z]+)(?:_[A-Z]+)?-(\d{1,2}[A-Z]{3}\d{2})-(\d+(?:d\d+)?)-([CP])$")
TARGET_DAYS = 30
N_ATM = 6


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)["result"]


def parse(name):
    m = NAME.match(name)
    if not m:
        return None
    base, exp, strike, cp = m.groups()
    exp_ms = time.mktime(time.strptime(exp, "%d%b%y")) * 1000
    return base, exp_ms, float(strike.replace("d", ".")), cp


def collect():
    os.makedirs(SNAP_DIR, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    now_ms = now.timestamp() * 1000

    # one book-summary call per distinct currency
    books = {}
    for cur in set(UNDERLYINGS.values()):
        try:
            books[cur] = get("get_book_summary_by_currency?currency=%s&kind=option" % cur)
        except Exception as e:
            print("book %s failed: %s" % (cur, str(e)[:80]), flush=True)
            books[cur] = []

    snap_path = os.path.join(SNAP_DIR, "surface_%s.csv" % stamp)
    summary_rows = []
    with open(snap_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts_utc", "underlying", "expiry_ms", "strike", "type",
                    "mark_iv", "mark_price", "bid_price", "ask_price",
                    "underlying_price", "open_interest", "volume"])
        for base, cur in UNDERLYINGS.items():
            rows = []
            for x in books[cur]:
                p = parse(x["instrument_name"])
                if not p or p[0] != base:
                    continue
                _, exp_ms, strike, cp = p
                w.writerow([stamp, base, int(exp_ms), strike, cp,
                            x.get("mark_iv"), x.get("mark_price"),
                            x.get("bid_price"), x.get("ask_price"),
                            x.get("underlying_price"), x.get("open_interest"),
                            x.get("volume")])
                rows.append((exp_ms, strike, x.get("instrument_name"),
                             x.get("underlying_price"), x.get("mark_iv")))
            summary_rows.append(atm_summary(stamp, base, rows, now_ms))

    write_summary(summary_rows)
    print("wrote surface -> %s (%d underlyings)" % (snap_path, len(summary_rows)), flush=True)


def atm_summary(stamp, base, rows, now_ms):
    """~30-day ATM implied-vol level and ATM bid-ask spread for one underlying."""
    rows = [r for r in rows if r[0] and r[3] and r[4]]  # need expiry, spot, mark_iv
    if not rows:
        return [stamp, base, "", "", "", "", 0]
    exps = sorted({r[0] for r in rows})
    exp = min(exps, key=lambda e: abs(e - (now_ms + TARGET_DAYS * 86400e3)))
    days = (exp - now_ms) / 86400e3
    spot = next(r[3] for r in rows if r[0] == exp)
    near = sorted((r for r in rows if r[0] == exp), key=lambda r: abs(r[1] - spot))[:N_ATM]
    atm_iv = sum(r[4] for r in near) / len(near)
    # ATM bid/ask vol needs ticker (book summary has no bid_iv/ask_iv)
    spreads = []
    for r in near:
        try:
            t = get("ticker?instrument_name=" + r[2])
            if t.get("bid_iv") and t.get("ask_iv"):
                spreads.append(t["ask_iv"] - t["bid_iv"])
        except Exception:
            continue
    spread = sum(spreads) / len(spreads) if spreads else ""
    return [stamp, base, round(days, 1), round(spot, 4), round(atm_iv, 3),
            (round(spread, 3) if spread != "" else ""), len(near)]


def write_summary(rows):
    new = not os.path.exists(SUMMARY)
    with open(SUMMARY, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc", "underlying", "atm_expiry_days", "spot",
                        "atm_mark_iv", "atm_spread_volpts", "n_atm"])
        w.writerows(rows)


if __name__ == "__main__":
    collect()
