"""Measure the live ~30-day ATM option bid-ask spread on Deribit (vol points).

Anchors the transaction-cost assumption for the short-vol strategy in real
quotes rather than a guess. Writes results/option_spread.csv. Note these are
current quotes; the 2021-22 book was thinner, so treat them as a lower bound on
the historical entry cost.
"""

import os
import re
import csv
import json
import time
import statistics
import urllib.request

BASE = "https://www.deribit.com/api/v2/public/"
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
NAME = re.compile(r"^[A-Z]+-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-[CP]$")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)["result"]


def atm_spread(currency, target_days=30, n_strikes=6):
    bs = get("get_book_summary_by_currency?currency=%s&kind=option" % currency)
    now = time.time() * 1000
    rows = []
    for x in bs:
        m = NAME.match(x["instrument_name"])
        if not m:
            continue
        exp = time.mktime(time.strptime(m.group(1), "%d%b%y")) * 1000
        rows.append((exp, float(m.group(2)), x["instrument_name"], x.get("underlying_price")))
    exps = sorted({r[0] for r in rows})
    exp = min(exps, key=lambda e: abs(e - (now + target_days * 86400e3)))
    days = (exp - now) / 86400e3
    spot = next(r[3] for r in rows if r[0] == exp and r[3])
    near = sorted((r for r in rows if r[0] == exp), key=lambda r: abs(r[1] - spot))[:n_strikes]
    spreads = []
    for _, _, name, _u in near:
        t = get("ticker?instrument_name=" + name)
        if t.get("bid_iv") and t.get("ask_iv"):
            spreads.append(t["ask_iv"] - t["bid_iv"])
    return days, spot, statistics.median(spreads), statistics.mean(spreads), len(spreads)


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "option_spread.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["currency", "expiry_days", "spot", "median_roundtrip_volpts",
                    "mean_roundtrip_volpts", "n_strikes"])
        for cur in ("BTC", "ETH"):
            days, spot, med, mean, n = atm_spread(cur)
            w.writerow([cur, "%.0f" % days, "%.0f" % spot, "%.2f" % med, "%.2f" % mean, n])
            print("%s: ~%.0fd ATM round-trip spread  median=%.2f  mean=%.2f vol pts (n=%d)"
                  % (cur, days, med, mean, n))
    print("wrote", path)


if __name__ == "__main__":
    main()
