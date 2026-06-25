"""Phase 1 daily signal: advisory short-vol recommendation for BTC. No trading.

Pulls live DVOL history, the BTC option surface, and recent spot from public
endpoints, runs the signal engine, prints a human-readable recommendation, and
appends a row to results/signals.csv. It places no orders and needs no API keys.

Usage: python run_signal.py [capital_usd] [risk_frac]
       python run_signal.py 10000 0.02
"""

import os
import re
import csv
import sys
import json
import time
import math
import urllib.request
from datetime import datetime, timezone

from crypto_vrp import signal as sig

DERIBIT = "https://www.deribit.com/api/v2/public/"
BINANCE = "https://api.binance.com/api/v3/klines"
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
LOG = os.path.join(RESULTS, "signals.csv")
NAME = re.compile(r"^BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")


def deribit(path):
    with urllib.request.urlopen(DERIBIT + path, timeout=30) as r:
        return json.load(r)["result"]


def dvol_history(days=720):
    now = int(time.time() * 1000)
    start = now - days * 86400 * 1000
    d = deribit("get_volatility_index_data?currency=BTC&start_timestamp=%d"
                "&end_timestamp=%d&resolution=86400" % (start, now))
    return [row[4] for row in d["data"]]  # daily close


def option_surface():
    bs = deribit("get_book_summary_by_currency?currency=BTC&kind=option")
    out, spot = [], None
    for x in bs:
        m = NAME.match(x["instrument_name"])
        if not m or x.get("mark_price") is None:
            continue
        exp = time.mktime(time.strptime(m.group(1), "%d%b%y")) * 1000
        out.append({"expiry_ms": exp, "strike": float(m.group(2)),
                    "cp": m.group(3), "mark": x["mark_price"],
                    "name": x["instrument_name"]})
        spot = x.get("underlying_price") or spot
    return out, spot


def trailing_rv_30d():
    """Annualised 30-day realised vol from recent hourly Binance spot."""
    try:
        url = "%s?symbol=BTCUSDT&interval=1h&limit=744" % BINANCE
        with urllib.request.urlopen(url, timeout=30) as r:
            kl = json.load(r)
        closes = [float(k[4]) for k in kl]
        rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
        mean_sq = sum(x * x for x in rets) / len(rets)
        return 100.0 * math.sqrt(mean_sq * 24 * 365)
    except Exception as e:
        print("  (trailing RV unavailable: %s)" % str(e)[:60])
        return None


def fmt_expiry(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%d%b%y")


def main():
    capital = float(sys.argv[1]) if len(sys.argv) > 1 else 10_000.0
    risk = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

    dvol = dvol_history()
    options, spot = option_surface()
    trv = trailing_rv_30d()
    s = sig.build_signal(dvol, spot, options, trailing_rv=trv,
                         capital_usd=capital, risk_frac=risk)
    reg = s["regime"]

    print("=" * 64)
    print("BTC variance-premium signal  %s" % stamp)
    print("  DVOL %.1f | top-tercile thresh %.1f | percentile %.0f%% | regime %s"
          % (reg["dvol"], reg["threshold"], 100 * reg["percentile"],
             "ELEVATED" if reg["elevated"] else "normal"))
    if trv is not None:
        print("  trailing 30d realised %.1f | carry (DVOL-RV) %+.1f vol pts"
              % (trv, s["carry"]))
    print("  DECISION: %s" % s["decision"])
    ic = s["structure"]
    if s["decision"] == "ENTER" and ic:
        print("  short iron condor, expiry %s (spot %.0f):" % (fmt_expiry(ic["expiry_ms"]), spot))
        print("    sell %.0f P / %.0f C, buy %.0f P / %.0f C wings"
              % (ic["short_put"], ic["short_call"], ic["long_put"], ic["long_call"]))
        print("    net credit %.4f BTC (~$%.0f) | max loss ~$%.0f/contract (approx, inverse)"
              % (ic["credit_btc"], ic["credit_usd"], ic["max_loss_usd"]))
        print("    breakevens ~%.0f / %.0f | size: %d contract(s) at %.0f%% risk of $%.0f"
              % (ic["be_low"], ic["be_high"], s["contracts"], 100 * risk, capital))
    else:
        print("  (%s)" % s.get("reason", ""))

    log_row(stamp, s, trv)
    print("  logged -> results/signals.csv")


def log_row(stamp, s, trv):
    os.makedirs(RESULTS, exist_ok=True)
    reg, ic = s["regime"], s["structure"]
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc", "dvol", "threshold", "percentile", "elevated",
                        "trailing_rv", "carry", "decision", "expiry", "short_put",
                        "short_call", "long_put", "long_call", "credit_usd",
                        "max_loss_usd", "contracts"])
        w.writerow([
            stamp, "%.2f" % reg["dvol"], "%.2f" % reg["threshold"],
            "%.3f" % reg["percentile"], reg["elevated"],
            ("%.2f" % trv) if trv is not None else "",
            ("%.2f" % s["carry"]) if s["carry"] is not None else "",
            s["decision"],
            fmt_expiry(ic["expiry_ms"]) if ic else "",
            ic["short_put"] if ic else "", ic["short_call"] if ic else "",
            ic["long_put"] if ic else "", ic["long_call"] if ic else "",
            ("%.0f" % ic["credit_usd"]) if ic else "",
            ("%.0f" % ic["max_loss_usd"]) if ic else "",
            s["contracts"],
        ])


if __name__ == "__main__":
    main()
