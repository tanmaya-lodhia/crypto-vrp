"""Shared live data fetchers for the signal and paper-trading engines.

Public Deribit + Binance endpoints, no auth, read-only. Kept in one place so the
Phase-1 signal and the Phase-2 paper layer pull data the same way.
"""

import re
import json
import math
import time
import urllib.request

DERIBIT = "https://www.deribit.com/api/v2/public/"
BINANCE = "https://api.binance.com/api/v3/klines"
_NAME = re.compile(r"^BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")


def deribit(path):
    with urllib.request.urlopen(DERIBIT + path, timeout=30) as r:
        return json.load(r)["result"]


def dvol_history(days=720):
    """Daily DVOL close (latest last)."""
    now = int(time.time() * 1000)
    start = now - days * 86400 * 1000
    d = deribit("get_volatility_index_data?currency=BTC&start_timestamp=%d"
                "&end_timestamp=%d&resolution=86400" % (start, now))
    return [row[4] for row in d["data"]]


def option_surface():
    """Live BTC option surface: list of dicts (expiry_ms, strike, cp, mark, name) + spot."""
    bs = deribit("get_book_summary_by_currency?currency=BTC&kind=option")
    out, spot = [], None
    for x in bs:
        m = _NAME.match(x["instrument_name"])
        if not m or x.get("mark_price") is None:
            continue
        exp = time.mktime(time.strptime(m.group(1), "%d%b%y")) * 1000
        out.append({"expiry_ms": exp, "strike": float(m.group(2)), "cp": m.group(3),
                    "mark": x["mark_price"], "name": x["instrument_name"]})
        spot = x.get("underlying_price") or spot
    return out, spot


def ticker(instrument):
    """Best bid/ask (BTC) and mark for one instrument."""
    t = deribit("ticker?instrument_name=" + instrument)
    return {"bid": t.get("best_bid_price"), "ask": t.get("best_ask_price"),
            "mark": t.get("mark_price"), "index": t.get("index_price")}


def delivery_price(date_str):
    """Deribit BTC settlement (delivery) price for a past expiry, e.g. '26JUN26'.

    Returns None if not found; the caller falls back to the current index.
    """
    try:
        want = time.strftime("%Y-%m-%d", time.strptime(date_str, "%d%b%y"))
        d = deribit("get_delivery_prices?index_name=btc_usd&count=120")
        for row in d.get("data", []):
            if row.get("date") == want:
                return float(row["delivery_price"])
    except Exception:
        pass
    return None


def trailing_rv_30d():
    """Annualised 30-day realised vol from recent hourly Binance spot, or None."""
    try:
        url = "%s?symbol=BTCUSDT&interval=1h&limit=744" % BINANCE
        with urllib.request.urlopen(url, timeout=30) as r:
            kl = json.load(r)
        closes = [float(k[4]) for k in kl]
        rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
        mean_sq = sum(x * x for x in rets) / len(rets)
        return 100.0 * math.sqrt(mean_sq * 24 * 365)
    except Exception:
        return None
