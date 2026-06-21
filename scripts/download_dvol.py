"""Download full daily DVOL history from Deribit (public API, no key).

DVOL is Deribit's 30-day implied-volatility index (a crypto VIX), available for
BTC and ETH from 2023-09 to today. The endpoint returns at most 1000 points per
request, so we page backwards from now in chunks until the API stops returning
new data.

Endpoint: public/get_volatility_index_data
  -> {"result": {"data": [[ts_ms, open, high, low, close], ...]}}

Usage: python download_dvol.py            # BTC and ETH, full history
       python download_dvol.py BTC        # one currency
"""

import os
import sys
import json
import time
import urllib.request

BASE = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
DAY_MS = 86400 * 1000
RES = 86400  # daily resolution


def fetch(currency, start_ms, end_ms):
    url = ("%s?currency=%s&start_timestamp=%d&end_timestamp=%d&resolution=%d"
           % (BASE, currency, start_ms, end_ms, RES))
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return json.load(resp)["result"]["data"]
        except Exception as e:
            print("  retry %d: %s" % (attempt + 1, e), flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("failed after retries: %s" % url)


def download(currency):
    # Page backwards: each call asks for ~900 days ending at `end`, then we move
    # `end` to just before the oldest row returned. Stop when nothing new comes.
    end = int(time.time() * 1000)
    span = 900 * DAY_MS
    seen = {}  # ts_ms -> row
    while True:
        start = end - span
        data = fetch(currency, start, end)
        if not data:
            break
        new = 0
        for row in data:
            if row[0] not in seen:
                seen[row[0]] = row
                new += 1
        oldest = min(r[0] for r in data)
        print("  %s: got %d rows (%d new), oldest=%s"
              % (currency, len(data), new, _date(oldest)), flush=True)
        if new == 0:
            break
        end = oldest - DAY_MS
        time.sleep(0.2)
    return [seen[k] for k in sorted(seen)]


def _date(ms):
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def write_csv(currency, rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "dvol_%s.csv" % currency.lower())
    with open(path, "w") as f:
        f.write("timestamp_ms,date,open,high,low,close\n")
        for ts, o, h, l, c in rows:
            f.write("%d,%s,%s,%s,%s,%s\n" % (ts, _date(ts), o, h, l, c))
    print("wrote %d rows -> %s (%s to %s)"
          % (len(rows), path, _date(rows[0][0]), _date(rows[-1][0])), flush=True)


def main():
    currencies = [sys.argv[1].upper()] if len(sys.argv) > 1 else ["BTC", "ETH"]
    for cur in currencies:
        print("downloading DVOL for %s ..." % cur, flush=True)
        rows = download(cur)
        write_csv(cur, rows)


if __name__ == "__main__":
    main()
