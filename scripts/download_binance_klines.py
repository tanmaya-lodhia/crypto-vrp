"""Download hourly spot klines from data.binance.vision (public, no key).

Hourly bars give ~24 intraday returns per day, enough for a clean realised-vol
estimate while keeping files tiny (~45 KB/month). We pull completed months from
the monthly archive and the running month from the daily archive, then stitch
into one CSV per symbol.

Kline CSV columns (Binance):
  open_time, open, high, low, close, volume, close_time, quote_vol, count,
  taker_buy_base, taker_buy_quote, ignore

Usage: python download_binance_klines.py                 # BTCUSDT, ETHUSDT
       python download_binance_klines.py BTCUSDT 2021-03 # one symbol from month
"""

import os
import io
import sys
import csv
import time
import zipfile
import urllib.request
from datetime import date, timedelta

INTERVAL = os.environ.get("CRYPTO_VRP_INTERVAL", "1h")  # 1h default; 5m for the RV robustness pass
MBASE = "https://data.binance.vision/data/spot/monthly/klines"
DBASE = "https://data.binance.vision/data/spot/daily/klines"
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
START_DEFAULT = "2021-03"  # DVOL history starts 2021-03-24


def fetch_zip(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read()
    except Exception:
        return None


def parse_zip(blob):
    rows = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = z.namelist()[0]
        for line in z.read(name).decode().splitlines():
            f = line.split(",")
            # some recent files carry a header row; skip non-numeric open_time
            if not f[0].lstrip("-").isdigit():
                continue
            ts = int(f[0])
            # Binance switched newer klines to microsecond timestamps; normalise to ms
            if ts > 1_000_000_000_000_000:
                ts //= 1000
            rows.append((ts, f[1], f[2], f[3], f[4], f[5]))
    return rows


def months(start_ym):
    y, m = map(int, start_ym.split("-"))
    today = date.today()
    cur_first = date(today.year, today.month, 1)
    d = date(y, m, 1)
    while d < cur_first:
        yield "%04d-%02d" % (d.year, d.month)
        d = date(d.year + (d.month // 12), (d.month % 12) + 1, 1)


def current_month_days():
    today = date.today()
    d = date(today.year, today.month, 1)
    while d < today:  # exclude today (incomplete)
        yield d.isoformat()
        d += timedelta(days=1)


def download(symbol, start_ym):
    seen = {}  # open_time_ms -> row
    for ym in months(start_ym):
        url = "%s/%s/%s/%s-%s-%s.zip" % (MBASE, symbol, INTERVAL, symbol, INTERVAL, ym)
        blob = fetch_zip(url)
        if blob is None:
            print("  miss month", ym, flush=True)
            continue
        for row in parse_zip(blob):
            seen[row[0]] = row
        print("  month %s: %d total bars" % (ym, len(seen)), flush=True)
    for day in current_month_days():
        url = "%s/%s/%s/%s-%s-%s.zip" % (DBASE, symbol, INTERVAL, symbol, INTERVAL, day)
        blob = fetch_zip(url)
        if blob is None:
            continue
        for row in parse_zip(blob):
            seen[row[0]] = row
    return [seen[k] for k in sorted(seen)]


def write_csv(symbol, rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "klines_%s_%s.csv" % (symbol.lower(), INTERVAL))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["open_time_ms", "open", "high", "low", "close", "volume"])
        w.writerows(rows)
    first = time.strftime("%Y-%m-%d", time.gmtime(rows[0][0] / 1000))
    last = time.strftime("%Y-%m-%d", time.gmtime(rows[-1][0] / 1000))
    print("wrote %d bars -> %s (%s to %s)" % (len(rows), path, first, last), flush=True)


def main():
    global INTERVAL
    if len(sys.argv) > 1:
        symbols = [sys.argv[1].upper()]
        start = sys.argv[2] if len(sys.argv) > 2 else START_DEFAULT
        if len(sys.argv) > 3:
            INTERVAL = sys.argv[3]
    else:
        symbols, start = ["BTCUSDT", "ETHUSDT"], START_DEFAULT
    for sym in symbols:
        print("downloading %s %s klines ..." % (sym, INTERVAL), flush=True)
        write_csv(sym, download(sym, start))


if __name__ == "__main__":
    main()
