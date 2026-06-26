"""Phase 3: arm the BTC condor for live execution. Defaults to printing tickets.

MODES
  (default)        dry run: print the exact order tickets to place BY HAND on
                   Deribit. Places nothing. No API keys needed. Safest.
  --submit         submit via the Deribit API. Defaults to TESTNET
                   (test.deribit.com, no real money) to validate the pipeline.
  --submit --mainnet   real money. Requires env keys, passes every gate, and asks
                   for a typed confirmation. Intended to be run BY YOU, not by any
                   automation.

Gates on any submission: signal must be ENTER, size <= the micro cap in
execution.py, approximate max loss <= --max-loss, and (mainnet) a typed YES.

Env for --submit: DERIBIT_CLIENT_ID, DERIBIT_CLIENT_SECRET (testnet or mainnet
keys to match the target). Usage:
  python go_live.py                      # dry run, micro size
  python go_live.py --max-loss 800       # dry run, set the loss tolerance
  python go_live.py --submit             # TESTNET submit (validation)
  python go_live.py --submit --mainnet   # REAL money (you run this)
"""

import os
import sys
import json
import urllib.request
from datetime import datetime, timezone

from crypto_vrp import execution as ex, live, signal as sig

CAPITAL, RISK = 10_000.0, 0.02
DEFAULT_MAX_LOSS = 800.0     # USD; deliberately conscious, ~min-size condor risk


def arg(flag, default=None, cast=str):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if cast is bool:
            return True
        return cast(sys.argv[i + 1])
    return default


def leg_quotes(structure):
    q = {}
    for key in ("short_put", "short_call", "long_put", "long_call"):
        name = structure["legs"][key]["name"]
        q[name] = live.ticker(name)
    return q


def print_tickets(tickets, structure, contracts, max_loss):
    print("  ORDER TICKETS (place these on Deribit, %s contracts each):" % contracts)
    for t in tickets:
        print("    %-4s %-22s  %.1f @ limit %.4f BTC   [%s]"
              % (t["direction"].upper(), t["instrument"], t["amount"],
                 t["limit_btc"], t["role"]))
    credit = sum((t["limit_btc"] if t["direction"] == "sell" else -t["limit_btc"])
                 for t in tickets) * contracts
    print("    net credit ~%.5f BTC | approx max loss ~$%.0f (cap $%.0f)"
          % (credit, ex.max_loss_usd(structure, contracts), max_loss))


# ── Deribit authenticated submission (only on --submit; you run this) ──────────

def auth(base):
    cid, sec = os.environ.get("DERIBIT_CLIENT_ID"), os.environ.get("DERIBIT_CLIENT_SECRET")
    if not (cid and sec):
        raise SystemExit("set DERIBIT_CLIENT_ID and DERIBIT_CLIENT_SECRET to submit")
    url = ("%s/api/v2/public/auth?grant_type=client_credentials"
           "&client_id=%s&client_secret=%s" % (base, cid, sec))
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)["result"]["access_token"]


def submit_ticket(base, token, t):
    ep = "private/buy" if t["direction"] == "buy" else "private/sell"
    url = ("%s/api/v2/%s?instrument_name=%s&amount=%.1f&type=limit&price=%.4f"
           % (base, ep, t["instrument"], t["amount"], t["limit_btc"]))
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["result"]


def do_submit(tickets, mainnet):
    base = "https://www.deribit.com" if mainnet else "https://test.deribit.com"
    where = "MAINNET (real money)" if mainnet else "testnet (no real money)"
    if mainnet:
        if input("  Type 'GO LIVE' to submit to %s: " % where) != "GO LIVE":
            print("  aborted."); return
    token = auth(base)
    print("  submitting %d legs to %s ..." % (len(tickets), where))
    for t in tickets:
        res = submit_ticket(base, token, t)
        oid = res.get("order", {}).get("order_id", "?")
        print("    %s %s x%.1f -> order %s" % (t["direction"], t["instrument"], t["amount"], oid))


def main():
    submit = "--submit" in sys.argv
    mainnet = "--mainnet" in sys.argv
    max_loss = arg("--max-loss", DEFAULT_MAX_LOSS, float)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

    dvol = live.dvol_history()
    options, spot = live.option_surface()
    trv = live.trailing_rv_30d()
    s = sig.build_signal(dvol, spot, options, trailing_rv=trv,
                         capital_usd=CAPITAL, risk_frac=RISK)

    print("=" * 64)
    print("GO-LIVE %s | DVOL %.1f | signal %s | mode %s"
          % (stamp, s["regime"]["dvol"], s["decision"],
             ("SUBMIT-" + ("mainnet" if mainnet else "testnet")) if submit else "dry-run"))
    if s["decision"] != "ENTER":
        print("  FLAT (%s). Nothing to arm; re-run when the regime turns elevated."
              % s.get("reason", ""))
        return

    contracts = ex.cap_contracts(ex.HARD_MAX_CONTRACTS)   # micro validation size
    ok, why = ex.preflight(s, contracts, s["structure"], max_loss)
    if not ok:
        print("  BLOCKED: %s" % why)
        return
    quotes = leg_quotes(s["structure"])
    tickets = ex.build_tickets(s["structure"], contracts, quotes)
    if tickets is None:
        print("  cannot build tickets: a leg has no live quote.")
        return
    print_tickets(tickets, s["structure"], contracts, max_loss)
    if submit:
        do_submit(tickets, mainnet)
    else:
        print("  dry run: nothing submitted. Place by hand, or use --submit (testnet).")


if __name__ == "__main__":
    main()
