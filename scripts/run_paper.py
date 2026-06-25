"""Phase 2 paper trading: open/mark/settle the condor on live quotes. No real orders.

Each run:
  1. settle any open paper position whose expiry has passed (Deribit delivery
     price, exact inverse-settlement P&L);
  2. mark remaining open positions to market on live bid/ask;
  3. if the signal says ENTER and nothing is open, open a new paper position at
     realistic fills (sell shorts at bid, buy wings at ask);
  4. persist state to data/paper_state.json and closed trades to
     data/paper_ledger.csv.

State and ledger live under data/ (git-ignored). Nothing here places real orders.

Usage: python run_paper.py [capital_usd] [risk_frac]
"""

import os
import csv
import sys
import json
from datetime import datetime, timezone

from crypto_vrp import live, paper, signal as sig

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
STATE = os.path.join(DATA, "paper_state.json")
LEDGER = os.path.join(DATA, "paper_ledger.csv")


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"open": [], "closed": []}


def save_state(state):
    os.makedirs(DATA, exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(state, f, indent=2)


def fmt_expiry(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%d%b%y").upper()


def settle_due(state, spot_now):
    now_ms = datetime.now(timezone.utc).timestamp() * 1000
    still_open = []
    for pos in state["open"]:
        if pos["expiry_ms"] > now_ms:
            still_open.append(pos)
            continue
        settle = live.delivery_price(pos["expiry_str"]) or spot_now
        pnl_btc = paper.settle_pnl(pos["legs"], settle) * pos["contracts"]
        pos.update(status="closed", settle_price=settle,
                   realized_pnl_btc=pnl_btc, realized_pnl_usd=pnl_btc * settle,
                   closed=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"))
        state["closed"].append(pos)
        append_ledger(pos)
        print("  settled %s at %.0f: realised %.5f BTC (~$%.0f)"
              % (pos["expiry_str"], settle, pnl_btc, pos["realized_pnl_usd"]))
    state["open"] = still_open


def mark_open(state, spot_now):
    for pos in state["open"]:
        quotes = {leg["name"]: live.ticker(leg["name"]) for leg in pos["legs"]}
        mtm = paper.mark_to_market(pos["legs"], quotes)
        if mtm is None:
            print("  open %s: mark unavailable (missing quote)" % pos["expiry_str"])
            continue
        print("  open %s: unrealised %.5f BTC (~$%.0f), credit %.5f BTC"
              % (pos["expiry_str"], mtm * pos["contracts"],
                 mtm * pos["contracts"] * spot_now, pos["credit_btc"]))


def try_open(state, s, spot_now):
    if state["open"]:
        print("  position already open; not stacking.")
        return
    ic = s["structure"]
    quotes = {ic["legs"][k]["name"]: live.ticker(ic["legs"][k]["name"])
              for k in ("short_put", "short_call", "long_put", "long_call")}
    legs = paper.build_legs(ic, quotes)
    if legs is None:
        print("  cannot open: a leg has no quote.")
        return
    credit = paper.condor_credit(legs)
    pos = {
        "id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ"),
        "opened": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "expiry_ms": ic["expiry_ms"], "expiry_str": fmt_expiry(ic["expiry_ms"]),
        "contracts": s["contracts"], "entry_spot": spot_now,
        "credit_btc": credit, "model_credit_usd": ic["credit_usd"],
        "legs": legs, "status": "open",
    }
    state["open"].append(pos)
    print("  OPENED condor %s x%d: credit %.5f BTC (~$%.0f); model credit ~$%.0f"
          % (pos["expiry_str"], pos["contracts"], credit, credit * spot_now,
             ic["credit_usd"]))


def append_ledger(pos):
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["opened", "closed", "expiry", "contracts", "entry_spot",
                        "settle_price", "credit_btc", "realized_pnl_btc",
                        "realized_pnl_usd"])
        w.writerow([pos["opened"], pos["closed"], pos["expiry_str"], pos["contracts"],
                    "%.0f" % pos["entry_spot"], "%.0f" % pos["settle_price"],
                    "%.6f" % pos["credit_btc"], "%.6f" % pos["realized_pnl_btc"],
                    "%.0f" % pos["realized_pnl_usd"]])


def main():
    capital = float(sys.argv[1]) if len(sys.argv) > 1 else 10_000.0
    risk = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

    dvol = live.dvol_history()
    options, spot = live.option_surface()
    trv = live.trailing_rv_30d()
    s = sig.build_signal(dvol, spot, options, trailing_rv=trv,
                         capital_usd=capital, risk_frac=risk)
    state = load_state()

    print("=" * 64)
    print("BTC paper trading  %s | DVOL %.1f | signal %s"
          % (stamp, s["regime"]["dvol"], s["decision"]))
    settle_due(state, spot)
    mark_open(state, spot)
    if s["decision"] == "ENTER":
        try_open(state, s, spot)
    else:
        print("  signal FLAT (%s); no new position." % s.get("reason", ""))
    save_state(state)
    realized = sum(p.get("realized_pnl_usd", 0.0) for p in state["closed"])
    print("  open: %d | closed: %d | cumulative realised ~$%.0f"
          % (len(state["open"]), len(state["closed"]), realized))


if __name__ == "__main__":
    main()
