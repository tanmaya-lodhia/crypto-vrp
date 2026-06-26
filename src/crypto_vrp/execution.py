"""Phase 3 execution: turn an ENTER signal into concrete Deribit order tickets.

Pure logic only -- no network, no orders. The go_live.py script supplies live
quotes and (optionally, behind several gates) submits. The design bias is human
control: the default path prints tickets for you to place by hand, so no code bug
can fire a real order and no mainnet secret is needed.

Hard rails enforced here:
  * a micro-size ceiling (HARD_MAX_CONTRACTS) that the script cannot exceed;
  * Deribit's 0.1 BTC minimum / 0.1 step on order size;
  * order amounts and limit prices computed from live quotes, shorts sold at the
    bid and wings bought at the ask (marketable, conservative fills).
"""

import math

HARD_MAX_CONTRACTS = 0.1     # validation ceiling; raise only by editing this file
DERIBIT_MIN = 0.1            # exchange minimum BTC option order
DERIBIT_STEP = 0.1          # size increment

_SPEC = [
    ("short_put", "sell", "bid"), ("short_call", "sell", "bid"),
    ("long_put", "buy", "ask"), ("long_call", "buy", "ask"),
]


def cap_contracts(requested, hard_max=HARD_MAX_CONTRACTS):
    """Round down to the exchange step and clamp into [min, hard_max]."""
    n = math.floor(max(requested, 0.0) / DERIBIT_STEP) * DERIBIT_STEP
    n = min(n, hard_max)
    return round(max(n, DERIBIT_MIN), 1)


def max_loss_usd(structure, contracts):
    """Approximate USD max loss for the position (per-contract cap x size)."""
    return structure["max_loss_usd"] * contracts


def build_tickets(structure, contracts, leg_quotes):
    """Four order tickets for the short condor, or None if a quote is missing.

    leg_quotes: {instrument_name: {"bid": .., "ask": ..}} in BTC. Shorts are sold
    at the bid, wings bought at the ask (cross the spread for a fill).
    """
    tickets = []
    for key, direction, px_side in _SPEC:
        leg = structure["legs"][key]
        q = leg_quotes.get(leg["name"], {})
        price = q.get(px_side)
        if price is None:
            return None
        tickets.append({
            "instrument": leg["name"], "direction": direction,
            "amount": contracts, "limit_btc": price,
            "role": key, "strike": leg["strike"],
        })
    return tickets


def preflight(signal, contracts, structure, max_loss_cap_usd):
    """Refuse to trade unless every safety condition holds. Returns (ok, reason)."""
    if signal.get("decision") != "ENTER":
        return False, "signal is not ENTER (never sell vol when the filter is flat)"
    if contracts <= 0 or contracts > HARD_MAX_CONTRACTS + 1e-9:
        return False, "size %.2f outside the micro cap (0 < n <= %.2f)" % (contracts, HARD_MAX_CONTRACTS)
    ml = max_loss_usd(structure, contracts)
    if ml > max_loss_cap_usd:
        return False, "max loss ~$%.0f exceeds the cap $%.0f" % (ml, max_loss_cap_usd)
    return True, "ok"
