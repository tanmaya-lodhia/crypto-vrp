"""Phase 2 paper-trading engine: exact Deribit inverse-settlement P&L.

Deribit BTC options are inverse: the contract is on 1 BTC, strikes are in USD, but
premium and settlement are paid in BTC. A long option's settlement value in BTC is
its USD intrinsic divided by the settlement (index) price:

    call -> max(0, S_T - K) / S_T ,   put -> max(0, K - S_T) / S_T    [BTC]

This is what Phase 1's USD-linear max-loss only approximated. Here everything is
computed in BTC and converted to USD at the relevant spot only for reporting.

A position is a short iron condor: short put + short call (we collect premium and
owe their settlement), long put + long call wings (we pay premium and receive
their settlement). All functions are pure -- the run_paper.py script supplies live
fills/quotes and persists the ledger.

Leg dict: {"name", "cp" ("C"/"P"), "strike", "side" ("short"/"long"), "fill_btc"}.
"""


def inverse_payoff(cp, strike, settle_price):
    """Settlement value of one *long* option, in BTC (intrinsic USD / settle)."""
    if settle_price <= 0:
        return 0.0
    intrinsic = max(0.0, settle_price - strike) if cp == "C" else max(0.0, strike - settle_price)
    return intrinsic / settle_price


def condor_credit(legs):
    """Net BTC received at entry: short fills collected minus long fills paid."""
    credit = 0.0
    for leg in legs:
        credit += leg["fill_btc"] if leg["side"] == "short" else -leg["fill_btc"]
    return credit


def settle_pnl(legs, settle_price):
    """Realised BTC P&L per contract of the short condor held to settlement.

    P&L = entry credit + (wings received) - (short legs owed), all in BTC.
    """
    credit = condor_credit(legs)
    cashflow = 0.0
    for leg in legs:
        v = inverse_payoff(leg["cp"], leg["strike"], settle_price)
        cashflow += v if leg["side"] == "long" else -v
    return credit + cashflow


def mark_to_market(legs, quotes):
    """Unrealised BTC P&L per contract: credit minus the cost to close now.

    Closing buys back the shorts at the ask and sells the wings at the bid.
    quotes: {instrument_name: {"bid": .., "ask": ..}} in BTC.
    """
    credit = condor_credit(legs)
    cost_to_close = 0.0
    for leg in legs:
        q = quotes.get(leg["name"], {})
        if leg["side"] == "short":
            px = q.get("ask")          # buy back the short
            if px is None:
                return None
            cost_to_close += px
        else:
            px = q.get("bid")          # sell the long wing
            if px is None:
                return None
            cost_to_close -= px
    return credit - cost_to_close


def build_legs(structure, leg_quotes):
    """Assemble the four legs with realistic entry fills from live quotes.

    Sell the shorts at the bid, buy the wings at the ask (cross the spread).
    structure: the select_iron_condor() output; leg_quotes: {name: {bid, ask}}.
    Returns the legs list, or None if any quote is missing.
    """
    spec = [
        ("short_put", "P", "short", "bid"), ("short_call", "C", "short", "bid"),
        ("long_put", "P", "long", "ask"), ("long_call", "C", "long", "ask"),
    ]
    legs = []
    for key, cp, side, px_side in spec:
        leg = structure["legs"][key]
        q = leg_quotes.get(leg["name"], {})
        fill = q.get(px_side)
        if fill is None:
            return None
        legs.append({"name": leg["name"], "cp": cp, "strike": leg["strike"],
                     "side": side, "fill_btc": fill})
    return legs
