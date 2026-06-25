"""Phase 1 signal engine: turn the research into a daily, advisory short-vol call.

Pure decision logic, no I/O and no order placement -- the script run_signal.py
feeds it live Deribit data and logs the recommendation. The rules come straight
from the paper:

  * BTC only (ETH was not harvestable).
  * Sell vol only when implied is *expensive*: the premium concentrated almost
    entirely in the top DVOL tercile, so we gate entry on a regime filter.
  * Cap the tail: recommend a defined-risk short iron condor (short strangle with
    long protective wings), never naked short vol, because the premium is given
    back in crashes.
  * Size to a fixed max-loss budget per cycle.

The structure economics here treat options as USD-linear for transparency; Deribit
BTC options are inverse-settled (premium in BTC, payoff in BTC at the settlement
index), so the USD max-loss figure is a Phase-1 approximation to be made exact in
the Phase-2 paper-trading layer. Nothing here trades; it only advises.
"""

import math

HORIZON_DAYS = 30
SHORT_SIGMA = 1.0      # short strikes ~1 std out (~16-delta)
WING_SIGMA = 2.0       # long protective wings ~2 std out
UPPER_Q = 0.66         # "expensive" = at/above the top-tercile DVOL threshold


def horizon_move(spot, dvol, horizon_days=HORIZON_DAYS):
    """One-standard-deviation spot move over the horizon implied by DVOL (USD)."""
    return spot * (dvol / 100.0) * math.sqrt(horizon_days / 365.0)


def regime_state(dvol_hist, lookback=504, upper_q=UPPER_Q):
    """Is implied vol currently expensive relative to its recent regime?

    dvol_hist: chronological list/Series of daily DVOL closes (latest last).
    Returns the current level, the top-tercile threshold over the lookback, the
    current percentile, and whether we are in the elevated (sellable) regime.
    """
    hist = list(dvol_hist)[-lookback:]
    current = hist[-1]
    s = sorted(hist)
    threshold = s[min(int(upper_q * len(s)), len(s) - 1)]
    pct = sum(1 for x in hist if x <= current) / len(hist)
    return {
        "dvol": current,
        "threshold": threshold,
        "percentile": pct,
        "elevated": current >= threshold,
        "n": len(hist),
    }


def _nearest_strike(strikes, target):
    return min(strikes, key=lambda k: abs(k - target))


def select_iron_condor(spot, dvol, options, horizon_days=HORIZON_DAYS,
                       short_sigma=SHORT_SIGMA, wing_sigma=WING_SIGMA):
    """Pick a defined-risk short iron condor from the listed surface.

    options: list of dicts with keys expiry_ms, strike, cp ('C'/'P'), mark (BTC).
    Chooses the expiry nearest the horizon, then short strikes ~short_sigma out
    and long wings ~wing_sigma out, snapped to listed strikes. Returns the four
    legs, the net credit (BTC and USD), the approximate USD max loss per contract,
    and the breakevens, or None if the surface is too sparse.
    """
    valid = [o for o in options if o.get("mark") is not None and o.get("expiry_ms")]
    if not valid:
        return None
    expiries = sorted({o["expiry_ms"] for o in valid})
    target_ms = expiries[0]  # caller passes a pre-filtered horizon if desired
    # nearest expiry to the horizon among those present
    now_like = min(expiries)
    target_ms = min(expiries, key=lambda e: abs(e - (now_like + horizon_days * 86400e3)))
    chain = [o for o in valid if o["expiry_ms"] == target_ms]
    puts = {o["strike"]: o for o in chain if o["cp"] == "P"}
    calls = {o["strike"]: o for o in chain if o["cp"] == "C"}
    if len(puts) < 2 or len(calls) < 2:
        return None

    move = horizon_move(spot, dvol, horizon_days)
    kp_s = _nearest_strike([k for k in puts if k < spot] or list(puts), spot - short_sigma * move)
    kc_s = _nearest_strike([k for k in calls if k > spot] or list(calls), spot + short_sigma * move)
    kp_l = _nearest_strike([k for k in puts if k < kp_s] or list(puts), spot - wing_sigma * move)
    kc_l = _nearest_strike([k for k in calls if k > kc_s] or list(calls), spot + wing_sigma * move)
    if len({kp_l, kp_s}) < 2 or len({kc_s, kc_l}) < 2:
        return None  # not enough distinct strikes for a spread

    credit_btc = (puts[kp_s]["mark"] + calls[kc_s]["mark"]
                  - puts[kp_l]["mark"] - calls[kc_l]["mark"])
    credit_usd = credit_btc * spot
    put_width = kp_s - kp_l
    call_width = kc_l - kc_s
    max_loss_usd = max(put_width, call_width) - credit_usd  # USD-linear approx
    return {
        "expiry_ms": target_ms,
        "short_put": kp_s, "long_put": kp_l,
        "short_call": kc_s, "long_call": kc_l,
        "credit_btc": credit_btc, "credit_usd": credit_usd,
        "max_loss_usd": max_loss_usd,
        "be_low": kp_s - credit_usd, "be_high": kc_s + credit_usd,
        "legs": {
            "short_put": puts[kp_s], "long_put": puts[kp_l],
            "short_call": calls[kc_s], "long_call": calls[kc_l],
        },
    }


def size_position(max_loss_usd_per_contract, capital_usd, risk_frac=0.02):
    """Number of condors so that the defined max loss is at most risk_frac of capital."""
    if max_loss_usd_per_contract <= 0:
        return 0
    return int(capital_usd * risk_frac // max_loss_usd_per_contract)


def build_signal(dvol_hist, spot, options, trailing_rv=None,
                 capital_usd=10_000, risk_frac=0.02, horizon_days=HORIZON_DAYS):
    """Combine regime filter, carry check, structure and sizing into one call.

    Entry requires the elevated DVOL regime AND positive carry (DVOL above
    trailing realised vol, when supplied) -- do not sell vol that is already cheap
    relative to what just realised. Otherwise the recommendation is FLAT.
    """
    reg = regime_state(dvol_hist)
    carry = (reg["dvol"] - trailing_rv) if trailing_rv is not None else None
    carry_ok = (carry is None) or (carry > 0)
    out = {
        "decision": "FLAT", "regime": reg, "carry": carry,
        "spot": spot, "structure": None, "contracts": 0,
    }
    if not (reg["elevated"] and carry_ok):
        out["reason"] = ("regime not elevated" if not reg["elevated"]
                         else "carry not positive")
        return out
    ic = select_iron_condor(spot, reg["dvol"], options, horizon_days)
    if ic is None:
        out["reason"] = "no tradeable condor on the live surface"
        return out
    out["structure"] = ic
    out["contracts"] = size_position(ic["max_loss_usd"], capital_usd, risk_frac)
    out["decision"] = "ENTER" if out["contracts"] > 0 else "FLAT"
    if out["contracts"] == 0:
        out["reason"] = "max loss per contract exceeds risk budget"
    return out
