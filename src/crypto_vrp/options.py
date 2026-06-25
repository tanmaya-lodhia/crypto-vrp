"""Black-Scholes pricing/greeks and a discretely delta-hedged short-straddle
backtest along the realized spot path.

Deribit's public API exposes option prices live only, so a historical option
backtest must model the prices. We price a 1-month ATM straddle with Black-
Scholes at the entry implied vol (DVOL[t]) and then walk it forward over the
actual realized spot path, delta-hedging on a fixed step and paying a spot
transaction cost per rehedge. The terminal P&L of a short delta-hedged straddle
is the realistic, path-dependent analogue of the variance-swap premium: it earns
theta priced at implied vol and pays realized gamma, net of hedge slippage.

Rates are taken as zero (crypto options carry no deterministic carry comparable
to the vol effects studied here); K = spot ATM. Both are stated assumptions.
"""

import numpy as np
from scipy.stats import norm


def _d1(S, K, sigma, T):
    return (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))


def straddle_price(S, K, sigma, T):
    """Price of a long ATM-ish straddle (call + put), r = 0."""
    if T <= 0 or sigma <= 0:
        return abs(S - K)
    d1 = _d1(S, K, sigma, T)
    d2 = d1 - sigma * np.sqrt(T)
    call = S * norm.cdf(d1) - K * norm.cdf(d2)
    put = K * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call + put


def straddle_delta(S, K, sigma, T):
    """Delta of a long straddle, 2 N(d1) - 1 (≈0 at the money)."""
    if T <= 0 or sigma <= 0:
        return float(np.sign(S - K))
    return 2 * norm.cdf(_d1(S, K, sigma, T)) - 1.0


def bs_call(S, K, sigma, T):
    """Black-Scholes call, r = 0."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0)
    d1 = _d1(S, K, sigma, T)
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * norm.cdf(d2)


def bs_put(S, K, sigma, T):
    """Black-Scholes put, r = 0."""
    if T <= 0 or sigma <= 0:
        return max(K - S, 0.0)
    d1 = _d1(S, K, sigma, T)
    d2 = d1 - sigma * np.sqrt(T)
    return K * norm.cdf(-d2) - S * norm.cdf(-d1)


def iron_condor_pnl(path, sigma_atm, horizon_days=30, short_sigma=1.0,
                    wing_sigma=2.0, skew=0.0):
    """Held-to-expiry P&L of a *short* iron condor, per unit spot.

    The deployable structure: sell a strangle ~`short_sigma` std out, buy
    protective wings ~`wing_sigma` std out, hold to expiry. Strikes are set off
    the ATM implied move; each leg is priced by Black--Scholes at a skew-adjusted
    vol, iv(K) = sigma_atm * (1 - skew * ln(K/S0)), so a positive `skew` makes
    out-of-the-money puts (K < S0) richer, the empirical crypto put skew. Pricing
    the wings at flat ATM vol (skew = 0) understates their cost and flatters the
    strategy, so `skew` is the key modelling lever and the result is suggestive,
    not a clean backtest on observed prices.

    Returns (pnl, credit, max_loss), all per unit spot. Loss is capped by the
    wings -- this is defined risk by construction.
    """
    S0 = path[0]
    ST = path[-1]
    T = horizon_days / 365.0
    mf = sigma_atm * np.sqrt(T)              # one-sigma move fraction
    kp_s, kc_s = S0 * (1 - short_sigma * mf), S0 * (1 + short_sigma * mf)
    kp_l, kc_l = S0 * (1 - wing_sigma * mf), S0 * (1 + wing_sigma * mf)

    def vol(K):
        return max(sigma_atm * (1 - skew * np.log(K / S0)), 1e-6)

    credit = (bs_put(S0, kp_s, vol(kp_s), T) + bs_call(S0, kc_s, vol(kc_s), T)
              - bs_put(S0, kp_l, vol(kp_l), T) - bs_call(S0, kc_l, vol(kc_l), T))
    put_loss = min(max(kp_s - ST, 0.0), kp_s - kp_l)
    call_loss = min(max(ST - kc_s, 0.0), kc_l - kc_s)
    pnl = credit - put_loss - call_loss
    max_loss = max(kp_s - kp_l, kc_l - kc_s) - credit
    return pnl / S0, credit / S0, max_loss / S0


def hedged_short_straddle_pnl(path, sigma, horizon_days=30, tc_bps=5.0,
                              iv_haircut=0.0):
    """Terminal P&L of a short, delta-hedged 1-month ATM straddle, per unit spot.

    Parameters
    ----------
    path : 1-D array of spot levels along the holding window, path[0] = entry.
    sigma : entry implied vol (annualised, e.g. 0.6 for DVOL 60).
    tc_bps : spot transaction cost per rehedge, in basis points of notional.
    iv_haircut : option entry spread (annualised vol, e.g. 0.004 for 0.4 vol pts).
        We are short, so we receive the *bid*: the premium is priced at
        sigma - iv_haircut while the hedge still uses sigma. Combines the option
        bid-ask with the spot-hedge bleed for a both-frictions estimate.

    We are short the straddle, so we hold q = straddle_delta(long) units of spot
    to neutralise. P&L = premium - terminal payoff + hedge P&L - hedge costs,
    normalised by entry spot so BTC and ETH are comparable across price levels.
    """
    S0 = path[0]
    K = S0
    n = len(path) - 1
    if n <= 0:
        return np.nan
    dt = (horizon_days / 365.0) / n
    tc = tc_bps / 1e4

    sell_sigma = max(sigma - iv_haircut, 1e-6)
    premium = straddle_price(S0, K, sell_sigma, T=horizon_days / 365.0)
    q_prev = 0.0
    hedge_pnl = 0.0
    cost = 0.0
    for i in range(n):
        T_rem = (horizon_days / 365.0) - i * dt
        q = straddle_delta(path[i], K, sigma, T_rem)  # spot held over [i, i+1]
        cost += abs(q - q_prev) * path[i] * tc          # rehedge trade cost
        hedge_pnl += q * (path[i + 1] - path[i])
        q_prev = q
    cost += abs(q_prev) * path[-1] * tc                  # unwind hedge at expiry
    payoff = abs(path[-1] - K)                           # short pays intrinsic

    return (premium - payoff + hedge_pnl - cost) / S0
