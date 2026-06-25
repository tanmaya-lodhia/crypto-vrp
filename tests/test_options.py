"""Black-Scholes pricing/greeks and the delta-hedged straddle, known answers."""

import numpy as np
import pytest

from crypto_vrp import options


class TestStraddlePrice:
    def test_atm_call_equals_put(self):
        # At S = K, r = 0, the call and put have equal value, so the straddle
        # is exactly twice either leg.
        S = K = 100.0
        sig, T = 0.5, 0.25
        d1 = options._d1(S, K, sig, T)
        d2 = d1 - sig * np.sqrt(T)
        from scipy.stats import norm
        call = S * norm.cdf(d1) - K * norm.cdf(d2)
        assert options.straddle_price(S, K, sig, T) == pytest.approx(2 * call, rel=1e-12)

    def test_increases_with_vol_and_time(self):
        base = options.straddle_price(100, 100, 0.5, 0.25)
        assert options.straddle_price(100, 100, 0.8, 0.25) > base
        assert options.straddle_price(100, 100, 0.5, 0.5) > base

    def test_zero_vol_or_expiry_is_intrinsic(self):
        assert options.straddle_price(110, 100, 0.0, 0.25) == pytest.approx(10.0)
        assert options.straddle_price(110, 100, 0.5, 0.0) == pytest.approx(10.0)


class TestStraddleDelta:
    def test_atm_delta_small_and_positive(self):
        # Spot-ATM BS straddle delta is 2 N(d1) - 1 with d1 > 0: small, positive.
        d = options.straddle_delta(100, 100, 0.5, 0.25)
        assert 0 < d < 0.15

    def test_deep_itm_and_otm_limits(self):
        assert options.straddle_delta(500, 100, 0.5, 0.25) == pytest.approx(1.0, abs=1e-3)
        assert options.straddle_delta(20, 100, 0.5, 0.25) == pytest.approx(-1.0, abs=1e-3)

    def test_expiry_is_sign(self):
        assert options.straddle_delta(110, 100, 0.5, 0.0) == 1.0
        assert options.straddle_delta(90, 100, 0.5, 0.0) == -1.0


class TestHedgedStraddlePnl:
    def test_flat_path_keeps_premium(self):
        # No spot moves: zero payoff, zero hedge P&L, zero cost -> keep premium,
        # which per unit spot is straddle_price(S,S,sigma,T)/S.
        path = np.full(31, 100.0)
        sig, T = 0.6, 30 / 365.0
        pnl = options.hedged_short_straddle_pnl(path, sig, horizon_days=30, tc_bps=0.0)
        expected = options.straddle_price(100, 100, sig, T) / 100.0
        assert pnl == pytest.approx(expected, rel=1e-9)

    def test_high_realized_vol_loses_versus_flat(self):
        flat = np.full(31, 100.0)
        rng = np.random.default_rng(0)
        # large daily moves -> realized >> implied -> short gamma bleeds
        steps = rng.normal(0, 0.08, 30)
        wild = 100.0 * np.exp(np.concatenate([[0], np.cumsum(steps)]))
        sig = 0.6
        p_flat = options.hedged_short_straddle_pnl(flat, sig, tc_bps=0.0)
        p_wild = options.hedged_short_straddle_pnl(wild, sig, tc_bps=0.0)
        assert p_wild < p_flat

    def test_cost_and_haircut_reduce_pnl(self):
        rng = np.random.default_rng(1)
        path = 100.0 * np.exp(np.concatenate([[0], np.cumsum(rng.normal(0, 0.02, 30))]))
        sig = 0.6
        base = options.hedged_short_straddle_pnl(path, sig, tc_bps=0.0, iv_haircut=0.0)
        costly = options.hedged_short_straddle_pnl(path, sig, tc_bps=10.0, iv_haircut=0.0)
        haircut = options.hedged_short_straddle_pnl(path, sig, tc_bps=0.0, iv_haircut=0.02)
        assert costly < base
        assert haircut < base


class TestIronCondor:
    def test_flat_path_keeps_credit(self):
        path = np.full(31, 100.0)
        pnl, credit, max_loss = options.iron_condor_pnl(path, 0.6)
        assert credit > 0
        assert pnl == pytest.approx(credit, rel=1e-9)  # both legs expire worthless
        assert max_loss > 0

    def test_deep_crash_hits_defined_max_loss(self):
        # spot collapses far below the long put: loss is capped at the defined max
        path = np.concatenate([[100.0], np.full(30, 20.0)])
        pnl, credit, max_loss = options.iron_condor_pnl(path, 0.6)
        assert pnl == pytest.approx(-max_loss, abs=1e-9)

    def test_loss_never_exceeds_defined_max(self):
        rng = np.random.default_rng(7)
        _, _, max_loss = options.iron_condor_pnl(np.full(31, 100.0), 0.6)
        for _ in range(50):
            path = 100.0 * np.exp(np.concatenate([[0], np.cumsum(rng.normal(0, 0.06, 30))]))
            pnl = options.iron_condor_pnl(path, 0.6)[0]
            assert pnl >= -max_loss - 1e-9
